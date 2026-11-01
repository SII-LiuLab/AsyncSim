"""Real WebSocket/codec batch handoff, synthetic physics and deterministic policy."""
# ruff: noqa: E402

from pathlib import Path
import sys
from threading import Thread
import time
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from manimux.cli import load_config
from manimux.policies.xpolicylab.ws_client import pack_frame, unpack_frame

from async_benchmark.scheduled_manimux_executor import (
    EnvBinding,
    EnvBoundClient,
    ScheduledManiMuxExecutor,
    _limit_cleanup_timeout,
    xpolicylab_connector_factory,
)
from async_benchmark.scheduled_robodojo_runtime import ScheduledRoboDojoRuntime
from async_runtime.env_context import EnvContext
from async_runtime.episode import AsyncEpisodeRuntime
from async_runtime.multi_scene_stepper import MultiSceneStepper
from async_server.scheduled_runtime import ScheduledSimulatorLoop
from async_server.server import AsyncSimServer
from async_server.transport import WebSocketTransport, WebSocketTransportThread


class FakeEvalGroup(ScheduledRoboDojoRuntime):
    def __init__(self, num_envs=2):
        self.num_envs = num_envs
        self._closed = False
        self.contexts = []
        self.started = self.prepared = False
        self.active_envs = tuple(range(num_envs))
        self.commands = [[] for _ in range(num_envs)]
        for i in range(num_envs):
            runtime = AsyncEpisodeRuntime()
            runtime.register_stream(
                "proprio.joint_state",
                250,
                lambda s, t, i=i: {i: {"left_joints": [i * 0.5] * 2, "right_joints": [i * 0.5] * 2}},
                capacity=32,
            )
            runtime.register_stream(
                "camera.head.rgb", 25, lambda s, t, i=i: {i: np.full((8, 8, 3), i * 100, dtype=np.uint8)}
            )
            runtime.set_command_handlers({"left_arm": 2, "right_arm": 2}, self.commands[i].append)
            runtime.set_result_provider(
                lambda i=i: {
                    "success_rate": 1.0,
                    "score": 100.0,
                    "episode_count": 1,
                    "action_count": len(self.commands[i]),
                }
            )

            def complete(ts, dt, runtime=runtime):
                if ts >= 0.4:
                    runtime.mark_done(True)

            adapter = SimpleNamespace(prepare_physics=lambda ts, dt: None, complete_physics=complete)
            self.contexts.append(EnvContext(i, f"/scene{i}", i, runtime, adapter))
        self.stepper = MultiSceneStepper(self.contexts, SimpleNamespace(step=lambda *args: None))

    def prepare(self, seeds, **kwargs):
        self.started = False
        self.active_envs = kwargs.get("active_envs") or tuple(range(self.num_envs))
        members = []
        for context in self.contexts:
            i = context.env_index
            members.append(
                {
                    **context.reset(seed=seeds[i], episode_id=f"ep{i}").to_dict(),
                    "env_index": i,
                    "generation": context.generation,
                    "active": i in self.active_envs,
                }
            )
        self.prepared = True
        return {"environments": members}

    def close(self):
        pass


class ScheduledExecutorTests(unittest.TestCase):
    def test_cleanup_has_its_own_short_rpc_budget(self):
        calls = []
        wire = SimpleNamespace(timeout_s=900.0)
        wire.request = lambda op, payload: calls.append((op, wire.timeout_s))
        wire.close = lambda: calls.append(("transport_close", wire.timeout_s))
        client = EnvBoundClient(wire, EnvBinding(3, "ep3", 2, 4))
        client.close()
        client.close()
        self.assertEqual(calls, [("close", 5.0), ("transport_close", 5.0)])
        wire.timeout_s = 0.5
        _limit_cleanup_timeout(wire)
        self.assertEqual(wire.timeout_s, 0.5)

    def test_bound_client_keeps_packet_identity_and_remaps_only_payload_slot(self):
        calls = []

        def request(op, payload):
            calls.append((op, payload))
            return {
                "episode_id": "ep3",
                "sim_ts": 0.04,
                "packets": {
                    "state": {
                        "packet": {
                            "episode_id": "ep3",
                            "seq": 8,
                            "capture_ts": 0.036,
                            "available_ts": 0.04,
                            "payload": {3: {"arm": [1.0]}},
                        }
                    }
                },
            }

        client = EnvBoundClient(SimpleNamespace(request=request), EnvBinding(3, "ep3", 2, 4))
        snapshot = client.read_snapshot(["state"])
        packet = snapshot["packets"]["state"]["packet"]
        self.assertEqual(packet["payload"], {0: {"arm": [1.0]}})
        self.assertEqual(packet["seq"], 8)
        self.assertEqual(packet["capture_ts"], 0.036)
        self.assertEqual(calls[0][1]["env_index"], 3)
        self.assertEqual(calls[0][1]["generation"], 2)

    def test_two_sessions_use_one_batch_service_and_step_during_inference(
        self, terminal_before_handoff=False, group_factory=FakeEvalGroup, skipped_envs=(),
        slow_peer=False, slow_poll=False, num_envs=2,
    ):
        from websockets.sync.server import serve

        batches, physical_progress, errors = [], [], []
        class HandoffRaceLoop(ScheduledSimulatorLoop):
            def _dispatch(self, operation, payload):
                if slow_peer and operation == "handoff_begin" and payload.get("env_index") == 1:
                    time.sleep(0.7)
                if terminal_before_handoff and operation == "handoff_begin" and payload.get("env_index") == 0:
                    context = self.runtime.contexts[0]
                    context.runtime.mark_done(True)
                    context.gate.stop("episode_finished")
                return super()._dispatch(operation, payload)

        handoff_timeout = 0.4 if slow_peer or slow_poll else 10.0
        def make_group():
            group = group_factory()
            group.handoff_timeout_s = handoff_timeout
            for context in group.contexts:
                context.gate.handoff_timeout_s = handoff_timeout
            return group
        loop = HandoffRaceLoop(make_group, tick_interval_s=0.002)
        loop.start()
        transport = WebSocketTransportThread(WebSocketTransport(AsyncSimServer(loop), port=0))
        transport.start()

        def handle(connection):
            try:
                for raw in connection:
                    frame = unpack_frame(raw)
                    kind = frame["message_type"]
                    if kind == "hello":
                        reply, payload = (
                            "hello_ack",
                            {"server": "test-batch", "capabilities": {"sampling_modes": ["default"]}},
                        )
                    elif kind == "reset":
                        reply, payload = "reset_result", {"ok": True}
                    elif kind == "call":
                        method = frame["payload"]["func_name"]
                        if method == "update_obs_batch":
                            observations = frame["payload"]["obs"]
                            batches.append([obs["env_idx"] for obs in observations])
                            payload = {"ok": True, "result": None}
                        else:
                            self.assertEqual(method, "get_action_batch")
                            indices = frame["payload"]["obs"]
                            before = [loop.call("health", env_index=i)["physics_step_id"] for i in indices]
                            time.sleep(0.04)
                            after = [loop.call("health", env_index=i)["physics_step_id"] for i in indices]
                            physical_progress.append([b > a for a, b in zip(before, after)])
                            actions = []
                            for i in indices:
                                row = {}
                                for side in ("left", "right"):
                                    row[f"{side}_arm_joint_state"] = [i + 0.1]
                                    row[f"{side}_ee_joint_state"] = [0.2]
                                actions.append([row] * 4)
                            payload = {"ok": True, "result": actions}
                        reply = "call_result"
                    else:
                        raise AssertionError(f"unexpected backend operation: {kind}")
                    connection.send(
                        pack_frame({"message_type": reply, "message_id": frame["message_id"], "payload": payload})
                    )
            except Exception as exc:
                errors.append(exc)

        with serve(handle, "127.0.0.1", 0) as backend:
            thread = Thread(target=backend.serve_forever, daemon=True)
            thread.start()
            config = load_config(ROOT / "manimux/manimux/configs/experiments/asyncsim/fake_joint.yaml")
            config["run"].update(simulation_time_timeline=True, max_control_steps=100)
            config["policy"].update(worker="xpolicylab_ws", expected_backend={"server": "test-batch"})
            config["policy"]["adapter"]["type"] = "manimux.policy_adapter.joint:JointAdapter"
            config["policy"]["options"] = {
                "server": f"ws://127.0.0.1:{backend.socket.getsockname()[1]}",
                "action_format": "joint",
            }
            config["policy"]["timeout_s"] = 2.0
            factory = xpolicylab_connector_factory(config["policy"], "test-group")
            if slow_poll:
                original_factory = factory
                def factory():
                    connector = original_factory()
                    original_poll = connector.poll
                    delayed = False
                    def poll():
                        nonlocal delayed
                        if not delayed and not connector._events.empty():
                            delayed = True
                            time.sleep(0.7)
                        return original_poll()
                    connector.poll = poll
                    return connector
            executor = ScheduledManiMuxExecutor(
                config,
                endpoint=transport.uri,
                connector_factory=factory,
                max_batch_size=num_envs,
                max_wait_s=0.01,
                request_timeout_s=5.0,
                handoff_timeout_s=handoff_timeout,
            )
            try:
                runs = executor.run_group(list(range(4, 4 + num_envs)), timeout_s=5.0)
            finally:
                backend.shutdown()
                thread.join(2.0)
                transport.close()
                loop.close()
        self.assertFalse(errors, errors)
        self.assertEqual(set(runs), set(range(num_envs)))
        self.assertTrue(all("error" not in run for run in runs.values()), runs)
        for i in skipped_envs:
            self.assertEqual(runs[i]["skipped_layout"], {"reason": "unstable_layout"})
            self.assertEqual(loop.runtime.commands[i], [])
        runs = {i: run for i, run in runs.items() if i not in skipped_envs}
        if terminal_before_handoff:
            completed = runs.pop(0)
            self.assertEqual(completed["accepted_plans"], 0)
            self.assertEqual(completed["asyncsim_result"]["state"], "succeeded")
            events = completed["audit"]["manimux_events"]
            self.assertTrue(any(e["kind"] == "episode_finished_before_inference" for e in events))
            self.assertFalse(any(e["kind"] == "inference_submitted" for e in events))
            self.assertTrue(all(0 not in batch for batch in batches))
            self.assertEqual(loop.runtime.commands[0], [])
        self.assertIn(set(runs), [set(batch) for batch in batches])
        self.assertTrue(any(all(values) for values in physical_progress), physical_progress)
        if slow_poll:
            # This short asynchronous episode can finish before the driver
            # consumes its result. Its ACK must still release physics in time.
            self.assertTrue(all(run["asyncsim_result"]["state"] == "succeeded" for run in runs.values()))
            return
        self.assertTrue(
            all(run["accepted_plans"] >= 1 for run in runs.values()),
            {i: run["rejection_reasons"] for i, run in runs.items()},
        )
        for i in runs:
            self.assertTrue(
                any(abs(command.groups["left_arm"][0] - (i + 0.1)) < 1e-6 for command in loop.runtime.commands[i])
            )

    def test_slow_peer_does_not_spend_another_envs_send_timeout(self):
        self.test_two_sessions_use_one_batch_service_and_step_during_inference(slow_peer=True)

    def test_forwarding_does_not_wait_for_driver_event_poll(self):
        self.test_two_sessions_use_one_batch_service_and_step_during_inference(slow_poll=True)

    def test_three_environment_group_uses_one_backend(self):
        self.test_two_sessions_use_one_batch_service_and_step_during_inference(
            group_factory=lambda: FakeEvalGroup(3), num_envs=3,
        )

    def test_terminal_handoff_race_collects_result_without_stopping_peer(self):
        self.test_two_sessions_use_one_batch_service_and_step_during_inference(terminal_before_handoff=True)

    def test_unstable_member_is_skipped_over_real_websocket_without_stopping_peer(self):
        class PartialGroup(FakeEvalGroup):
            def prepare(self, seeds, **kwargs):
                result = super().prepare(seeds, **kwargs)
                self.active_envs = (1,)
                self.contexts[0].gate.stop("inactive_trial_slot")
                result["environments"][0].update(
                    active=False, skipped_layout={"reason": "unstable_layout"}, layout_sha256="layout4",
                )
                return result

        self.test_two_sessions_use_one_batch_service_and_step_during_inference(
            group_factory=PartialGroup, skipped_envs=(0,),
        )

    def test_all_unstable_members_return_without_starting_group(self):
        from unittest.mock import patch

        client = SimpleNamespace(
            timeout_s=1.0, connect=lambda: None, close=lambda: None,
            health=lambda: {"topology": "multi_physics_scene", "num_envs": 2, "handoff_timeout_s": 10.0},
        )

        def request(operation, payload):
            self.assertEqual(operation, "group_prepare")
            return {"environments": [
                {"env_index": i, "active": False, "layout_sha256": f"layout{i}",
                 "skipped_layout": {"reason": "unstable_layout"}} for i in range(2)
            ]}

        client.request = request
        connector = SimpleNamespace(start=lambda **kw: None, close=lambda **kw: None, capabilities={})
        config = {"run": {"simulation_time_timeline": True}}
        executor = ScheduledManiMuxExecutor(config, endpoint="unused", connector_factory=lambda: connector)
        with patch("manimux.embodiments.asyncsim.AsyncSimClient", return_value=client), \
                patch("manimux.runtime.asyncsim.AsyncSimRuntime"):
            result = executor.run_group([4, 9])
        self.assertEqual(set(result), {0, 1})
        self.assertTrue(all("skipped_layout" in run for run in result.values()))


if __name__ == "__main__":
    unittest.main()
