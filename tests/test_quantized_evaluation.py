"""Exact task cadence and controlled response timing, without Isaac or model assets."""

from pathlib import Path
from itertools import product
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

from async_benchmark.robodojo_runtime import _control_period
from async_runtime.adapters import ActionAdapter, CanonicalJointMapper, RenderAdapter, SensorAdapter
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime
from async_server.runtime import SimulatorLoop
from async_server.server import AsyncSimServer
from async_server.transport import WebSocketTransport, WebSocketTransportThread
from tests.test_canonical_robodojo import make_env
from tests.test_robodojo_adapters import FakeMetaControl


class JointFixture:
    def reset(self, session_id):
        pass

    def infer(self, request):
        time.sleep(0.01)
        # Make decoded commands depend on the actual image, so a stale/empty
        # request cannot pass a control-clock-only comparison.
        image = request.observation.frames["head"].data
        np.testing.assert_array_equal(image, np.full_like(image, image[0, 0, 0]))
        visual_offset = float(image[0, 0, 0]) / 1000
        return {
            "format": "joint",
            "actions": {name: np.tile(value + visual_offset, (50, 1)) for name, value in request.observation.state.groups.items()},
        }

    def capabilities(self):
        from manimux.policies.capabilities import PolicyCapabilities

        return PolicyCapabilities(sampling_modes=frozenset({"default", "rtc"}))

    def close(self):
        pass


def build_model(_config):
    return JointFixture()


class QuantizedControlTests(unittest.TestCase):
    def test_thirty_hz_source_ramp_reaches_one_second_at_one_hundred_hz(self):
        from manimux.runtime.executors.direct import DirectExecutor
        from manimux.runtime.timeline import ActionTimeline
        from manimux.types import ActionChunk, RobotState

        dt = round(1e9 / 30)
        source = np.arange(50)[:, None] / 30
        chunk = ActionChunk("ramp", 1, 0, 0, "joint", dt, {"arm": source})
        timeline = ActionTimeline({"arm": 1}, action_start_mode="first_step_when_ready")
        self.assertTrue(timeline.commit(
            chunk, now_ns=0, max_plan_age_ns=2_000_000_000,
            current_command={"arm": np.zeros(1)}, blend_steps=0,
        ).accepted)
        executor = DirectExecutor(control_dt_s=0.01)
        for slot in range(101):
            stamp = slot * 10_000_000
            state = RobotState({"arm": np.zeros(1)}, stamp, slot)
            reference = timeline.reference_horizon(
                now_ns=stamp, dt_ns=10_000_000, horizon_steps=2,
            )
            command = executor.step(stamp, state, reference)
            # This fails for source rows held ten ticks or a second 80% Dojo ramp.
            self.assertAlmostEqual(command.groups["arm"][0], slot / 100, places=6)

    def test_thirty_and_legacy_twenty_five_hz_have_no_accumulated_drift(self):
        for frequency, physics_hz in ((30, 500), (30, 1000), (25, 250)):
            with self.subTest(policy=frequency, physics=physics_hz):
                env = make_env()
                env.obs_manager = SimpleNamespace(collect_freq=frequency, quantized_control=True)
                completed = []
                period = _control_period(env, 1 / physics_hz)
                adapter = ActionAdapter(
                    env,
                    meta_control_factory=FakeMetaControl,
                    canonical_mapper=CanonicalJointMapper(env.robot_manager),
                    control_dt_s=period,
                    on_control_step=lambda _indices: completed.append(tick + 1),
                )
                for tick in range(120 * physics_hz):
                    adapter.complete_step(1 / physics_hz)
                self.assertEqual(len(completed), 120 * frequency)
                lateness = np.array(completed) / physics_hz - np.arange(1, len(completed) + 1) / frequency
                self.assertGreaterEqual(lateness.min(), -1e-10)
                self.assertLess(lateness.max(), 1 / physics_hz + 1e-10)
                env.obs_manager.quantized_control = False
                if frequency == 30:
                    with self.assertRaises(ValueError):
                        _control_period(env, 1 / physics_hz)

    def test_state_sampling_never_requests_camera_readback(self):
        calls = []

        class Observations:
            def render_for_capture(self):
                pass

            def get_obs(self, env_idx_list=None, *, include_vision=True):
                calls.append(include_vision)
                return {
                    0: {
                        "state": {"arm_joint_state": [0]},
                        "vision": {name: {"color": np.zeros((2, 2, 3))} for name in ("left", "top", "right")}
                        if include_vision
                        else {},
                    }
                }

        obs = Observations()
        sensor = SensorAdapter(obs, render_adapter=RenderAdapter(obs))
        sensor.capture("proprio.joint_state", 0)
        for name in ("left", "top", "right"):
            sensor.capture(f"camera.{name}.rgb", 0)
        sensor.capture("proprio.joint_state", 0.01)
        self.assertEqual(calls, [False, True, False])


class ControlledResponseTests(unittest.TestCase):
    def test_snapshot_payload_cache_preserves_pixels_and_resets_episode(self):
        from manimux.embodiments.asyncsim.client import AsyncSimClient

        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.002)
        runtime.register_stream(
            "camera.head.rgb", 30,
            lambda _name, ts: {0: np.full((480, 640, 3), round(ts * 100), np.uint8)},
        )
        runtime.set_command_handlers({"arm": 1}, lambda _command: None)
        loop = SimulatorLoop(runtime, manual_step=True)
        loop.start()
        network = WebSocketTransportThread(
            WebSocketTransport(AsyncSimServer(loop), port=0, compression=None)
        )
        network.start()
        client = AsyncSimClient(network.uri, compression=None, cache_snapshot_payloads=True)
        try:
            client.connect()
            first_episode = client.reset()["episode_id"]
            client.subscribe(["camera.head.rgb"])
            client.request("advance", {"steps": 1})
            before = client.wire_received_bytes
            first = client.read_snapshot(["camera.head.rgb"])
            full_size = client.wire_received_bytes - before
            first["packets"]["camera.head.rgb"]["packet"]["payload"][0].fill(255)
            before = client.wire_received_bytes
            repeated = client.read_snapshot(["camera.head.rgb"])
            cached_size = client.wire_received_bytes - before
            self.assertLess(cached_size, full_size / 100)
            np.testing.assert_array_equal(
                repeated["packets"]["camera.head.rgb"]["packet"]["payload"][0], 0,
            )
            client.request("advance", {"steps": 20})
            advanced = client.read_snapshot(["camera.head.rgb"])
            packet = advanced["packets"]["camera.head.rgb"]["packet"]
            self.assertGreater(packet["seq"], 0)
            self.assertLessEqual(packet["capture_ts"], advanced["sim_ts"])
            self.assertGreater(packet["payload"][0].mean(), 0)
            next_episode = client.reset()["episode_id"]
            self.assertNotEqual(first_episode, next_episode)
            client.subscribe(["camera.head.rgb"])
            client.request("advance", {"steps": 1})
            reset = client.read_snapshot(["camera.head.rgb"])
            np.testing.assert_array_equal(
                reset["packets"]["camera.head.rgb"]["packet"]["payload"][0], 0,
            )
        finally:
            client.close()
            network.close()
            loop.close()

    def test_three_strategies_at_zero_and_one_source_frame_delay(self):
        from manimux.cli import load_config
        from manimux.runtime.asyncsim import AsyncSimRuntime

        source = Path(__file__).parents[1] / "manimux/manimux/configs/experiments/asyncsim/fake_joint.yaml"
        parents = {}
        for strategy, frames, sparse_vision in product(("serial", "async", "rtc"), (0, 1), (False, True)):
            with self.subTest(strategy=strategy, frames=frames, sparse=sparse_vision), tempfile.TemporaryDirectory() as directory:
                runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.002)
                runtime.register_stream(
                    "proprio.joint_state",
                    100,
                    lambda *_args: {
                        0: {"left_joints": [0.0, 0.0], "right_joints": [0.0, 0.0]},
                    },
                )
                runtime.register_stream(
                    "camera.head.rgb",
                    30,
                    lambda _name, ts: {
                        0: np.full((64, 96, 3), round(ts * 100) % 256, dtype=np.uint8),
                    },
                )
                runtime.set_command_handlers({"left_arm": 2, "right_arm": 2}, lambda _command: None)

                def physics(sim_ts, dt):
                    if sim_ts >= 2.5 - 1e-9:
                        runtime.mark_done(True)

                runtime.set_physics_handler(physics)
                runtime.set_result_provider(lambda: {"success_rate": 1.0})
                loop = SimulatorLoop(runtime, manual_step=True)
                loop.start()
                network = WebSocketTransportThread(
                    WebSocketTransport(AsyncSimServer(loop), port=0, compression=None)
                )
                network.start()
                try:
                    raw = yaml.safe_load(source.read_text())
                    raw["run"].update(simulation_time_timeline=True, skip_unplanned_commands=False)
                    raw["robot"]["control_hz"] = 100
                    raw["robot"]["options"].update(
                        endpoint=network.uri,
                        command_ttl_s=1,
                        simulation_response_delay_s=frames / 30,
                        websocket_compression=None,
                        cache_snapshot_payloads=True,
                        inference_only_vision=sparse_vision,
                    )
                    raw["policy"].update(action_dt_s=1 / 30, horizon_policy_steps=50, inference_delay_s=0.01)
                    raw["policy"]["worker"] = "tests.test_quantized_evaluation:build_model"
                    raw["policy"]["adapter"]["type"] = "manimux.policy_adapter.joint:JointAdapter"
                    raw["inference"].update(
                        algorithm=strategy,
                        inference_schedule="serial" if strategy == "serial" else "single_inflight",
                        chunk_policy_steps=32,
                        max_chunk_policy_steps=None if strategy == "rtc" else 32,
                        action_start_mode="first_step_when_ready" if strategy == "serial" else "drop_infer_latency",
                    )
                    if strategy == "rtc":
                        raw["inference"]["rtc"] = {
                            "beta": 10, "initial_delay_policy_steps": None,
                            "min_execute_policy_steps": 32,
                        }
                    path = Path(directory) / "config.yaml"
                    path.write_text(yaml.safe_dump(raw))
                    controller = AsyncSimRuntime(load_config(path))
                    try:
                        result = controller.run_policy(max_steps=400, timeout_s=8)
                    except TimeoutError as error:
                        error.add_note(f"server={runtime.info()} snapshots={controller._snapshot_audit[-1:]}")
                        raise
                    self.assertEqual(result["asyncsim_result"]["state"], "succeeded")
                    self.assertAlmostEqual(result["asyncsim_result"]["sim_ts"], 2.5)
                    events = result["audit"]["manimux_events"]
                    releases = [e for e in events if e["kind"] == "virtual_response"]
                    requests = {e["request_seq"]: e for e in events if e["kind"] == "inference_submitted"}
                    self.assertGreater(len(releases), 0)
                    for event in releases:
                        requested = requests[event["request_seq"]]["observation_time_ns"]
                        self.assertGreaterEqual(event["simulation_finished_ns"] - requested, frames * 1e9 / 30 - 1)
                    self.assertEqual(result["rejected_plans"], 0, result["rejection_reasons"][:3])
                    self.assertGreaterEqual(result["accepted_plans"], 3)
                    if strategy == "rtc":
                        stamps = [row["request_time_ns"] for row in requests.values()]
                        self.assertTrue(all(
                            gap >= 32 * 1e9 / 30 - 2e6
                            for gap in np.diff(stamps)
                        ), stamps)
                    acks = result["command_acks"]
                    self.assertEqual([e["control_slot"] for e in acks], list(range(len(acks))))
                    signature = {
                        "requests": [row["request_time_ns"] - controller._timeline_origin_ns for row in requests.values()],
                        "commands": [(row["issued_sim_ts"], row["control_slot"]) for row in acks],
                        "plans": [row["groups"] for row in events if row["kind"] == "plan_committed"],
                        "produced": {name: row["produced"] for name, row in result["asyncsim_metrics"]["runtime"]["streams"].items()},
                    }
                    size = result["transport"]["wire_received_bytes"]
                    if sparse_vision:
                        expected, parent_bytes = parents[strategy, frames]
                        self.assertEqual(signature, expected)
                        self.assertLess(size, parent_bytes / 2)
                    else:
                        parents[strategy, frames] = signature, size
                finally:
                    network.close()
                    loop.close()
