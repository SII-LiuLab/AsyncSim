from __future__ import annotations

# Imports follow the local ManiMux checkout path binding.
# ruff: noqa: E402
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from async_benchmark.parallel_robodojo_runtime import build_parallel_robodojo_runtime
from async_benchmark.profile_loader import load_profile
from async_benchmark.runner import BenchmarkCondition, BenchmarkPlan, BenchmarkRunner, EpisodeOutcome
from async_client import AsyncSimClient, AsyncSimRemoteError
from async_runtime.canonical_command import CanonicalCommand
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState
from async_runtime.multi_environment import MultiEnvironmentRuntime
from async_server.errors import UnstableLayoutError
from async_server.protocol import Request
from async_server.recording import RoboDojoVideoRecorder
from async_server.runtime import SimulatorLoop
from async_server.server import AsyncSimServer
from async_server.transport import WebSocketTransport
from tests.test_canonical_robodojo import make_command, make_env
from tests.test_manimux_benchmark import benchmark_cli, profile as controller_profile
from tests.test_robodojo_adapters import FakeControlManager, FakeMetaControl


def coordinator(*, reset=None, physics=None, timeout=1.0):
    runtimes = []
    for index in range(2):
        runtime = AsyncEpisodeRuntime(physics_dt=0.01)
        runtime.register_stream("state", 100, lambda _s, _t, i=index: {i: [i]})
        runtime.set_command_handlers({"arm": 1}, lambda _c: None)
        runtime.set_result_provider(lambda: {"score": 0.0, "success_rate": 0.0, "episode_count": 1})
        runtimes.append(runtime)
    return MultiEnvironmentRuntime(
        runtimes,
        clock=DeterministicClock(),
        reset_batch=reset or (lambda _seeds: None),
        physics_step=physics or (lambda _ts, _dt, _active: None),
        reset_timeout_s=timeout,
    )


class MultiEnvironmentTests(unittest.TestCase):
    def test_generated_episode_id_cannot_duplicate_a_custom_peer_id(self):
        runtime = coordinator()
        runtime.reset_environment(0, session_id="s0", episode_id="batch-000001-env-1")
        with self.assertRaisesRegex(ValueError, "unique across environments"):
            runtime.reset_environment(1, session_id="s1")
        runtime.reset_environment(1, session_id="s1", episode_id="custom-env-1")
        self.assertNotEqual(runtime.environments[0].episode_id, runtime.environments[1].episode_id)

    def test_disconnect_before_first_tick_holds_only_its_slot(self):
        runtime = coordinator()
        for index in range(2):
            runtime.reset_environment(index, session_id=f"s{index}")
        runtime.release_environment(0, "s0")
        self.assertEqual(runtime.environments[0].state, EpisodeState.SAFE_HOLD)
        self.assertEqual(runtime.environments[1].state, EpisodeState.READY)
        runtime.tick()
        self.assertEqual(runtime.environments[0].state, EpisodeState.SAFE_HOLD)
        self.assertEqual(runtime.environments[1].state, EpisodeState.RUNNING)

    def test_context_clocks_must_be_independent(self):
        first = AsyncEpisodeRuntime()
        second = AsyncEpisodeRuntime(clock=first.clock)
        with self.assertRaisesRegex(ValueError, "distinct clock"):
            MultiEnvironmentRuntime(
                [first, second],
                clock=DeterministicClock(),
                reset_batch=lambda _s: None,
                physics_step=lambda _ts, _dt, _a: None,
            )

    def test_late_reset_cannot_reuse_timed_out_preparation(self):
        runtime = coordinator(timeout=0.1)
        runtime.reset_environment(0, session_id="s0")
        with patch("async_runtime.multi_environment.time.monotonic", return_value=time.monotonic() + 1):
            runtime.reset_environment(1, session_id="s1")
        self.assertEqual(set(runtime._pending), {1})
        self.assertFalse(runtime.should_tick)

    def test_barrier_and_one_physics_step_with_commands_before_capture(self):
        events = []
        runtime = coordinator(
            reset=lambda seeds: events.append(("reset", seeds)),
            physics=lambda ts, _dt, active: events.append(("physics", ts, active)),
        )
        for index, env in enumerate(runtime.environments):
            env._command_handler = lambda _c, i=index: events.append(("command", i))
            env._producers["state"] = lambda _s, _t, i=index: events.append(("capture", i)) or {i: [i]}
        runtime.reset_environment(0, session_id="s0", seed=7)
        runtime.tick()
        self.assertEqual(events, [])
        runtime.reset_environment(1, session_id="s1", seed=9)
        self.assertEqual(events, [("reset", (7, 9))])
        for env in runtime.environments:
            command = CanonicalCommand(env.episode_id, 1, 0.0, 0.0, 1.0, "p", "joint_position", {"arm": (1.0,)})
            self.assertTrue(env.submit_command(command)["accepted"])
        runtime.tick()
        self.assertEqual(events[1:4], [("command", 0), ("command", 1), ("physics", 0.01, (0, 1))])
        self.assertTrue(all(event[0] == "capture" for event in events[4:]))
        self.assertEqual([env.clock.now() for env in runtime.environments], [0.01, 0.01])
        self.assertNotEqual(runtime.environments[0].episode_id, runtime.environments[1].episode_id)

    def test_completed_slot_freezes_while_other_slot_continues(self):
        runtime = coordinator()
        for index in range(2):
            runtime.reset_environment(index, session_id=f"s{index}", seed=index)
        runtime.tick()
        runtime.environments[0].mark_done(True)
        frozen = runtime.environments[0].metrics()
        runtime.tick()
        self.assertEqual(runtime.environments[0].metrics(), frozen)
        self.assertAlmostEqual(runtime.environments[1].clock.now(), 0.02)
        with self.assertRaisesRegex(RuntimeError, "batch is active"):
            runtime.reset_environment(0, session_id="s0", seed=2)

    def test_pending_disconnect_and_timeout_surface_batch_failure(self):
        runtime = coordinator()
        runtime.reset_environment(0, session_id="s0", seed=0)
        runtime.release_environment(0, "s0")
        self.assertIn("disconnected", runtime.preparation_error)
        self.assertFalse(runtime.should_tick)
        runtime.reset_environment(0, session_id="new", seed=3)
        self.assertIsNone(runtime.preparation_error)
        with patch("async_runtime.multi_environment.time.monotonic", return_value=time.monotonic() + 2):
            self.assertFalse(runtime.should_tick)
        self.assertIn("timed out", runtime.preparation_error)
        self.assertFalse(runtime._pending)
        runtime.reset_environment(1, session_id="s1", seed=4)
        self.assertFalse(runtime.should_tick)
        runtime.reset_environment(0, session_id="new", seed=5)
        self.assertTrue(runtime.should_tick)

    def test_slot_reset_failure_cancels_preparation_and_releases_owner(self):
        runtime = coordinator()
        runtime.reset_environment(0, session_id="s0")
        runtime.environments[1].add_reset_handler(
            lambda: (_ for _ in ()).throw(ValueError("local reset failed")),
        )
        with self.assertRaisesRegex(ValueError, "local reset failed"):
            runtime.reset_environment(1, session_id="s1")
        self.assertFalse(runtime._pending)
        self.assertNotIn(1, runtime._owners)
        self.assertIn("local reset failed", runtime.preparation_error)

    def test_next_batch_clears_commands_packets_and_uses_new_sessions(self):
        seeds = []
        runtime = coordinator(reset=seeds.append)
        for index in range(2):
            runtime.reset_environment(index, session_id=f"s{index}", seed=index)
        runtime.tick()
        old_ids = [slot.episode_id for slot in runtime.environments]
        for index, slot in enumerate(runtime.environments):
            command = CanonicalCommand(slot.episode_id, 1, 0.01, 1.0, 2.0, "old", "joint_position", {"arm": (1.0,)})
            slot.submit_command(command)
            slot.mark_done(True)
            runtime.release_environment(index, f"s{index}")
        for index, slot in enumerate(runtime.environments):
            runtime.reset_environment(index, session_id=f"new{index}", seed=index + 2)
            self.assertIsNone(slot.get_latest("state"))
            self.assertFalse(slot.command_buffer.pending)
            self.assertNotIn(slot.episode_id, old_ids)
        runtime.tick()
        self.assertEqual(seeds, [(0, 1), (2, 3)])
        self.assertEqual([slot.clock.now() for slot in runtime.environments], [0.01, 0.01])
        self.assertEqual([slot.get_latest("state").seq for slot in runtime.environments], [1, 1])

    def test_failed_collective_reset_releases_unbound_owner(self):
        runtime = coordinator(reset=lambda _seeds: (_ for _ in ()).throw(RuntimeError("bad layout")))
        runtime.reset_environment(0, session_id="s0")
        with self.assertRaisesRegex(RuntimeError, "bad layout"):
            runtime.reset_environment(1, session_id="unbound")
        self.assertNotIn(1, runtime._owners)
        self.assertIn("bad layout", runtime.preparation_error)


class ParallelRoutingTests(unittest.TestCase):
    def setUp(self):
        self.simulator = SimulatorLoop(coordinator(), tick_interval_s=0.005)
        self.simulator.start()
        self.server = AsyncSimServer(self.simulator)
        self.sessions = [self.server.open_session() for _ in range(3)]

    def tearDown(self):
        self.simulator.close()

    def request(self, index, op, payload=None):
        return self.server.handle(self.sessions[index].session_id, Request(str(time.monotonic_ns()), op, payload or {}))

    def wait_for_running(self):
        deadline = time.monotonic() + 1.0
        while any(slot.state == EpisodeState.READY for slot in self.simulator.runtime.environments):
            if time.monotonic() > deadline:
                self.fail("shared batch did not start")
            time.sleep(0.005)

    def test_owned_slot_cross_environment_commands_and_disconnect(self):
        first = self.request(0, "reset", {"env_index": 0, "seed": 1})
        self.assertTrue(first.ok)
        duplicate = self.request(2, "reset", {"env_index": 0, "seed": 8})
        self.assertFalse(duplicate.ok)
        self.assertIn("owned", duplicate.error["message"])
        second = self.request(1, "reset", {"env_index": 1, "seed": 2})
        self.assertTrue(second.ok)
        self.wait_for_running()
        switch = self.request(0, "health", {"env_index": 1})
        self.assertFalse(switch.ok)
        foreign = CanonicalCommand(
            second.payload["episode_id"], 1, 0.0, 0.0, 1.0, "p", "joint_position", {"arm": (1.0,)}
        )
        self.assertEqual(
            self.request(0, "submit_command", {"command": foreign.to_dict()}).error["code"], "episode_mismatch"
        )
        self.server.disconnect(self.sessions[0].session_id)
        self.assertEqual(self.simulator.runtime.environments[0].state, EpisodeState.SAFE_HOLD)
        self.assertEqual(self.simulator.runtime.environments[1].state, EpisodeState.RUNNING)

    def test_failed_reset_of_bound_session_can_release_its_owner(self):
        for index in range(2):
            self.assertTrue(self.request(index, "reset", {"env_index": index}).ok)
        self.wait_for_running()
        for slot in self.simulator.runtime.environments:
            slot.mark_done(True)
        self.simulator.runtime._reset_batch = lambda _s: (_ for _ in ()).throw(RuntimeError("bad layout"))
        self.assertTrue(self.request(0, "reset", {"env_index": 0}).ok)
        failed = self.request(1, "reset", {"env_index": 1})
        self.assertFalse(failed.ok)
        self.server.disconnect(self.sessions[1].session_id)
        self.assertNotIn(1, self.simulator.runtime._owners)
        self.assertTrue(self.request(2, "reset", {"env_index": 1}).ok)

    def test_unstable_collective_reset_preserves_error_code_for_waiting_peers(self):
        self.simulator.runtime._reset_batch = lambda _s: (_ for _ in ()).throw(UnstableLayoutError("unstable scene"))
        self.assertTrue(self.request(0, "reset", {"env_index": 0}).ok)
        failure = self.request(1, "reset", {"env_index": 1})
        self.assertEqual(failure.error["code"], "unstable_layout")
        waiting_peer = self.request(0, "subscribe", {"streams": ["state"]})
        self.assertEqual(waiting_peer.error["code"], "unstable_layout")


class ParallelRecordingTests(unittest.TestCase):
    def test_video_recorders_select_only_their_own_environment(self):
        writers = []

        class Writer:
            def __init__(self, path, *shape, fps):
                self.out_path = path
                self.frames = []
                writers.append(self)

            def append(self, frame):
                self.frames.append(frame.copy())

            def close(self, *, announce):
                pass

            def abort(self):
                pass

        observations = {
            index: {
                "vision": {
                    name: {"color": np.full((2, 2, 3), index, dtype=np.uint8)} for name in RoboDojoVideoRecorder.CAMERAS
                }
            }
            for index in range(2)
        }
        with tempfile.TemporaryDirectory() as directory, patch("async_server.recording.os.replace") as move:
            for index in range(2):
                recorder = RoboDojoVideoRecorder(25, env_index=index, writer_factory=Writer)
                recorder.start(str(Path(directory) / str(index)))
                recorder.record(observations)
                paths = recorder.finish(index == 0)
                self.assertEqual(len(paths), 3)
                self.assertEqual(paths, recorder.finish(index == 0))
                self.assertTrue(all(Path(path).parent.name == str(index) for path in paths))
                self.assertTrue(all(np.all(writer.frames[0] == index) for writer in writers[index * 3 : index * 3 + 3]))
            self.assertEqual(move.call_count, 6)


class ParallelRoboDojoTests(unittest.TestCase):
    def make_bundle(self):
        env = make_env()
        env.num_envs = 2
        env.robot_manager.control_manager = FakeControlManager(2)
        env.step_lim = 3
        env.reset_calls = []
        env.close_calls = 0

        class Reward:
            steps = 0

            def init_state(self):
                self.steps = 0

            def step(self, env_idx_list=None):
                self.steps += 1

            def get_reward(self, final_check=True):
                return [float(self.steps == 1), 0.0]

            def get_score(self, reward_lst=None):
                return [100.0 if reward_lst[0] else 0.0, 25.0]

        class Observations:
            collect_freq = 25.0
            renders = 0

            def render_for_capture(self):
                self.renders += 1

            def get_obs(self, env_idx_list=None):
                return {
                    i: {
                        "state": {
                            "left_arm_joint_state": np.full(6, i),
                            "right_arm_joint_state": np.full(6, i),
                        },
                        "vision": {
                            name: {"color": np.full((2, 3, 3), i, dtype=np.uint8)}
                            for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                        },
                        "instruction": f"env-{i}",
                    }
                    for i in range(2)
                }

        def reset(**kwargs):
            env.reset_calls.append(kwargs)
            env.take_action_cnt = [0, 0]
            env.success = [True, True]
            env.end_flag = [False, False]

        def close():
            env.close_calls += 1

        env.reset = reset
        env.close = close
        env.reward_manager = Reward()
        env.obs_manager = Observations()
        env.run_reward = lambda: None
        profile = load_profile(ROOT / "async_config/profiles/manimux_pi05_zero_delay.yml")
        bundle = build_parallel_robodojo_runtime(env, profile, meta_control_factory=FakeMetaControl)
        return env, bundle

    def test_collective_control_capture_and_frozen_results(self):
        env, bundle = self.make_bundle()
        runtime = bundle.runtime
        for index in range(2):
            runtime.reset_environment(index, session_id=f"s{index}", seed=4 + index)
        self.assertEqual(env.reset_calls, [{"seed": [4, 5]}])
        for index, slot in enumerate(runtime.environments):
            slot.submit_command(
                replace(
                    make_command(1, expires=10),
                    episode_id=slot.episode_id,
                    apply_after_sim_ts=0,
                    groups={
                        "left_arm": tuple([0.1 + index] * 6 + [1.0]),
                        "right_arm": tuple([0.2 + index] * 6 + [0.0]),
                    },
                )
            )
        runtime.tick()
        self.assertEqual(env.physics_steps, 1)
        self.assertEqual(len(env.robot_manager.applied), 1)
        for index in range(2):
            self.assertAlmostEqual(
                env.robot_manager.applied[0][index]["left_arm_joint_state"]["position"][0], 0.1 + index
            )
            packet = runtime.environments[index].get_latest("camera.cam_head.rgb")
            self.assertEqual(set(packet.payload), {index})
            self.assertEqual(int(packet.payload[index][0, 0, 0]), index)
        self.assertEqual(env.obs_manager.renders, 1)
        for _ in range(9):
            runtime.tick()
        self.assertEqual(runtime.environments[0].state, EpisodeState.SUCCEEDED)
        frozen = runtime.environments[0].result()
        for _ in range(20):
            runtime.tick()
        self.assertEqual(runtime.environments[0].result(), frozen)
        self.assertEqual(env.physics_steps, 30)
        self.assertEqual(env.take_action_cnt, [1, 3])
        self.assertEqual(runtime.environments[1].state, EpisodeState.FAILED)
        self.assertEqual(frozen["result"]["score"], 100.0)
        self.assertEqual(runtime.environments[1].result()["result"]["score"], 25.0)
        runtime.close()
        runtime.close()
        self.assertEqual(env.close_calls, 1)

    def test_catch_up_sampling_with_independent_drops_renders_once_per_tick(self):
        env, bundle = self.make_bundle()
        runtime = bundle.runtime
        for index in range(2):
            runtime.reset_environment(index, session_id=f"s{index}", seed=index)
        for stream, latency in runtime.environments[0]._latency_models.items():
            if stream.startswith("camera."):
                latency.sample_available_ts = lambda ts: ts if ts >= 0.16 else None
        runtime.clock.advance(0.2)
        runtime.tick()
        self.assertEqual(env.physics_steps, 1)
        self.assertEqual(env.obs_manager.renders, 1)
        for index in range(2):
            packet = runtime.environments[index].get_latest("camera.cam_head.rgb")
            self.assertAlmostEqual(packet.capture_ts, 0.2)
            self.assertEqual(int(packet.payload[index][0, 0, 0]), index)
        runtime.close()

    def test_new_batch_does_not_expose_previous_results_during_barrier(self):
        env, bundle = self.make_bundle()
        runtime = bundle.runtime
        for index in range(2):
            runtime.reset_environment(index, session_id=f"s{index}", seed=index)
        for _ in range(30):
            runtime.tick()
        old_ids = [slot.episode_id for slot in runtime.environments]
        runtime.reset_environment(0, session_id="s0", seed=2)
        slot = runtime.environments[0]
        self.assertEqual(slot.result()["result"]["score"], 0.0)
        self.assertEqual(slot.result()["result"]["evaluation_steps"], 0)
        self.assertIsNone(slot.get_latest("camera.cam_head.rgb"))
        runtime.reset_environment(1, session_id="s1", seed=3)
        self.assertEqual(env.reset_calls, [{"seed": [0, 1]}, {"seed": [2, 3]}])
        for index, slot in enumerate(runtime.environments):
            self.assertNotEqual(slot.episode_id, old_ids[index])
            self.assertEqual(slot.metrics()["runtime"]["ticks"], 0)
        for _ in range(10):
            runtime.tick()
        self.assertEqual(env.take_action_cnt, [1, 1])
        runtime.close()


class ParallelTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_clients_share_transport_but_not_packets(self):
        runtime = coordinator()
        simulator = SimulatorLoop(runtime, tick_interval_s=0.005)
        simulator.start()
        transport = WebSocketTransport(AsyncSimServer(simulator), port=0)
        await transport.start()
        clients = [AsyncSimClient(transport.uri, env_index=i) for i in range(2)]
        try:
            await asyncio.gather(*(client.connect() for client in clients))
            self.assertEqual((await clients[1].health())["num_envs"], 2)
            await clients[0].reset(seed=3)
            self.assertFalse(runtime.should_tick)
            await clients[1].reset(seed=6)
            for client in clients:
                await client.subscribe(["state"])
            snapshots = await asyncio.gather(*(client.read_snapshot(["state"]) for client in clients))
            for i, snapshot in enumerate(snapshots):
                self.assertEqual(snapshot["packets"]["state"]["packet"]["payload"], {i: [i]})
            with self.assertRaises(AsyncSimRemoteError):
                await clients[0].request("read_snapshot", {"env_index": 1, "streams": ["state"]})
        finally:
            await asyncio.gather(*(client.close() for client in clients))
            await transport.close()
            simulator.close()

    async def test_independent_policy_services_with_real_manimux_workers(self):
        from websockets.asyncio.server import serve
        from websockets.exceptions import ConnectionClosed

        from async_benchmark.manimux_runtime_executor import AsyncSimRuntimeBenchmarkExecutor
        from manimux.policies.xpolicylab.ws_client import pack_frame, unpack_frame

        slow_started = asyncio.Event()
        fast_applied = Event()
        requests = [[], []]
        resets = [0, 0]
        overlaps = []
        scene_resets = []
        slots = []
        for index in range(2):
            slot = AsyncEpisodeRuntime(physics_dt=0.01)
            slot.register_stream(
                "proprio.joint_state",
                100,
                lambda _s, _t, i=index: {
                    i: {"left_joints": [0.01 * (i + 1), 0.0], "right_joints": [0.02 * (i + 1), 0.0]},
                },
            )
            slot.register_stream(
                "camera.head.rgb",
                50,
                lambda _s, _t, i=index: {
                    i: np.full((2, 2, 3), i, dtype=np.uint8),
                },
            )

            def apply(command, runtime=slot, i=index):
                if command.plan_id != "hold":
                    runtime.mark_done(True)
                    if i == 1:
                        fast_applied.set()

            slot.set_command_handlers({"left_arm": 2, "right_arm": 2}, apply)
            slot.set_result_provider(lambda: {"success_rate": 1.0, "score": 100.0, "action_count": 1})
            slots.append(slot)
        runtime = MultiEnvironmentRuntime(
            slots,
            clock=DeterministicClock(),
            reset_batch=scene_resets.append,
            physics_step=lambda _ts, _dt, _active: None,
        )

        def policy_handler(index):
            async def handle(connection):
                try:
                    async for raw in connection:
                        frame = unpack_frame(raw)
                        kind = frame["message_type"]
                        if kind == "hello":
                            reply, payload = (
                                "hello_ack",
                                {
                                    "server": "parallel-test",
                                    "server_instance_id": f"policy-{index}",
                                    "model_metadata": {"policy_name": "echo"},
                                    "capabilities": {"sampling_modes": ["default"]},
                                },
                            )
                        elif kind == "reset":
                            resets[index] += 1
                            reply, payload = "reset_result", {}
                        else:
                            self.assertEqual(kind, "infer")
                            requests[index].append(frame)
                            if index == 0:
                                before = runtime.clock.now()
                                slow_started.set()
                                self.assertTrue(await asyncio.to_thread(fast_applied.wait, 3.0))
                                await asyncio.sleep(0.05)
                                overlaps.append((slots[1].state, runtime.clock.now() > before))
                            else:
                                await asyncio.wait_for(slow_started.wait(), timeout=3.0)
                            reply, payload = (
                                "infer_result",
                                {"actions": [frame["payload"]["observation"]["state"] for _ in range(4)]},
                            )
                        await connection.send(pack_frame({**frame, "message_type": reply, "payload": payload}))
                except ConnectionClosed:
                    pass

            return handle

        simulator = SimulatorLoop(runtime, tick_interval_s=0.01)
        simulator.start()
        transport = WebSocketTransport(AsyncSimServer(simulator, recording_root=tempfile.gettempdir()), port=0)
        await transport.start()
        try:
            async with (
                serve(policy_handler(0), "127.0.0.1", 0) as slow,
                serve(policy_handler(1), "127.0.0.1", 0) as fast,
            ):
                urls = [f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}" for server in (slow, fast)]
                identities = await asyncio.gather(
                    *(asyncio.to_thread(benchmark_cli._policy_instance, url, 3.0) for url in urls)
                )
                self.assertEqual(identities, ["policy-0", "policy-1"])
                self.assertEqual(resets, [0, 0])
                experiment = ROOT / "manimux/manimux/configs/experiments/asyncsim/fake_joint.yaml"
                executors = []
                for index, url in enumerate(urls):
                    executor = AsyncSimRuntimeBenchmarkExecutor(
                        experiment,
                        endpoint=transport.uri,
                        policy_url=url,
                        env_index=index,
                        timeout_s=10,
                        request_timeout_s=3,
                        max_actions=100,
                    )
                    executor.config["policy"].update(
                        worker="xpolicylab_ws",
                        timeout_s=3,
                        expected_backend={"server": "parallel-test", "model": {"policy_name": "echo"}},
                    )
                    executor.config["policy"]["options"].update(action_format="joint", request_timeout_s=3)
                    executor.config["policy"]["adapter"]["type"] = "manimux.policy_adapter.joint:JointAdapter"
                    executor.config["run"].update(simulation_time_timeline=True, skip_unplanned_commands=True)
                    executor.config["robot"]["options"]["command_ttl_s"] = 3.0
                    executor.config["inference"]["max_plan_age_s"] = 3.0
                    executors.append(executor)
                plan = BenchmarkPlan(
                    "fake AsyncSim joint policy",
                    [0, 1],
                    "echo",
                    "test",
                    [BenchmarkCondition.asynchronous(controller_profile())],
                )
                with tempfile.TemporaryDirectory() as directory:
                    written = await BenchmarkRunner(executors[0], directory).run_parallel(plan, executors)
                    for index, path in enumerate(written):
                        manifest = json.loads((path / "_manifest.json").read_text())
                        self.assertEqual(manifest["metadata"]["env_index"], index)
                        self.assertEqual(manifest["metadata"]["policy_url"], urls[index])
                        self.assertEqual(
                            json.loads((path / "_result.json").read_text())["termination_reason"], "succeeded"
                        )
                self.assertEqual(resets, [1, 1])
                self.assertEqual(scene_resets, [(0, 1)])
                self.assertEqual(overlaps, [(EpisodeState.SUCCEEDED, True)])
                for index in range(2):
                    observation = requests[index][0]["payload"]["observation"]
                    self.assertAlmostEqual(float(observation["state"]["left_arm_joint_state"][0]), 0.01 * (index + 1))
                    self.assertEqual(int(observation["vision"]["head"]["color"][0, 0, 0]), index)
        finally:
            await transport.close()
            simulator.close()


class ParallelBenchmarkTests(unittest.IsolatedAsyncioTestCase):
    def cli_args(self):
        return benchmark_cli._parser().parse_args(
            [
                "--experiment",
                str(ROOT / "manimux/manimux/configs/experiments/asyncsim/fake_joint.yaml"),
                "--task",
                "fake AsyncSim joint policy",
                "--policy",
                "echo",
                "--checkpoint",
                "test",
                "--profile",
                str(ROOT / "async_config/profiles/manimux_zero_delay.yml"),
                "--policy-urls",
                "ws://policy-0",
                "ws://policy-1",
                "--seeds",
                "0",
                "1",
            ]
        )

    def cli_executor(self, experiment, *, endpoint=None, policy_url=None, env_index=0, **_kwargs):
        class Executor:
            uses_manimux = True
            config = {
                "robot": {"options": {"endpoint": endpoint or "ws://simulator", "env_index": env_index}},
                "policy": {"worker": "xpolicylab_ws", "options": {"server": policy_url}},
            }

            def validate_profile(self, _task, _streams):
                pass

            async def run(self, request):
                await asyncio.sleep(0.01)
                return EpisodeOutcome(f"ep-{request.seed}", 1.0, 100.0, 0.1, 1, 0.01, 1.0)

        return Executor()

    async def test_cli_rejects_incomplete_batches_and_repeated_endpoints(self):
        for urls, seeds, message in (
            (["ws://policy-0"], [0], "at least two"),
            (["ws://policy-0", "ws://policy-0"], [0, 1], "distinct"),
            (["ws://policy-0", "ws://policy-1"], [0, 1, 2], "multiple"),
        ):
            with self.subTest(urls=urls, seeds=seeds):
                args = self.cli_args()
                args.policy_urls, args.seeds = urls, seeds
                with self.assertRaisesRegex(ValueError, message):
                    await benchmark_cli._run(args)

    async def test_cli_requires_a_service_backed_policy_worker(self):
        args = self.cli_args()
        with patch.object(benchmark_cli, "load_profile", return_value=controller_profile()):
            with self.assertRaisesRegex(ValueError, "xpolicylab_ws"):
                await benchmark_cli._run(args)

    async def test_cli_checks_environment_count_readiness_and_service_identity(self):
        executor_path = "async_benchmark.manimux_runtime_executor.AsyncSimRuntimeBenchmarkExecutor"
        for count, ready, identities, message in (
            (1, True, ["service-0", "service-1"], "environment count"),
            (2, False, ["service-0", "service-1"], "not ready"),
            (2, True, ["same-service", "same-service"], "distinct policy server"),
        ):
            with self.subTest(count=count, ready=ready, identities=identities):
                with (
                    patch(executor_path, side_effect=self.cli_executor),
                    patch("async_client.AsyncSimClient") as client,
                    patch.object(benchmark_cli, "_policy_instance", side_effect=identities),
                    patch.object(BenchmarkRunner, "run_parallel", new_callable=AsyncMock) as run,
                ):
                    client.return_value.__aenter__.return_value.health = AsyncMock(
                        return_value={"num_envs": count, "ready": ready, "last_error": "test failure"},
                    )
                    with self.assertRaisesRegex((ValueError, RuntimeError), message):
                        await benchmark_cli._run(self.cli_args())
                    run.assert_not_called()

    async def test_cli_maps_urls_to_slots_and_writes_individual_manifests(self):
        args = self.cli_args()
        args.seeds = [0, 1, 2, 3]
        executor_path = "async_benchmark.manimux_runtime_executor.AsyncSimRuntimeBenchmarkExecutor"
        with tempfile.TemporaryDirectory() as directory:
            args.output = Path(directory)
            with (
                patch(executor_path, side_effect=self.cli_executor),
                patch("async_client.AsyncSimClient") as client,
                patch.object(benchmark_cli, "_policy_instance", side_effect=["service-0", "service-1"]),
            ):
                client.return_value.__aenter__.return_value.health = AsyncMock(
                    return_value={"num_envs": 2, "ready": True},
                )
                written = await benchmark_cli._run(args)
            self.assertEqual(len(written), 4)
            for seed, path in enumerate(written):
                metadata = json.loads((path / "_manifest.json").read_text())["metadata"]
                self.assertEqual(metadata["num_envs"], 2)
                self.assertEqual(metadata["env_index"], seed % 2)
                self.assertEqual(metadata["policy_url"], args.policy_urls[seed % 2])
            self.assertTrue((args.output / "_summary.json").exists())

    async def test_fixed_batches_run_concurrently_and_write_individual_results(self):
        events = []

        class Executor:
            uses_manimux = True

            async def run(self, request):
                events.append(("start", request.seed))
                await asyncio.sleep(0.01)
                events.append(("end", request.seed))
                return EpisodeOutcome(f"ep-{request.seed}", 1.0, 100.0, 0.1, 1, 0.01, 1.0)

        profile = load_profile(ROOT / "async_config/profiles/manimux_zero_delay.yml")
        plan = BenchmarkPlan("task", [0, 1, 2, 3], "policy", "ckpt", [BenchmarkCondition.asynchronous(profile)])
        executors = [Executor(), Executor()]
        with tempfile.TemporaryDirectory() as directory:
            runner = BenchmarkRunner(executors[0], directory)
            written = await runner.run_parallel(plan, executors)
            self.assertEqual(len(written), 4)
            self.assertTrue(all((path / "_result.json").exists() for path in written))
            self.assertEqual(events[:2], [("start", 0), ("start", 1)])
            self.assertEqual(events[4:6], [("start", 2), ("start", 3)])
            with self.assertRaisesRegex(ValueError, "multiple"):
                await runner.run_parallel(replace(plan, seeds=[4, 5, 6]), executors)

    async def test_peer_failure_keeps_successful_slot_artifacts(self):
        class Executor:
            uses_manimux = True

            async def run(self, request):
                if request.seed == 0:
                    raise RuntimeError("policy failed")
                await asyncio.sleep(0.01)
                return EpisodeOutcome("successful-peer", 1.0, 100.0, 0.1, 1, 0.01, 1.0)

        profile = load_profile(ROOT / "async_config/profiles/manimux_zero_delay.yml")
        plan = BenchmarkPlan("task", [0, 1], "policy", "ckpt", [BenchmarkCondition.asynchronous(profile)])
        executors = [Executor(), Executor()]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "policy failed"):
                await BenchmarkRunner(executors[0], directory).run_parallel(plan, executors)
            self.assertEqual(len(list(Path(directory).rglob("_result.json"))), 1)


if __name__ == "__main__":
    unittest.main()
