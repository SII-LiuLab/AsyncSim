"""Strict paused ablations never advance physics without an executing action."""

from copy import deepcopy
from dataclasses import replace
import importlib.util
from pathlib import Path
import time
import unittest

from async_runtime.adapters.native_eef import NativeEEFActionAdapter, NativeJointActionAdapter
from async_runtime.episode import AsyncEpisodeRuntime
from async_server.ablation import IDLE_PAUSE_EXECUTION
from async_server.runtime import SimulatorLoop, SimulatorLoopError
from tests.test_native_action_chunk import CPUClient, Clock, Worker, chunk, configuration
from tests.test_native_atomic_action import AtomicNativeActionTests
from manimux.runtime.asyncsim import AsyncSimRuntime

_spec = importlib.util.spec_from_file_location("strict_idle_validator",
    Path(__file__).resolve().parents[1] / "scripts/validate_strict_idle_pause.py")
_validator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_validator)
validate_strict_idle_audit = _validator.validate_strict_idle_audit


class StrictIdlePauseTests(unittest.TestCase):
    def fixture(self, action_type=NativeJointActionAdapter):
        env, adapter, runtime = AtomicNativeActionTests().fixture(action_type)
        runtime.register_stream("camera.head.rgb", 25, lambda _s, ts: {0: [ts]})
        runtime.register_stream("proprio.joint_state", 250, lambda _s, ts: {0: [ts]})
        runtime.set_policy_snapshot_handler(lambda streams, ts: {stream: {0: [ts]} for stream in streams})
        return env, adapter, runtime, SimulatorLoop(runtime, pause_when_idle=True)

    def test_reset_primes_streams_at_zero_without_physical_steps(self):
        env, _, runtime, loop = self.fixture()
        loop._dispatch("reset", {"episode_id": "e"})
        packets = runtime.read_snapshot(tuple(runtime.stream_scheduler.registrations()))["packets"]
        self.assertTrue(all(entry["packet"]["capture_ts"] == 0 for entry in packets.values()))
        self.assertEqual(env.sim._sim_step_counter, 0)
        self.assertEqual(runtime.metrics_recorder.snapshot()["ticks"], 0)
        for _ in range(100):
            self.assertFalse(loop._should_tick())
            loop._dispatch("health", {})
        self.assertEqual(runtime.clock.now(), 0)

    def test_owner_thread_stays_idle_before_and_after_a_chunk(self):
        env, adapter, runtime, loop = self.fixture()
        loop.tick_interval_s = .001
        loop.start()
        try:
            loop.call("reset", episode_id="e")
            time.sleep(.02)
            self.assertEqual(loop.call("health")["episode"]["sim_ts"], 0)
            self.assertTrue(loop.call("submit_action_chunk", chunk=chunk(NativeJointActionAdapter, 2))["accepted"])
            deadline = time.monotonic() + 2
            while loop.call("health")["action_chunk"]["busy"]:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.002)
            time.sleep(.02)
            self.assertAlmostEqual(loop.call("health")["episode"]["sim_ts"], .08)
            self.assertEqual(env.sim._sim_step_counter, 20)
            self.assertEqual(adapter.native_ticks, 20)
        finally:
            loop.close()

    def test_32_and_50_actions_are_complete_for_joint_and_eef(self):
        for action_type in (NativeJointActionAdapter, NativeEEFActionAdapter):
            for count in (32, 50):
                with self.subTest(action=action_type.action_space, count=count):
                    env, adapter, runtime, loop = self.fixture(action_type)
                    loop._dispatch("reset", {"episode_id": "e"})
                    for first, plan in ((1, "a"), (count + 1, "b")):
                        now = runtime.clock.now()
                        packet = chunk(action_type, count, first, plan)
                        packet = replace(packet, commands=tuple(replace(c, issued_sim_ts=now,
                            apply_after_sim_ts=now, expires_at_sim_ts=now + 10) for c in packet.commands))
                        loop._dispatch("submit_action_chunk", {"chunk": packet})
                        for _ in range(count * 10):
                            self.assertTrue(loop._should_tick())
                            loop._tick_once()
                        for _ in range(37):
                            self.assertFalse(loop._should_tick())
                    self.assertEqual(env.sim._sim_step_counter, count * 20)
                    self.assertEqual(adapter.native_ticks, count * 20)
                    self.assertEqual([r["start_physics_step"] for r in adapter.records], list(range(0, count * 20, 10)))
                    self.assertTrue(all(r["executed_interpolation_ticks"] == 10 for r in adapter.records))

    def test_inference_release_without_action_remains_paused(self):
        for mode in ("stream_paused", "fresh_paused"):
            _, _, runtime, loop = self.fixture()
            loop._dispatch("reset", {"episode_id": "e"})
            snapshot = loop._dispatch("policy_snapshot", {"streams": ("proprio.joint_state",),
                "mode": mode, "session_id": "owner", "request_seq": 1, "timeout_s": 10})
            loop._dispatch("finish_inference", {"token": snapshot["ablation"]["pause_token"],
                "session_id": "owner", "reason": "request_not_admitted"})
            self.assertFalse(loop._should_tick())
            self.assertEqual(runtime.clock.now(), 0)

    def test_future_actions_and_individual_commands_are_rejected(self):
        _, _, runtime, loop = self.fixture()
        loop._dispatch("reset", {"episode_id": "e"})
        packet = chunk(NativeJointActionAdapter, 2)
        future = replace(packet, commands=tuple(replace(c, apply_after_sim_ts=1) for c in packet.commands))
        with self.assertRaisesRegex(ValueError, "future action"):
            loop._dispatch("submit_action_chunk", {"chunk": future})
        with self.assertRaisesRegex(ValueError, "complete native chunks"):
            loop._dispatch("submit_command", {"command": packet.first})
        self.assertFalse(runtime.action_chunk_status()["busy"])

    def test_default_advancing_physics_behavior_is_unchanged(self):
        _, _, runtime, _ = self.fixture()
        loop = SimulatorLoop(runtime)
        self.assertTrue(loop._should_tick())
        loop._tick_once()
        self.assertEqual(runtime.clock.now(), .004)

    def test_idle_pause_rejects_unsupported_command_backends(self):
        loop = SimulatorLoop(AsyncEpisodeRuntime(), pause_when_idle=True)
        with self.assertRaisesRegex(SimulatorLoopError, "native chunks"):
            loop.start()
        loop.close()

    def test_slow_client_rpcs_and_inference_add_no_idle_ticks(self):
        for mode in ("stream_paused", "fresh_paused"):
            for count in (32, 50):
                with self.subTest(mode=mode, count=count):
                    clock = Clock()
                    client = CPUClient(clock)
                    client.loop.pause_when_idle = True
                    worker = Worker(client, clock, count)
                    run = AsyncSimRuntime(configuration(count, mode), client=client, clock=clock,
                                          worker=worker).run_policy(max_steps=10, timeout_s=10)
                    self.assertEqual(len(worker.requests), 2)
                    self.assertEqual(client.runtime.metrics_recorder.snapshot()["ticks"], 20 * count)
                    self.assertEqual(client.adapter.native_ticks, 20 * count)
                    audit = {"execution_contract": client.adapter.audit(),
                             "manimux_events": run["audit"]["manimux_events"],
                             "idle_pause": run["asyncsim_metrics"]["idle_pause"]}
                    validate_strict_idle_audit(audit)
                    self.assertEqual(audit["idle_pause"]["execution"], IDLE_PAUSE_EXECUTION)
                    damaged = deepcopy(audit)
                    damaged["idle_pause"]["physics_ticks"] += 1
                    with self.assertRaisesRegex(ValueError, "without an executing"):
                        validate_strict_idle_audit(damaged)
                    damaged = deepcopy(audit)
                    requests = [event for event in damaged["manimux_events"] if event["kind"] == "inference_submitted"]
                    requests[1]["input_snapshot_ts"] += .004
                    with self.assertRaisesRegex(ValueError, "chunk completion"):
                        validate_strict_idle_audit(damaged)


if __name__ == "__main__":
    unittest.main()
