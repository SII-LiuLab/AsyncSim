from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from async_benchmark.manimux_runtime_executor import AsyncSimRuntimeBenchmarkExecutor
from async_benchmark.profile_loader import CommandProfile, AsyncProfile, ClockProfile, StreamProfile, dump_profile
from async_benchmark.profile_loader import load_profile
from async_benchmark.runner import BenchmarkCondition, BenchmarkPlan, BenchmarkRequest, BenchmarkRunner
from async_benchmark.result_schema import load_json
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime
from async_server.runtime import SimulatorLoop
from async_server.errors import UnstableLayoutError
from async_server.server import AsyncSimServer
from async_server.transport import WebSocketTransport
from manimux.embodiments.asyncsim.client import AsyncSimClient as ManiMuxAsyncSimClient, AsyncSimRemoteError

# ManiMux has its own scripts package; load the AsyncSim CLI by its file path.
spec = importlib.util.spec_from_file_location("asyncsim_benchmark_cli", ROOT / "scripts/run_async_benchmark.py")
benchmark_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark_cli)
_parser, _run = benchmark_cli._parser, benchmark_cli._run


class FinishedRuntime:
    def __init__(self, config, *, client):
        self.config = config
        self.client = client

    def run_policy(self, *, seed, max_steps, timeout_s, recording_directory):
        assert (seed, max_steps, timeout_s) == (4, 3, 2.0)
        assert recording_directory.is_dir()
        return {
            "session_id": "manimux-fake", "episode_id": "episode-fake",
            "accepted_plans": 1, "rejected_plans": 0, "rejection_reasons": [],
            "backend_metadata": {"server": "fake"},
            "inference_time_s": 0.04, "wall_elapsed_s": 0.5,
            "asyncsim_result": {
                "episode_id": "episode-fake", "state": "succeeded", "sim_ts": 0.4,
                "result": {"success_rate": 1.0, "score": 0.9, "action_count": 2,
                           "evaluation_dt_s": .2, "evaluation_steps": 2},
            },
            "asyncsim_metrics": {
                "episode_id": "episode-fake", "sim_ts": 0.4,
                "commands": {"applied_seq": 2, "last_applied": {"command_seq": 2, "plan_id": "p1"}},
                "runtime": {"ticks": 100},
            },
            "audit": {
                "episode_id": "episode-fake", "snapshots": [],
                "actions": [{"accepted": True, "command_seq": 2, "plan_id": "p1"}],
                "manimux_events": [
                    {"kind": "plan_committed", "request_seq": 1, "plan_id": "p1"},
                    {"kind": "command_ack", "command_seq": 2, "plan_id": "p1"},
                ],
            },
            "packets": [{
                "episode_id": "episode-fake", "stream": "camera.head.rgb", "seq": 1,
                "capture_ts": 0.1, "available_ts": 0.1, "payload": None,
            }],
        }


class UnfinishedRuntime(FinishedRuntime):
    def run_policy(self, *, seed, max_steps, timeout_s, recording_directory):
        run = super().run_policy(
            seed=seed, max_steps=max_steps, timeout_s=timeout_s,
            recording_directory=recording_directory,
        )
        run["asyncsim_result"]["state"] = "running"
        return run


class CapturingRuntime(FinishedRuntime):
    submitted_budget = None

    def run_policy(self, *, seed, max_steps, timeout_s, recording_directory):
        type(self).submitted_budget = max_steps
        return super().run_policy(
            seed=seed, max_steps=3, timeout_s=timeout_s,
            recording_directory=recording_directory,
        )


def profile():
    stream = StreamProfile(50, 0, 0, 0, 16, "drop_old")
    return AsyncProfile(1, "manimux_test", "async_zero_delay", ClockProfile("deterministic", 1, 0.01),
                        CommandProfile(0),
                        {"proprio.joint_state": stream, "camera.head.rgb": stream})


class ManiMuxBenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_wire_client_heartbeat_matches_long_rpc_deadline(self):
        for timeout_s, expected in ((10, 20), (900, 900)):
            with self.subTest(timeout_s=timeout_s), patch("websockets.sync.client.connect") as connect:
                client = ManiMuxAsyncSimClient("ws://127.0.0.1:8765", timeout_s=timeout_s)
                client.connect()
                self.assertEqual(connect.call_args.kwargs["ping_timeout"], expected)
                self.assertEqual(connect.call_args.kwargs["open_timeout"], timeout_s)

    async def test_unstable_reset_round_trips_without_closing_websocket(self):
        def factory():
            runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)

            def reset():
                if runtime.seed == 2:
                    raise UnstableLayoutError("saved scene is unstable")

            runtime.add_reset_handler(reset)
            return runtime

        simulator = SimulatorLoop(factory, tick_interval_s=0.01)
        simulator.start()
        transport = WebSocketTransport(AsyncSimServer(simulator), port=0)
        await transport.start()
        try:
            def client_round_trip():
                client = ManiMuxAsyncSimClient(transport.uri, timeout_s=2)
                client.connect()
                try:
                    with self.assertRaises(AsyncSimRemoteError) as caught:
                        client.reset(seed=2)
                    self.assertEqual(caught.exception.code, "unstable_layout")
                    self.assertTrue(client.health()["ready"])
                    self.assertEqual(client.reset(seed=3)["seed"], 3)
                finally:
                    client.close()

            await asyncio.to_thread(client_round_trip)
        finally:
            await transport.close()
            simulator.close()

    async def test_manimux_worker_through_real_asyncsim_transport(self):
        def factory():
            runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)
            runtime.register_stream("proprio.joint_state", 100, lambda _name, _ts: {
                0: {"left_joints": [0.0, 0.0], "right_joints": [0.0, 0.0]},
            })
            runtime.register_stream("camera.head.rgb", 50, lambda _name, _ts: {
                0: np.zeros((2, 2, 3), dtype=np.uint8),
            })
            runtime.set_command_handlers(
                {"left_arm": 2, "right_arm": 2},
                lambda command: runtime.mark_done(True) if command.plan_id != "hold" else None,
            )
            runtime.set_result_provider(lambda: {
                "success_rate": 1.0 if runtime.state.value == "succeeded" else 0.0,
                "score": 1.0 if runtime.state.value == "succeeded" else 0.0,
                "action_count": max(0, runtime.command_buffer.applied_seq),
            })
            return runtime

        simulator = SimulatorLoop(factory, tick_interval_s=0.01)
        simulator.start()
        transport = WebSocketTransport(
            AsyncSimServer(simulator, recording_root=tempfile.gettempdir()), port=0,
        )
        await transport.start()
        try:
            experiment = ROOT / "manimux/manimux/configs/experiments/asyncsim/fake_joint.yaml"
            with tempfile.TemporaryDirectory() as directory:
                executor = AsyncSimRuntimeBenchmarkExecutor(
                    experiment, endpoint=transport.uri, timeout_s=5, max_actions=100,
                    request_timeout_s=2,
                )
                plan = BenchmarkPlan(
                    "fake AsyncSim joint policy", (2,), "fake", "fake-checkpoint",
                    (BenchmarkCondition.asynchronous(profile()),),
                )
                (written,) = await BenchmarkRunner(executor, directory).run(plan)
                audit = load_json(written / "_audit.json")
                self.assertEqual(load_json(written / "_result.json")["termination_reason"], "succeeded")
                self.assertTrue(any(e["kind"] == "plan_committed" for e in audit["manimux_events"]))
                self.assertGreater(load_json(written / "_async_metrics.json")["commands"]["applied_seq"], 0)
        finally:
            await transport.close()
            simulator.close()

    async def test_runtime_runner_merges_manifests_metrics_and_timeline_audit(self):
        experiment = ROOT / "manimux/manimux/configs/experiments/asyncsim/fake_joint.yaml"
        with tempfile.TemporaryDirectory() as directory:
            executor = AsyncSimRuntimeBenchmarkExecutor(
                experiment, runtime_factory=FinishedRuntime, timeout_s=2, max_actions=3,
            )
            executor.validate_profile("fake AsyncSim joint policy", profile().streams)
            plan = BenchmarkPlan(
                "fake AsyncSim joint policy", (4,), "fake", "fake-checkpoint",
                (BenchmarkCondition.asynchronous(profile()),),
                metadata={"controller": "manimux", "manimux_git_commit": "test-sha"},
            )
            (written,) = await BenchmarkRunner(executor, directory, git_commit="parent-sha").run(plan)
            manifest = load_json(written / "_manifest.json")
            result = load_json(written / "_result.json")
            audit = load_json(written / "_audit.json")
            metrics = load_json(written / "_async_metrics.json")
            resolved = load_json(written / "_manimux_config.json")
            self.assertEqual(manifest["metadata"]["manimux_git_commit"], "test-sha")
            self.assertEqual(result["extra"]["manimux_session_id"], "manimux-fake")
            self.assertEqual(result["extra"]["evaluation_dt_s"], .2)
            self.assertEqual(result["extra"]["evaluation_steps"], 2)
            self.assertEqual(audit["manimux_events"][0]["request_seq"], 1)
            self.assertEqual(audit["actions"][0]["command_seq"], 2)
            self.assertEqual(metrics["commands"]["last_applied"]["plan_id"], "p1")
            self.assertEqual(resolved["robot"]["type"], "asyncsim")
            self.assertEqual(json.loads((written / "packets/index.jsonl").read_text())["payload"], None)

    async def test_profile_mismatch_fails_before_network(self):
        executor = AsyncSimRuntimeBenchmarkExecutor(
            ROOT / "manimux/manimux/configs/experiments/asyncsim/fake_joint.yaml",
            runtime_factory=FinishedRuntime,
        )
        with self.assertRaisesRegex(ValueError, "task does not match"):
            executor.validate_profile("wrong task", profile().streams)
        with self.assertRaisesRegex(ValueError, "profile lacks"):
            executor.validate_profile("fake AsyncSim joint policy", {"proprio.joint_state": object()})

    async def test_pi05_profiles_require_real_instruction_stream(self):
        experiment = ROOT / "manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_key.yaml"
        local = ROOT / "manimux/manimux/configs/local/asyncsim_pi05.example.yaml"
        executor = AsyncSimRuntimeBenchmarkExecutor(experiment, local=local)
        self.assertTrue(Path(executor.config["policy"]["expected_backend"]["model"]["model_root"]).is_dir())
        for name in ("manimux_pi05_zero_delay", "manimux_pi05_fixed_delay"):
            loaded = load_profile(ROOT / f"async_config/profiles/{name}.yml")
            executor.validate_profile("insert_key", loaded.streams)
            self.assertEqual(loaded.streams["camera.cam_head.rgb"].rate_hz, 25)
            with self.assertRaisesRegex(ValueError, "language.instruction"):
                executor.validate_profile("insert_key", {
                    stream: spec for stream, spec in loaded.streams.items()
                    if stream != "language.instruction"
                })

    async def test_pi05_command_budget_can_exceed_task_action_limit(self):
        experiment = ROOT / "manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_key.yaml"
        local = ROOT / "manimux/manimux/configs/local/asyncsim_pi05.example.yaml"
        executor = AsyncSimRuntimeBenchmarkExecutor(
            experiment, local=local, runtime_factory=CapturingRuntime,
            timeout_s=2, max_actions=10_000,
        )
        loaded = load_profile(ROOT / "async_config/profiles/manimux_pi05_fixed_delay.yml")
        with tempfile.TemporaryDirectory() as directory:
            request = BenchmarkRequest(
                "budget-test", "insert_key", 4, BenchmarkCondition.asynchronous(loaded),
                "Pi_05", "checkpoint", Path(directory),
            )
            await executor.run(request)
            self.assertEqual(executor.config["run"]["max_control_steps"], 300)
            self.assertEqual(CapturingRuntime.submitted_budget, 600)

    async def test_unfinished_episode_is_not_written_as_success(self):
        experiment = ROOT / "manimux/manimux/configs/experiments/asyncsim/fake_joint.yaml"
        with tempfile.TemporaryDirectory() as directory:
            executor = AsyncSimRuntimeBenchmarkExecutor(
                experiment, runtime_factory=UnfinishedRuntime, timeout_s=2, max_actions=3,
            )
            plan = BenchmarkPlan(
                "fake AsyncSim joint policy", (4,), "fake", "fake-checkpoint",
                (BenchmarkCondition.asynchronous(profile()),),
            )
            with self.assertRaisesRegex(RuntimeError, "did not terminate"):
                await BenchmarkRunner(executor, directory).run(plan)
            self.assertFalse(list(Path(directory).rglob("_result.json")))

    async def test_entry_requires_experiment_and_rejects_legacy_option(self):
        args = ["--task", "task", "--policy", "policy", "--checkpoint", "checkpoint",
                "--profile", str(ROOT / "async_config/profiles/zero_delay.yml"), "--seeds", "1"]
        with self.assertRaises(SystemExit):
            _parser().parse_args(args)
        with self.assertRaises(SystemExit):
            _parser().parse_args(args + ["--controller", "legacy"])

    async def test_entry_rejects_retired_multiple_policy_endpoints(self):
        args = ["--experiment", "experiment.yaml", "--task", "task", "--policy", "policy",
                "--checkpoint", "checkpoint", "--profile", "profile.yml", "--seeds", "1"]
        with self.assertRaises(SystemExit) as error:
            _parser().parse_args(args + ["--policy-urls", "ws://localhost:20766", "ws://localhost:20767"])
        self.assertEqual(error.exception.code, 2)

    async def test_entry_selects_runtime_and_writes_merged_manifest(self):
        experiment = ROOT / "manimux/manimux/configs/experiments/asyncsim/fake_joint.yaml"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = dump_profile(profile(), root / "profile.yml")
            options = _parser().parse_args([
                "--experiment", str(experiment), "--task", "fake AsyncSim joint policy",
                "--policy", "fake", "--checkpoint", "fake-checkpoint",
                "--profile", str(source), "--seeds", "4", "--output", str(root / "runs"),
            ])

            def make_executor(*_args, **_kwargs):
                return AsyncSimRuntimeBenchmarkExecutor(
                    experiment, runtime_factory=FinishedRuntime, timeout_s=2, max_actions=3,
                )

            with patch(
                "async_benchmark.manimux_runtime_executor.AsyncSimRuntimeBenchmarkExecutor",
                side_effect=make_executor,
            ):
                (written,) = await _run(options)
            metadata = load_json(written / "_manifest.json")["metadata"]
            self.assertEqual(metadata["controller"], "manimux")
            self.assertEqual(metadata["experiment_path"], str(experiment))
            self.assertEqual(metadata["wire_version"], "v1")


if __name__ == "__main__":
    unittest.main()
