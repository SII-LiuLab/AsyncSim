from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from async_benchmark import ManiMuxBenchmarkExecutor, RoboDojoResultExecutor
from async_benchmark.profile_loader import (
    ActionProfile,
    AsyncProfile,
    ClockProfile,
    ProfileValidationError,
    StreamProfile,
    load_profile,
)
from async_benchmark.replay import ReplayTrace, ReplayValidationError
from async_benchmark.result_schema import EpisodeResult, build_async_metrics
from async_benchmark.runner import (
    BenchmarkCondition,
    BenchmarkPlan,
    BenchmarkRunner,
    EpisodeOutcome,
)
from async_benchmark.summarize import summarize_runs, write_summary
from async_client import AsyncSimClient
from async_mux import AsyncMuxInterface
from async_mux.audit import ActionAudit, AuditRecorder, FrameSelection, SnapshotAudit
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime
from async_runtime.packet import StreamPacket
from async_server.runtime import SimulatorLoop
from async_server.server import AsyncSimServer
from async_server.transport import WebSocketTransport

ROOT = Path(__file__).resolve().parents[1]


class ProfileLoaderTests(unittest.TestCase):
    def test_profiles_inherit_defaults_and_keep_independent_stream_settings(self) -> None:
        zero = load_profile(ROOT / "async_config/profiles/zero_delay.yml")
        delayed = load_profile(ROOT / "async_config/profiles/fixed_delay.yml")
        jitter = load_profile(ROOT / "async_config/profiles/jitter_drop.yml")

        self.assertEqual(zero.clock.mode, "deterministic")
        self.assertEqual(zero.streams["proprio"].rate_hz, 250.0)
        self.assertEqual(delayed.streams["camera.cam_head.rgb"].latency_ms, 80.0)
        self.assertEqual(delayed.streams["proprio"].latency_ms, 3.0)
        self.assertEqual(jitter.streams["camera.cam_left_wrist.rgb"].jitter_ms, 30.0)
        self.assertEqual(jitter.actions.expires_after_ms, 200.0)

        producers = {name: (lambda stream, ts: {"stream": stream, "ts": ts}) for name in delayed.streams}
        runtime = delayed.create_runtime(producers)
        self.assertEqual(runtime.physics_dt, 0.004)
        self.assertEqual(runtime.action_buffer.policy, "latest_wins")
        self.assertEqual(runtime.stream_scheduler.registrations()["proprio"], 250.0)
        self.assertEqual(runtime._latency_models["camera.cam_head.rgb"].latency_s, 0.08)
        self.assertEqual(delayed.actions.timestamps(1.0), (1.02, None))
        apply_after, expires_at = jitter.actions.timestamps(1.0)
        self.assertAlmostEqual(apply_after, 1.02)
        self.assertAlmostEqual(expires_at, 1.22)

    def test_profile_rejects_unknown_fields_and_extends_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unknown = root / "unknown.yml"
            unknown.write_text(
                f"extends: {ROOT / 'async_config/default.yml'}\nunknown: true\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ProfileValidationError, "unknown fields"):
                load_profile(unknown)

            first = root / "first.yml"
            second = root / "second.yml"
            first.write_text("extends: second.yml\n", encoding="utf-8")
            second.write_text("extends: first.yml\n", encoding="utf-8")
            with self.assertRaisesRegex(ProfileValidationError, "extends cycle"):
                load_profile(first)


class FakeExecutor:
    uses_manimux = True

    async def run(self, request):
        episode_id = f"{request.condition.name}-{request.seed}"
        is_sync = request.condition.kind == "sync"
        audit = None
        packets = ()
        runtime_metrics = {}
        if not is_sync:
            packet = StreamPacket(
                episode_id=episode_id,
                stream="proprio",
                seq=0,
                capture_ts=0.1,
                available_ts=0.1,
                payload={0: {"joint": [0.0]}},
            )
            packets = (packet,)
            audit = AuditRecorder()
            audit.reset(episode_id)
            audit.record_snapshot(
                SnapshotAudit(
                    snapshot_id=0,
                    episode_id=episode_id,
                    snapshot_ts=0.2,
                    selections=(
                        FrameSelection(
                            stream="proprio",
                            source="fresh",
                            read_ts=0.2,
                            seq=0,
                            capture_ts=0.1,
                            available_ts=0.1,
                            age_s=0.1,
                        ),
                    ),
                )
            )
            audit.record_action(ActionAudit(episode_id, 0, 0.2, 0.2, None, True))
            runtime_metrics = {
                "episode_id": episode_id,
                "state": "finished",
                "sim_ts": 1.0,
                "streams": {
                    "proprio": {
                        "pushed": 10,
                        "duplicate": 0,
                        "dropped_old": 1,
                        "dropped_new": 0,
                        "available_reads": 1,
                        "misses": 0,
                    }
                },
                "actions_buffer": {
                    "submitted": 1,
                    "duplicate": 0,
                    "expired": 0,
                    "applied": 1,
                    "rejected_stale": 0,
                },
                "runtime": {
                    "ticks": 250,
                    "actions": {
                        "submitted": 1,
                        "applied": 1,
                        "expired": 0,
                        "latency_s": {"count": 1, "mean": 0.004, "p50": 0.004, "p95": 0.004, "max": 0.004},
                    },
                    "streams": {
                        "proprio": {
                            "produced": 10,
                            "dropped": 0,
                            "reads": 1,
                            "misses": 0,
                            "fallbacks": 0,
                            "age_s": {"count": 1, "mean": 0.1, "p50": 0.1, "p95": 0.1, "max": 0.1},
                        }
                    },
                },
            }
        return EpisodeOutcome(
            episode_id=episode_id,
            success_rate=1.0 if is_sync else 0.0,
            score=1.0 if is_sync else 0.75,
            episode_time_s=1.0,
            action_count=1,
            policy_inference_time_s=0.02,
            sim_real_time_factor=0.8,
            runtime_metrics=runtime_metrics,
            audit=audit,
            packets=packets,
        )


class DemoModelClient:
    def call(self, func_name=None, obs=None, **kwargs):
        del obs, kwargs
        if func_name == "get_action":
            return [{"target": 1}]
        return None


class ManiMuxExecutorIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.profile = AsyncProfile(
            schema_version=1,
            name="integration",
            condition="async_zero_delay",
            clock=ClockProfile("deterministic", 1.0, 0.01),
            actions=ActionProfile("latest_wins", True, 0.0, None),
            streams={"proprio": StreamProfile(100.0, 0.0, 0.0, 0.0, 16, "drop_old")},
        )

        def runtime_factory():
            runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)
            runtime.register_stream(
                "proprio",
                100.0,
                lambda _stream, ts: {0: {"joint_state": [ts]}},
                capacity=16,
            )
            completed = {"value": False}

            def apply(_packet):
                completed["value"] = True
                runtime.mark_done(True)

            runtime.set_action_handlers(apply=apply)
            runtime.set_result_provider(
                lambda: {
                    "success_rate": 1.0 if completed["value"] else 0.0,
                    "score": 100.0 if completed["value"] else 0.0,
                    "episode_count": 1 if completed["value"] else 0,
                    "action_count": int(completed["value"]),
                }
            )
            return runtime

        self.simulator = SimulatorLoop(runtime_factory, tick_interval_s=0.001)
        self.simulator.start()
        self.transport = WebSocketTransport(AsyncSimServer(self.simulator), port=0)
        await self.transport.start()

    async def asyncTearDown(self) -> None:
        await self.transport.close()
        self.simulator.close()

    async def test_executor_runs_policy_through_real_manimux_transport(self) -> None:
        executor = ManiMuxBenchmarkExecutor(
            lambda _request: AsyncMuxInterface(AsyncSimClient(self.transport.uri)),
            lambda _request: DemoModelClient(),
            timeout_s=2.0,
        )
        plan = BenchmarkPlan(
            task="insert_key",
            seeds=(0,),
            policy="demo_policy",
            checkpoint="demo",
            conditions=(BenchmarkCondition.asynchronous(self.profile),),
        )
        with tempfile.TemporaryDirectory() as directory:
            (run_directory,) = await BenchmarkRunner(executor, directory).run(plan)
            result = json.loads((run_directory / "_result.json").read_text())
            metrics = json.loads((run_directory / "_async_metrics.json").read_text())

        self.assertEqual(result["success_rate"], 1.0)
        self.assertEqual(result["action_count"], 1)
        self.assertGreater(result["policy_inference_time_s"], 0.0)
        self.assertEqual(metrics["actions"]["applied"], 1)


class BenchmarkRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_imports_existing_robodojo_sync_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "robodojo_result.json"
            source.write_text(
                json.dumps(
                    {
                        "success_rate": 0.5,
                        "eval_time": 2,
                        "score": 75.0,
                        "details": {"0": {"success": True}, "1": {"success": False}},
                    }
                ),
                encoding="utf-8",
            )
            plan = BenchmarkPlan(
                task="insert_key",
                seeds=(3,),
                policy="policy",
                checkpoint="checkpoint",
                conditions=(BenchmarkCondition.sync(),),
            )
            (run_directory,) = await BenchmarkRunner(RoboDojoResultExecutor(source), root / "runs").run(plan)

            manifest = json.loads((run_directory / "_manifest.json").read_text())
            result = json.loads((run_directory / "_result.json").read_text())

        self.assertEqual(manifest["condition"], "sync")
        self.assertEqual(result["episode_count"], 2)
        self.assertEqual(result["score"], 75.0)

    async def test_runner_writes_artifacts_summarizes_and_replays(self) -> None:
        profile = load_profile(ROOT / "async_config/profiles/zero_delay.yml")
        plan = BenchmarkPlan(
            task="insert_key",
            seeds=(3, 7),
            policy="demo_policy",
            checkpoint="checkpoint.pt",
            conditions=(BenchmarkCondition.sync(), BenchmarkCondition.asynchronous(profile)),
        )
        with tempfile.TemporaryDirectory() as directory:
            runner = BenchmarkRunner(FakeExecutor(), directory, git_commit="3f0bf2f")
            paths = await runner.run(plan)
            self.assertEqual(len(paths), 4)
            for path in paths:
                self.assertTrue((path / "_result.json").is_file())
                self.assertTrue((path / "_async_metrics.json").is_file())
                self.assertTrue((path / "_profile.yml").is_file())
                self.assertTrue((path / "_manifest.json").is_file())

            summary = summarize_runs(directory)
            self.assertEqual(summary["run_count"], 4)
            async_group = next(group for group in summary["groups"] if group["condition"] == "async_zero_delay")
            self.assertEqual(async_group["success_rate"], 0.0)
            self.assertAlmostEqual(async_group["async_penalty"], 0.25)
            summary_path = write_summary(summary, Path(directory) / "summary.json")
            self.assertEqual(json.loads(summary_path.read_text())["run_count"], 4)

            async_path = next(
                path
                for path in paths
                if json.loads((path / "_manifest.json").read_text())["condition"] == "async_zero_delay"
            )
            trace = ReplayTrace.load(async_path)
            trace.require_consistent()
            self.assertEqual(trace.latest_before("proprio", 0.2).seq, 0)
            self.assertEqual([event.kind for event in trace.events()], ["packet_available", "action_apply_after"])
            metrics = json.loads((async_path / "_async_metrics.json").read_text())
            self.assertEqual(metrics["streams"]["proprio"]["selection_age_s"]["count"], 1)

            with self.assertRaises(FileExistsError):
                await runner.run(plan)

    async def test_async_runner_requires_manimux_executor(self) -> None:
        profile = load_profile(ROOT / "async_config/profiles/zero_delay.yml")

        async def executor(_request):
            raise AssertionError("executor must not run")

        plan = BenchmarkPlan(
            task="insert_key",
            seeds=(0,),
            policy="demo",
            checkpoint="checkpoint.pt",
            conditions=(BenchmarkCondition.asynchronous(profile),),
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "uses_manimux"):
                await BenchmarkRunner(executor, directory).run(plan)


class MetricsAndReplayTests(unittest.TestCase):
    def test_robodojo_result_is_preserved_in_uniform_schema(self) -> None:
        result = EpisodeResult.from_robodojo(
            "sync-run",
            {
                "success_rate": 0.5,
                "eval_time": 2,
                "score": 75.0,
                "details": {"0": {"success": True}, "1": {"success": False}},
            },
        )
        self.assertEqual(result.episode_count, 2)
        self.assertEqual(result.success_rate, 0.5)
        self.assertEqual(len(result.extra["details"]), 2)

    def test_audit_fallbacks_are_included_in_async_metrics(self) -> None:
        audit = {
            "episode_id": "episode",
            "snapshots": [
                {
                    "snapshot_id": 0,
                    "episode_id": "episode",
                    "snapshot_ts": 1.0,
                    "selections": [
                        {
                            "stream": "camera.front.rgb",
                            "source": "previous",
                            "read_ts": 1.0,
                            "seq": 2,
                            "capture_ts": 0.7,
                            "available_ts": 0.8,
                            "age_s": 0.3,
                        }
                    ],
                }
            ],
            "actions": [],
        }
        metrics = build_async_metrics({}, audit)
        stream = metrics["streams"]["camera.front.rgb"]
        self.assertEqual(stream["fallbacks"], 1)
        self.assertAlmostEqual(stream["selection_age_s"]["p95"], 0.3)

    def test_stream_metrics_separate_injected_drop_from_buffer_overflow(self) -> None:
        metrics = build_async_metrics(
            {
                "runtime": {
                    "streams": {
                        "camera.front.rgb": {
                            "produced": 100,
                            "dropped": 92,
                            "injected_dropped": 2,
                            "overflow_dropped": 90,
                        }
                    }
                },
                "streams": {"camera.front.rgb": {"dropped_old": 90, "dropped_new": 0}},
            }
        )
        stream = metrics["streams"]["camera.front.rgb"]
        self.assertEqual(stream["injected_dropped"], 2)
        self.assertAlmostEqual(stream["drop_rate"], 0.02)
        self.assertEqual(stream["overflow_dropped"], 90)
        self.assertAlmostEqual(stream["total_discard_rate"], 0.92)

    def test_replay_reports_missing_selected_packet(self) -> None:
        trace = ReplayTrace(
            (),
            {
                "episode_id": "episode",
                "snapshots": [
                    {
                        "snapshot_ts": 0.2,
                        "selections": [{"stream": "proprio", "source": "fresh", "seq": 1}],
                    }
                ],
                "actions": [],
            },
        )
        with self.assertRaisesRegex(ReplayValidationError, "missing packet"):
            trace.require_consistent()


if __name__ == "__main__":
    unittest.main()
