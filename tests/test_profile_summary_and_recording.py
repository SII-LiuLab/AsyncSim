"""验证内置 profile 一致性、profile sweep 汇总、CLI 错误透传与录像失败目录清理。"""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from async_benchmark.profile_loader import load_profile
from async_benchmark.runner import BenchmarkCondition, BenchmarkPlan, BenchmarkRunner, EpisodeOutcome
from async_benchmark.summarize import summarize_runs
from async_server.recording import RoboDojoVideoRecorder

ROOT = Path(__file__).resolve().parents[1]


class _SweepExecutor:
    uses_manimux = True

    def __init__(self, scores_by_profile: dict[str, float]) -> None:
        self.scores_by_profile = scores_by_profile

    async def run(self, request) -> EpisodeOutcome:
        if request.condition.kind == "sync":
            score = 1.0
        else:
            score = self.scores_by_profile[request.condition.profile.name]
        return EpisodeOutcome(
            episode_id=f"{request.run_id}-ep",
            success_rate=score,
            score=score,
            episode_time_s=1.0,
            action_count=10,
            policy_inference_time_s=0.1,
            sim_real_time_factor=1.0,
        )


class ProfileSummaryAndRecordingTests(unittest.IsolatedAsyncioTestCase):
    def test_all_checked_in_profiles_load_and_xr1_fixed_delay_has_correct_condition(self) -> None:
        profiles_dir = ROOT / "async_config/profiles"
        loaded = {}
        for path in sorted(profiles_dir.glob("*.yml")):
            profile = load_profile(path)
            loaded[path.name] = profile
            self.assertEqual(profile.name, path.stem)

        xr1_fixed = loaded["manimux_xr1_fixed_delay.yml"]
        self.assertEqual(xr1_fixed.condition, "async_fixed_delay")
        self.assertEqual(xr1_fixed.commands.apply_delay_ms, 20.0)

    async def test_summarize_runs_separates_profile_sweep_sharing_same_condition(self) -> None:
        base = load_profile(ROOT / "async_config/profiles/manimux_pi05_fixed_delay.yml")
        higher_delay = replace(
            base,
            name="manimux_pi05_fixed_delay_50ms",
            commands=replace(base.commands, apply_delay_ms=50.0),
        )
        executor = _SweepExecutor({base.name: 0.8, higher_delay.name: 0.5})

        with tempfile.TemporaryDirectory() as directory:
            runner = BenchmarkRunner(executor, directory)
            await runner.run(
                BenchmarkPlan(
                    task="insert_tubes",
                    seeds=(0, 1),
                    policy="pi05",
                    checkpoint="ckpt-1",
                    conditions=(BenchmarkCondition.sync(), BenchmarkCondition.asynchronous(base)),
                )
            )
            await runner.run(
                BenchmarkPlan(
                    task="insert_tubes",
                    seeds=(0, 1),
                    policy="pi05",
                    checkpoint="ckpt-1",
                    conditions=(BenchmarkCondition.asynchronous(higher_delay),),
                )
            )

            summary = summarize_runs(directory)
            self.assertEqual(summary["run_count"], 6)
            by_profile = {group["profile_name"]: group for group in summary["groups"]}
            self.assertIn(base.name, by_profile)
            self.assertIn(higher_delay.name, by_profile)
            self.assertAlmostEqual(by_profile[base.name]["async_penalty"], 0.2)
            self.assertAlmostEqual(by_profile[higher_delay.name]["async_penalty"], 0.5)
            self.assertEqual(len(by_profile[base.name]["profile_sha256"]), 64)

    def test_run_async_benchmark_cli_does_not_mask_early_errors_with_manimux_import(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "asyncsim_benchmark_cli_test", ROOT / "scripts/run_async_benchmark.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with self.assertRaises(FileNotFoundError):
            module.main(
                [
                    "--experiment",
                    "missing-exp.yaml",
                    "--task",
                    "insert_tubes",
                    "--policy",
                    "pi05",
                    "--checkpoint",
                    "ckpt",
                    "--profile",
                    "/nonexistent/async_profile.yml",
                    "--seeds",
                    "0",
                ]
            )

    def test_recorder_abort_cleans_empty_stream_dir_and_supports_custom_cameras(self) -> None:
        class _FakeWriter:
            def __init__(self, path, *shape, fps):
                del shape, fps
                self.out_path = Path(path)
                self.out_path.parent.mkdir(parents=True, exist_ok=True)
                self.out_path.write_bytes(b"tmp")

            def append(self, frame):
                del frame

            def close(self, announce=False):
                del announce

            def abort(self):
                self.out_path.unlink(missing_ok=True)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = RoboDojoVideoRecorder(
                25,
                writer_factory=_FakeWriter,
                expected_cameras=("cam_head", "cam_wrist"),
                env_index=1,
            )
            recorder.start(str(root))
            recorder.record(
                {
                    1: {
                        "vision": {
                            "cam_head": {"color": np.zeros((4, 4, 3), dtype=np.uint8)},
                        }
                    }
                }
            )
            self.assertTrue((root / "_stream").is_dir())
            recorder.abort()
            self.assertFalse((root / "_stream").exists())
            self.assertEqual(list(root.iterdir()), [])

            # Successful two-camera custom recording also removes empty _stream directory.
            recorder.start(str(root))
            recorder.record(
                {
                    1: {
                        "vision": {
                            "cam_head": {"color": np.zeros((4, 4, 3), dtype=np.uint8)},
                            "cam_wrist": {"color": np.zeros((4, 4, 3), dtype=np.uint8)},
                        }
                    }
                }
            )
            paths = recorder.finish(True)
            self.assertEqual(len(paths), 2)
            self.assertFalse((root / "_stream").exists())


if __name__ == "__main__":
    unittest.main()
