from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.pi05_insert_key_eval_state import EvalState, LAYOUT_COUNT, LAYOUT_SEEDS
from scripts import detect_gpu_render_failure, run_async_benchmark


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "async_config/profiles/manimux_pi05_fixed_delay.yml"


class Pi05EvalResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        base = Path(self.temporary.name)
        self.experiment = base / "experiment.yaml"
        self.experiment.write_text("test: experiment\n")
        self.layouts = base / "layouts"
        self.state = EvalState(base / "results", PROFILE, self.experiment, self.layouts)

    def test_supports_fold_clothes_task_layouts(self) -> None:
        state = EvalState(
            self.state.root,
            PROFILE,
            self.experiment,
            self.layouts,
            task="fold_clothes",
            layout_count=55,
            target=100,
        )
        self.assertEqual(state.task, "fold_clothes")
        self.assertTrue(state.run_dir(0, 0).name.startswith("fold_clothes--Pi_05--"))
        self.complete(0, 0, state=state)
        partial = state.run_dir(0, 1)
        partial.mkdir()
        self.assertEqual(state.scan()[2], [(0, 1)])
        archived = state.archive(0, 1, "interrupted")
        self.assertTrue(archived.is_dir())
        self.assertEqual(state.pending()[0], (0, 1))

    def test_insert_tubes_and_build_tower_use_distinct_rtc_configs_and_layouts(self) -> None:
        from manimux.cli import load_config

        base = ROOT / "manimux/manimux/configs/experiments/asyncsim"
        local = ROOT / "manimux/manimux/configs/local/asyncsim_pi05.example.yaml"
        for task, step_limit in (("insert_tubes", 500), ("build_tower", 1050)):
            with self.subTest(task=task):
                config = load_config(base / f"robodojo_pi05_{task}_rtc.yaml", local=local)
                self.assertEqual(config["run"]["task"], task)
                self.assertEqual(config["run"]["max_control_steps"], step_limit)
                self.assertEqual(config["run"]["max_command_submissions"], step_limit * 2)
                self.assertEqual(config["policy_server"]["task_name"], task)
                self.assertEqual(config["policy"]["expected_backend"]["model"]["task_name"], task)
                self.assertEqual(config["policy"]["action_dt_s"], 0.04)
                self.assertEqual(config["inference"]["algorithm"], "rtc")

                state = EvalState(self.state.root / task, PROFILE, self.experiment, self.layouts, task=task)
                self.assertTrue(state.run_dir(0, 0).name.startswith(f"{task}--Pi_05--"))
                with self.assertRaisesRegex(ValueError, f"{task}_0.json"):
                    state.validate_layouts()

    def test_archives_gpu_failure_without_skipping_layout(self) -> None:
        run_dir = self.state.run_dir(0, 0)
        run_dir.mkdir(parents=True)
        archived = self.state.archive(0, 0, "gpu_allocation_failure")
        self.assertEqual(json.loads((archived / "_attempt.json").read_text())["reason"], "gpu_allocation_failure")
        self.assertEqual(self.state.pending()[0], (0, 0))
        with self.assertRaisesRegex(ValueError, "requires two"):
            self.state.mark_skipped(0, 0)

    def test_xr1_resumes_and_rejects_mixed_model_or_experiment_results(self) -> None:
        state = EvalState(
            self.state.root, ROOT / "async_config/profiles/manimux_xr1_zero_delay.yml",
            self.experiment, self.layouts, task="insert_tubes", target=2,
            policy="Xiaomi_Robotics_1", checkpoint="HF-RoboDojo-sim-arx_x5-ee-0-35efbc7",
            inference="default", inference_schedule="serial",
        )
        self.complete(0, 0, 0.0, state=state)
        self.assertEqual(state.pending()[0], (0, 1))
        self.complete(0, 1, 1.0, state=state)
        summary = state.verify()
        self.assertEqual(summary["policy"], "Xiaomi_Robotics_1")
        self.assertEqual(summary["checkpoint"], state.checkpoint)
        self.assertEqual((summary["inference"], summary["inference_schedule"]), ("default", "serial"))
        self.assertEqual(summary["mean_success_rate"], 0.5)
        manifest = state.run_dir(0, 0) / "_manifest.json"
        original = manifest.read_text()
        for field in ("policy", "checkpoint", "experiment_sha256"):
            with self.subTest(field=field):
                payload = json.loads(original)
                target = payload["metadata"] if field == "experiment_sha256" else payload
                target[field] = "wrong"
                manifest.write_text(json.dumps(payload))
                with self.assertRaisesRegex(ValueError, "does not match"):
                    state.scan()
                manifest.write_text(original)

    def test_xr1_serial_config_matches_backend_and_zero_delay_profile(self) -> None:
        from manimux.cli import load_config

        config = load_config(
            ROOT / "manimux/manimux/configs/experiments/asyncsim/robodojo_xr1_insert_tubes_default_serial.yaml",
            local=ROOT / "manimux/manimux/configs/local/asyncsim_xr1.example.yaml",
        )
        self.assertEqual(config["policy"]["expected_backend"]["model"]["task_name"], "insert_tubes")
        self.assertEqual(config["inference"]["algorithm"], "manimux")
        self.assertEqual(config["inference"]["inference_schedule"], "serial")
        self.assertEqual(config["inference"]["max_chunk_policy_steps"], 30)
        self.assertEqual(config["policy"]["action_dt_s"], 0.04)
        self.assertEqual(config["run"]["max_control_steps"], 500)
        from async_benchmark import load_profile

        profile = load_profile(ROOT / "async_config/profiles/manimux_xr1_zero_delay.yml")
        self.assertEqual(profile.commands.apply_delay_ms, 0)
        for stream in profile.streams.values():
            self.assertEqual(stream.latency_ms, 0)
            self.assertEqual(stream.jitter_ms, 0)
            self.assertEqual(stream.drop_prob, 0)

    def complete(self, eval_seed: int, layout_id: int, rate: float = 0.5, *, state: EvalState | None = None) -> None:
        state = state or self.state
        directory = state.run_dir(eval_seed, layout_id)
        directory.mkdir(parents=True)
        (directory / "_manifest.json").write_text(json.dumps({
            "run_id": directory.name, "seed": layout_id, "task": state.task, "policy": state.policy,
            "checkpoint": state.checkpoint, "condition": state.condition.name,
            "profile_sha256": state.profile_hash,
            "metadata": {"experiment_sha256": state.experiment_hash},
        }))
        (directory / "_result.json").write_text(json.dumps({"episode_count": 1, "success_rate": rate}))

    def test_preserves_partial_attempts_and_fills_100_without_counting_skip(self) -> None:
        self.complete(0, 0)
        self.complete(0, 1)
        unfinished = self.state.run_dir(0, 2)
        unfinished.mkdir(parents=True)
        (unfinished / "old_trace.txt").write_text("failed reset")

        self.assertEqual(self.state.pending()[0], (0, 2))
        archived = self.state.archive(0, 2, "interrupted")
        self.assertEqual((archived / "old_trace.txt").read_text(), "failed reset")
        for _ in range(2):
            unfinished.mkdir()
            (unfinished / "trace.txt").write_text("unstable_layout")
            archived = self.state.archive(0, 2, "unstable_layout")
            self.assertEqual((archived / "trace.txt").read_text(), "unstable_layout")
        marker = self.state.mark_skipped(0, 2)
        self.assertTrue(marker.is_file())
        self.assertEqual(self.state.pending()[0], (0, 3))

        for eval_seed, layout_id in self.state.pending()[:98]:
            self.complete(eval_seed, layout_id)
        summary = self.state.verify()
        self.assertEqual(summary["episode_count"], 100)
        self.assertEqual(summary["eval_seed_layout_counts"], {"0": 54, "1": 46, "2": 0})
        self.assertEqual(summary["skipped_layouts"][0]["layout_id"], 2)
        self.assertEqual(len(list((self.state.root / "attempts/eval_seed0/layout-2").iterdir())), 3)

    def test_refuses_skip_without_two_unstable_attempts_and_rejects_mismatched_manifest(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires two"):
            self.state.mark_skipped(0, 2)
        self.complete(0, 0)
        manifest = self.state.run_dir(0, 0) / "_manifest.json"
        payload = json.loads(manifest.read_text())
        payload["metadata"]["experiment_sha256"] = "wrong"
        manifest.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.state.scan()

    def test_checks_every_replacement_layout_exists(self) -> None:
        for eval_seed in LAYOUT_SEEDS:
            directory = self.layouts / str(eval_seed)
            directory.mkdir(parents=True)
            for layout_id in range(LAYOUT_COUNT):
                (directory / f"insert_key_{layout_id}.json").touch()
        self.state.validate_layouts()
        (self.layouts / "2/insert_key_54.json").unlink()
        with self.assertRaisesRegex(ValueError, "insert_key_54"):
            self.state.validate_layouts()


class BenchmarkExitStatusTests(unittest.TestCase):
    def test_only_unstable_layout_has_recoverable_exit_code(self) -> None:
        from manimux.embodiments.asyncsim.client import AsyncSimRemoteError

        async def fail(_args):
            raise AsyncSimRemoteError("unstable_layout", "saved scene is unstable")

        args = ["--experiment", "unused", "--task", "insert_key", "--policy", "Pi_05",
                "--checkpoint", "checkpoint", "--profile", "unused", "--seeds", "2"]
        with patch.object(run_async_benchmark, "_run", fail):
            self.assertEqual(run_async_benchmark.main(args), 42)

        async def unrelated(_args):
            raise AsyncSimRemoteError("runtime_error", "unrelated")

        with patch.object(run_async_benchmark, "_run", unrelated):
            with self.assertRaises(AsyncSimRemoteError):
                run_async_benchmark.main(args)

        async def timed_out(_args):
            raise TimeoutError("timed out in 180.0s")

        with patch.object(run_async_benchmark, "_run", timed_out):
            with self.assertRaises(TimeoutError):
                run_async_benchmark.main(args)


class GpuFailureDetectionTests(unittest.TestCase):
    def test_only_reads_current_simulator_log_region(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "sim.log"
            log.write_bytes(b"Unable to allocate descriptor sets.\n")
            offset = log.stat().st_size
            self.assertFalse(detect_gpu_render_failure.gpu_allocation_failed(log, offset))
            with log.open("ab") as stream:
                stream.write(b"[gpu.foundation.plugin] Unable to allocate descriptor sets.\n")
            self.assertTrue(detect_gpu_render_failure.gpu_allocation_failed(log, offset))
            with patch.object(sys, "argv", ["detector", "--sim-log", str(log),
                                            "--start-offset", str(offset), "--check-only"]):
                self.assertEqual(detect_gpu_render_failure.main(), 0)
            with patch.object(sys, "argv", ["detector", "--sim-log", str(log),
                                            "--start-offset", str(log.stat().st_size), "--check-only"]):
                self.assertEqual(detect_gpu_render_failure.main(), 1)

    def test_watches_gpu_error_and_preserves_unrelated_failures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sim_log, runner_log = root / "sim.log", root / "runner.log"
            sim_log.write_text("old: [gpu.foundation.plugin] Unable to allocate descriptor sets.\n")
            offset = sim_log.stat().st_size
            self.assertEqual(detect_gpu_render_failure.run_watched(
                [sys.executable, "-c", "raise SystemExit(7)"], sim_log, offset, runner_log,
            ), 7)
            self.assertEqual(detect_gpu_render_failure.run_watched(
                [sys.executable, "-c", "print('success')"], sim_log, offset, runner_log,
            ), 0)

            code = (
                "from pathlib import Path; import time; "
                f"Path({str(sim_log)!r}).open('ab').write("
                "b'[gpu.foundation.plugin] Unable to allocate descriptor sets.\\n'); "
                "print('waiting for simulated GPU failure'); time.sleep(10)"
            )
            self.assertEqual(detect_gpu_render_failure.run_watched(
                [sys.executable, "-u", "-c", code], sim_log, offset, runner_log,
            ), 44)
            self.assertIn(b"waiting for simulated GPU failure", runner_log.read_bytes())


if __name__ == "__main__":
    unittest.main()
