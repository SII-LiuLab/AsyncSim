from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.pi05_insert_key_eval_state import EvalState, LAYOUT_COUNT, LAYOUT_SEEDS
from scripts import run_async_benchmark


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

    def test_archives_timeout_without_skipping_layout(self) -> None:
        run_dir = self.state.run_dir(0, 0)
        run_dir.mkdir(parents=True)
        archived = self.state.archive(0, 0, "request_timeout")
        self.assertEqual(json.loads((archived / "_attempt.json").read_text())["reason"], "request_timeout")
        self.assertEqual(self.state.pending()[0], (0, 0))
        with self.assertRaisesRegex(ValueError, "requires two"):
            self.state.mark_skipped(0, 0)

    def complete(self, eval_seed: int, layout_id: int, rate: float = 0.5, *, state: EvalState | None = None) -> None:
        state = state or self.state
        directory = state.run_dir(eval_seed, layout_id)
        directory.mkdir(parents=True)
        (directory / "_manifest.json").write_text(json.dumps({
            "run_id": directory.name, "seed": layout_id, "task": state.task, "policy": "Pi_05",
            "checkpoint": "RoboDojo-sim-arx_x5-joint-0/59999", "condition": state.condition.name,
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
            self.assertEqual(run_async_benchmark.main(args), 43)


if __name__ == "__main__":
    unittest.main()
