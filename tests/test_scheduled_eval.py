# ruff: noqa: E402
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from async_benchmark.scheduled_eval import (
    completed_attempt,
    load_scheduled_config,
    prepare_scheduled_config,
    run_scheduled_eval,
)


def fake_run(seed):
    return {
        "session_id": f"session{seed}",
        "episode_id": f"ep{seed}",
        "accepted_plans": 1,
        "rejected_plans": 0,
        "rejection_reasons": [],
        "backend_metadata": {},
        "asyncsim_result": {
            "state": "succeeded",
            "episode_id": f"ep{seed}",
            "sim_ts": 0.04,
            "result": {"success_rate": 1.0, "score": 100.0, "episode_count": 1, "action_count": 1},
        },
        "audit": {"snapshots": []},
        "asyncsim_metrics": {},
        "packets": (),
        "inference_time_s": 0.01,
        "wall_elapsed_s": 0.04,
    }


class ScheduledEvalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.settings = load_scheduled_config(ROOT / "async_config/scheduled_eval.yml")
        self.settings.update(output_directory=Path(self.temp.name), seeds=[5, 6, 7])

    def test_partial_last_group_and_completed_trial_resume(self):
        calls = []

        class Executor:
            def __init__(self, *args, **kwargs):
                pass

            def run_group(self, seeds, *, directories, timeout_s, on_complete, active_envs):
                calls.append((list(seeds), list(active_envs)))
                result = {}
                for i in active_envs:
                    run = fake_run(seeds[i])
                    on_complete(i, run)
                    result[i] = run
                return result

        result = run_scheduled_eval(self.settings, executor_factory=Executor)
        self.assertEqual(set(result["completed"]), {5, 6, 7})
        self.assertEqual(calls, [([5, 6], [0, 1]), ([7, 7], [0])])
        repeat = run_scheduled_eval(self.settings, executor_factory=Executor)
        self.assertEqual(result["completed"], repeat["completed"])
        self.assertEqual(len(calls), 2)

    def test_partial_failure_preserves_completed_member_and_uses_fresh_attempt(self):
        calls = []

        class Executor:
            def __init__(self, *args, **kwargs):
                pass

            def run_group(self, seeds, *, directories, timeout_s, on_complete, active_envs):
                calls.append(list(active_envs))
                result = {}
                for i in active_envs:
                    if len(calls) == 1 and i == 1:
                        result[i] = {"error": "backend failure"}
                    else:
                        result[i] = fake_run(seeds[i])
                        on_complete(i, result[i])
                return result

        first = run_scheduled_eval(self.settings, executor_factory=Executor)
        path = Path(first["completed"][5]) / "_result.json"
        original = path.read_bytes()
        self.assertEqual(set(first["errors"]), {6})
        second = run_scheduled_eval(self.settings, executor_factory=Executor)
        self.assertEqual(calls, [[0, 1], [1], [0]])
        self.assertEqual(original, path.read_bytes())
        self.assertEqual(set(second["completed"]), {5, 6, 7})
        self.assertIn("attempt-0002", second["completed"][6])

    def test_rtc_is_rejected_before_backend_connection(self):
        settings = deepcopy(self.settings)
        settings["experiment"] = ROOT / "manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_key_rtc.yaml"
        with self.assertRaisesRegex(ValueError, "RTC batch"):
            prepare_scheduled_config(settings)

    def test_resume_refuses_different_configuration(self):
        seed_dir = Path(self.temp.name) / "seed-5"
        attempt = seed_dir / "attempt-0001"
        attempt.mkdir(parents=True)
        (attempt / "_manifest.json").write_text(json.dumps({"seed": 5, "metadata": {"scheduled_config_sha256": "old"}}))
        with self.assertRaisesRegex(ValueError, "resume identity mismatch"):
            completed_attempt(seed_dir, config_digest="new", seed=5)


if __name__ == "__main__":
    unittest.main()
