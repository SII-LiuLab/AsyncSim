# ruff: noqa: E402
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from async_benchmark.scheduled_eval import (
    completed_attempt,
    create_scheduled_resume_import,
    load_scheduled_config,
    prepare_scheduled_config,
    run_scheduled_eval,
    scheduled_resume_status,
    skipped_attempt,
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
            "result": {"success_rate": 1.0, "score": 100.0, "episode_count": 1, "action_count": 1,
                       "layout_sha256": f"layout{seed}"},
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

    def make_import(self):
        source = deepcopy(self.settings)
        source_root = Path(self.temp.name) / "old"
        target_root = Path(self.temp.name) / "new"
        source["output_directory"] = source_root / "results"
        source_root.mkdir()
        source_config = source_root / "config.yml"
        source_config.write_text(yaml.safe_dump(json.loads(json.dumps(source, default=str))))

        class Executor:
            def __init__(self, *args, **kwargs):
                pass

            def run_group(self, seeds, *, on_complete, active_envs, **kwargs):
                out = {}
                for i in active_envs:
                    if seeds[i] == 5:
                        out[i] = fake_run(5)
                        on_complete(i, out[i])
                    elif seeds[i] == 6:
                        out[i] = {"skipped_layout": {"reason": "unstable_layout"}, "layout_sha256": "layout6"}
                    else:
                        out[i] = {"error": "stage rebuild failed"}
                return out

        previous = run_scheduled_eval(source, executor_factory=Executor)
        target = {**source, "output_directory": target_root / "results"}
        document = create_scheduled_resume_import(
            target, source_config=source_config, source_root=source_root, target_root=target_root,
            layouts={s: f"layout{s}" for s in target["seeds"]},
        )
        marker = target["output_directory"] / "_resume.json"
        marker.parent.mkdir(parents=True)
        marker.write_text(json.dumps(document))
        return target, previous, marker, document

    def test_import_preserves_artifacts_and_original_group_slots(self):
        target, previous, marker, document = self.make_import()
        status = scheduled_resume_status(target)
        self.assertEqual(status["completed"], previous["completed"])
        self.assertEqual(status["skipped"], previous["skipped"])
        self.assertFalse(status["finished"])
        original = Path(previous["completed"][5], "_manifest.json").read_bytes()
        calls = []

        class Executor:
            def __init__(self, *args, **kwargs):
                pass

            def run_group(self, seeds, *, on_complete, active_envs, **kwargs):
                calls.append((list(seeds), list(active_envs)))
                for i in active_envs:
                    on_complete(i, fake_run(seeds[i]))
                return {}

        result = run_scheduled_eval(target, executor_factory=Executor)
        self.assertEqual(calls, [([7, 7], [0])])
        self.assertEqual(set(result["completed"]), {5, 7})
        self.assertEqual(set(result["skipped"]), {6})
        self.assertEqual(Path(previous["completed"][5], "_manifest.json").read_bytes(), original)
        self.assertFalse((marker.parent / "seed-000005").exists())

    def test_import_rejects_changed_hash_layout_source_or_semantics(self):
        target, previous, marker, document = self.make_import()
        artifact = Path(previous["completed"][5], "_result.json")
        original = artifact.read_text()
        artifact.write_text(original + " ")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            scheduled_resume_status(target)
        artifact.write_text(original)
        bad = deepcopy(document)
        bad["artifacts"][0]["layout_sha256"] = "wrong"
        marker.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, "layout identity mismatch"):
            scheduled_resume_status(target)
        marker.write_text(json.dumps(document))
        source = Path(document["source_config"])
        data = yaml.safe_load(source.read_text())
        data["checkpoint"] += "-different"
        source.write_text(yaml.safe_dump(data))
        with self.assertRaisesRegex(ValueError, "source configuration changed"):
            scheduled_resume_status(target)
        data["checkpoint"] = self.settings["checkpoint"]
        source.write_text(yaml.safe_dump(data))
        changed = {**target, "checkpoint": "different"}
        from async_benchmark.scheduled_eval import scheduled_config_digest
        config, profile = prepare_scheduled_config(changed)
        document["target_config_sha256"] = scheduled_config_digest(changed, config, profile)
        marker.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, "semantics beyond path relocation"):
            scheduled_resume_status(changed)

    def test_unstable_member_is_not_scored_and_does_not_block_peer_or_next_group(self):
        calls = []

        class Executor:
            def __init__(self, *args, **kwargs):
                pass

            def run_group(self, seeds, *, directories, timeout_s, on_complete, active_envs):
                calls.append((list(seeds), list(active_envs)))
                runs = {}
                for i in active_envs:
                    if seeds[i] == 6:
                        runs[i] = {"skipped_layout": {"reason": "unstable_layout"},
                                   "layout_sha256": "layout6", "env_index": i}
                    else:
                        runs[i] = fake_run(seeds[i])
                        on_complete(i, runs[i])
                return runs

        result = run_scheduled_eval(self.settings, executor_factory=Executor)
        self.assertEqual(set(result["completed"]), {5, 7})
        self.assertEqual(set(result["skipped"]), {6})
        self.assertFalse(result["errors"])
        self.assertEqual(calls, [([5, 6], [0, 1]), ([7, 7], [0])])
        directory = Path(result["skipped"][6])
        marker = json.loads((directory / "_skipped.json").read_text())
        self.assertFalse(marker["scored"])
        self.assertEqual(marker["layout_sha256"], "layout6")
        self.assertFalse((directory / "_result.json").exists())
        status = scheduled_resume_status(self.settings)
        self.assertTrue(status["finished"])
        self.assertEqual(set(status["completed"]), {5, 7})
        self.assertEqual(set(status["skipped"]), {6})
        repeat = run_scheduled_eval(self.settings, executor_factory=Executor)
        self.assertEqual(result, repeat)
        self.assertEqual(len(calls), 2)

    def test_all_unstable_group_continues_and_skip_identity_is_checked(self):
        class Executor:
            def __init__(self, *args, **kwargs):
                pass

            def run_group(self, seeds, *, directories, timeout_s, on_complete, active_envs):
                return {i: {"skipped_layout": {"reason": "unstable_layout"},
                            "layout_sha256": f"layout{seeds[i]}", "env_index": i} for i in active_envs}

        result = run_scheduled_eval(self.settings, executor_factory=Executor)
        self.assertEqual(set(result["skipped"]), {5, 6, 7})
        self.assertFalse(result["completed"])
        self.assertFalse(result["errors"])
        directory = Path(result["skipped"][5]).parent
        with self.assertRaisesRegex(ValueError, "skip resume identity mismatch"):
            skipped_attempt(directory, config_digest="different", seed=5)

    def test_unknown_skip_reason_is_not_accepted(self):
        class Executor:
            def __init__(self, *args, **kwargs):
                pass

            def run_group(self, seeds, **kwargs):
                return {0: {"skipped_layout": {"reason": "cuda_oom"}, "layout_sha256": "layout5"}}

        with self.assertRaisesRegex(ValueError, "unknown layout skip reason"):
            run_scheduled_eval(self.settings, executor_factory=Executor)

    def test_resume_refuses_different_configuration(self):
        seed_dir = Path(self.temp.name) / "seed-5"
        attempt = seed_dir / "attempt-0001"
        attempt.mkdir(parents=True)
        (attempt / "_manifest.json").write_text(json.dumps({"seed": 5, "metadata": {"scheduled_config_sha256": "old"}}))
        with self.assertRaisesRegex(ValueError, "resume identity mismatch"):
            completed_attempt(seed_dir, config_digest="new", seed=5)

if __name__ == "__main__":
    unittest.main()
