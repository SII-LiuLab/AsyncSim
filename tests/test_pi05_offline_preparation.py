from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


assets = load("verify_pi05_eval_assets")
coordinator = load("coordinate_pi05_qz_eval")
stage = load("stage_pi05_offline_assets")
deployer = load("prepare_pi05_qz_eval")


class OfflineAssetTests(unittest.TestCase):
    def test_publish_imports_actual_policy_before_gpu_allocation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "deployment").mkdir()
            binding = {"interpreters": {name: {"path": name} for name in ("model", "runtime")}}
            with (
                patch.object(assets, "verify", return_value=binding),
                patch.object(assets.subprocess, "run") as run,
                patch.object(sys, "argv", ["verify_assets", "--root", str(root), "--publish"]),
            ):
                assets.main()
            self.assertIn("import XPolicyLab.policy.Pi_05.model", run.call_args_list[0].args[0][2])
            self.assertIn("get_robot_action_dim_info(cfg)", run.call_args_list[0].args[0][2])
            self.assertIn("pi05._resolve_train_config(cfg)", run.call_args_list[0].args[0][2])
            self.assertIn("pi05._normalize.load(", run.call_args_list[0].args[0][2])
            self.assertEqual(run.call_args_list[0].kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertTrue((root / "deployment/assets-ready.json").is_file())

    def test_failed_model_configuration_blocks_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "deployment").mkdir()
            binding = {"interpreters": {name: {"path": name} for name in ("model", "runtime")}}
            with (
                patch.object(assets, "verify", return_value=binding),
                patch.object(assets.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "model")),
                patch.object(sys, "argv", ["verify_assets", "--root", str(root), "--publish"]),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                assets.main()
            self.assertFalse((root / "deployment/assets-ready.json").exists())

    def test_package_includes_legacy_robot_metadata_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = {"manimux/env_cfg/arx_x5.yml", "manimux/env_cfg/robot/_robot_info.json",
                        "manimux/env_cfg/sim/sim_config.yml"}
            for name in expected:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT / name).read_bytes())
            self.write(root / "async_eval_result/xr1_qz_20261010/deployment/eval-plan.json", {
                "asset_revision": deployer.REVISION, "tasks": [{} for _ in range(54)]})
            checkpoint = root / "checkpoint-manifest.json"
            self.write(checkpoint, {"revision": deployer.REVISION, "repo_id": "RoboDojo-Benchmark/RoboDojo",
                "prefix": "ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999",
                "files": [{"relative": "assets/arx_x5_sim/norm_stats.json", "bytes": 1}]})
            output = root / "output"
            output.mkdir()
            with patch.object(deployer, "ROOT", root), patch.object(
                deployer, "checkpoint_files", side_effect=AssertionError("Unexpected checkpoint download")
            ):
                deployer.package(output, checkpoint_manifest=checkpoint)
            manifest = json.loads((output / "source-manifest.json").read_text())
            self.assertTrue(expected <= {entry["path"] for entry in manifest["files"]})
            with tarfile.open(output / "source.tar.gz") as archive:
                self.assertTrue(expected <= set(archive.getnames()))

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def fixture(self, root):
        deployment = root / "deployment"
        source = root / "source.py"
        source.write_text("# fixture\n")
        self.write(deployment / "source-manifest.json", {"files": [
            {"path": "source.py", "bytes": source.stat().st_size, "sha256": assets.sha(source)}]})
        self.write(deployment / "bootstrap-manifest.json", {})
        checkpoint = root / "model-assets/Pi_05/checkpoints/RoboDojo-sim-arx_x5-joint-0/59999/params/test"
        self.write(checkpoint, {"weights": "fixture"})
        self.write(deployment / "checkpoint-manifest.json", {"revision": "reference", "files": [
            {"relative": "params/test", "bytes": checkpoint.stat().st_size, "sha256": assets.sha(checkpoint)}]})
        self.write(deployment / "modelscope-checkpoint-provenance.json", {
            "source": "modelscope", "modelscope_revision": "modelscope", "reference_revision": "reference",
            "verified_files": 1})
        tokenizer = root / "cache/openpi/big_vision/paligemma_tokenizer.model"
        self.write(tokenizer, "tokenizer")
        tasks = []
        for index in range(54):
            name = f"task{index}"
            layout = root / f"RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0/{name}_0.json"
            self.write(layout, {"task": index})
            tasks.append({"name": name, "episodes": [
                {"trial": i, "eval_seed": 0, "layout_id": 0, "layout_sha256": assets.sha(layout),
                 "repeat": int(index * 100 + i < 140)} for i in range(100)]})
        self.write(deployment / "eval-plan.json", {"task_count": 54, "episodes_per_task": 100, "tasks": tasks})
        self.write(deployment / "assets-manifest.json", {
            "deployment_hashes": {name: assets.sha(deployment / name) for name in (
                "eval-plan.json", "source-manifest.json", "checkpoint-manifest.json")},
            "modelscope_revision": "modelscope",
            "tokenizer": {"relative": str(tokenizer.relative_to(root)), "bytes": tokenizer.stat().st_size,
                          "sha256": assets.sha(tokenizer)},
            "interpreters": {"model": {"path": sys.executable, "sha256": assets.sha(Path(sys.executable))}},
        })
        return deployment

    def test_complete_snapshot_binds_all_formal_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            receipt = assets.verify(root)
            self.assertEqual(receipt["formal_episodes"], 5400)
            self.assertEqual(receipt["planned_repeats"], 140)

    def test_changed_checkpoint_tokenizer_plan_or_source_blocks_readiness(self):
        for name in ("source.py", "cache/openpi/big_vision/paligemma_tokenizer.model",
                     "model-assets/Pi_05/checkpoints/RoboDojo-sim-arx_x5-joint-0/59999/params/test",
                     "deployment/eval-plan.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.fixture(root)
                (root / name).write_text("changed")
                with self.assertRaises(RuntimeError):
                    assets.verify(root)

    def test_changed_layout_blocks_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            (root / "RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0/task0_0.json").write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "Layout changed"):
                assets.verify(root)

    def test_attach_is_idempotent_but_never_replaces_existing_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            stage.attach(root / "link", target)
            stage.attach(root / "link", target)
            (root / "other").mkdir()
            with self.assertRaises(RuntimeError):
                stage.attach(root / "other", target)


class CoordinatorTests(unittest.TestCase):
    def test_transient_end_state_is_rechecked_without_resubmitting(self):
        state = {"project_id": "project", "gpu_count": 1, "priority_name": "10", "status": "job_finishing"}
        succeeded = {**state, "status": "job_succeeded"}
        query = Mock(side_effect=[state, succeeded])
        with patch.object(coordinator.time, "sleep") as sleep:
            result = coordinator.confirmed_disposition(query, gpu_count=1, project="project")
        self.assertEqual(result, (succeeded, "ready"))
        self.assertEqual(query.call_count, 2)
        sleep.assert_called_once_with(30)

    def test_confirmed_terminal_failure_is_bounded(self):
        state = {"project_id": "project", "gpu_count": 1, "priority_name": "10", "status": "job_failed"}
        query = Mock(return_value=state)
        with patch.object(coordinator.time, "sleep") as sleep:
            result = coordinator.confirmed_disposition(query, gpu_count=1, project="project")
        self.assertEqual(result, (state, "failed"))
        self.assertEqual(query.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_only_successful_correctly_bound_preparation_can_start_eval(self):
        state = {"project_id": "project", "gpu_count": 1, "priority_name": "10", "status": "job_running"}
        self.assertEqual(coordinator.disposition(state, gpu_count=1, project="project"), "wait")
        state["status"] = "job_succeeded"
        self.assertEqual(coordinator.disposition(state, gpu_count=1, project="project"), "ready")
        state["status"] = "job_failed"
        self.assertEqual(coordinator.disposition(state, gpu_count=1, project="project"), "failed")
        for key, value in (("project_id", "other"), ("gpu_count", 8), ("priority_name", "5")):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                coordinator.disposition({**state, key: value}, gpu_count=1, project="project")


if __name__ == "__main__":
    unittest.main()
