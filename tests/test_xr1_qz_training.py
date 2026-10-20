import importlib.util
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("xr1_qz_training", ROOT / "scripts/xr1_qz_training.py")
training = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(training)


class XR1TrainingTests(unittest.TestCase):
    def test_mounted_conversion_uses_the_isolated_interpreter(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / 'pretrained'
            training.dump(root / 'deployment/training-plan.json', {
                'mounted_dataset': str(root / 'mount'), 'pretrained_directory': str(base),
            })
            training.dump(base / '.base-checkpoint-ready.json', {
                'initialization': 'original_pretrained_not_robodojo_finetuned', 'files': [],
            })
            training.dump(root / 'deployment/official-config.json', {'data': {'params': {'train_datasets': {}}}})
            training.dump(root / 'deployment/mounted-data-manifest.json', {})
            training.dump(root / 'deployment/source-manifest.json', {})
            (training.xr1(root) / 'configs/data').mkdir(parents=True)
            python = root / 'environment/bin/python'
            with patch.object(training, 'verify_source'), \
                    patch.object(training, 'mounted_manifest', return_value=[{}]), \
                    patch.object(training.os, 'statvfs', return_value=SimpleNamespace(f_flag=training.os.ST_RDONLY)), \
                    patch.object(training, 'prepare_environment', return_value=python), \
                    patch.object(training.subprocess, 'run') as run, \
                    patch.dict(training.os.environ, {}, clear=True):
                training.prepare_mounted(root, Path('/base/python'), 2)
            command = run.call_args_list[0].args[0]
            self.assertEqual(command[0], str(python))
            self.assertEqual(command[3], 'convert')
            self.assertEqual(run.call_args_list[0].kwargs['env']['CUDA_VISIBLE_DEVICES'], '')

    def test_mounted_manifest_is_modelscope_pinned_and_immutable(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "mount"
            directory = source / "task/arx_x5/data"
            directory.mkdir(parents=True)
            for index in range(3500):
                (directory / f"episode_{index:07d}.hdf5").write_bytes(b"raw")
            training.dump(root / "deployment/training-plan.json", {
                "mounted_dataset": str(source),
                "data_reference": "modelscope:" + training.MODELSCOPE_DATA_REVISION,
            })
            with patch.object(training, "data_manifest", side_effect=AssertionError("No HF dataset access")):
                files = training.mounted_manifest(root)
                self.assertEqual(len(files), 3500)
                self.assertEqual(files[0]["path"], "task/arx_x5/data/episode_0000000.hdf5")
                self.assertNotIn("sha256", files[0])
                self.assertEqual(training.mounted_manifest(root), files)
                (directory / "episode_0000000.hdf5").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "inventory changed"):
                    training.mounted_manifest(root)

    def test_mounted_manifest_rejects_incomplete_dataset(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            training.dump(root / "deployment/training-plan.json", {
                "mounted_dataset": str(root / "missing"),
                "data_reference": "modelscope:" + training.MODELSCOPE_DATA_REVISION,
            })
            with self.assertRaisesRegex(ValueError, "3500"):
                training.mounted_manifest(root)

    def test_download_limit_can_be_disabled(self):
        with patch.object(training.time, "monotonic", return_value=100):
            self.assertIsNone(training.download_deadline(0))
            self.assertEqual(training.download_deadline(20), 72100)
            self.assertEqual(training.download_deadline(72), 259300)
        with self.assertRaises(ValueError):
            training.download_deadline(-1)

    def test_dataset_download_finishes_with_durable_marker_and_lock(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "raw/data/RoboDojo"

            def download(path, workers, dataset_only):
                self.assertTrue(dataset_only)
                with (destination / ".download.lock").open("a") as second:
                    with self.assertRaises(BlockingIOError):
                        training.fcntl.flock(second, training.fcntl.LOCK_EX | training.fcntl.LOCK_NB)
                training.dump(path / "deployment/dataset-downloads-ready.json",
                              dict(dataset_only=True, data_files=3500, data_revision=training.DATA_REVISION))

            with patch.object(training, "verify_source"), \
                    patch.object(training, "download_assets", side_effect=download), \
                    patch.dict(training.os.environ, {}, clear=True):
                training.download_dataset(root, 32)
            marker = json.loads((destination / ".download-complete.json").read_text())
            self.assertEqual(marker["data_files"], 3500)
            self.assertIn("checked_at", marker)
            state = json.loads((root / "deployment/preparation-state.json").read_text())
            self.assertEqual(state["phase"], "dataset_download_complete")

    def test_isolates_image_torch_constraints(self):
        with patch.dict(training.os.environ, {"PIP_CONSTRAINT": "/image/torch.txt", "HTTP_PROXY": "proxy"}):
            env = training.clean_env()
            self.assertNotIn("PIP_CONSTRAINT", env)
            self.assertNotIn("HTTP_PROXY", env)
            self.assertEqual(training.os.environ["PIP_CONSTRAINT"], "/image/torch.txt")

    def test_matches_released_recipe(self):
        values = dict(item.split("=", 1) for item in training.training_overrides(Path("/run"), 42, 8))
        self.assertEqual(values["trainer.max_steps"], "60000")
        self.assertEqual(values["trainer.save_interval"], "20000")
        self.assertEqual(8 * 8 * int(values["trainer.accumulate_grad_batches"]), 256)
        self.assertEqual(values["model.params.pretrained"], "/run/assets/xiaomi/model_states.pt")
        self.assertEqual(values["model.params.model.async_train"], "true")
        self.assertNotIn("trainer.ckpt_path", values)

    def test_preserves_effective_batch_on_smaller_nodes(self):
        for gpus in (1, 2, 4, 8):
            values = dict(item.split("=", 1) for item in training.training_overrides(Path("/run"), 43, gpus))
            self.assertEqual(8 * gpus * int(values["trainer.accumulate_grad_batches"]), 256)

    def test_rejects_incompatible_batch(self):
        for gpus in (0, 3, 5):
            with self.assertRaises(ValueError):
                training.training_overrides(Path("/run"), 42, gpus)

    def test_seeds_have_disjoint_outputs(self):
        first = training.training_overrides(Path("/run"), 42)
        second = training.training_overrides(Path("/run"), 43)
        self.assertNotEqual(first[3], second[3])

    def test_mirror_requires_matching_pinned_hashes(self):
        self.assertIsNone(training.mirror_revision({}, "model", 3500))
        plan = {"model_mirror": {"source": "modelscope", "revision": training.MODELSCOPE_MODEL_REVISION,
                                  "verified_hf_sha256": training.MODEL_SHA256}}
        self.assertEqual(training.mirror_revision(plan, "model", 3500), training.MODELSCOPE_MODEL_REVISION)
        plan["model_mirror"]["verified_hf_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            training.mirror_revision(plan, "model", 3500)

    def test_data_mirror_covers_all_pinned_files(self):
        plan = {"data_mirror": {"source": "modelscope", "revision": training.MODELSCOPE_DATA_REVISION,
                                 "verified_hf_files": 3500}}
        self.assertEqual(training.mirror_revision(plan, "dataset", 3500), training.MODELSCOPE_DATA_REVISION)
        with self.assertRaises(ValueError):
            training.mirror_revision(plan, "dataset", 3499)

    def test_aria2_preserves_pinned_path_and_checksum(self):
        item = dict(path="data/RoboDojo/task/arx_x5/data/episode_0000000.hdf5", sha256="abc123")
        entry = training.aria2_entry(item, training.DATA_REPO, "dataset", training.MODELSCOPE_DATA_REVISION,
                                     Path("/run/raw"))
        self.assertIn("/datasets/" + training.DATA_REPO + "/resolve/" + training.MODELSCOPE_DATA_REVISION, entry)
        self.assertIn("dir=/run/raw/data/RoboDojo/task/arx_x5/data", entry)
        self.assertIn("out=episode_0000000.hdf5", entry)
        self.assertIn("checksum=sha-256=abc123", entry)

    def test_aria2_model_uses_original_xiaomi_mirror(self):
        entry = training.aria2_entry(dict(path="model_states.pt", sha256=training.MODEL_SHA256),
                                     training.MODEL_REPO, "model", training.MODELSCOPE_MODEL_REVISION,
                                     Path("/run/assets/xiaomi"))
        self.assertIn("https://modelscope.cn/XiaomiRobotics/Xiaomi-Robotics-1-5B/resolve/", entry)
        self.assertNotIn("/datasets/", entry)
        self.assertIn(training.MODEL_SHA256, entry)

    def test_aria2_downloads_into_shared_storage_not_training_symlink(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            storage = root / "datasets"
            storage.mkdir()
            (root / "training").symlink_to(storage, target_is_directory=True)
            entry = training.aria2_entry(dict(path="data/RoboDojo/task/episode.hdf5", sha256="abc"),
                                         training.DATA_REPO, "dataset", training.MODELSCOPE_DATA_REVISION,
                                         root / "training")
            self.assertIn(f"dir={storage}/data/RoboDojo/task", entry)
            self.assertNotIn(f"dir={root}/training", entry)

    def test_dataset_only_download_does_not_download_model_or_processor(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = [dict(path="data/RoboDojo/task/episode.hdf5", bytes=3, sha256="abc")]
            hub = SimpleNamespace(hf_hub_download=Mock())
            hub_download = SimpleNamespace(http_get=Mock())
            with patch.dict(sys.modules, {"huggingface_hub": hub, "huggingface_hub.file_download": hub_download}), \
                    patch.object(training, "data_manifest", return_value=files), \
                    patch.object(training, "root_plan", return_value={"download_backend": "aria2"}), \
                    patch.object(training, "mirror_revision", return_value="pinned"), \
                    patch.object(training, "download_aria2") as download, \
                    patch.object(training, "finish_downloads") as processors:
                training.download_assets(root, 64, dataset_only=True)
            tasks = download.call_args.args[1]
            self.assertEqual(len(tasks), 1)
            self.assertTrue(all(task[2] == "dataset" for task in tasks))
            processors.assert_not_called()
            marker = json.loads((root / "deployment/dataset-downloads-ready.json").read_text())
            self.assertTrue(marker["dataset_only"])
            self.assertFalse((root / "deployment/downloads-ready.json").exists())

    def test_conversion_order_is_manifest_order_not_download_order(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = [dict(path=f"data/RoboDojo/task-{index}/arx_x5/data/episode_0000000.hdf5",
                          bytes=3, sha256=str(index)) for index in range(2)]

            def make_verified(index):
                item = files[index]
                path = root / "raw" / item["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"raw")
                training.dump(root / "deployment/verified" / (item["sha256"] + ".json"),
                              dict(mtime_ns=path.stat().st_mtime_ns))

            class Job:
                def __init__(self, **kwargs):
                    self.__dict__.update(kwargs)

                def dst_json(self, destination):
                    return destination / f"{self.global_index}.json"

            def convert(job, destination, fps, matrix):
                destination.mkdir(parents=True, exist_ok=True)
                job.dst_json(destination).write_text(json.dumps(dict(task=job.task_name)))
                if job.global_index == 1:
                    make_verified(0)
                return job.global_index, 1, None

            make_verified(1)
            converter = SimpleNamespace(Job=Job, eef_reframe_p=lambda *args: None, convert_one=convert, CAM_MAP=[])
            with patch.dict(sys.modules, {"process_data": converter}), \
                    patch.object(training, "data_manifest", return_value=files), \
                    patch.object(training, "ProcessPoolExecutor", ThreadPoolExecutor):
                training.convert_available(root, 2)
            destination = root / "converted/RoboDojo-all-arx_x5-ee"
            for index in range(2):
                self.assertEqual(json.loads((destination / f"{index}.json").read_text())["task"], f"task-{index}")
            self.assertEqual(json.loads((root / "deployment/conversion-ready.json").read_text())["episodes"], 2)


if __name__ == "__main__":
    unittest.main()
