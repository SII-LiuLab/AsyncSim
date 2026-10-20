from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pi05_parallel_launcher", ROOT / "scripts/run_pi05_parallel_eval.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
deploy_spec = importlib.util.spec_from_file_location("pi05_qz_deploy", ROOT / "scripts/prepare_pi05_qz_eval.py")
deploy = importlib.util.module_from_spec(deploy_spec)
deploy_spec.loader.exec_module(deploy)
probe_spec = importlib.util.spec_from_file_location("qz_node_probe", ROOT / "scripts/probe_qz_robodojo_node.py")
probe = importlib.util.module_from_spec(probe_spec)
probe_spec.loader.exec_module(probe)


class BatchTests(unittest.TestCase):
    def episodes(self, count):
        return [{"trial": index, "eval_seed": index % 3, "layout_id": index // 3} for index in range(count)]

    def test_exact_hundred_has_complete_small_tail_batches(self):
        episodes = self.episodes(100)
        groups = launcher.batches(episodes, 8)
        self.assertEqual(sorted(e["trial"] for batch in groups for e in batch), list(range(100)))
        self.assertEqual([len(batch) for batch in groups], [8, 8, 8, 8, 2, 8, 8, 8, 8, 1, 8, 8, 8, 8, 1])
        self.assertTrue(all(len({e["eval_seed"] for e in batch}) == 1 for batch in groups))

    def test_planned_repeated_layouts_do_not_collide_in_one_benchmark(self):
        episodes = [{"trial": i, "eval_seed": 0, "layout_id": i % 3} for i in range(8)]
        groups = launcher.batches(episodes, 8)
        self.assertEqual([len(batch) for batch in groups], [3, 3, 2])
        self.assertTrue(all(len({e["layout_id"] for e in batch}) == len(batch) for batch in groups))

    def test_resume_does_not_change_pending_identity(self):
        episodes = self.episodes(100)
        pending = [episode for episode in episodes if episode["trial"] not in {0, 3, 8, 99}]
        groups = launcher.batches(pending, 8)
        self.assertEqual(
            sorted(e["trial"] for batch in groups for e in batch), [i for i in range(100) if i not in {0, 3, 8, 99}]
        )

    def test_pilot_selects_full_width_matched_layouts_without_rewriting_plan(self):
        episodes = self.episodes(100)
        ids = list(range(0, 24, 3))
        selected = launcher.select_episodes({"episodes": episodes}, 8, ids)
        self.assertEqual([e["trial"] for e in selected], ids)
        self.assertEqual(launcher.batches(selected, 8), [selected])
        self.assertTrue(all(selected[i] is episodes[trial] for i, trial in enumerate(ids)))
        for invalid, limit in (([101], 8), (ids, 4)):
            with self.assertRaises(ValueError):
                launcher.select_episodes({"episodes": episodes}, limit, invalid)

    def test_all_official_task_limits_are_read_without_importing_isaac(self):
        plan = json.loads((ROOT / "async_eval_result/xr1_qz_20261010/deployment/eval-plan.json").read_text())
        self.assertEqual(len(plan["tasks"]), 54)
        self.assertTrue(all(launcher.step_limit(task["name"]) > 0 for task in plan["tasks"]))


class ResultTests(unittest.TestCase):
    def make_results(self, root, *, count=3):
        evaluation = object.__new__(launcher.Evaluation)
        evaluation.binding = {"algorithm": "rtc"}
        episodes = []
        attempt = root / "attempt"
        launcher.write_json(attempt / "status.json", {"rollout_wall_s": 1, "wall_s": 1})
        for index in range(count):
            layout = root / "RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0" / f"insert_tubes_{index}.json"
            launcher.write_json(layout, {"layout": index})
            episodes.append(
                {"trial": index, "layout_id": index, "eval_seed": 0, "layout_sha256": launcher.digest(layout)}
            )
            run = attempt / f"run{index}"
            launcher.write_json(
                run / "_manifest.json",
                {
                    "task": "insert_tubes",
                    "seed": index,
                    "policy": "Pi_05",
                    "checkpoint": launcher.CHECKPOINT,
                    "metadata": {"env_index": index},
                },
            )
            launcher.write_json(
                run / "_result.json",
                {
                    "episode_count": 1,
                    "termination_reason": "failed",
                    "policy_inference_time_s": 1,
                    "success_rate": 0,
                    "score": 0,
                },
            )
            launcher.write_json(
                run / "_audit.json", {"manimux": {"accepted_plans": 1}, "actions": [{"command_id": "fixture"}]}
            )
        return evaluation, episodes, attempt

    def test_startup_failure_retries_only_with_fresh_owned_services(self):
        evaluation = object.__new__(launcher.Evaluation)
        evaluation.runner = None
        episode = {"trial": 0, "layout_id": 0, "eval_seed": 0, "layout_sha256": "hash"}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(launcher, "digest", return_value="hash"),
            patch.object(evaluation, "start_models", side_effect=RuntimeError("startup error")) as start,
            patch.object(evaluation, "close") as close,
        ):
            with self.assertRaisesRegex(RuntimeError, "Batch incomplete"):
                evaluation.run_batch("insert_tubes", [episode], Path("experiment"), [], Path(directory))
        self.assertEqual(start.call_count, 3)
        self.assertEqual(close.call_count, 3)

    def test_changed_result_cannot_be_resumed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation, episodes, attempt = self.make_results(root, count=1)
            with patch.object(launcher, "ROOT", root):
                records = evaluation.save_results("insert_tubes", episodes, attempt, root / "output", 1, 0)
            self.assertEqual(evaluation.completed(root / "output", episodes[0]), records[0])
            result = Path(records[0]["result_file"])
            result.write_text('{"changed": true}')
            self.assertIsNone(evaluation.completed(root / "output", episodes[0]))

    def test_missing_or_changed_audit_and_layout_remain_pending(self):
        for name in ("_audit.json", "_manifest.json", "layout"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                evaluation, episodes, attempt = self.make_results(root, count=1)
                with patch.object(launcher, "ROOT", root):
                    record = evaluation.save_results("insert_tubes", episodes, attempt, root / "output", 1, 0)[0]
                path = Path(record["layout_file"] if name == "layout" else record["artifacts"][name]["path"])
                path.unlink()
                self.assertIsNone(evaluation.completed(root / "output", episodes[0]))

    def test_incomplete_peer_does_not_hide_other_valid_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation, episodes, attempt = self.make_results(root)
            (attempt / "run1/_audit.json").unlink()
            with patch.object(launcher, "ROOT", root):
                records = evaluation.save_results("insert_tubes", episodes, attempt, root / "output", 1, 1)
            self.assertEqual([record["episode"]["trial"] for record in records], [0, 2])
            self.assertIsNone(evaluation.completed(root / "output", episodes[1]))
            self.assertEqual(len(json.loads((attempt / "rejected-results.json").read_text())), 1)

    def test_corrupt_completion_marker_is_not_a_completed_trial(self):
        evaluation = object.__new__(launcher.Evaluation)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "trial000").mkdir()
            (root / "trial000/completed.json").write_text("{")
            self.assertIsNone(evaluation.completed(root, {"trial": 0}))

    def test_incomplete_metadata_does_not_abort_peer_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation, episodes, attempt = self.make_results(root)
            path = attempt / "run1/_manifest.json"
            manifest = json.loads(path.read_text())
            del manifest["metadata"]
            launcher.write_json(path, manifest)
            with patch.object(launcher, "ROOT", root):
                records = evaluation.save_results("insert_tubes", episodes, attempt, root / "output", 1, 1)
            self.assertEqual([record["episode"]["trial"] for record in records], [0, 2])

    def test_wrong_json_types_and_nonfinite_score_do_not_abort_peers(self):
        for name, payload in (
            ("_result.json", []),
            (
                "_result.json",
                {
                    "episode_count": 1,
                    "termination_reason": "failed",
                    "policy_inference_time_s": 1,
                    "success_rate": 0,
                    "score": float("nan"),
                },
            ),
            (
                "_manifest.json",
                {
                    "task": "insert_tubes",
                    "seed": 1,
                    "policy": "Pi_05",
                    "checkpoint": launcher.CHECKPOINT,
                    "metadata": None,
                },
            ),
        ):
            with self.subTest(name=name, payload=payload), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                evaluation, episodes, attempt = self.make_results(root)
                launcher.write_json(attempt / "run1" / name, payload)
                with patch.object(launcher, "ROOT", root):
                    records = evaluation.save_results("insert_tubes", episodes, attempt, root / "output", 1, 1)
                self.assertEqual([record["episode"]["trial"] for record in records], [0, 2])

    def test_invalid_clutter_limit_is_rejected_before_upstream_imports(self):
        from async_server.robodojo import build_robodojo_config

        for value in (0, -1, True):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                build_robodojo_config("insert_tubes", clutter_env_limit=value)

    def test_cleanup_targets_only_owned_process_group(self):
        with patch.object(launcher.os, "killpg") as kill:
            process = unittest.mock.Mock(pid=1234)
            launcher.stop(process)
            self.assertEqual(
                kill.call_args_list,
                [
                    unittest.mock.call(1234, launcher.signal.SIGTERM),
                    unittest.mock.call(1234, launcher.signal.SIGKILL),
                ],
            )
            process.wait.assert_called_once_with(timeout=45)


class DeploymentGateTests(unittest.TestCase):
    def test_single_simulator_remains_on_gpu_zero_with_colocated_policy_services(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation = object.__new__(launcher.Evaluation)
            evaluation.args = SimpleNamespace(num_envs=8, sim_python=Path('/sim/python'), sim_port=20765)
            evaluation.profile = Path('/profile.yml')
            evaluation.sim = None
            evaluation.sim_key = None
            evaluation.env = {}
            output = Path(directory)
            simulator = Mock()
            simulator.poll.return_value = None
            with (patch.object(launcher, 'port_open', return_value=False),
                  patch.object(evaluation, 'start', return_value=simulator) as start,
                  patch.object(evaluation, 'ready')):
                evaluation.start_sim('insert_tubes', 0, 8, output)
                evaluation.start_sim('insert_tubes', 0, 8, output)
            self.assertEqual(start.call_count, 1)
            command = start.call_args.args[0]
            self.assertEqual(command[command.index('--device-id') + 1], '0')
            self.assertEqual(command[command.index('--num-envs') + 1], '8')
            count, policies = launcher.gpu_placement(8, [1, 2, 3, 4, 5, 6, 7, 7], 8)
            self.assertEqual(count, 8)
            self.assertEqual(len(policies), 8)

    def test_serial_only_exercises_default_sampling(self):
        self.assertEqual(launcher.sampling_modes("serial"), ("default",))
        self.assertEqual(launcher.sampling_modes("rtc"), ("default", "rtc"))
        with self.assertRaises(ValueError):
            launcher.sampling_modes("unknown")

    def test_serial_configuration_replaces_every_rtc_setting(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation = object.__new__(launcher.Evaluation)
            evaluation.algorithm = "serial"
            evaluation.args = SimpleNamespace(num_envs=2, policy_port=21000,
                                              checkpoint_base=Path(directory) / "own-checkpoint")
            experiment, stations = evaluation.configurations("insert_tubes", Path(directory))
            cfg = launcher.yaml.safe_load(experiment.read_text())
            self.assertEqual(cfg["inference"]["algorithm"], "serial")
            self.assertEqual(cfg["inference"]["inference_schedule"], "serial")
            self.assertEqual(cfg["inference"]["chunk_policy_steps"], 50)
            self.assertEqual(cfg["inference"]["action_start_mode"], "first_step_when_ready")
            self.assertNotIn("rtc", cfg["inference"])
            self.assertEqual(cfg["policy"]["horizon_policy_steps"], 50)
            self.assertEqual(len(stations), 2)
            for station in stations:
                bound = launcher.yaml.safe_load(station.read_text())
                self.assertEqual(bound["paths"]["checkpoints"], str(evaluation.args.checkpoint_base))

    def test_gpu_mapping_preserves_default_and_allows_independent_colocated_services(self):
        self.assertEqual(launcher.gpu_placement(8, None, None), (8, tuple(range(8))))
        mapping = [1, 1, 1, 1, 2, 2, 3, 3]
        self.assertEqual(launcher.gpu_placement(8, mapping, 4), (4, tuple(mapping)))
        self.assertEqual(launcher.gpu_placement(2, [0, 0], 1), (1, (0, 0)))
        for devices, count in (([0], 1), ([-1, 0], 1), ([0, 2], 2), ([0, 1], 0), ([0, 1], 9)):
            with self.subTest(devices=devices, count=count), self.assertRaises(ValueError):
                launcher.gpu_placement(2, devices, count)

    def test_same_gpu_services_load_and_warmup_sequentially_with_unique_identities(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluation = object.__new__(launcher.Evaluation)
            evaluation.args = SimpleNamespace(num_envs=2, policy_port=21000, model_python=Path("model"))
            evaluation.output = Path(directory)
            evaluation.policy_gpus = (1, 1)
            evaluation.models = []
            order = []

            def start(command, log, *, gpu):
                order.append(("start", gpu, command[-1]))
                return Mock()

            def warmup(index, task):
                order.append(("warmup", index))
                return {"env_index": index, "gpu": 1, "backend": {"server_instance_id": str(index)}}

            with (
                patch.object(launcher, "port_open", return_value=False),
                patch.object(evaluation, "start", side_effect=start),
                patch.object(evaluation, "ready") as ready,
                patch.object(evaluation, "warmup", side_effect=warmup),
            ):
                evaluation.start_models("insert_tubes", Path("experiment"), [Path("env0"), Path("env1")])
            self.assertEqual(order, [("start", 1, "env0"), ("warmup", 0),
                                     ("start", 1, "env1"), ("warmup", 1)])
            self.assertEqual(ready.call_count, 2)
            self.assertEqual(len(evaluation.models), 2)
            metadata = json.loads(next((Path(directory) / "insert_tubes").glob("warmup-*.json")).read_text())
            self.assertEqual([m["gpu"] for m in metadata], [1, 1])
            self.assertEqual(len({m["backend"]["server_instance_id"] for m in metadata}), 2)

    def test_failed_calibration_blocks_all_formal_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint_manifest = root / "deployment/checkpoint-manifest.json"
            launcher.write_json(checkpoint_manifest, {})
            model_python = root / "model/bin/python"
            launcher.write_json(root / "deployment/preparation-ready.json", {
                "binding": {
                    "fixture": True,
                    "checkpoint_manifest_sha256": launcher.digest(checkpoint_manifest),
                    "model_python": str(model_python),
                },
                "real_default_and_rtc_forward": True,
            })
            evaluation = Mock()
            evaluation.plan = {"tasks": [{"name": "insert_tubes"}]}
            evaluation.binding = {"fixture": True, "max_envs": 8,
                                  "gpu_placement": {"gpu_count": 4, "policy_gpus": [1, 1, 1, 1, 2, 2, 3, 3]}}
            evaluation.env = {}
            evaluation.output = root / "output"
            evaluation.configurations.return_value = (root / "experiment", [root / "station"])
            evaluation.calibration.side_effect = RuntimeError("pending calibration")

            def gate(command, **_kwargs):
                self.assertEqual(command[command.index("--expected-gpus") + 1], "4")
                output = Path(command[command.index("--output") + 1])
                launcher.write_json(output / "node-gate.json", {"icd": {"path": "fixture"}})

            with (
                patch.object(launcher, "ROOT", root),
                patch.object(launcher, "Evaluation", return_value=evaluation),
                patch.object(launcher.subprocess, "run", side_effect=gate),
                patch("manimux.cli.load_config"),
                patch.object(launcher.sys, "argv", [
                    "eval", "--plan", str(root / "plan"), "--checkpoint-base", str(root / "weights"),
                    "--model-python", str(model_python), "--sim-python", str(root / "sim"),
                    "--output", str(evaluation.output), "--calibrate",
                    "--gpu-count", "4", "--policy-gpus", "1", "1", "1", "1", "2", "2", "3", "3",
                ]),
            ):
                with self.assertRaisesRegex(RuntimeError, "formal evaluation was not started"):
                    launcher.main()
            evaluation.evaluate.assert_not_called()
            evaluation.close.assert_called_once()

    def test_offline_preparation_reuses_model_without_install_or_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = Path("/shared/verified/model/bin/python")
            deploy.job(root, offline_only=True, model_python=model)
            for name in ("prepare.sh", "job.sh"):
                script = (root / name).read_text()
                self.assertNotIn("pip install", script)
                self.assertNotIn("uv sync", script)
                self.assertIn("HF_HUB_OFFLINE=1", script)
                self.assertIn("deployment/verify_assets.py", script)
                self.assertIn("assets-ready.json", script)
                self.assertIn(str(model), script)
            self.assertIn("--prepare-only", (root / "prepare.sh").read_text())
            with self.assertRaises(ValueError):
                deploy.job(root, model_python=model)

    def test_probe_requires_marker_and_successful_exit(self):
        marker = json.dumps({"event": "node_camera_passed", "pixel_std": 20})
        self.assertEqual(probe.require_probe(0, marker, "node_camera_passed")["pixel_std"], 20)
        for code, log in ((1, marker), (0, "app ready"), (0, marker + "\n" + marker)):
            with self.subTest(code=code, log=log), self.assertRaises(RuntimeError):
                probe.require_probe(code, log, "node_camera_passed")

    def test_invalid_icd_is_not_fabricated(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.json"
            good = Path(directory) / "good.json"
            bad.write_text("{}")
            good.write_text(
                json.dumps(
                    {
                        "file_format_version": "1.0.0",
                        "ICD": {"api_version": "1.3.0", "library_path": "libGLX_nvidia.so.0"},
                    }
                )
            )
            self.assertEqual(probe.select_icd([bad, good])[0], good)
            with self.assertRaises(RuntimeError):
                probe.select_icd([bad])

    def test_cpu_policy_cannot_pass_cuda_readiness(self):
        for devices in ([], [{"platform": "cpu", "id": 0}], [{"platform": "gpu", "id": 1}]):
            with self.subTest(devices=devices), self.assertRaises(RuntimeError):
                launcher.require_cuda_backend(
                    {"model": {"execution": {"backend": "jax", "parameter_devices": devices}}}
                )
        launcher.require_cuda_backend(
            {"model": {"execution": {"backend": "jax", "parameter_devices": [{"platform": "gpu", "id": 0}]}}}
        )

    def test_evaluation_job_never_installs_or_downloads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            deploy.job(root)
            script = (root / "job.sh").read_text()
            self.assertNotIn("uv sync", script)
            self.assertNotIn("pip install", script)
            self.assertIn("download_checkpoint.py --verify-only", script)
            self.assertIn("preparation-ready.json", script)
            prepare = (root / "prepare.sh").read_text()
            self.assertIn("--group lerobot", prepare)
            self.assertIn(deploy.SIM + " -m pip install --target", prepare)
            self.assertNotIn(deploy.RUNTIME + " -m pip", prepare)
            self.assertIn("--prepare-only", prepare)
            self.assertIn("probe_qz_robodojo_node.py", prepare)
            job = json.loads((root / "job.json").read_text())
            self.assertEqual(job["task_priority"], 10)
            self.assertEqual(job["runtime_attributes"], [{"key": "compute-stack", "values": ["cuda12.8"]}])


if __name__ == "__main__":
    unittest.main()
