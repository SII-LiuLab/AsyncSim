import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "scripts/run_xr1_put_bottles_official_sync_100.py"
spec = importlib.util.spec_from_file_location("official_xr1_launcher", SOURCE)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class OfficialXR1LauncherTest(unittest.TestCase):
    def plan(self, output):
        return launcher.build_plan(argparse.Namespace(
            output=output, checkpoint=Path("/checkpoint"), processor=Path("/processor"),
            policy_python=Path("/model-env/bin/python"), sim_python=Path("/sim-env/bin/python"),
            gpu=0, port=19666))

    def test_native_single_environment_commands(self):
        plan = self.plan(Path("/output"))
        command = launcher.client_command(plan, plan["batches"][0])
        self.assertIn("/RoboDojo/src/eval_client/main.py", command[2])
        self.assertEqual(command[command.index("--num_envs") + 1], "1")
        self.assertNotIn("run_async_benchmark.py", " ".join(command))
        self.assertIn("model_dir=/checkpoint", launcher.server_command(plan))
        self.assertEqual([b["target"] for b in plan["batches"]], [50, 50])

    def test_official_import_precedence_and_venv_path(self):
        plan = self.plan(Path("/output"))
        env = launcher.runtime_env(plan, plan["policy_python"])
        self.assertEqual(env["PYTHONPATH"].split(":")[0], plan["robodojo"])
        self.assertEqual(env["PATH"].split(":")[0], "/model-env/bin")
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_distinct_outputs_have_distinct_stable_run_ids(self):
        first = self.plan(Path("/output1"))
        second = self.plan(Path("/output2"))
        self.assertEqual(first, self.plan(Path("/output1")))
        self.assertNotEqual(first["batches"][0]["run_id"], second["batches"][0]["run_id"])

    def test_only_verified_100_episodes_are_summarized(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = self.plan(Path(folder))
            for seed, batch in enumerate(plan["batches"]):
                path = Path(folder) / str(seed)
                path.mkdir()
                batch["result_dir"] = str(path)
                launcher.write_json(path / "_result.json", dict(
                    eval_time=50, success_rate=0.2 + 0.2 * seed, score=10 + 20 * seed,
                    details={str(i): {} for i in range(50)}))
            result = launcher.summarize(plan)
            self.assertEqual(result["completed"], 100)
            self.assertAlmostEqual(result["success_rate"], 0.3)
            self.assertEqual(result["score"], 20)
            path = Path(plan["batches"][1]["result_dir"]) / "_result.json"
            record = json.loads(path.read_text())
            record["eval_time"] = 49
            record["details"].pop("49")
            launcher.write_json(path, record)
            with self.assertRaisesRegex(RuntimeError, "49/50"):
                launcher.summarize(plan)

    def test_invalid_counts_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            batch = dict(result_dir=folder, target=50)
            self.assertEqual(launcher.result_count(batch), 0)
            launcher.write_json(Path(folder) / "_result.json", dict(eval_time=50, details={}))
            with self.assertRaises(ValueError):
                launcher.result_count(batch)

    def test_partial_results_require_native_resume_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            result_dir = Path(folder) / "run"
            result_dir.mkdir()
            batch = dict(result_dir=str(result_dir), target=50, run_id="run", seed=0)
            launcher.write_json(result_dir / "_result.json", dict(eval_time=1, details={"0": {}}))
            with self.assertRaisesRegex(RuntimeError, "avoid overwriting"):
                launcher.check_resumable(batch)
            launcher.write_json(Path(folder) / "_resume_run.json", {})
            launcher.check_resumable(batch)


if __name__ == "__main__":
    unittest.main()
