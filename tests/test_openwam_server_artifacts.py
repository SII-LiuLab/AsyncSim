"""Official provenance and model fingerprints use distinct metadata schemas."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from manimux.servers.asyncsim_openwam import resolve_server


class OpenWAMServerArtifactTests(unittest.TestCase):
    def fixture(self, root):
        payloads = {
            "checkpoint_step_60000.safetensors": b"synthetic weights",
            "config.yaml": b"dataloader:\n  num_frames: 33\n",
            "normalization_stats.npy": b"synthetic normalization stats",
        }
        files = []
        for name, data in payloads.items():
            (root / name).write_bytes(data)
            files.append({"path": name, "bytes": len(data), "verified": True,
                          "sha256": hashlib.sha256(data).hexdigest()})
        hashes = {item["path"]: item["sha256"] for item in files}
        manifest = {"repo_id": "OpenWAM/official", "revision": "pinned-revision", "files": files}
        (root / "download-manifest.json").write_text(json.dumps(manifest))
        server = {
            "policy_name": "OpenWAM", "protocol": "ws", "env_cfg_type": "arx_x5",
            "action_type": "ee", "allow_dummy_policy": False, "model_dir": str(root),
            "action_horizon": 32, "replan_steps": 32,
            "expected_artifacts": {
                "repo_id": manifest["repo_id"], "revision": manifest["revision"],
                "checkpoint_file": "checkpoint_step_60000.safetensors",
                "checkpoint_sha256": hashes["checkpoint_step_60000.safetensors"],
                "config_sha256": hashes["config.yaml"],
                "norm_stats_sha256": hashes["normalization_stats.npy"],
            },
        }
        return {"policy_server": server, "policy": {"horizon_policy_steps": 32}}

    def test_verified_recipe_is_translated_to_actual_model_fingerprint_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.fixture(root)
            with patch("manimux.servers.asyncsim_openwam.read_experiment", return_value=config):
                server = resolve_server("experiment", "local")
            spec = importlib.util.spec_from_file_location(
                "openwam_artifact_identity_fixture",
                ROOT / "manimux/XPolicyLab/policy/OpenWAM/artifact_identity.py",
            )
            identity_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(identity_module)
            identity = identity_module.artifact_identity(root)
            self.assertEqual(set(server["expected_artifacts"]), {
                "checkpoint_file", "checkpoint_sha256", "training_config_sha256", "norm_stats_sha256",
            })
            for key, value in server["expected_artifacts"].items():
                self.assertEqual(identity[key], value)
            self.assertEqual(server["ckpt_dir"], str(root))

    def test_wrong_repository_or_revision_is_still_rejected(self):
        for key in ("repo_id", "revision"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                config = self.fixture(Path(directory))
                config["policy_server"]["expected_artifacts"][key] = "wrong"
                with patch("manimux.servers.asyncsim_openwam.read_experiment", return_value=config):
                    with self.assertRaisesRegex(ValueError, "official checkpoint identity"):
                        resolve_server("experiment", "local")

    def test_changed_assets_are_not_accepted_by_schema_translation(self):
        for name in ("checkpoint_step_60000.safetensors", "config.yaml", "normalization_stats.npy"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = self.fixture(root)
                data = (root / name).read_bytes()
                (root / name).write_bytes(bytes([data[0] ^ 1]) + data[1:])
                with patch("manimux.servers.asyncsim_openwam.read_experiment", return_value=deepcopy(config)):
                    with self.assertRaisesRegex(ValueError, "file hash mismatch"):
                        resolve_server("experiment", "local")


if __name__ == "__main__":
    unittest.main()
