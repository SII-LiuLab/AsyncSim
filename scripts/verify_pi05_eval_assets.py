#!/usr/bin/env python3
"""Verify a pinned, fully offline Pi05 deployment without loading a model."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_files(root: Path, entries: list[dict]) -> None:
    for entry in entries:
        path = root / entry.get("relative", entry.get("path", ""))
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha(path) != entry["sha256"]:
            raise RuntimeError("Missing or changed asset: " + str(path))


def verify(root: Path) -> dict:
    deployment = root / "deployment"
    assets = json.loads((deployment / "assets-manifest.json").read_text())
    binding = {}
    for name, expected in assets["deployment_hashes"].items():
        actual = sha(deployment / name)
        if actual != expected:
            raise RuntimeError("Deployment manifest changed: " + name)
        binding[name] = actual
    source = json.loads((deployment / "source-manifest.json").read_text())
    verify_files(root, source["files"])
    bootstrap = json.loads((deployment / "bootstrap-manifest.json").read_text())
    for name, expected in bootstrap.items():
        if sha(deployment / name) != expected:
            raise RuntimeError("Bootstrap changed: " + name)
    checkpoint = json.loads((deployment / "checkpoint-manifest.json").read_text())
    checkpoint_base = root / "model-assets/Pi_05/checkpoints/RoboDojo-sim-arx_x5-joint-0/59999"
    verify_files(checkpoint_base, checkpoint["files"])
    provenance = json.loads((deployment / "modelscope-checkpoint-provenance.json").read_text())
    if (
        provenance["source"] != "modelscope"
        or provenance["modelscope_revision"] != assets["modelscope_revision"]
        or provenance["reference_revision"] != checkpoint["revision"]
        or provenance["verified_files"] != len(checkpoint["files"])
    ):
        raise RuntimeError("Checkpoint is not the verified ModelScope snapshot")
    verify_files(root, [assets["tokenizer"]])
    plan = json.loads((deployment / "eval-plan.json").read_text())
    if plan["task_count"] != 54 or plan["episodes_per_task"] != 100 or len(plan["tasks"]) != 54:
        raise RuntimeError("Expected the frozen 54 x 100 evaluation plan")
    if len({task["name"] for task in plan["tasks"]}) != 54:
        raise RuntimeError("Repeated task names")
    episodes, repeats = 0, 0
    for task in plan["tasks"]:
        if sorted(episode["trial"] for episode in task["episodes"]) != list(range(100)):
            raise RuntimeError("Incomplete task: " + task["name"])
        for episode in task["episodes"]:
            layout = root / "RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5" / str(episode["eval_seed"])
            layout /= f"{task['name']}_{episode['layout_id']}.json"
            if sha(layout) != episode["layout_sha256"]:
                raise RuntimeError("Layout changed: " + str(layout))
            episodes += 1
            repeats += episode.get("repeat", 0) > 0
    if episodes != 5400 or repeats != 140:
        raise RuntimeError("Formal trial/repeat count changed")
    interpreters = {}
    for name, entry in assets["interpreters"].items():
        path = Path(entry["path"])
        if not os.access(path, os.X_OK) or sha(path) != entry["sha256"]:
            raise RuntimeError("Interpreter missing/changed: " + name)
        interpreters[name] = entry
    return {
        "deployment_hashes": binding,
        "assets_manifest_sha256": sha(deployment / "assets-manifest.json"),
        "bootstrap_manifest_sha256": sha(deployment / "bootstrap-manifest.json"),
        "modelscope_provenance_sha256": sha(deployment / "modelscope-checkpoint-provenance.json"),
        "tokenizer_sha256": assets["tokenizer"]["sha256"],
        "interpreters": interpreters,
        "source_files": len(source["files"]),
        "checkpoint_files": len(checkpoint["files"]),
        "formal_episodes": episodes,
        "planned_repeats": repeats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    binding = verify(root)
    receipt_path = root / "deployment/assets-ready.json"
    if args.publish:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1", PYTHONPATH=f"{root}/manimux:{root}")
        tokenizer = str(root / "cache/openpi/big_vision/paligemma_tokenizer.model")
        recipe = str(root / "manimux/manimux/configs/policy/pi05/robodojo/sim_arx_x5_joint_59999.yaml")
        stats = str(root / "model-assets/Pi_05/checkpoints/RoboDojo-sim-arx_x5-joint-0/59999/assets/arx_x5_sim")
        for name, imports in {
            "model": "import jax, openpi, XPolicyLab, sentencepiece, yaml; from pathlib import Path; "
            + "import XPolicyLab.policy.Pi_05.model as pi05; "
            + "from XPolicyLab.utils.process_data import get_robot_action_dim_info; "
            + f"cfg=yaml.safe_load(Path({recipe!r}).read_text()); "
            + "assert get_robot_action_dim_info(cfg)=={'arm_dim':[6,6],'ee_dim':[1,1]}; "
            + "pi05._resolve_train_config(cfg); "
            + f"pi05._normalize.load({stats!r}); "
            + f"p=sentencepiece.SentencePieceProcessor(model_file={tokenizer!r}); assert p.vocab_size()>0; "
            + "print('MODEL_IMPORTS_LAYOUT_STATS_AND_TOKENIZER_PASSED', jax.__version__, p.vocab_size())",
            "runtime": "import mink, manimux.cli, yaml; print('RUNTIME_IMPORTS_PASSED')",
        }.items():
            subprocess.run([binding["interpreters"][name]["path"], "-c", imports], cwd=root,
                           env=env, timeout=180, check=True)
        receipt = {"binding": binding, "verified_at": datetime.now(timezone.utc).isoformat(),
                   "cpu_only": True, "real_policy_forward": False}
        temporary = receipt_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(receipt_path)
    elif json.loads(receipt_path.read_text())["binding"] != binding:
        raise RuntimeError("Offline readiness receipt does not match these assets")
    print(json.dumps({"event": "OFFLINE_ASSETS_VERIFIED", **binding}), flush=True)


if __name__ == "__main__":
    main()
