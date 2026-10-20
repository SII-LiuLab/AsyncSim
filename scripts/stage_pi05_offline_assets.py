#!/usr/bin/env python3
"""Attach verified shared assets to a fresh deployment, then prove CPU readiness."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


def attach(path: Path, target: Path) -> None:
    if not target.is_dir():
        raise RuntimeError("Shared asset directory is missing: " + str(target))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        if not path.is_symlink() or path.resolve() != target.resolve():
            raise RuntimeError("Refuse to replace an existing asset: " + str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    deployment = root / "deployment"
    assets = json.loads((deployment / "assets-manifest.json").read_text())
    previous = Path(assets["reuse_root"])
    for name in ("model-environment.ready", "checkpoint.ready", "modelscope-checkpoint-provenance.json"):
        source = previous / "deployment" / name
        if not source.is_file():
            raise RuntimeError("Shared preparation has not completed: " + str(source))
    attach(root / "model-assets/Pi_05", previous / "model-assets/Pi_05")
    attach(root / "cache/openpi", Path(assets["openpi_cache"]))
    for name in ("model-environment.ready", "checkpoint.ready", "modelscope-checkpoint-provenance.json"):
        target = deployment / name
        source = previous / "deployment" / name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise RuntimeError("Refuse to replace a changed preparation artifact: " + name)
        shutil.copyfile(source, target)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1", PYTHONPATH=f"{root}/manimux:{root}",
               OPENPI_DATA_HOME=str(root / "cache/openpi"))
    model = assets["interpreters"]["model"]["path"]
    runtime = assets["interpreters"]["runtime"]["path"]
    subprocess.run([model, str(deployment / "verify_assets.py"), "--publish"], cwd=root,
                   env=env, timeout=600, check=True)
    subprocess.run([
        runtime, "scripts/run_pi05_parallel_eval.py", "--plan", "deployment/eval-plan.json",
        "--checkpoint-base", str(root / "model-assets/Pi_05"), "--model-python", model,
        "--sim-python", assets["interpreters"]["sim"]["path"], "--runner-python", runtime,
        "--output", str(deployment / "cpu-config-check"), "--num-envs", "8", "--episodes", "100", "--check",
    ], cwd=root, env=env, timeout=180, check=True)
    receipt = {"phase": "cpu_assets_and_all54configs_verified", "formal_episodes": 0,
               "assets_ready": json.loads((deployment / "assets-ready.json").read_text())}
    temporary = deployment / "cpu-preflight.tmp"
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(deployment / "cpu-preflight.json")
    print(json.dumps({"event": "CPU_PREFLIGHT_PASSED", "formal_episodes": 0}), flush=True)


if __name__ == "__main__":
    main()
