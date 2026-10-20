#!/usr/bin/env python3
"""Package and deploy a private, pinned Pi05 parallel evaluation to the owned QZ project."""

from __future__ import annotations

import argparse
import base64
from datetime import UTC, datetime
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = "/inspire/hdd3/project/agent-driven-world-model/ky26325"
PROJECT = "project-7e1061b9-ba1f-4cea-a850-9e0ec009aff9"
WORKSPACE = "ws-6040202d-b785-4b37-98b0-c68d65dd52ce"
GROUP = "lcg-cd05d6f9-913c-4665-a11f-1c01a97eb954"
SPEC = "7058190a-3d78-4963-af53-4ffa1ae5c0c9"
PREP_SPEC = "951e852d-7227-49b8-8611-8ff0863c5f2e"
IMAGE = "docker.sii.shaipower.online/inspire-studio/pytorch25.06-py3-robodojo-eval:v2-20261010"
REVISION = "43dacb13d3051a9ccd421f4e7e08e4e3eb29dfab"
REMOTE_NAME = "pi05_rtc_parallel_20261014_v3"
CPU_NOTEBOOK = "ac249e85-192a-4145-be2e-fe95359a49e4"
PREDECESSOR = "job-20d7fcd4-8d2a-44c3-8ea3-9d3e1690927d"
PREPARATION_PREDECESSORS = [
    {"job_id": "job-e8b83b88-5d62-4e83-b628-0c5a732730ef", "status": "job_failed", "reason": "runtime_has_no_pip"}
]
RUNTIME = BASE + "/official_eval_20261010/xr1/deployment/envs/runtime/bin/python"
SIM = BASE + "/official_rebuild_20261010/home/miniconda3/envs/RoboDojo/bin/python"
sys.path.insert(0, str(ROOT / "async_eval_result/official_qz_resume_20261010"))


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_files(prefix: str, revision: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/RoboDojo-Benchmark/RoboDojo/tree/{revision}/{prefix}?recursive=true&limit=1000"
    files = []
    while url:
        with urllib.request.urlopen(url, timeout=90) as response:
            entries = json.load(response)
            links = response.headers.get("Link", "")
        for entry in entries:
            relative = entry["path"].removeprefix(prefix + "/")
            if entry["type"] == "file" and (
                relative.startswith(("params/", "assets/")) or relative == "_CHECKPOINT_METADATA"
            ):
                files.append(
                    {
                        "path": entry["path"],
                        "relative": relative,
                        "bytes": entry["size"],
                        "sha256": (entry.get("lfs") or {}).get("oid"),
                    }
                )
        url = None
        for link in links.split(","):
            if 'rel="next"' in link:
                url = link.split("<", 1)[1].split(">", 1)[0]
    return files


def package(output: Path, *, remote_metadata: bool = False, checkpoint_manifest: Path | None = None) -> None:
    blocked = {
        ".git",
        ".cache",
        "__pycache__",
        ".venv",
        "checkpoints",
        "data",
        "logs",
        "wandb",
        "node_modules",
        "build",
        "dist",
        ".agents",
        ".github",
    }
    prefixes = [
        "async_benchmark",
        "async_client",
        "async_config",
        "async_runtime",
        "async_server",
        "manimux/manimux",
        "manimux/env_cfg",
        "manimux/licenses",
        "manimux/XPolicyLab/client_server",
        "manimux/XPolicyLab/utils",
        "manimux/XPolicyLab/policy/Pi_05",
        "RoboDojo/env",
        "RoboDojo/env_cfg",
        "RoboDojo/task",
        "RoboDojo/src",
        "RoboDojo/utils",
    ]
    explicit = [
        "scripts/run_async_benchmark.py",
        "scripts/run_robodojo_async_server.py",
        "scripts/run_pi05_parallel_eval.py",
        "scripts/probe_qz_robodojo_node.py",
        "manimux/pyproject.toml",
        "manimux/README.md",
        "manimux/THIRD_PARTY_NOTICES.md",
        "RoboDojo/LICENSE",
    ]
    explicit += [
        "manimux/XPolicyLab/" + name
        for name in (
            "pyproject.toml",
            "XPolicyLab.py",
            "__init__.py",
            "model_template.py",
            "setup_policy_server.py",
            "LICENSE",
        )
    ]
    paths = {ROOT / relative for relative in explicit if (ROOT / relative).is_file()}
    for prefix in prefixes:
        for folder, directories, names in os.walk(ROOT / prefix, followlinks=False):
            directories[:] = [name for name in directories if name not in blocked and not name.startswith(".")]
            for name in names:
                path = Path(folder) / name
                if name.startswith(".") or path.is_symlink():
                    continue
                if "/configs/local/" in str(path) and not name.endswith(".example.yaml"):
                    continue
                if path.suffix in {".py", ".yml", ".yaml", ".json", ".toml", ".lock", ".md"} or name.startswith(
                    "LICENSE"
                ):
                    paths.add(path)
    manifest = {
        "files": [],
        "remote_root": BASE + "/" + REMOTE_NAME,
        "scope": "Private snapshot; shared official assets/interpreters are read-only",
    }
    with tarfile.open(output / "source.tar.gz", "w:gz") as archive:
        for path in sorted(paths):
            relative = path.relative_to(ROOT).as_posix()
            manifest["files"].append({"path": relative, "sha256": sha(path), "bytes": path.stat().st_size})
            archive.add(path, arcname=relative, recursive=False)
    dump(output / "source-manifest.json", manifest)
    plan = json.loads((ROOT / "async_eval_result/xr1_qz_20261010/deployment/eval-plan.json").read_text())
    if plan["asset_revision"] != REVISION or len(plan["tasks"]) != 54:
        raise ValueError("Unexpected official plan")
    dump(output / "eval-plan.json", plan)
    prefix = "ckpt/RoboDojo/Pi_05/RoboDojo-sim-arx_x5-joint-0/59999"
    if checkpoint_manifest is not None:
        previous = json.loads(checkpoint_manifest.read_text())
        if (
            previous["revision"] != REVISION
            or previous["prefix"] != prefix
            or previous["repo_id"] != "RoboDojo-Benchmark/RoboDojo"
        ):
            raise ValueError("Checkpoint manifest does not match the pinned official Pi05 checkpoint")
        files = previous["files"]
    elif remote_metadata:
        import notebook_access

        notebook_access.NOTEBOOK = CPU_NOTEBOOK
        code = (
            "import json, urllib.request\n"
            + inspect.getsource(checkpoint_files)
            + f"\nprint(json.dumps(checkpoint_files({prefix!r}, {REVISION!r})))\n"
        )
        files = json.loads(notebook_access.execute(code, timeout=180))
    else:
        files = checkpoint_files(prefix, REVISION)
    if not files or not any(f["relative"].endswith("norm_stats.json") for f in files):
        raise ValueError("Official Pi05 checkpoint files are missing")
    dump(
        output / "checkpoint-manifest.json",
        {
            "repo_id": "RoboDojo-Benchmark/RoboDojo",
            "repo_type": "dataset",
            "revision": REVISION,
            "prefix": prefix,
            "files": files,
        },
    )
    print(
        json.dumps(
            {
                "bundle_bytes": (output / "source.tar.gz").stat().st_size,
                "source_files": len(paths),
                "checkpoint_bytes": sum(f["bytes"] for f in files),
            }
        ),
        flush=True,
    )


def deploy(output: Path) -> None:
    import notebook_access

    notebook_access.NOTEBOOK = CPU_NOTEBOOK
    payload = {
        name: base64.b64encode((output / name).read_bytes()).decode()
        for name in (
            "source.tar.gz",
            "source-manifest.json",
            "eval-plan.json",
            "checkpoint-manifest.json",
            "prepare.sh",
            "job.sh",
            "download_checkpoint.py",
            "bootstrap-manifest.json",
        )
    }
    for name in ("verify_assets.py", "stage_assets.py", "assets-manifest.json"):
        if (output / name).is_file():
            payload[name] = base64.b64encode((output / name).read_bytes()).decode()
    remote = BASE + "/" + REMOTE_NAME
    code = (
        "import base64, hashlib, json, tarfile\nfrom pathlib import Path\n"
        + "payload = "
        + repr(payload)
        + "\n"
        + f"root = Path({remote!r})\n"
        + "if root.exists():\n    raise RuntimeError('Refuse to overwrite an existing deployment')\n"
        + "root.mkdir()\n(root / 'deployment').mkdir()\n"
        + "for name, encoded in payload.items():\n"
        + "    (root / 'deployment' / name).write_bytes(base64.b64decode(encoded))\n"
        + "with tarfile.open(root / 'deployment/source.tar.gz') as archive:\n"
        + "    archive.extractall(root, filter='data')\n"
        + "manifest = json.loads((root / 'deployment/source-manifest.json').read_text())\n"
        + "for entry in manifest['files']:\n"
        + "    assert hashlib.sha256((root / entry['path']).read_bytes()).hexdigest() == entry['sha256']\n"
        + "bootstrap = json.loads((root / 'deployment/bootstrap-manifest.json').read_text())\n"
        + "for name, expected in bootstrap.items():\n"
        + "    assert hashlib.sha256((root / 'deployment' / name).read_bytes()).hexdigest() == expected\n"
        + f"official = Path({BASE!r}) / 'official_rebuild_20261010/RoboDojo'\n"
        + "for name in ('Assets', 'third_party', 'XPolicyLab'):\n"
        + "    (root / 'RoboDojo' / name).symlink_to(official / name, target_is_directory=True)\n"
        + "print(json.dumps({'remote_root': str(root), 'verified_files': len(manifest['files'])}))\n"
    )
    report = notebook_access.execute(code, timeout=240)
    (output / "deployment-report.json").write_text(report)
    print(report, flush=True)


def job(output: Path, *, offline_only: bool = False, model_python: Path | None = None) -> None:
    if model_python is not None and not offline_only:
        raise ValueError("A reused model environment requires offline-only preparation")
    root = BASE + "/" + REMOTE_NAME
    model = str(model_python) if model_python is not None else root + "/deployment/envs/model/bin/python"
    if offline_only:
        (output / "verify_assets.py").write_bytes((ROOT / "scripts/verify_pi05_eval_assets.py").read_bytes())
        (output / "stage_assets.py").write_bytes((ROOT / "scripts/stage_pi05_offline_assets.py").read_bytes())
    common = f"""#!/usr/bin/env bash
set -euo pipefail
ROOT={shlex.quote(root)}
source {BASE}/preconfigure_20261010/activate_robodojo.sh
export NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd "$ROOT"
export PYTHONPATH="$ROOT/manimux:$ROOT"
export OPENPI_DATA_HOME="$ROOT/cache/openpi" HF_HOME="$ROOT/cache/hf"
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR="$ROOT/cache/jax"
{RUNTIME} - <<'VERIFY_SOURCE'
import hashlib
import json
from pathlib import Path
root = Path.cwd()
manifest = json.loads((root / "deployment/source-manifest.json").read_text())
for entry in manifest["files"]:
    actual = hashlib.sha256((root / entry["path"]).read_bytes()).hexdigest()
    if actual != entry["sha256"]:
        raise RuntimeError("Source snapshot mismatch: " + entry["path"])
print("SOURCE_SNAPSHOT_VERIFIED", len(manifest["files"]), flush=True)
bootstrap = json.loads((root / "deployment/bootstrap-manifest.json").read_text())
for name, expected in bootstrap.items():
    if hashlib.sha256((root / "deployment" / name).read_bytes()).hexdigest() != expected:
        raise RuntimeError("Bootstrap snapshot mismatch: " + name)
VERIFY_SOURCE
MODEL={shlex.quote(model)}
"""
    if offline_only:
        common += """
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test -f deployment/assets-ready.json
"$MODEL" deployment/verify_assets.py
"""
    prepare = (
        common
        + f"""
mkdir -p deployment/logs cache
{RUNTIME} scripts/probe_qz_robodojo_node.py --sim-python {SIM} --expected-gpus 1 --output deployment/preparation-node
if [[ ! -x "$ROOT/tools/uv/bin/uv" ]]; then
    {SIM} -m pip install --target "$ROOT/tools/uv" 'uv==0.8.13'
fi
export PATH="$ROOT/tools/uv/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="$ROOT/deployment/envs/model"
export UV_CACHE_DIR="$ROOT/cache/uv" UV_LINK_MODE=copy
OPENPI="$ROOT/manimux/XPolicyLab/policy/Pi_05/openpi"
if [[ ! -f deployment/model-environment.ready ]]; then
    GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --no-dev --group lerobot --project "$OPENPI" --python {RUNTIME}
    uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" -e "$ROOT/manimux/XPolicyLab" \\
        'numpy<2' 'websockets>=14,<18' 'huggingface-hub>=0.33,<1'
    "$UV_PROJECT_ENVIRONMENT/bin/python" -c \\
        'import jax, openpi, XPolicyLab; print("MODEL_IMPORTS_PASSED", jax.__version__)'
    touch deployment/model-environment.ready
fi
"$MODEL" deployment/download_checkpoint.py
uv pip freeze --python "$MODEL" > deployment/model-packages.txt
exec {RUNTIME} -u scripts/run_pi05_parallel_eval.py --plan deployment/eval-plan.json \\
    --checkpoint-base "$ROOT/model-assets/Pi_05" --model-python "$MODEL" \\
    --sim-python {SIM} --runner-python {RUNTIME} \\
    --output "$ROOT/deployment/preparation" --num-envs 1 --episodes 100 --prepare-only
"""
    )
    if offline_only:
        prepare = common + f"""
test -f deployment/model-environment.ready
test -f deployment/checkpoint.ready
"$MODEL" deployment/download_checkpoint.py --verify-only
exec {RUNTIME} -u scripts/run_pi05_parallel_eval.py --plan deployment/eval-plan.json \\
    --checkpoint-base "$ROOT/model-assets/Pi_05" --model-python "$MODEL" \\
    --sim-python {SIM} --runner-python {RUNTIME} \\
    --output "$ROOT/deployment/preparation" --num-envs 1 --episodes 100 --prepare-only
"""
    script = (
        common
        + f"""
test -f deployment/model-environment.ready
test -f deployment/preparation-ready.json
test -f deployment/checkpoint.ready
"$MODEL" deployment/download_checkpoint.py --verify-only
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec {RUNTIME} -u scripts/run_pi05_parallel_eval.py --plan deployment/eval-plan.json \\
    --checkpoint-base "$ROOT/model-assets/Pi_05" --model-python "$MODEL" \\
    --sim-python {SIM} --runner-python {RUNTIME} \\
    --output "$ROOT/async_eval_result/pi05_rtc_alltasks_100" --num-envs 8 --episodes 100 --calibrate
"""
    )
    downloader = '''"""Download in preparation; evaluation may only verify existing inference files."""
import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

parser = argparse.ArgumentParser()
parser.add_argument('--verify-only', action='store_true')
args = parser.parse_args()
root = Path(__file__).resolve().parent.parent
manifest = json.loads((root / 'deployment/checkpoint-manifest.json').read_text())
target = root / 'model-assets/Pi_05/checkpoints/RoboDojo-sim-arx_x5-joint-0/59999'
for entry in manifest['files']:
    path = target / entry['relative']
    if not path.is_file() or path.stat().st_size != entry['bytes']:
        if args.verify_only:
            raise RuntimeError('Prepared checkpoint file missing/corrupt: ' + str(path))
        downloaded = Path(hf_hub_download(repo_id=manifest['repo_id'], repo_type=manifest['repo_type'],
                          revision=manifest['revision'], filename=entry['path'],
                          cache_dir=root / 'cache/checkpoints', token=False))
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() or path.is_symlink():
            raise RuntimeError('Refuse to replace an unexpected checkpoint file: ' + str(path))
        path.symlink_to(downloaded)
    if path.stat().st_size != entry['bytes']:
        raise RuntimeError('Checkpoint size mismatch: ' + str(path))
    if entry['sha256']:
        hasher = hashlib.sha256()
        with path.open('rb') as source:
            while block := source.read(8 * 1024 * 1024):
                hasher.update(block)
        if hasher.hexdigest() != entry['sha256']:
            raise RuntimeError('Checkpoint hash mismatch: ' + str(path))
    print('CHECKPOINT_FILE_VERIFIED', entry['relative'], entry['bytes'], flush=True)
if not args.verify_only:
    (root / 'deployment/checkpoint.ready').touch()
print('OFFICIAL_PI05_CHECKPOINT_VERIFIED', manifest['revision'], flush=True)
'''
    (output / "download_checkpoint.py").write_text(downloader)
    (output / "prepare.sh").write_text(prepare)
    (output / "job.sh").write_text(script)
    dump(
        output / "bootstrap-manifest.json",
        {
            name: sha(output / name)
            for name in ("job.sh", "prepare.sh", "download_checkpoint.py", "verify_assets.py",
                         "stage_assets.py", "assets-manifest.json")
            if (output / name).is_file()
        },
    )
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    subprocess.run(["bash", "-n"], input=prepare, text=True, check=True)
    command = "bash -lc " + shlex.quote("exec bash " + shlex.quote(root + "/deployment/job.sh"))
    spec = {
        "logic_compute_group_id": GROUP,
        "workspace_id": WORKSPACE,
        "project_id": PROJECT,
        "name": "pi05-rtc-oneisaac-8envs-8policies-all54tasks-100-" + REMOTE_NAME.removeprefix("pi05_rtc_parallel_"),
        "framework": "pytorch",
        "command": command,
        "task_priority": 10,
        "max_running_time_ms": "259200000",
        "auto_fault_tolerance": False,
        "enable_notification": False,
        "is_publicpath_readonly": True,
        "framework_config": [
            {"image_type": "SOURCE_PRIVATE", "image": IMAGE, "instance_count": 1, "shm_gi": 64, "spec_id": SPEC}
        ],
        "envs": [{"name": "NVIDIA_DRIVER_CAPABILITIES", "value": "compute,utility,graphics,display"}],
        "runtime_attributes": [{"key": "compute-stack", "values": ["cuda12.8"]}],
        "description": "One 8x4090-48GB node; one Isaac instance, up to 8 envs, 8 independent Pi05 RTC services. "
        "All 54 tasks x100 frozen trials; original reward/limits; zero injected delay, 25Hz. "
        "Separate matched-layout serial/parallel calibration; real inference gate, resumable, 72h limit.",
    }
    dump(output / "job.json", spec)
    preparation = {
        **spec,
        "name": "pi05-rtc-official-prepare-realforward-" + REMOTE_NAME.removeprefix("pi05_rtc_parallel_"),
        "command": "bash -lc " + shlex.quote("exec bash " + shlex.quote(root + "/deployment/prepare.sh")),
        "max_running_time_ms": "21600000",
        "framework_config": [
            {"image_type": "SOURCE_PRIVATE", "image": IMAGE, "instance_count": 1, "shm_gi": 16, "spec_id": PREP_SPEC}
        ],
        "description": "One-time official Pi05 environment/checkpoint preparation; real CUDA + Kit RGB gate, "
        "real default/RTC forwards on one GPU; no formal episodes. Reused by the 8-GPU evaluation.",
    }
    dump(output / "prepare.job.json", preparation)


def main() -> None:
    global REMOTE_NAME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("package", "deploy", "job", "submit", "status"))
    parser.add_argument("--remote-metadata", action="store_true")
    parser.add_argument("--checkpoint-manifest", type=Path)
    parser.add_argument("--remote-name", default=REMOTE_NAME)
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--model-python", type=Path)
    parser.add_argument("--phase", choices=("prepare", "eval"), default="eval")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "async_eval_result/pi05_parallel_qz_20261014_v3/deployment"
    )
    args = parser.parse_args()
    if args.remote_name in {".", ".."} or Path(args.remote_name).name != args.remote_name:
        parser.error("remote-name must be one directory name")
    REMOTE_NAME = args.remote_name
    args.output.mkdir(parents=True, exist_ok=True)
    if args.operation == "package":
        package(args.output, remote_metadata=args.remote_metadata, checkpoint_manifest=args.checkpoint_manifest)
    elif args.operation == "deploy":
        deploy(args.output)
    elif args.operation == "job":
        job(args.output, offline_only=args.offline_only, model_python=args.model_python)
    elif args.operation == "status":
        import recovery_tools

        receipt_name = "prepare.created.json" if args.phase == "prepare" else "job.created.json"
        receipt = json.loads((args.output / receipt_name).read_text())
        current = recovery_tools.summary(recovery_tools.call("GetJob", {"job_id": receipt["job_id"]}))
        if current["project_id"] != PROJECT or current["gpu_count"] != (1 if args.phase == "prepare" else 8):
            raise RuntimeError("Unexpected evaluation project or GPU count")
        current["checked_at"] = datetime.now(UTC).isoformat()
        dump(args.output / ("prepare.latest.json" if args.phase == "prepare" else "job.latest.json"), current)
        print(json.dumps(current, indent=2), flush=True)
        logs = "" if current["status"] == "job_queuing" else recovery_tools.logs(receipt["job_id"])
        (args.output / ("prepare.stdout.log" if args.phase == "prepare" else "stdout.log")).write_text(logs + "\n")
        print(logs[-12000:], flush=True)
    else:
        import recovery_tools

        with (args.output / ".submission.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            receipt = args.output / ("prepare.created.json" if args.phase == "prepare" else "job.created.json")
            attempted = args.output / (args.phase + ".submission-attempt.json")
            if receipt.exists() or attempted.exists():
                raise RuntimeError("Submission already recorded/attempted; reconcile before retrying")
            if args.phase == "eval":
                import notebook_access

                preparation = json.loads((args.output / "prepare.created.json").read_text())
                state = recovery_tools.call("GetJob", {"job_id": preparation["job_id"]})
                if state["status"] != "job_succeeded":
                    raise RuntimeError("Preparation job has not exited successfully")
                notebook_access.NOTEBOOK = CPU_NOTEBOOK
                remote = BASE + "/" + REMOTE_NAME
                ready = json.loads(
                    notebook_access.execute(
                        "import json\nfrom pathlib import Path\n"
                        + f"print((Path({remote!r})/'deployment/preparation-ready.json').read_text())\n",
                        timeout=90,
                    )
                )
                if not ready.get("real_default_and_rtc_forward") or ready["binding"]["source_manifest_sha256"] != sha(
                    args.output / "source-manifest.json"
                ):
                    raise RuntimeError("Preparation receipt is not a verified forward of this snapshot")
                dump(args.output / "preparation-verified.json", ready)
            spec = json.loads(
                (args.output / ("prepare.job.json" if args.phase == "prepare" else "job.json")).read_text()
            )
            if spec["project_id"] != PROJECT or spec["task_priority"] != 10:
                raise RuntimeError("Unexpected submission project/priority")
            dump(attempted, {"phase": args.phase, "wall_time": datetime.now(UTC).isoformat(), "request": spec})
            result = recovery_tools.summary(recovery_tools.call("CreateJob", spec))
            if not result.get("job_id"):
                raise RuntimeError("No job ID returned; reconcile this ambiguous submission")
            dump(receipt, result)
            canonical_path = args.output / "submission-record.json"
            canonical = (
                json.loads(canonical_path.read_text())
                if canonical_path.exists()
                else {
                    "project_id": PROJECT,
                    "predecessor_job_id": PREDECESSOR,
                    "predecessor_state": "job_stopped",
                    "preparation_predecessors": PREPARATION_PREDECESSORS,
                    "remote_root": BASE + "/" + REMOTE_NAME,
                    "result_root": BASE + "/" + REMOTE_NAME + "/async_eval_result/pi05_rtc_alltasks_100",
                    "source_manifest_sha256": sha(args.output / "source-manifest.json"),
                    "formal_episodes": 5400,
                    "gpu_topology": "1 Isaac + up to 8 envs + 8 policy services",
                }
            )
            canonical[args.phase] = result
            dump(canonical_path, canonical)
            print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
