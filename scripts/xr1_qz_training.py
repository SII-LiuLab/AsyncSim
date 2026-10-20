#!/usr/bin/env python3
"""Prepare and run XR1 post-training without loading a RoboDojo checkpoint."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

MODEL_REPO = "XiaomiRobotics/Xiaomi-Robotics-1-5B"
MODEL_REVISION = "ee21d524b5c52ac961d941e1bc7d6d92836c3d5e"
MODEL_SHA256 = "94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7"
MODEL_BYTES = 10226684862
DATA_REPO = "RoboDojo-Benchmark/RoboDojo"
DATA_REVISION = "35efbc7dedfdbeeb6e95fb749bd885d73d483e41"
MODELSCOPE_DATA_REVISION = "3635baceb16008fa123ddd56e2f52e61bc9ccdf1"
MODELSCOPE_MODEL_REVISION = "2381965c82002793fda82277954b37cda34902bc"
PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state(root: Path, phase: str, **details) -> None:
    record = dict(phase=phase, checked_at=datetime.now(timezone.utc).isoformat(), **details)
    dump(root / "deployment/preparation-state.json", record)
    print(json.dumps(record), flush=True)


def policy(root: Path) -> Path:
    return root / "RoboDojo/XPolicyLab/policy/Xiaomi_Robotics_1"


def xr1(root: Path) -> Path:
    return policy(root) / "xiaomi_robotics_1/xr1"


def clean_env() -> dict:
    env = os.environ.copy()
    for name in (*PROXIES, "PIP_CONSTRAINT", "PIP_BUILD_CONSTRAINT"):
        env.pop(name, None)
    env.update(TOKENIZERS_PARALLELISM="false", WANDB_MODE="offline", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    return env


def verify_source(root: Path) -> None:
    manifest = json.loads((root / "deployment/source-manifest.json").read_text())
    for item in manifest["files"]:
        path = root / item["path"]
        if not path.is_file() or sha(path) != item["sha256"]:
            raise ValueError(f"Source hash mismatch: {path}")


def training_overrides(root: Path, seed: int, gpus: int = 8) -> list[str]:
    if gpus <= 0 or 256 % (8 * gpus):
        raise ValueError("GPU count must divide the official effective batch 256 with microbatch 8")
    return [
        "data=robodojo_official_qz",
        "trainer.project=xr1_robodojo_reproduction",
        f"trainer.exp_name=RoboDojo-all-arx_x5-ee-{seed}",
        f"trainer.default_root_dir={root / 'runs' / ('seed-' + str(seed))}",
        f"trainer.seed={seed}",
        "trainer.num_nodes=1",
        "trainer.max_steps=60000",
        "trainer.save_interval=20000",
        f"trainer.accumulate_grad_batches={256 // (8 * gpus)}",
        "trainer.enable_progress_bar=false",
        f"model.params.pretrained={root / 'assets/xiaomi/model_states.pt'}",
        "model.params.model.async_train=true",
        f"hydra.run.dir={root / 'runs' / ('seed-' + str(seed)) / 'hydra'}",
    ]


def prepare_environment(root: Path, base_python: Path) -> Path:
    python = root / "environment/bin/python"
    if not python.exists():
        subprocess.run([str(base_python), "-m", "venv", str(root / "environment")], check=True)
        site = subprocess.check_output(
            [str(base_python), "-c", "import sysconfig;print(sysconfig.get_path('purelib'))"], text=True
        ).strip()
        own_site = subprocess.check_output(
            [str(python), "-c", "import sysconfig;print(sysconfig.get_path('purelib'))"], text=True
        ).strip()
        # Reuse the validated Torch/FlashAttention binaries without modifying their environment.
        (Path(own_site) / "qz_shared_model.pth").write_text(site + "\n")
    env = clean_env()
    env.update(DS_BUILD_OPS="0", MAX_JOBS="2")
    subprocess.run(
        [str(python), "-m", "pip", "install", "wheel", "ninja", "packaging", "py-cpuinfo"], env=env, check=True
    )
    subprocess.run(
        [str(python), "-m", "pip", "install", "--no-build-isolation", "-r",
         str(xr1(root) / "assets/requirements.txt"), "imageio", "imageio-ffmpeg", "pytest",
         "opencv-python-headless==5.0.0.93"], env=env, check=True
    )
    # A shared distribution can be marked installed while its cv2 files are GUI-only.
    subprocess.run(
        [str(python), "-m", "pip", "install", "--ignore-installed", "--no-deps",
         "opencv-python-headless==5.0.0.93"], env=env, check=True
    )
    subprocess.run(
        [str(python), "-c", "import cv2,sys; from pathlib import Path; "
         "assert Path(cv2.__file__).is_relative_to(Path(sys.prefix)); "
         "print('ISOLATED_OPENCV_PASS',cv2.__version__,cv2.__file__)"], env=env, check=True
    )
    return python


def retry(operation, attempts: int = 6):
    for attempt in range(attempts):
        try:
            return operation()
        except Exception as error:
            if attempt + 1 == attempts:
                raise
            print(f"Retry {attempt + 1}/{attempts}: {type(error).__name__}: {error}", flush=True)
            time.sleep(min(60 * (attempt + 1), 300))


def data_manifest(root: Path) -> list[dict]:
    from huggingface_hub import HfApi

    target = root / "deployment/data-manifest.json"
    if target.exists():
        saved = json.loads(target.read_text())
        if saved["revision"] != DATA_REVISION or saved["repo_id"] != DATA_REPO:
            raise ValueError("Dataset manifest revision mismatch")
        return saved["files"]

    def discover():
        files = []
        for entry in HfApi().list_repo_tree(DATA_REPO, "data/RoboDojo", recursive=True,
                                           repo_type="dataset", revision=DATA_REVISION):
            if entry.path.endswith(".hdf5") and "/arx_x5/data/episode_" in entry.path:
                files.append(dict(path=entry.path, bytes=entry.size, sha256=entry.lfs.sha256))
        if not files:
            raise ValueError("No official arx_x5 HDF5 episodes found")
        return sorted(files, key=lambda item: item["path"])

    files = retry(discover)
    dump(target, dict(repo_id=DATA_REPO, revision=DATA_REVISION, files=files))
    return files


def mirror_revision(plan: dict, kind: str, data_files: int) -> str | None:
    if kind == "dataset":
        mirror = plan.get("data_mirror")
        expected = {"source": "modelscope", "revision": MODELSCOPE_DATA_REVISION,
                    "verified_hf_files": data_files}
    else:
        mirror = plan.get("model_mirror")
        expected = {"source": "modelscope", "revision": MODELSCOPE_MODEL_REVISION,
                    "verified_hf_sha256": MODEL_SHA256}
    if mirror is None:
        return None
    if mirror != expected:
        raise ValueError("ModelScope mirror must match the pinned Hugging Face LFS objects")
    return mirror["revision"]


def aria2_entry(item: dict, repo: str, kind: str, revision: str, destination: Path) -> str:
    prefix = "datasets/" if kind == "dataset" else ""
    target = (destination / item["path"]).resolve()
    url = f"https://modelscope.cn/{prefix}{repo}/resolve/{revision}/{item['path']}?download={uuid.uuid4().hex}"
    return (f"{url}\n  dir={target.parent}\n  out={target.name}\n"
            f"  checksum=sha-256={item['sha256']}\n")


def aria2_rpc(port: int, method: str, params: list | None = None):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/jsonrpc",
        json.dumps(dict(jsonrpc="2.0", id="xr1-preparation", method="aria2." + method,
                        params=params or [])).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=30) as response:
        result = json.load(response)
    if "error" in result:
        raise RuntimeError(f"aria2 RPC {method}: {result['error']}")
    return result["result"]


def download_deadline(hours: float) -> float | None:
    if hours < 0:
        raise ValueError("Download time limit cannot be negative; use 0 for no total time limit")
    return time.monotonic() + hours * 3600 if hours else None


def download_aria2(root: Path, tasks: list, workers: int, mirrors: dict) -> None:
    binary = shutil.which("aria2c")
    if not binary or not all(mirrors.values()):
        raise RuntimeError("aria2 backend requires aria2c and both verified ModelScope mirrors")
    entries = []
    known = {}
    targets = {}
    total_bytes = sum(task[0]["bytes"] for task in tasks)
    for item, repo, kind, _, destination in tasks:
        target = (destination / item["path"]).resolve()
        targets[str(target)] = item
        marker = root / "deployment/verified" / (item["sha256"] + ".json")
        if marker.exists() and target.exists() and target.stat().st_size == item["bytes"]:
            cached = json.loads(marker.read_text())
            if cached.get("mtime_ns") == target.stat().st_mtime_ns:
                known[str(target)] = item
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".partial")
        if partial.exists():
            if target.exists():
                raise ValueError(f"Both legacy partial and aria2 target exist: {target}")
            partial.replace(target)
        entries.append(aria2_entry(item, repo, kind, mirrors[kind], destination))
    initial_bytes = sum(item["bytes"] for item in known.values())
    if not entries:
        return
    input_file = root / "deployment/aria2-input.txt"
    input_file.write_text("\n".join(entries))
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        port = available.getsockname()[1]
    command = [binary, "--input-file=" + str(input_file), "--continue=true", "--always-resume=true",
               "--check-integrity=true", "--auto-file-renaming=false", "--allow-overwrite=true",
               "--file-allocation=none", "--disk-cache=64M", "--max-tries=6", "--retry-wait=10",
               "--timeout=120", "--connect-timeout=30", "--lowest-speed-limit=0", "--split=16",
               "--max-connection-per-server=16", "--min-split-size=4M",
               f"--max-concurrent-downloads={workers}", "--max-download-result=4000",
               "--enable-rpc=true", "--rpc-listen-all=false", f"--rpc-listen-port={port}",
               "--show-console-readout=false", "--download-result=hide",
               "--summary-interval=0", "--console-log-level=warn", "--enable-color=false"]
    checking = {}
    scheduled = set()

    def verify(target_string):
        target = Path(target_string)
        item = targets[target_string]
        if target.stat().st_size != item["bytes"] or sha(target) != item["sha256"]:
            raise ValueError(f"Downloaded file hash mismatch: {target}")
        dump(root / "deployment/verified" / (item["sha256"] + ".json"),
             dict(path=target_string, sha256=item["sha256"], mtime_ns=target.stat().st_mtime_ns))
        return target_string, item

    with (root / "deployment/aria2.log").open("a") as log, ThreadPoolExecutor(max_workers=4) as pool:
        process = subprocess.Popen(command, env=clean_env(), stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT)
        dump(root / "deployment/aria2-pid.json", dict(pid=process.pid, rpc_port=port, command=command))
        timeout_hours = float(root_plan(root).get("download_timeout_hours", 20))
        deadline = download_deadline(timeout_hours)
        try:
            for _ in range(60):
                try:
                    aria2_rpc(port, "getGlobalStat")
                    break
                except OSError:
                    if process.poll() is not None:
                        raise RuntimeError(f"aria2 exited at startup: {process.returncode}")
                    time.sleep(1)
            else:
                raise TimeoutError("aria2 RPC startup timed out")
            while len(known) < len(tasks):
                conversion_pid = root / "deployment/conversion-pid.json"
                if conversion_pid.exists() and not (root / "deployment/conversion-ready.json").exists():
                    pid = json.loads(conversion_pid.read_text())["pid"]
                    command_line = Path(f"/proc/{pid}/cmdline")
                    if not command_line.exists() or not command_line.read_bytes():
                        raise RuntimeError("Conversion process exited before readiness; inspect conversion.log")
                if process.poll() is not None:
                    raise RuntimeError(f"aria2 exited before verification: {process.returncode}")
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(f"aria2 exceeded the {timeout_hours:g}-hour download budget")
                keys = ["gid", "status", "completedLength", "totalLength", "files", "errorCode"]
                active = aria2_rpc(port, "tellActive", [keys])
                stopped = aria2_rpc(port, "tellStopped", [0, 4000, keys])
                global_stat = aria2_rpc(port, "getGlobalStat")
                for result in stopped:
                    if result["status"] == "error":
                        raise RuntimeError(f"aria2 transfer failed: code={result.get('errorCode')} gid={result['gid']}")
                    if result["status"] != "complete":
                        continue
                    target = result["files"][0]["path"]
                    if target not in known and target not in scheduled:
                        checking[pool.submit(verify, target)] = target
                        scheduled.add(target)
                for future in list(checking):
                    if future.done():
                        target, item = future.result()
                        known[target] = item
                        del checking[future]
                done_bytes = sum(item["bytes"] for item in known.values())
                transferred = initial_bytes + sum(int(r["completedLength"]) for r in active + stopped)
                state(root, "downloading", backend="aria2", files_done=len(known), files_total=len(tasks),
                      data_files_done=sum(item["path"] != "model_states.pt" for item in known.values()),
                      data_files_total=sum(task[2] == "dataset" for task in tasks), bytes_done=done_bytes,
                      bytes_partial=max(0, transferred - done_bytes), bytes_total=total_bytes,
                      download_speed_bytes=int(global_stat["downloadSpeed"]),
                      download_timeout_hours=timeout_hours,
                      active_files=int(global_stat["numActive"]), pending_files=int(global_stat["numWaiting"]))
                time.sleep(30)
        finally:
            process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def finish_downloads(root: Path, data_files: int) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download("Qwen/Qwen3-VL-4B-Instruct", revision=root_plan(root)["qwen_revision"],
                      allow_patterns=["*.json", "*.txt", "*.jinja"], local_files_only=True)
    dump(root / "deployment/downloads-ready.json", dict(
        data_revision=DATA_REVISION, data_files=data_files, model_repo=MODEL_REPO,
        model_revision=MODEL_REVISION, model_sha256=MODEL_SHA256))


def download_assets(root: Path, workers: int, dataset_only: bool = False) -> None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.file_download import http_get

    state(root, "discovering_data")
    files = data_manifest(root)
    plan = root_plan(root)
    mirrors = {kind: mirror_revision(plan, kind, len(files)) for kind in ("dataset", "model")}
    model = dict(path="model_states.pt", bytes=MODEL_BYTES, sha256=MODEL_SHA256)
    tasks = [(item, DATA_REPO, "dataset", DATA_REVISION, root / "raw") for item in files]
    if not dataset_only:
        tasks.insert(0, (model, MODEL_REPO, "model", MODEL_REVISION, root / "assets/xiaomi"))
    if plan.get("download_backend") == "aria2":
        download_aria2(root, tasks, workers, mirrors)
        if dataset_only:
            dump(root / "deployment/dataset-downloads-ready.json", dict(
                data_repo=DATA_REPO, data_revision=DATA_REVISION, data_files=len(files),
                bytes=sum(item["bytes"] for item in files), dataset_only=True))
        else:
            finish_downloads(root, len(files))
        return

    def download(task):
        item, repo, kind, revision, destination = task
        target = (destination / item["path"]).resolve()
        marker = root / "deployment/verified" / (item["sha256"] + ".json")
        if marker.exists() and target.exists() and target.stat().st_size == item["bytes"]:
            cached = json.loads(marker.read_text())
            if cached.get("mtime_ns") == target.stat().st_mtime_ns:
                return item
        if mirrors[kind]:
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(target.suffix + ".partial")

            def fetch_mirror():
                prefix = "datasets/" if kind == "dataset" else ""
                url = (f"https://modelscope.cn/{prefix}{repo}/resolve/"
                       f"{mirrors[kind]}/{item['path']}?download={uuid.uuid4().hex}")
                if partial.exists() and partial.stat().st_size > item["bytes"]:
                    raise ValueError(f"Oversized partial download: {partial}")
                if partial.exists() and partial.stat().st_size == item["bytes"]:
                    return
                with partial.open("ab") as handle:
                    http_get(url, handle, resume_size=handle.tell(), expected_size=item["bytes"])

            if not target.exists() or target.stat().st_size != item["bytes"]:
                retry(fetch_mirror)
                partial.replace(target)
        else:
            retry(lambda: hf_hub_download(repo, item["path"], repo_type=kind, revision=revision,
                                          local_dir=str(destination)))
        if target.stat().st_size != item["bytes"] or sha(target) != item["sha256"]:
            raise ValueError(f"Downloaded file hash mismatch: {target}")
        dump(marker, dict(path=str(target), sha256=item["sha256"], mtime_ns=target.stat().st_mtime_ns))
        return item

    total_bytes = sum(item[0]["bytes"] for item in tasks)
    done_bytes = 0
    done_count = 0
    dataset_count = 0
    state(root, "downloading", files_done=0, files_total=len(tasks), bytes_done=0, bytes_total=total_bytes)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(download, task) for task in tasks}
        try:
            while pending:
                completed, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for future in completed:
                    item = future.result()
                    done_count += 1
                    done_bytes += item["bytes"]
                    dataset_count += int(item["path"] != "model_states.pt")
                partial_bytes = sum(p.stat().st_size for directory in (root / "raw", root / "assets")
                                    for p in directory.rglob("*.partial") if p.is_file())
                state(root, "downloading", files_done=done_count, files_total=len(tasks),
                      data_files_done=dataset_count, data_files_total=len(files), bytes_done=done_bytes,
                      bytes_partial=partial_bytes, bytes_total=total_bytes)
        except BaseException as error:
            for future in pending:
                future.cancel()
            state(root, "failed", error=f"{type(error).__name__}: {error}")
            raise

    if dataset_only:
        dump(root / "deployment/dataset-downloads-ready.json", dict(
            data_repo=DATA_REPO, data_revision=DATA_REVISION, data_files=len(files),
            bytes=sum(item["bytes"] for item in files), dataset_only=True))
    else:
        finish_downloads(root, len(files))


def download_dataset(root: Path, workers: int) -> None:
    verify_source(root)
    for key in (*PROXIES, "PIP_CONSTRAINT", "PIP_BUILD_CONSTRAINT"):
        os.environ.pop(key, None)
    os.environ.update(clean_env())
    destination = (root / "raw/data/RoboDojo").resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        download_assets(root, workers, dataset_only=True)
        ready = json.loads((root / "deployment/dataset-downloads-ready.json").read_text())
        ready.update(dataset_root=str(destination))
        dump(destination / ".download-complete.json",
             dict(ready, checked_at=datetime.now(timezone.utc).isoformat()))
        state(root, "dataset_download_complete", **ready)


def root_plan(root: Path) -> dict:
    return json.loads((root / "deployment/training-plan.json").read_text())


def mounted_manifest(root: Path) -> list[dict]:
    plan = root_plan(root)
    source = Path(plan["mounted_dataset"])
    if plan["data_reference"] != "modelscope:" + MODELSCOPE_DATA_REVISION:
        raise ValueError("Expected the verified ModelScope dataset revision")
    files = [{"path": str(p.relative_to(source)), "bytes": p.stat().st_size,
              "mtime_ns": p.stat().st_mtime_ns}
             for p in sorted(source.glob("*/arx_x5/data/episode_*.hdf5"))]
    if len(files) != 3500:
        raise ValueError(f"Expected 3500 mounted simulation episodes, found {len(files)}")
    target = root / "deployment/mounted-data-manifest.json"
    manifest = {"source": str(source), "reference": plan["data_reference"], "files": files,
                "verification": "Mounted inventory; prior ModelScope size comparison and sampled hashes"}
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise ValueError("Mounted dataset inventory changed after preparation")
    dump(target, manifest)
    return files


def convert_available(root: Path, workers: int) -> None:
    sys.path.insert(0, str(xr1(root) / "scripts"))
    import process_data as converter

    plan = root_plan(root) if (root / "deployment/training-plan.json").exists() else {}
    mounted = "mounted_dataset" in plan
    files = mounted_manifest(root) if mounted else data_manifest(root)
    destination = root / "converted/RoboDojo-all-arx_x5-ee"
    matrix = converter.eef_reframe_p("RoboDojo", "arx_x5")
    done = set()
    scheduled = set()
    pending = {}
    deadline = time.monotonic() + 21 * 3600
    jobs = []
    for index, item in enumerate(files):
        path = Path(plan["mounted_dataset"]) / item["path"] if mounted else root / "raw" / item["path"]
        task = Path(item["path"]).parts[0 if mounted else 2]
        jobs.append(converter.Job(src_hdf5=path, task_name=task,
                                  src_episode_index=int(path.stem.removeprefix("episode_")), global_index=index))
        marker_key = hashlib.sha256(item["path"].encode()).hexdigest() if mounted else item["sha256"]
        marker = root / "deployment/converted" / (marker_key + ".json")
        if marker.exists():
            cached = json.loads(marker.read_text())
            output = jobs[-1].dst_json(destination)
            if (cached.get("index") == index and output.exists() and
                    cached.get("json_sha256") == sha(output) and
                    all(jobs[-1].dst_video(destination, camera).exists() for camera, _ in converter.CAM_MAP)):
                done.add(index)
    last_report = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(done) < len(files):
            if time.monotonic() > deadline:
                raise TimeoutError("Conversion exceeded the 21-hour preparation budget")
            for index, item in enumerate(files):
                if len(pending) >= workers * 2:
                    break
                if index in done or index in scheduled:
                    continue
                source = jobs[index].src_hdf5
                if mounted:
                    cached = item
                else:
                    marker = root / "deployment/verified" / (item["sha256"] + ".json")
                    if not marker.exists() or not source.exists():
                        continue
                    cached = json.loads(marker.read_text())
                if source.stat().st_size != item["bytes"] or cached.get("mtime_ns") != source.stat().st_mtime_ns:
                    raise ValueError(f"Verified source changed before conversion: {source}")
                pending[pool.submit(converter.convert_one, jobs[index], destination, None, matrix)] = index
                scheduled.add(index)
            if pending:
                completed, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                for future in completed:
                    expected = pending.pop(future)
                    index, frames, error = future.result()
                    if index != expected or error or frames <= 0:
                        raise RuntimeError(f"Conversion failed at episode {expected}: {error}")
                    item = files[index]
                    marker_key = hashlib.sha256(item["path"].encode()).hexdigest() if mounted else item["sha256"]
                    provenance = dict(mounted_source=item) if mounted else dict(raw_sha256=item["sha256"])
                    dump(root / "deployment/converted" / (marker_key + ".json"),
                         dict(index=index, frames=frames, **provenance,
                              json_sha256=sha(jobs[index].dst_json(destination))))
                    done.add(index)
            else:
                time.sleep(5)
            if time.monotonic() - last_report >= 30:
                record = dict(checked_at=datetime.now(timezone.utc).isoformat(), converted=len(done),
                              total=len(files), active=len(pending), stable_manifest_order=True)
                dump(root / "deployment/conversion-state.json", record)
                print("CONVERSION_PROGRESS", json.dumps(record), flush=True)
                last_report = time.monotonic()
    dump(root / "deployment/conversion-ready.json", dict(
        episodes=len(files), data_revision=MODELSCOPE_DATA_REVISION if mounted else DATA_REVISION))


def prepare_mounted(root: Path, base_python: Path, conversion_workers: int) -> None:
    verify_source(root)
    plan = root_plan(root)
    source = Path(plan["mounted_dataset"])
    if not os.statvfs(source).f_flag & os.ST_RDONLY:
        raise ValueError("Expected the read-only public dataset mount")
    files = mounted_manifest(root)
    base = Path(plan["pretrained_directory"])
    marker = json.loads((base / ".base-checkpoint-ready.json").read_text())
    if marker["initialization"] != "original_pretrained_not_robodojo_finetuned":
        raise ValueError("Expected verified original pretrained checkpoint")
    for record in marker["files"]:
        path = base / record["item"]["path"]
        stat = path.stat()
        if stat.st_size != record["item"]["bytes"] or stat.st_mtime_ns != record["mtime_ns"]:
            raise ValueError(f"Verified checkpoint file changed: {path}")
    for key in (*PROXIES, "PIP_CONSTRAINT", "PIP_BUILD_CONSTRAINT"):
        os.environ.pop(key, None)
    os.environ.update(clean_env())
    os.environ.update(PIP_INDEX_URL="http://nexus.sii.shaipower.online/repository/pypi/simple",
                      PIP_TRUSTED_HOST="nexus.sii.shaipower.online", PIP_PROGRESS_BAR="off")
    state(root, "preparing_environment", mounted_source=str(source), episodes=len(files))
    python = prepare_environment(root, base_python)
    cache = root / "cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct"
    snapshot = cache / "snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if not snapshot.exists():
        snapshot.symlink_to(base / "qwen3-vl-4b-instruct", target_is_directory=True)
    (cache / "refs").mkdir(exist_ok=True)
    (cache / "refs/main").write_text(snapshot.name)
    os.environ.update(HF_HOME=str(root / "cache/huggingface"), HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    state(root, "converting_data", episodes=len(files), destination=str((root / "converted").resolve()))
    conversion_env = clean_env()
    conversion_env.update(PYTHONPATH=str(root / "RoboDojo"), CUDA_VISIBLE_DEVICES="")
    subprocess.run([str(python), "-u", str(root / "scripts/xr1_qz_training.py"), "convert", "--root", str(root),
                    "--conversion-workers", str(conversion_workers)], env=conversion_env, check=True)
    reference = json.loads((root / "deployment/official-config.json").read_text())
    reference["data"]["params"]["train_datasets"]["paths"] = [
        str(root / "converted/RoboDojo-all-arx_x5-ee/data")]
    target = xr1(root) / "configs/data/robodojo_official_qz.yaml"
    target.write_text("# @package _global_\n" + json.dumps({"data": reference["data"]}, indent=2) + "\n")
    env = clean_env()
    env.update(PYTHONPATH=str(xr1(root)) + os.pathsep + str(root / "RoboDojo"),
               HF_HOME=str(root / "cache/huggingface"), HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    probe = """import json,torch
from pathlib import Path
from mibot.data.collate.custom_collate import CustomCollate
from mibot.data.datasets.json_dataset import JsonDataset
cfg=json.loads(Path('configs/data/robodojo_official_qz.yaml').read_text().split('\\n',1)[1])
cfg['data']['params']['max_steps']=1
dataset=JsonDataset(cfg['data']['params'])
batch=CustomCollate()([dataset[0]])
assert batch['input_ids'].numel()>0
checkpoint=torch.load(MODEL_PATH,map_location='cpu',mmap=True,weights_only=False)
assert 'module' in checkpoint and len(checkpoint['module'])>100
assert all(key.startswith('model.') for key in checkpoint['module'])
print('XR1_TRAINING_CPU_PREFLIGHT_PASS',len(dataset.files),len(checkpoint['module']),flush=True)
""".replace("MODEL_PATH", repr(str(base / "model_states.pt")))
    subprocess.run([str(python), "-c", probe], cwd=xr1(root), env=env, check=True)
    subprocess.run([str(python), "-m", "pytest", "tests", "-q"], cwd=xr1(root), env=env, check=True)
    ready = dict(model_repo=MODEL_REPO, model_sha256=MODEL_SHA256, data_revision=MODELSCOPE_DATA_REVISION,
                 episodes=len(files), data_config_sha256=sha(target),
                 mounted_manifest_sha256=sha(root / "deployment/mounted-data-manifest.json"),
                 source_manifest_sha256=sha(root / "deployment/source-manifest.json"))
    dump(root / "deployment/assets-ready.json", ready)
    state(root, "ready", **ready)


def prepare(root: Path, base_python: Path, workers: int, conversion_workers: int = 8) -> None:
    verify_source(root)
    os.environ.update(clean_env())
    for key in (*PROXIES, "PIP_CONSTRAINT", "PIP_BUILD_CONSTRAINT"):
        os.environ.pop(key, None)
    os.environ.update(HF_HOME=str(root / "cache/huggingface"), HF_HUB_DISABLE_XET="1",
                      HF_HUB_DOWNLOAD_TIMEOUT="300", HF_HUB_ETAG_TIMEOUT="60")
    python = prepare_environment(root, base_python)
    env = clean_env()
    env.update(HF_HOME=str(root / "cache/huggingface"), HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=str(root / "RoboDojo"))
    converted = root / "converted/RoboDojo-all-arx_x5-ee"
    with (root / "deployment/conversion.log").open("a") as log:
        conversion = subprocess.Popen([str(python), "-u", str(root / "scripts/xr1_qz_training.py"),
                                       "convert", "--root", str(root), "--conversion-workers",
                                       str(conversion_workers)], env=env, stdout=log, stderr=subprocess.STDOUT)
        dump(root / "deployment/conversion-pid.json", dict(pid=conversion.pid))
        try:
            download_assets(root, workers)
            state(root, "converting_data")
            if conversion.wait() != 0:
                raise RuntimeError("Conversion process failed; inspect deployment/conversion.log")
        finally:
            if conversion.poll() is None:
                conversion.terminate()
                conversion.wait(timeout=60)
    raw_count = len(data_manifest(root))
    jsons = sorted((converted / "data").glob("chunk-*/episode_*.json"))
    if len(jsons) != raw_count:
        raise ValueError(f"Conversion incomplete: {len(jsons)} != {raw_count}")
    reference = json.loads((root / "deployment/official-config.json").read_text())
    dataset = reference["data"]["params"]["train_datasets"]
    dataset["paths"] = [str(converted / "data")]
    # JSON is valid YAML. Preserve the released checkpoint's normalization exactly.
    target = xr1(root) / "configs/data/robodojo_official_qz.yaml"
    target.write_text("# @package _global_\n" + json.dumps({"data": reference["data"]}, indent=2) + "\n")
    probe = """import json, torch
from pathlib import Path
from mibot.data.collate.custom_collate import CustomCollate
from mibot.data.datasets.json_dataset import JsonDataset
from mibot.models import MIMODEL
cfg=json.loads(Path('configs/data/robodojo_official_qz.yaml').read_text().split('\\n',1)[1])
cfg['data']['params']['max_steps']=1
dataset=JsonDataset(cfg['data']['params'])
batch=CustomCollate()([dataset[0]])
assert batch['input_ids'].numel()>0
checkpoint=torch.load(MODEL_PATH,map_location='cpu',mmap=True,weights_only=False)
assert 'module' in checkpoint and len(checkpoint['module'])>100
assert all(key.startswith('model.') for key in checkpoint['module'])
print('XR1_TRAINING_CPU_PREFLIGHT_PASS', len(dataset.files), len(checkpoint['module']), flush=True)
""".replace("MODEL_PATH", repr(str(root / "assets/xiaomi/model_states.pt")))
    env["PYTHONPATH"] = str(xr1(root)) + os.pathsep + str(root / "RoboDojo")
    subprocess.run([str(python), "-c", probe], cwd=xr1(root), env=env, check=True)
    subprocess.run([str(python), "-m", "pytest", "tests", "-q"], cwd=xr1(root), env=env, check=True)
    ready = dict(model_repo=MODEL_REPO, model_revision=MODEL_REVISION, model_sha256=MODEL_SHA256,
                 data_revision=DATA_REVISION, episodes=len(jsons), data_config_sha256=sha(target),
                 source_manifest_sha256=sha(root / "deployment/source-manifest.json"))
    dump(root / "deployment/assets-ready.json", ready)
    state(root, "ready", **ready)


def train(root: Path, seed: int, gpus: int) -> None:
    ready = json.loads((root / "deployment/assets-ready.json").read_text())
    if ready["model_repo"] != MODEL_REPO or ready["model_sha256"] != MODEL_SHA256:
        raise ValueError("Training must start from Xiaomi's original pretrained weights")
    verify_source(root)
    if sha(root / "assets/xiaomi/model_states.pt") != MODEL_SHA256:
        raise ValueError("Pretrained checkpoint hash mismatch")
    if sha(xr1(root) / "configs/data/robodojo_official_qz.yaml") != ready["data_config_sha256"]:
        raise ValueError("Training data config changed after preflight")
    python = root / "environment/bin/python"
    env = clean_env()
    env.update(HF_HOME=str(root / "cache/huggingface"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONPATH=str(xr1(root)) + os.pathsep + str(root / "RoboDojo"),
               CUDA_VISIBLE_DEVICES=",".join(map(str, range(gpus))), MAX_LENGTH="20000",
               WANDB_DIR=str(root / "runs" / f"seed-{seed}"), MAX_JOBS="4",
               TORCH_EXTENSIONS_DIR=str(root / "extensions" / f"seed-{seed}"))
    output = root / "runs" / f"seed-{seed}"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".writer.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run([str(python), "-c", "import torch; "
                        f"assert torch.cuda.device_count()=={gpus}; "
                        "print([(torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i).total_memory) "
                        "for i in range(torch.cuda.device_count())]); "
                        "print(torch.ones(1,device='cuda').item())"], env=env, check=True)
        subprocess.run(["nvidia-smi"], env=env, check=True)
        command = [str(python), "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                   f"--nproc_per_node={gpus}", "tools/train.py", *training_overrides(root, seed, gpus)]
        dump(output / "launch.json", dict(seed=seed, command=command, assets=ready,
                                         effective_batch=256, pretrained=MODEL_REPO))
        subprocess.run(command, cwd=xr1(root), env=env, check=True)
        dump(output / "completed.json", dict(seed=seed, max_steps=60000))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("download", "prepare", "prepare-mounted", "convert", "train", "plan"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base-python", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--conversion-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", type=int, default=8)
    args = parser.parse_args()
    if args.operation == "plan":
        print(json.dumps(training_overrides(args.root, args.seed, args.gpus), indent=2))
    elif args.operation == "train":
        train(args.root, args.seed, args.gpus)
    elif args.operation == "convert":
        convert_available(args.root, args.conversion_workers)
    elif args.operation == "download":
        try:
            download_dataset(args.root, args.workers)
        except BaseException as error:
            state(args.root, "failed", error=f"{type(error).__name__}: {error}")
            raise
    else:
        if args.base_python is None:
            parser.error("prepare requires --base-python")
        try:
            if args.operation == "prepare-mounted":
                prepare_mounted(args.root, args.base_python, args.conversion_workers)
            else:
                prepare(args.root, args.base_python, args.workers, args.conversion_workers)
        except BaseException as error:
            state(args.root, "failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    main()
