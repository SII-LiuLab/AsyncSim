#!/usr/bin/env python3
"""QZ-only CUDA and official Kit camera gate, without loading any policy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from qz_startup import isolate_kit, run_logged_probe

BASE = Path("/inspire/hdd3/project/agent-driven-world-model/ky26325")
VALIDATED_DRIVERS = {"570.124.06", "570.195.03"}


def select_icd(candidates: list[Path]) -> tuple[Path, dict]:
    for path in candidates:
        try:
            data = json.loads(path.read_text())
            icd = data["ICD"]
            library = icd.get("library_path")
            if (
                isinstance(library, str)
                and "nvidia" in library.lower()
                and isinstance(icd.get("api_version"), str)
                and data.get("file_format_version")
            ):
                return path, data
        except (OSError, ValueError, KeyError, TypeError):
            continue
    raise RuntimeError("No valid host-provided NVIDIA Vulkan ICD")


def require_probe(returncode: int, log: str, marker: str) -> dict:
    records = []
    for line in log.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("event") == marker:
            records.append(record)
    if returncode != 0 or len(records) != 1:
        raise RuntimeError(f"Probe failed: {marker}, exit={returncode}")
    return records[0]


def cuda_probe(expected: int) -> None:
    import torch

    if torch.cuda.device_count() != expected:
        raise RuntimeError(f"Expected {expected} CUDA devices, found {torch.cuda.device_count()}")
    for index in range(expected):
        value = torch.arange(16, device=f"cuda:{index}").sum()
        torch.cuda.synchronize(index)
        if value.cpu().item() != 120:
            raise RuntimeError(f"CUDA allocation/readback failed on GPU{index}")
    print(
        json.dumps(
            {
                "event": "node_cuda_passed",
                "gpu_count": expected,
                "torch_version": torch.__version__,
                "torch_cuda": torch.version.cuda,
            }
        ),
        flush=True,
    )


def camera_probe(output: Path) -> None:
    sys.path.insert(0, str(BASE / "official_rebuild_20261010/RoboDojo"))
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(
        [
            "--headless",
            "--enable_cameras",
            "--device",
            "cuda:0",
            "--kit_args",
            "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false",
        ]
    )
    isolate_kit(args)
    add_zero_delay_kit_args(args)
    app = AppLauncher(args).app
    try:
        import numpy as np
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdGeom

        context = omni.usd.get_context()
        context.new_stage()
        UsdGeom.Cube.Define(context.get_stage(), "/World/NodeProbeCube")
        camera = rep.create.camera(position=(5, 5, 5), look_at=(0, 0, 0))
        rep.create.light(light_type="dome", intensity=1000)
        product = rep.create.render_product(camera, (128, 128))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            app.update()
            try:
                pixels = np.asarray(rgb.get_data())
                if pixels.shape[:2] != (128, 128) or pixels.ndim != 3 or pixels.shape[2] < 3:
                    continue
                variation = float(np.std(pixels[:, :, :3]))
                if not np.isfinite(variation) or variation <= 2:
                    continue
                np.save(output / "camera-frame.npy", pixels)
                print(
                    json.dumps({"event": "node_camera_passed", "shape": list(pixels.shape), "pixel_std": variation}),
                    flush=True,
                )
                return
            except (TypeError, ValueError, RuntimeError):
                continue
        raise RuntimeError("Official Kit RGB did not produce a nonblank 128x128 frame")
    finally:
        app.close()


def gate(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "passed": False,
        "hostname": socket.gethostname(),
        "wall_time": time.time(),
        "expected_gpus": args.expected_gpus,
        "image": args.image,
    }
    try:
        rows = list(
            csv.reader(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,name,uuid,memory.total,driver_version",
                        "--format=csv,noheader",
                    ],
                    text=True,
                    timeout=30,
                ).splitlines()
            )
        )
        report["gpus"] = [
            dict(
                zip(("index", "name", "uuid", "memory_total", "driver"), (value.strip() for value in row), strict=True)
            )
            for row in rows
        ]
        if len(rows) != args.expected_gpus or any(row[-1].strip() not in VALIDATED_DRIVERS for row in rows):
            raise RuntimeError("Node GPU count or host driver is not validated for the prepared Isaac image")
        report["kernel_driver"] = Path("/proc/driver/nvidia/version").read_text()
        candidates = []
        for key in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"):
            candidates.extend(Path(value) for value in os.environ.get(key, "").split(os.pathsep) if value)
        for folder in ("/etc/vulkan/icd.d", "/usr/share/vulkan/icd.d", "/usr/local/share/vulkan/icd.d"):
            candidates.extend(sorted(Path(folder).glob("*.json")))
        path, manifest = select_icd(candidates)
        report["icd"] = {
            "path": str(path),
            "metadata": manifest,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        env = os.environ.copy()
        env.update(VK_DRIVER_FILES=str(path), VK_ICD_FILENAMES=str(path), PYTHONUNBUFFERED="1")
        for mode, marker in (("cuda", "node_cuda_passed"), ("camera", "node_camera_passed")):
            if mode == "camera":
                env["CUDA_VISIBLE_DEVICES"] = "0"
            log = output / f"{mode}.log"
            result = run_logged_probe(
                    [
                        str(args.sim_python),
                        str(Path(__file__).resolve()),
                        "--probe",
                        mode,
                        "--expected-gpus",
                        str(args.expected_gpus),
                        "--output",
                        str(output),
                    ],
                    env=env,
                    cwd=Path(__file__).resolve().parents[1], log=log,
                    timeout=1800 if mode == "camera" else 300,
                )
            report[mode + '_startup'] = {k: v for k, v in result.items() if k != 'stdout'}
            if result['timed_out']:
                raise RuntimeError(f'{mode} probe cold-start timeout; see {log}')
            report[mode] = require_probe(result['returncode'], result['stdout'], marker)
        report["passed"] = True
    except Exception as error:
        report["error"] = repr(error)
        raise
    finally:
        (output / "node-gate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"event": "node_gate_passed", "record": str(output / "node-gate.json")}), flush=True)


def main() -> None:
    if not Path(__file__).resolve().is_relative_to(BASE):
        raise RuntimeError("GPU node probes are restricted to QZ")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-python", type=Path)
    parser.add_argument("--expected-gpus", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", default="pytorch25.06-py3-robodojo-eval:v2-20261010")
    parser.add_argument("--probe", choices=("cuda", "camera"))
    args = parser.parse_args()
    if args.probe == "cuda":
        cuda_probe(args.expected_gpus)
    elif args.probe == "camera":
        camera_probe(args.output)
    elif args.sim_python is None:
        parser.error("--sim-python is required for the node gate")
    else:
        gate(args)


if __name__ == "__main__":
    main()
