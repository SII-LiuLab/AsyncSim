#!/usr/bin/env python3
"""Supervise existing Pi05 services and AsyncSim CLI over an immutable task plan."""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

import yaml
from eval_layout_progress import save_skips, skipped_record, task_outcome
from eval_process_watchdog import ControlProgressWatchdog, EvaluationStalled

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "RoboDojo-sim-arx_x5-joint-0/59999"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def event(name: str, **values: object) -> None:
    print(json.dumps({"event": name, "wall_time": time.time(), **values}), flush=True)


def batches(episodes: list[dict], width: int) -> list[list[dict]]:
    """Keep reset datasets homogeneous and duplicate layout IDs in separate batches."""
    result: list[list[dict]] = []
    for seed in sorted({episode["eval_seed"] for episode in episodes}):
        current: list[dict] = []
        for episode in sorted((e for e in episodes if e["eval_seed"] == seed), key=lambda e: e["trial"]):
            if len(current) == width or episode["layout_id"] in {e["layout_id"] for e in current}:
                result.append(current)
                current = []
            current.append(episode)
        if current:
            result.append(current)
    return result


def select_episodes(task_plan: dict, limit: int, trial_ids: list[int] | None) -> list[dict]:
    """小规模试验只选择冻结计划中的原始 trial，不生成或替换布局。"""
    if trial_ids is None:
        return task_plan["episodes"][:limit]
    selected = [episode for episode in task_plan["episodes"] if episode["trial"] in trial_ids]
    if len(selected) != len(trial_ids) or len(selected) > limit:
        raise ValueError("Every selected trial must exist in the frozen plan and fit within episodes")
    return selected


def step_limit(task: str) -> int:
    source = ROOT / "RoboDojo/task/RoboDojo/tasks" / f"{task}.py"
    values = [
        node.value.value
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and type(node.value.value) is int
        and any(
            isinstance(target, ast.Attribute)
            and target.attr == "step_lim"
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            for target in node.targets
        )
    ]
    if len(values) != 1 or values[0] <= 0:
        raise ValueError(f"Expected one official task step limit: {source}")
    return values[0]


def stop(process: subprocess.Popen | None) -> None:
    if process is None:
        return
    # The group may retain ffmpeg/worker children after its parent has exited.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=45)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=15)
    # Parent exit alone does not guarantee that its worker group has exited.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def gpu_placement(num_envs: int, policy_gpus: list[int] | None, gpu_count: int | None) -> tuple[int, tuple[int, ...]]:
    """将环境数量与物理 GPU 数量解耦，保留原先一服务一卡的默认值。"""
    devices = tuple(range(num_envs) if policy_gpus is None else policy_gpus)
    if len(devices) != num_envs or any(type(index) is not int or index < 0 for index in devices):
        raise ValueError("policy-gpus must contain one nonnegative GPU index per environment")
    count = max(devices, default=0) + 1 if gpu_count is None else gpu_count
    if type(count) is not int or not 1 <= count <= 8 or any(index >= count for index in devices):
        raise ValueError("gpu-count must be 1..8 and include every policy GPU index")
    return count, devices


def require_cuda_backend(metadata: dict) -> None:
    execution = metadata.get("model", {}).get("execution", {})
    devices = execution.get("parameter_devices", [])
    if (
        execution.get("backend") != "jax"
        or not devices
        or any(device.get("platform") not in {"gpu", "cuda"} or device.get("id") != 0 for device in devices)
    ):
        raise RuntimeError("Pi05 evaluation requires real JAX parameters on the service's sole visible CUDA device")


def sampling_modes(algorithm: str) -> tuple[str, ...]:
    if algorithm == "serial":
        return ("default",)
    if algorithm == "rtc":
        return ("default", "rtc")
    raise ValueError(f"Unsupported Pi05 evaluation algorithm: {algorithm}")


class Evaluation:
    policy_name = 'Pi_05'
    checkpoint_name = CHECKPOINT
    profile_name = 'manimux_pi05_zero_delay.yml'

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.algorithm = getattr(args, "algorithm", "rtc")
        sampling_modes(self.algorithm)
        self.gpu_count, self.policy_gpus = gpu_placement(args.num_envs, args.policy_gpus, args.gpu_count)
        self.profile = ROOT / 'async_config/profiles' / self.profile_name
        self.output = args.output.resolve()
        self.models: list[subprocess.Popen] = []
        self.sim: subprocess.Popen | None = None
        self.runner: subprocess.Popen | None = None
        self.sim_key: tuple | None = None
        self.sim_log: Path | None = None
        self.sim_episodes = 0
        self.env = os.environ.copy()
        self.env.update(
            PYTHONPATH=f"{ROOT / 'manimux'}:{ROOT}",
            PYTHONNOUSERSITE="1",
            PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="4",
            XLA_PYTHON_CLIENT_PREALLOCATE="false",
            OMNI_KIT_ACCEPT_EULA="YES",
            HF_HOME=str(ROOT / "cache/hf"),
            OPENPI_DATA_HOME=str(ROOT / "cache/openpi"),
            JAX_COMPILATION_CACHE_DIR=str(ROOT / "cache/jax"),
        )
        self.plan = json.loads(args.plan.read_text())
        if self.plan["task_count"] != len(self.plan["tasks"]):
            raise ValueError("Task count does not match plan")
        self.binding = {
            "plan_sha256": digest(args.plan),
            "profile_sha256": digest(self.profile),
            "checkpoint": self.checkpoint_name,
            "checkpoint_base": str(args.checkpoint_base.resolve()),
            "source_manifest_sha256": digest(ROOT / "deployment/source-manifest.json"),
            "max_envs": args.num_envs,
            "algorithm": self.algorithm,
            "unstable_layout_policy": "skip_without_score",
            "valid_results_per_task": 100,
        }
        if self.gpu_count != args.num_envs or self.policy_gpus != tuple(range(args.num_envs)):
            self.binding["gpu_placement"] = {
                "gpu_count": self.gpu_count,
                "sim_gpu": 0,
                "policy_gpus": list(self.policy_gpus),
            }

    def start(self, command: list[str], log: Path, *, gpu: int | None = None) -> subprocess.Popen:
        log.parent.mkdir(parents=True, exist_ok=True)
        env = self.env.copy()
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        with log.open("ab") as output:
            return subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
            )

    def ready(self, process, port, log, *, marker=""):
        from qz_service_startup import wait_for_service
        wait_for_service(process, port, log, marker=marker, output=self.output,
                         port_open=port_open, timeout_s=900 if marker else 1800)

    def configurations(self, task: str, output: Path) -> tuple[Path, list[Path]]:
        template = ROOT / "manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_tubes_rtc.yaml"
        cfg = yaml.safe_load(template.read_text())
        if self.algorithm == "serial":
            cfg["inference"] = {
                "algorithm": "serial",
                "inference_schedule": "serial",
                "chunk_policy_steps": 50,
                "action_start_mode": "first_step_when_ready",
                "max_plan_age_s": 120.0,
                "blend_policy_steps": 0,
            }
        cfg["run"].update(
            task=task,
            output_dir=str(output),
            max_control_steps=step_limit(task),
            max_command_submissions=2 * step_limit(task),
        )
        cfg["policy_server"]["task_name"] = task
        cfg["policy_server"]["config"] = str((template.parent / cfg["policy_server"]["config"]).resolve())
        directory = output / "configs"
        directory.mkdir(parents=True, exist_ok=True)
        experiment = directory / "experiment.yaml"
        experiment.write_text(yaml.safe_dump(cfg, sort_keys=False))
        stations = []
        for index in range(self.args.num_envs):
            station = directory / f"env{index}.yaml"
            station.write_text(
                yaml.safe_dump(
                    {
                        "services": {"policy": {"endpoint": self.policy_url(index)}},
                        "paths": {"checkpoints": str(self.args.checkpoint_base.resolve())},
                    }
                )
            )
            stations.append(station)
        return experiment, stations

    def policy_url(self, index: int) -> str:
        return f"ws://127.0.0.1:{self.args.policy_port + index}"

    def warmup(self, index: int, task: str) -> dict:
        from manimux.policies.xpolicylab.codec import GroupLayout, decode_policy_actions
        from manimux.policies.xpolicylab.ws_client import XPolicyLabWsClient
        import numpy as np

        identity = f"warmup-{task}-{index}-{time.time_ns()}"
        client = XPolicyLabWsClient(
            url=self.policy_url(index), evaluation_id=identity, trial_id=identity, request_timeout_s=1200
        )
        try:
            client.connect()
            modes = sampling_modes(self.algorithm)
            if set(modes) - set(client.sampling_modes):
                raise RuntimeError(f"Loaded policy does not support required sampling modes: {modes}")
            require_cuda_backend(client.backend_metadata)
            client.reset()
            observation = {
                "images": {
                    name: np.zeros((3, 224, 224), dtype=np.uint8)
                    for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")
                },
                "state": np.zeros(14, dtype=np.float32),
                "instruction": task,
            }
            # Compile only the selected sampler paths before the episode clock starts.
            for mode in modes:
                sampling = {"mode": mode}
                if mode == "rtc":
                    sampling.update(
                        action_condition=np.zeros((50, 14), dtype=np.float32),
                        condition_weights=np.zeros(50, dtype=np.float32),
                        beta=9.1,
                    )
                actions = client.infer(observation, sampling=sampling)
                decoded = decode_policy_actions(
                    actions,
                    layouts=tuple(
                        GroupLayout(name + "_arm", name, arm_dofs=6, gripper_dofs=1) for name in ("left", "right")
                    ),
                    format="joint",
                )
                if any(
                    values.shape != (50, 7) or not np.isfinite(values).all() for values in decoded["actions"].values()
                ):
                    raise RuntimeError("Pi05 warmup returned an invalid action chunk")
            client.reset()
            return {"env_index": index, "gpu": self.policy_gpus[index], "backend": client.backend_metadata,
                    "sampling_modes_exercised": list(modes)}
        finally:
            client.close()

    def start_models(self, task: str, experiment: Path, stations: list[Path]) -> None:
        if self.models:
            return
        stamp = time.time_ns()
        logs = [self.output / task / "logs" / f"policy{index}-{stamp}.log" for index in range(self.args.num_envs)]
        for index in range(self.args.num_envs):
            port = self.args.policy_port + index
            if port_open(port):
                raise RuntimeError(f"Port {port} is occupied; no existing service stopped")

        def start_group(indices: list[int]) -> list[dict]:
            metadata = []
            for index in indices:
                process = self.start(
                    [
                        str(self.args.model_python),
                        "-m",
                        "manimux.servers.asyncsim_pi05",
                        "--experiment",
                        str(experiment),
                        "--local",
                        str(stations[index]),
                    ],
                    logs[index],
                    gpu=self.policy_gpus[index],
                )
                self.models.append(process)
                self.ready(process, self.args.policy_port + index, logs[index])
                metadata.append(self.warmup(index, task))
                event('model_ready', task=task, env_index=index, gpu=self.policy_gpus[index])
            return metadata

        # 同卡串行加载和编译，避免多个冷启动同时争抢临时显存；不同卡独立启动。
        groups = [[index for index, device in enumerate(self.policy_gpus) if device == gpu]
                  for gpu in sorted(set(self.policy_gpus))]
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            metadata = sorted((entry for group in pool.map(start_group, groups) for entry in group),
                              key=lambda entry: entry["env_index"])
        if len({entry["backend"]["server_instance_id"] for entry in metadata}) != self.args.num_envs:
            raise RuntimeError("Model services are not independent")
        write_json(self.output / task / f"warmup-{stamp}.json", metadata)
        event("policy_warmup_complete", task=task, services=len(metadata), synthetic_warmup_only=True)

    def stop_sim(self) -> None:
        stop(self.sim)
        self.sim = None
        self.sim_key = None
        self.sim_log = None
        self.sim_episodes = 0

    def close(self) -> None:
        stop(self.runner)
        self.runner = None
        self.stop_sim()
        for model in self.models:
            stop(model)
        self.models.clear()

    def start_sim(self, task: str, seed: int, width: int, output: Path) -> None:
        if self.sim_key == (task, seed, width, output) and self.sim and self.sim.poll() is None:
            return
        self.stop_sim()
        if port_open(self.args.sim_port):
            raise RuntimeError("Simulator port is occupied; no existing service stopped")
        log = output / "logs" / f"sim-seed{seed}-envs{width}-{time.time_ns()}.log"
        command = [
            str(self.args.sim_python),
            "scripts/run_robodojo_async_server.py",
            "--task-name",
            task,
            "--env-cfg",
            "arx_x5",
            "--profile",
            str(self.profile),
            "--eval-seed",
            str(seed),
            "--num-envs",
            str(width),
            "--clutter-env-limit",
            str(self.args.num_envs),
            "--device-id",
            "0",
            "--port",
            str(self.args.sim_port),
            "--tick-interval",
            "0.004",
            "--recording-root",
            str(output),
            "--headless",
            "--enable_cameras",
            "--kit_args",
            "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false",
        ]
        self.sim_log = log
        self.sim_episodes = 0
        self.sim = self.start(command, log, gpu=0)
        self.ready(self.sim, self.args.sim_port, log, marker="[AsyncSim] ready")
        self.sim_key = (task, seed, width, output)
        event("sim_ready", task=task, eval_seed=seed, num_envs=width, gpu=0, log=str(log))

    def completed(self, output: Path, episode: dict) -> dict | None:
        path = output / f"trial{episode['trial']:03d}" / "completed.json"
        if not path.exists():
            return None
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            event("completion_rejected", trial=episode["trial"], error=repr(error), marker=str(path))
            return None
        if not isinstance(record, dict) or "episode" not in record or "binding" not in record:
            event("completion_rejected", trial=episode["trial"], marker=str(path), error="Malformed completion marker")
            return None
        if record["episode"] != episode or record["binding"] != self.binding:
            raise ValueError(f"Existing result binding mismatch: {path}")
        try:
            artifacts = record["artifacts"]
            if not {"_result.json", "_manifest.json", "_audit.json"} <= artifacts.keys():
                raise ValueError("Completion does not bind all required artifacts")
            for artifact in artifacts.values():
                if digest(Path(artifact["path"])) != artifact["sha256"]:
                    raise ValueError("Completed artifact was changed")
            if digest(Path(record["layout_file"])) != episode["layout_sha256"]:
                raise ValueError("Completed layout was changed")
            if record["result"] != json.loads(Path(record["result_file"]).read_text()):
                raise ValueError("Cached score differs from original result")
        except (OSError, ValueError, KeyError, TypeError) as error:
            write_json(
                path.parent / f"rejected-completion-{time.time_ns()}.json", {"record": record, "error": repr(error)}
            )
            event("completion_rejected", trial=episode["trial"], error=repr(error), marker=str(path))
            return None
        return record

    def skipped(self, output: Path, episode: dict) -> dict | None:
        return skipped_record(output, episode, self.binding)

    def save_skips(self, task: str, episodes: list[dict], output: Path,
                   *, attempt: Path | None = None, returncode: int | None = None) -> list[int]:
        events = output / 'layout-events'
        if attempt is not None:
            log = attempt / 'runner.log'
            text = log.read_text(errors='replace') if log.is_file() else ''
            matches = re.findall(r'saved scene is unstable; unstable_envs=(\[[0-9, ]*\]), '
                                 r'invalid_layout_envs=(\[[0-9, ]*\])', text)
            if matches and (returncode == 42 or 'UnstableLayoutError' in text):
                indices = {i for pair in matches for value in pair for i in ast.literal_eval(value)}
                if any(type(i) is not int or not 0 <= i < len(episodes) for i in indices):
                    raise ValueError('Unstable reset error named an invalid environment index')
                for index in sorted(indices):
                    episode = episodes[index]
                    write_json(events / f'{attempt.name}-env{index}.json', {
                        'event': 'layout_skipped', 'reason': 'unstable_layout', 'task': task,
                        'eval_seed': episode['eval_seed'], 'layout_id': episode['layout_id'],
                        'detail': 'Existing simulator unstable-layout reset error',
                        'runner_log': str(log), 'runner_log_sha256': digest(log),
                        'runner_returncode': returncode})
        if not events.is_dir():
            return []
        return save_skips(events, output, task, episodes, self.binding,
                          ROOT / 'RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5')

    def save_results(
        self, task: str, batch: list[dict], attempt: Path, output: Path, elapsed: float, returncode: int | None
    ) -> list[dict]:
        by_layout = {episode["layout_id"]: episode for episode in batch}
        records = []
        rejected = []
        for result_path in sorted(attempt.glob("*/_result.json")):
            try:
                manifest = json.loads(result_path.with_name("_manifest.json").read_text())
                result = json.loads(result_path.read_text())
                audit = json.loads(result_path.with_name("_audit.json").read_text())
                episode = by_layout[manifest["seed"]]
                if (
                    manifest["task"] != task
                    or manifest["policy"] != self.policy_name
                    or manifest["checkpoint"] != self.checkpoint_name
                    or result.get("episode_count") != 1
                    or result.get("termination_reason") not in {"succeeded", "failed", "finished"}
                ):
                    raise ValueError("Incomplete or wrong task/checkpoint result")
                if (
                    audit["manimux"]["accepted_plans"] < 1
                    or not audit["actions"]
                    or result["policy_inference_time_s"] <= 0
                ):
                    raise ValueError("Result lacks real inference and accepted execution")
                layout = (
                    ROOT
                    / "RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5"
                    / str(episode["eval_seed"])
                    / f"{task}_{episode['layout_id']}.json"
                )
                if digest(layout) != episode["layout_sha256"]:
                    raise ValueError("Layout hash differs from immutable trial plan")
                names = [
                    "_result.json",
                    "_manifest.json",
                    "_audit.json",
                    "_async_metrics.json",
                    "_profile.yml",
                    "_manimux_config.json",
                ]
                artifacts = {
                    name: {"path": str(result_path.with_name(name)), "sha256": digest(result_path.with_name(name))}
                    for name in names
                    if result_path.with_name(name).is_file()
                }
                record = {
                    "episode": episode,
                    "binding": self.binding,
                    "result_file": str(result_path),
                    "result_sha256": artifacts["_result.json"]["sha256"],
                    "artifacts": artifacts,
                    "layout_file": str(layout),
                    "result": result,
                    "num_envs": len(batch),
                    "env_index": manifest["metadata"].get("env_index", 0),
                    "batch_wall_s": elapsed,
                    "attempt_directory": str(attempt),
                    "runner_returncode": returncode,
                }
                for field in ("success_rate", "score"):
                    if not isinstance(result[field], (int, float)) or not math.isfinite(result[field]):
                        raise ValueError(f"Invalid result {field}")
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                rejected.append({"result_file": str(result_path), "error": repr(error)})
                event("result_rejected", task=task, result_file=str(result_path), error=repr(error))
                continue
            write_json(output / f"trial{episode['trial']:03d}" / "completed.json", record)
            records.append(record)
            event(
                "episode_complete",
                task=task,
                trial=episode["trial"],
                num_envs=len(batch),
                success_rate=result["success_rate"],
                score=result["score"],
            )
        write_json(attempt / "rejected-results.json", rejected)
        return records

    def run_batch(self, task: str, batch: list[dict], experiment: Path, stations: list[Path], output: Path) -> None:
        layout_root = ROOT / "RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5"
        for episode in batch:
            layout = layout_root / str(episode["eval_seed"]) / f"{task}_{episode['layout_id']}.json"
            if digest(layout) != episode["layout_sha256"]:
                raise ValueError(f"Layout changed: {layout}")
        remaining = list(batch)
        retry = infrastructure_failures = 0
        while infrastructure_failures < 3:
            attempt = output / "batches" / f"batch-{time.time_ns()}"
            attempt.mkdir(parents=True, exist_ok=True)
            start = time.monotonic()
            rollout_start = None
            error = None
            returncode = None
            try:
                self.start_models(task, experiment, stations)
                self.start_sim(task, remaining[0]["eval_seed"], len(remaining), output)
                command = [
                    str(self.args.runner_python),
                    "scripts/run_async_benchmark.py",
                    "--experiment",
                    str(experiment),
                    "--local",
                    str(stations[0]),
                    "--asyncsim-url",
                    f"ws://127.0.0.1:{self.args.sim_port}",
                    "--task",
                    task,
                    "--policy",
                    self.policy_name,
                    "--checkpoint",
                    self.checkpoint_name,
                    "--profile",
                    str(self.profile),
                    "--seeds",
                    *[str(episode["layout_id"]) for episode in remaining],
                    "--output",
                    str(attempt),
                    "--timeout",
                    "7200",
                    "--request-timeout",
                    "900",
                ]
                command += (
                    ["--policy-url", self.policy_url(0)]
                    if len(remaining) == 1
                    else ["--policy-urls", *[self.policy_url(i) for i in range(len(remaining))]]
                )
                write_json(attempt / "batch.json", {"episodes": remaining, "command": command, "retry": retry})
                rollout_start = time.monotonic()
                policy_timeout = float(yaml.safe_load(experiment.read_text())["policy"]["timeout_s"])
                guard = ControlProgressWatchdog(self.sim_log,
                    stall_timeout_s=max(600., policy_timeout + 60.))
                self.runner = self.start(command, attempt / "runner.log")
                while self.runner.poll() is None:
                    try:
                        current = guard.check()
                    except EvaluationStalled:
                        write_json(attempt / "stall.json", guard.snapshot())
                        if self.sim is not None and self.sim.poll() is None:
                            try:
                                os.kill(self.sim.pid, signal.SIGUSR1)
                            except ProcessLookupError:
                                pass
                            time.sleep(1)
                        raise
                    write_json(attempt / "progress.json", current)
                    if self.sim is not None and self.sim.poll() is not None:
                        raise RuntimeError(f"Simulator exited during rollout: {self.sim.returncode}")
                    if time.monotonic() - rollout_start > 7500:
                        raise TimeoutError("Batch rollout exceeded 7500 seconds")
                    sample = subprocess.run(
                        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader"],
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    with (attempt / "gpu-samples.jsonl").open("a") as stream:
                        stream.write(
                            json.dumps({"elapsed_s": time.monotonic() - rollout_start, "gpus": sample.stdout.strip()})
                            + "\n"
                        )
                    try:
                        self.runner.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                returncode = self.runner.wait()
            except Exception as failure:
                error = repr(failure)
                event("attempt_failed", task=task, retry=retry, error=error)
            finally:
                stop(self.runner)
                if self.runner is not None:
                    returncode = self.runner.returncode
                self.runner = None
            elapsed = time.monotonic() - start
            # Persist timing before publishing any completion marker for crash-safe resume.
            status = {
                "returncode": returncode,
                "wall_s": elapsed,
                "retry": retry,
                "error": error,
                "episodes": remaining,
                "rollout_wall_s": 0 if rollout_start is None else time.monotonic() - rollout_start,
            }
            write_json(attempt / "status.json", status)
            saved = self.save_results(task, remaining, attempt, output, elapsed, returncode)
            saved_trials = {record["episode"]["trial"] for record in saved}
            skipped = set(self.save_skips(task, remaining, output, attempt=attempt, returncode=returncode))
            remaining = [episode for episode in remaining if episode["trial"] not in saved_trials | skipped]
            write_json(
                attempt / "status.json",
                {**status, "saved": len(saved), "skipped_unstable": sorted(skipped), "remaining": remaining},
            )
            event(
                "batch_complete",
                task=task,
                num_envs=len(saved) + len(remaining),
                saved=len(saved),
                skipped_unstable=len(skipped),
                returncode=returncode,
                wall_s=elapsed,
            )
            if skipped:
                self.stop_sim()
                infrastructure_failures = 0
            if not remaining:
                self.sim_episodes += len(saved)
                if self.sim_episodes >= 16:
                    event("scheduled_sim_recycle", task=task, completed=self.sim_episodes)
                    self.stop_sim()
                return
            if not skipped:
                infrastructure_failures += 1
                self.close()
            retry += 1
        raise RuntimeError(f"Batch incomplete after three fresh attempts: {task}, {remaining}")

    def evaluate(
        self,
        task_plan: dict,
        *,
        width: int | None = None,
        output: Path | None = None,
        episodes: list[dict] | None = None,
    ) -> dict:
        task = task_plan["name"]
        output = output or self.output / task
        episodes = task_plan['episodes'] if episodes is None else episodes
        task_plan = {**task_plan, 'episodes': episodes}
        experiment, stations = self.configurations(task, output)
        binding = {**self.binding, "experiment_sha256": digest(experiment)}
        path = output / "binding.json"
        if path.exists() and json.loads(path.read_text()) != binding:
            raise ValueError(f"Changed experiment cannot resume: {path}")
        write_json(path, binding)
        started = time.monotonic()
        try:
            completed_ids = {e['trial'] for e in episodes if self.completed(output, e) is not None}
            skipped_ids = {e['trial'] for e in episodes if self.skipped(output, e) is not None}
            pending = [e for e in episodes if e['trial'] not in completed_ids | skipped_ids]
            blocked = []
            while pending and not task_outcome(task_plan, completed_ids, skipped_ids,
                                               default_target=self.args.episodes)['passed']:
                need = task_outcome(task_plan, completed_ids, skipped_ids,
                                    default_target=self.args.episodes)['target'] - len(completed_ids)
                batch = batches(pending, width or self.args.num_envs)[0][:need]
                selected_ids = {e['trial'] for e in batch}
                pending = [e for e in pending if e['trial'] not in selected_ids]
                try:
                    self.run_batch(task, batch, experiment, stations, output)
                except Exception as error:
                    blocked.append({"episodes": batch, "error": repr(error)})
                    event("batch_pending", task=task, episodes=batch, error=repr(error))
                    self.close()
                completed_ids.update(e['trial'] for e in batch if self.completed(output, e) is not None)
                skipped_ids.update(e['trial'] for e in batch if self.skipped(output, e) is not None)
                write_json(output / "pending-batches.json", blocked)
            records = [record for episode in episodes if (record := self.completed(output, episode)) is not None]
            attempts = {Path(record["result_file"]).parent.parent for record in records}
            measured_wall = sum(
                json.loads((attempt / "status.json").read_text())["rollout_wall_s"] for attempt in attempts
            )
            summary = {
                "task": task,
                **task_outcome(task_plan, completed_ids, skipped_ids, default_target=self.args.episodes),
                "wall_s": time.monotonic() - started,
                "measured_batch_wall_s": measured_wall,
                "episodes_per_hour": 3600 * len(records) / measured_wall if measured_wall > 0 else 0,
                "success_rate": sum(record["result"]["success_rate"] for record in records) / len(records)
                if records
                else None,
                "mean_score": sum(record["result"]["score"] for record in records) / len(records) if records else None,
                "unique_layouts": len({(e["eval_seed"], e["layout_id"]) for e in episodes}),
                "planned_repeats": sum(e.get("repeat", 0) > 0 for e in episodes),
            }
            write_json(output / "task-summary.json", summary)
            event("task_complete" if summary['passed'] else "task_pending", **summary)
            return summary
        finally:
            self.close()

    def calibration(self) -> None:
        path = self.output / "calibration" / "comparison.json"
        if path.exists():
            return
        task = next(task for task in self.plan["tasks"] if task["name"] == "insert_tubes")
        episodes = [e for e in task["episodes"] if e["eval_seed"] == 0][: self.args.num_envs]
        reports = {}
        for name, width in (("serial", 1), ("parallel", self.args.num_envs)):
            reports[name] = self.evaluate(
                task, width=width, episodes=episodes, output=self.output / "calibration" / name
            )
        if any(report["completed"] != report["target"] for report in reports.values()):
            write_json(self.output / "calibration/pending.json", reports)
            raise RuntimeError("Matched-layout calibration has pending trials")
        reports["speedup_including_startup"] = reports["serial"]["wall_s"] / reports["parallel"]["wall_s"]
        reports["rollout_throughput_speedup"] = (
            reports["parallel"]["episodes_per_hour"] / reports["serial"]["episodes_per_hour"]
        )
        reports["excluded_from_formal_episodes"] = True
        write_json(path, reports)
        event("calibration_complete", **reports)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--checkpoint-base", type=Path, required=True)
    parser.add_argument("--model-python", type=Path, required=True)
    parser.add_argument("--sim-python", type=Path, required=True)
    parser.add_argument("--runner-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--algorithm", choices=("serial", "rtc"), default="rtc",
                        help="serial waits for the full action chunk; rtc retains legacy campaigns")
    parser.add_argument("--policy-gpus", type=int, nargs="+", help="one allocated GPU index per policy service")
    parser.add_argument("--gpu-count", type=int, help="allocated GPU count; inferred from policy-gpus by default")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--trial-ids", type=int, nargs="+", help="select original frozen trial IDs for a pilot")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--sim-port", type=int, default=20765)
    parser.add_argument("--policy-port", type=int, default=20766)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="warm up one real policy; no formal rollout")
    args = parser.parse_args()
    if not 1 <= args.num_envs <= 8 or not 1 <= args.episodes <= 100:
        parser.error("num-envs must be 1..8 and episodes 1..100")
    try:
        gpu_count, policy_gpus = gpu_placement(args.num_envs, args.policy_gpus, args.gpu_count)
    except ValueError as error:
        parser.error(str(error))
    if not args.prepare_only and {0, *policy_gpus} != set(range(gpu_count)):
        parser.error("Every allocated GPU must host the simulator or a policy service")
    if args.trial_ids is not None and (
        len(set(args.trial_ids)) != len(args.trial_ids) or any(not 0 <= trial < 100 for trial in args.trial_ids)
    ):
        parser.error("trial-ids must be distinct original trial IDs in 0..99")
    sys.path.insert(0, str(ROOT / "manimux"))
    evaluation = Evaluation(args)

    def terminate(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    selected = args.tasks or [task["name"] for task in evaluation.plan["tasks"]]
    tasks = {task["name"]: task for task in evaluation.plan["tasks"]}
    if len(set(selected)) != len(selected) or set(selected) - tasks.keys():
        parser.error("Tasks must be distinct and present in the frozen plan")
    from manimux.cli import load_config

    for name in selected:
        experiment, stations = evaluation.configurations(name, evaluation.output / name)
        load_config(experiment, local=stations[0])
    if args.check:
        event("configuration_check_passed", tasks=len(selected), episodes=args.episodes, num_envs=args.num_envs)
        return 0
    gate_output = evaluation.output / "node-gates" / str(time.time_ns())
    subprocess.run(
        [
            str(args.runner_python),
            str(ROOT / "scripts/probe_qz_robodojo_node.py"),
            "--sim-python",
            str(args.sim_python),
            "--expected-gpus",
            str(gpu_count),
            "--output",
            str(gate_output),
        ],
        check=True,
    )
    node_report = json.loads((gate_output / "node-gate.json").read_text())
    evaluation.env.update(VK_DRIVER_FILES=node_report["icd"]["path"], VK_ICD_FILENAMES=node_report["icd"]["path"])
    preparation_binding = {key: value for key, value in evaluation.binding.items()
                           if key not in {"max_envs", "gpu_placement"}}
    preparation_binding.update(
        checkpoint_manifest_sha256=digest(ROOT / "deployment/checkpoint-manifest.json"),
        model_python=str(args.model_python.absolute()),
    )
    preparation_path = ROOT / "deployment/preparation-ready.json"
    if args.prepare_only:
        if args.num_envs != 1:
            parser.error("--prepare-only requires exactly one policy service")
        experiment, stations = evaluation.configurations("insert_tubes", evaluation.output)
        try:
            evaluation.start_models("insert_tubes", experiment, stations)
            write_json(
                preparation_path,
                {
                    "binding": preparation_binding,
                    "node_gate": str(gate_output),
                    "real_sampling_forward": list(sampling_modes(args.algorithm)),
                    "real_default_and_rtc_forward": args.algorithm == "rtc",
                    "gpu_placement": {"gpu_count": gpu_count, "policy_gpus": list(policy_gpus)},
                    "formal_episodes": 0,
                    "wall_time": time.time(),
                },
            )
            event("pi05_preparation_passed", receipt=str(preparation_path), formal_episodes=0)
        finally:
            evaluation.close()
        return 0
    prepared = json.loads(preparation_path.read_text())
    forward_ready = prepared.get("real_sampling_forward") == list(sampling_modes(args.algorithm))
    if args.algorithm == "rtc" and prepared.get("real_default_and_rtc_forward") is True:
        forward_ready = True
    if prepared.get("binding") != preparation_binding or not forward_ready:
        raise RuntimeError("Prepared model environment/checkpoint binding does not match evaluation")
    summaries, failures = [], []
    try:
        if args.calibrate:
            try:
                evaluation.calibration()
            except Exception as error:
                failures.append({"task": "calibration", "error": repr(error)})
                event("calibration_pending", error=repr(error))
                raise RuntimeError("Calibration did not pass; formal evaluation was not started") from error
        for name in selected:
            try:
                report = evaluation.evaluate(
                    tasks[name], episodes=(None if args.trial_ids is None else
                        select_episodes(tasks[name], args.episodes, args.trial_ids))
                )
                summaries.append(report)
                if not report['passed']:
                    failures.append({"task": name, "error": "Pending trials after bounded retries"})
            except Exception as error:
                failure = {"task": name, "error": repr(error)}
                failures.append(failure)
                write_json(evaluation.output / name / "failure.json", failure)
                event("task_incomplete", **failure)
            write_json(
                evaluation.output / "summary.json",
                {
                    "completed_tasks": summaries,
                    "failures": failures,
                    "target_tasks": len(selected),
                    "episodes_per_task": args.episodes if args.trial_ids is None else len(args.trial_ids),
                    "trial_ids": args.trial_ids,
                },
            )
    finally:
        evaluation.close()
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
