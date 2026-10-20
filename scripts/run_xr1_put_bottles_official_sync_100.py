#!/usr/bin/env python3
"""Launch two native synchronous RoboDojo runs without changing upstream code."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TASK = "put_bottles_into_dustbin"
POLICY = "Xiaomi_Robotics_1"
CHECKPOINT = "HF-RoboDojo-sim-arx_x5-ee-0-35efbc7"
ADDITIONAL_INFO = f"ckpt_name={CHECKPOINT},action_type=ee,mode=official_sync"
SEEDS = (0, 1)
PER_SEED = 50


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_plan(args):
    robodojo = ROOT / "RoboDojo"
    policy_dir = robodojo / "XPolicyLab/policy" / POLICY
    identifier = hashlib.sha256(str(args.output).encode()).hexdigest()[:16]
    result_base = robodojo / "eval_result/RoboDojo" / TASK / POLICY / "arx_x5"
    batches = [dict(seed=seed, target=PER_SEED,
                   run_id=f"xr1-official-sync-{identifier}-seed{seed}",
                   result_dir=str(result_base / f"{seed}_{ADDITIONAL_INFO}" /
                                  f"xr1-official-sync-{identifier}-seed{seed}"))
               for seed in SEEDS]
    return dict(task=TASK, policy=POLICY, mode="official_native_synchronous",
                checkpoint=str(args.checkpoint), processor=str(args.processor),
                policy_python=str(args.policy_python), sim_python=str(args.sim_python),
                gpu=args.gpu, policy_port=args.port, num_envs=1, action_length=30,
                step_limit=700, target=PER_SEED * len(SEEDS), batches=batches,
                robodojo=str(robodojo), policy_dir=str(policy_dir))


def runtime_env(plan, python):
    env = os.environ.copy()
    robodojo, policy_dir = Path(plan["robodojo"]), Path(plan["policy_dir"])
    # Select the frozen RoboDojo copy, not the ManiMux XPolicyLab fork.
    env["PYTHONPATH"] = os.pathsep.join(map(str, (
        robodojo, robodojo / "XPolicyLab", policy_dir / "xiaomi_robotics_1/xr1")))
    env["PATH"] = str(Path(python).parent) + os.pathsep + env.get("PATH", "")
    env.update(CUDA_VISIBLE_DEVICES=str(plan["gpu"]), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1", EVAL_ENV_TYPE="sim")
    env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1,::1"
    return env


def server_command(plan):
    return [plan["policy_python"], "-u", str(Path(plan["robodojo"]) / "XPolicyLab/setup_policy_server.py"),
            "--config_path", str(Path(plan["policy_dir"]) / "deploy.yml"), "--overrides",
            f"policy_name={POLICY}", "bench_name=RoboDojo", f"task_name={TASK}",
            "env_cfg_type=arx_x5", "action_type=ee", "seed=0", f"ckpt_name={CHECKPOINT}",
            f"model_dir={plan['checkpoint']}", f"vlm_processor_path={plan['processor']}",
            "action_length=30", "eval_env=sim", "host=127.0.0.1", f"port={plan['policy_port']}"]


def client_command(plan, batch):
    # The public shell wrapper fixes ten environments from YAML. The same
    # native Python entry exposes --num_envs without changing that config.
    return [plan["sim_python"], "-u", str(Path(plan["robodojo"]) / "src/eval_client/main.py"),
            "--task_name", TASK, "--env_cfg_type", "arx_x5", "--num_envs", "1",
            "--device_id", str(plan["gpu"]), "--policy_name", POLICY,
            "--port", str(plan["policy_port"]), "--host", "127.0.0.1",
            "--protocol", "ws", "--additional_info", ADDITIONAL_INFO,
            "--seed", str(batch["seed"]), "--enable_cameras", "--headless",
            "--kit_args", "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"]


def result_count(batch):
    path = Path(batch["result_dir"]) / "_result.json"
    if not path.exists():
        return 0
    result = read_json(path)
    details = result.get("details", {})
    count = result["eval_time"]
    if not isinstance(count, int) or count < 0 or count > batch["target"] or len(details) != count:
        raise ValueError(f"Invalid result count: {path}")
    return count


def check_resumable(batch):
    count = result_count(batch)
    resume = Path(batch["result_dir"]).parent / f"_resume_{batch['run_id']}.json"
    if 0 < count < batch["target"] and not resume.exists():
        raise RuntimeError(f"Seed {batch['seed']}: partial results have no native resume manifest; "
                           "choose a new --output directory to avoid overwriting them")


def summarize(plan):
    results = []
    for batch in plan["batches"]:
        count = result_count(batch)
        if count != batch["target"]:
            raise RuntimeError(f"Seed {batch['seed']}: only {count}/{batch['target']} valid episodes; "
                               "not reporting the evaluation as complete")
        results.append(read_json(Path(batch["result_dir"]) / "_result.json"))
    total = sum(result["eval_time"] for result in results)
    return dict(task=TASK, mode=plan["mode"], completed=total, target=plan["target"],
                success_rate=sum(r["success_rate"] * r["eval_time"] for r in results) / total,
                score=sum(r["score"] * r["eval_time"] for r in results) / total,
                batches=plan["batches"],
                note="Native layout queues: seed 0 and seed 1, 50 valid episodes each. "
                     "This is not the QZ asynchronous immutable 100-trial sample plan.")


def preflight(plan):
    policy_dir, robodojo = Path(plan["policy_dir"]), Path(plan["robodojo"])
    checkpoint = Path(plan["checkpoint"])
    required = [Path(plan["policy_python"]), Path(plan["sim_python"]),
                checkpoint / "config.py", checkpoint / "source_manifest.json",
                checkpoint / "last.ckpt/checkpoint/mp_rank_00_model_states.pt",
                Path(plan["processor"]) / "tokenizer.json",
                policy_dir / "deploy.yml", robodojo / "scripts/eval_policy.sh"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    provenance = read_json(checkpoint / "source_manifest.json")
    for path, field in ((checkpoint / "config.py", "verified_config_sha256"),
                        (required[4], "verified_checkpoint_sha256")):
        if sha256(path) != provenance[field]:
            raise ValueError(f"Checkpoint provenance mismatch: {path}")
    for seed in SEEDS:
        folder = robodojo / f"Assets/Eval_Layout/RoboDojo/arx_x5/{seed}"
        count = len(list(folder.glob(f"{TASK}_*.json")))
        if count < PER_SEED:
            raise ValueError(f"Only {count} native layouts for seed {seed}")
    subprocess.run([plan["policy_python"], "-c",
                    "import torch; from transformers import Qwen3VLConfig; "
                    "import XPolicyLab.policy.Xiaomi_Robotics_1.model as m; "
                    "from mibot.server.deploy import load_model, load_stats; "
                    "assert torch.cuda.is_available(); "
                    "Qwen3VLConfig.from_pretrained('Qwen/Qwen3-VL-4B-Instruct', local_files_only=True); "
                    "print('Official model:', m.__file__); print('GPU:', torch.cuda.get_device_name(0))"],
                   env=runtime_env(plan, plan["policy_python"]), cwd=robodojo, check=True)
    subprocess.run([plan["sim_python"], "-c",
                    "import importlib.util, torch, yaml; "
                    "assert torch.cuda.is_available(); "
                    "assert importlib.util.find_spec('isaacsim'); "
                    "assert importlib.util.find_spec('isaaclab'); "
                    "cfg=yaml.safe_load(open('task/RoboDojo/config/_task.yml')); "
                    f"task=cfg['tasks']['{TASK}']; "
                    "assert task.get('eval_nums',cfg['common']['eval_nums']) >= 50; "
                    "print('Simulator preflight passed')"],
                   env=runtime_env(plan, plan["sim_python"]), cwd=robodojo, check=True)


def stop_process(process):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def wait_for_server(process, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Official XR1 server exited; inspect logs/model.log")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(2)
    raise TimeoutError("Official XR1 server did not become ready")


def launch(plan, output, timeout):
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((output / ".run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / "launch-plan.json"
        if manifest.exists() and read_json(manifest) != plan:
            raise ValueError("Launch settings changed; choose a new --output directory")
        write_json(manifest, plan)
        pending = [batch for batch in plan["batches"] if result_count(batch) < batch["target"]]
        for batch in pending:
            check_resumable(batch)
        if not pending:
            write_json(output / "combined-summary.json", summarize(plan))
            print("All 100 episodes were already completed", flush=True)
            return
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", plan["policy_port"]))
        logs = output / "logs"
        logs.mkdir(exist_ok=True)
        model_log = stack.enter_context((logs / "model.log").open("a"))
        server = subprocess.Popen(server_command(plan), env=runtime_env(plan, plan["policy_python"]),
                                  cwd=plan["robodojo"], stdout=model_log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        stack.callback(stop_process, server)
        print(f"XR1 model PID={server.pid}, log={logs / 'model.log'}", flush=True)
        wait_for_server(server, plan["policy_port"], timeout)
        print("Official XR1 server ready", flush=True)
        for batch in pending:
            result_dir = Path(batch["result_dir"])
            result_dir.mkdir(parents=True, exist_ok=True)
            link = output / f"seed{batch['seed']}"
            if not link.exists():
                link.symlink_to(result_dir, target_is_directory=True)
            env = runtime_env(plan, plan["sim_python"])
            env.update(EVAL_NUM=str(batch["target"]), ROBODOJO_RUN_ID=batch["run_id"])
            client_log = stack.enter_context((logs / f"eval-seed{batch['seed']}.log").open("a"))
            print(f"Start seed={batch['seed']}, target={batch['target']}, results={result_dir}", flush=True)
            client = subprocess.Popen(client_command(plan, batch), env=env, cwd=plan["robodojo"],
                                      stdout=client_log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while client.poll() is None:
                    if server.poll() is not None:
                        raise RuntimeError("XR1 server died while the simulator was running")
                    time.sleep(5)
                if client.returncode != 0:
                    raise RuntimeError(f"Official eval exited {client.returncode}; inspect {client_log.name}")
            finally:
                stop_process(client)
            count = result_count(batch)
            if count != batch["target"]:
                raise RuntimeError(f"Seed {batch['seed']} ended with {count}/{batch['target']} episodes")
            print(f"Seed {batch['seed']} completed {count}/{batch['target']}", flush=True)
        result = summarize(plan)
        write_json(output / "combined-summary.json", result)
        print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate and print the plan without starting eval")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "async_eval_result/xr1_put_bottles_official_sync_100")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "manimux/checkpoints/finetuned/robodojo_xr1")
    parser.add_argument("--processor", type=Path, default=ROOT / "manimux/checkpoints/pretrained/qwen3_vl_4b_processor")
    parser.add_argument("--policy-python", type=Path, default=ROOT / "manimux/envs/xr1/.venv/bin/python")
    parser.add_argument("--sim-python", type=Path, default=Path.home() / "miniconda3/envs/RoboDojo/bin/python")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=19666)
    parser.add_argument("--server-timeout", type=float, default=900)
    args = parser.parse_args()
    for name in ("output", "checkpoint", "processor", "policy_python", "sim_python"):
        # Keep the venv interpreter symlink path so Python retains its environment.
        setattr(args, name, Path(os.path.abspath(getattr(args, name))))
    plan = build_plan(args)
    preflight(plan)
    print(json.dumps(plan, indent=2), flush=True)
    if args.check:
        return

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    launch(plan, args.output, args.server_timeout)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print(f"[ERROR] {error}", file=sys.stderr, flush=True)
        sys.exit(1)
