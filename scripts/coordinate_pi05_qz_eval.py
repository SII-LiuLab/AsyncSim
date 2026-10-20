#!/usr/bin/env python3
"""One-shot authorized handoff: CPU assets -> real GPU preparation -> one 8-GPU eval."""

from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "async_eval_result/official_qz_resume_20261010"))


def disposition(state: dict, *, gpu_count: int, project: str) -> str:
    if state.get("project_id") != project or state.get("gpu_count") != gpu_count or state.get("priority_name") != "10":
        raise RuntimeError("Job ownership/resource/priority mismatch")
    if state["status"] == "job_succeeded":
        return "ready"
    if state["status"] in {"job_queuing", "job_pending", "job_creating", "job_running"}:
        return "wait"
    return "failed"


def confirmed_disposition(query, *, gpu_count: int, project: str) -> tuple[dict, str]:
    # QZ can briefly report an intermediate terminal state while publishing exit 0.
    for attempt in range(3):
        state = query()
        action = disposition(state, gpu_count=gpu_count, project=project)
        if action != "failed" or attempt == 2:
            return state, action
        print(json.dumps({"event": "confirming_terminal_state", "attempt": attempt + 1,
                          "state": state}), flush=True)
        time.sleep(30)
    raise AssertionError("Unreachable")


def main() -> int:
    import notebook_access as access
    import recovery_tools as recovery

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=43200)
    args = parser.parse_args()
    output = args.output.resolve()
    config = json.loads((output / "coordinator-config.json").read_text())
    access.NOTEBOOK = config["notebook"]
    remote = config["remote_root"]
    model = config["model_python"]
    project = config["project_id"]
    deadline = time.monotonic() + args.timeout

    def record(phase: str, **details) -> None:
        value = {"phase": phase, "checked_at": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
                 "remote_root": remote, **details}
        recovery.atomic_json(output / "coordinator.latest.json", value)
        print(json.dumps(value), flush=True)

    def submit(phase: str) -> dict:
        receipt_path = output / ("prepare.created.json" if phase == "prepare" else "job.created.json")
        if receipt_path.exists():
            return json.loads(receipt_path.read_text())
        if (output / f"{phase}.submission-attempt.json").exists():
            raise RuntimeError("Ambiguous submission; reconciliation required, never resubmit automatically")
        script = ROOT / "scripts/prepare_pi05_qz_eval.py"
        if hashlib.sha256(script.read_bytes()).hexdigest() != config["deployer_sha256"]:
            raise RuntimeError("Deployer changed after coordinator authorization")
        record("submitting_" + phase)
        result = subprocess.run([
            sys.executable, str(script), "submit", "--phase", phase, "--output", str(output),
            "--remote-name", config["remote_name"],
        ], cwd=ROOT, capture_output=True, text=True, timeout=300)
        (output / f"coordinator-submit-{phase}.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError("Submission failed; inspect " + phase + " receipt/log before any retry")
        return json.loads(receipt_path.read_text())

    with (output / ".coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = 0
        assets_done = (output / "cpu-preflight.json").exists()
        while time.monotonic() < deadline:
            try:
                if not assets_done:
                    code = f"""import json,os,time
from pathlib import Path
root=Path({remote!r})
worker=Path({config['checkpoint_status']!r})
status=json.loads(worker.read_text())
checkpoint=Path({config['reuse_root']!r})/'deployment/checkpoint.ready'
tokenizer=Path({config['openpi_cache']!r})/'big_vision/paligemma_tokenizer.model'
snapshot=Path({config['modelscope_snapshot']!r})
manifest=json.loads((root/'deployment/checkpoint-manifest.json').read_text())
def size(path):
    try: return path.stat().st_size
    except FileNotFoundError: return 0
downloaded=0
for entry in manifest['files']:
    path=snapshot/entry['path']
    complete=size(path)
    partial=size(path.with_suffix(path.suffix+'.incomplete'))
    parts=sum(size(p) for p in path.parent.glob(path.name+'_*') if p.name.rsplit('_',1)[-1].isdigit())
    downloaded+=min(entry['bytes'],max(complete,partial,parts))
print(json.dumps({{'worker':status,'checkpoint_ready':checkpoint.is_file(),'tokenizer_ready':tokenizer.is_file(),'downloaded_bytes':downloaded}}))
"""
                    state = json.loads(access.execute(code, timeout=120))
                    recovery.atomic_json(output / "checkpoint-predownload.latest.json", state)
                    if state["worker"]["phase"] in {"failed", "verification_failed"}:
                        raise RuntimeError("Checkpoint download/verification failed")
                    if not (state["checkpoint_ready"] and state["tokenizer_ready"]
                            and state["worker"]["phase"] == "checkpoint_verified"):
                        record("waiting_cpu_assets", downloaded_bytes=state["downloaded_bytes"],
                               expected_bytes=state["worker"]["expected_bytes"], worker_phase=state["worker"]["phase"])
                        failures = 0
                        time.sleep(60)
                        continue
                    record("verifying_offline_assets")
                    code = f"""import subprocess,json,os,hashlib
from pathlib import Path
root=Path({remote!r})
manifest=json.loads((root/'deployment/bootstrap-manifest.json').read_text())
for name,expected in manifest.items():
    assert hashlib.sha256((root/'deployment'/name).read_bytes()).hexdigest()==expected,name
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',HF_HUB_OFFLINE='1')
with (root/'deployment/cpu-stage.log').open('ab') as log:
    result=subprocess.run([{model!r},str(root/'deployment/stage_assets.py'),'--root',str(root)],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=840)
print(json.dumps({{'returncode':result.returncode,'log_tail':(root/'deployment/cpu-stage.log').read_text()[-5000:],'preflight':json.loads((root/'deployment/cpu-preflight.json').read_text()) if result.returncode==0 else None}}))
"""
                    result = json.loads(access.execute(code, timeout=900))
                    recovery.atomic_json(output / "cpu-stage-result.json", result)
                    if result["returncode"]:
                        raise RuntimeError("Offline CPU staging failed; no GPU job submitted")
                    recovery.atomic_json(output / "cpu-preflight.json", result["preflight"])
                    assets_done = True
                if not (output / "job.created.json").exists():
                    preparation = submit("prepare")
                    state, action = confirmed_disposition(
                        lambda: recovery.summary(recovery.call("GetJob", {"job_id": preparation["job_id"]})),
                        gpu_count=1, project=project,
                    )
                    recovery.atomic_json(output / "prepare.latest.json", state)
                    if action == "failed":
                        (output / "prepare.stdout.log").write_text(recovery.logs(preparation["job_id"]))
                        raise RuntimeError("Real GPU preparation failed; no evaluation submitted")
                    if action == "wait":
                        record("waiting_gpu_preparation", state=state)
                        failures = 0
                        time.sleep(60)
                        continue
                    submit("eval")
                evaluation = json.loads((output / "job.created.json").read_text())
                state, action = confirmed_disposition(
                    lambda: recovery.summary(recovery.call("GetJob", {"job_id": evaluation["job_id"]})),
                    gpu_count=8, project=project,
                )
                recovery.atomic_json(output / "job.latest.json", state)
                progress = json.loads(access.execute(f"""import json
from pathlib import Path
root=Path({remote!r})/'async_eval_result/pi05_rtc_alltasks_100'
formal=[str(p) for p in root.glob('*/trial*/completed.json')]
calibration=root/'calibration/comparison.json'
print(json.dumps({{'formal_completed_markers':len(formal),'calibration_complete':calibration.is_file(),'calibration':json.loads(calibration.read_text()) if calibration.is_file() else None}}))
""", timeout=120))
                recovery.atomic_json(output / "rollout.latest.json", progress)
                if progress["formal_completed_markers"] and progress["calibration_complete"]:
                    record("formal_rollout_observed", state=state, progress=progress)
                    return 0
                if action == "failed":
                    (output / "stdout.log").write_text(recovery.logs(evaluation["job_id"]))
                    raise RuntimeError("Evaluation failed before a formal rollout was observed")
                if action == "ready":
                    raise RuntimeError("Evaluation exited successfully without expected rollout evidence")
                record("evaluation_submitted_waiting_rollout", state=state, progress=progress)
                failures = 0
            except (OSError, TimeoutError, subprocess.TimeoutExpired) as error:
                failures += 1
                record("transport_error", error=repr(error), consecutive_failures=failures)
                if failures >= 3:
                    return 1
            except Exception as error:
                record("stopped_on_failure", error=repr(error))
                return 1
            time.sleep(60)
        record("deadline_expired", error="No further automatic submissions")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
