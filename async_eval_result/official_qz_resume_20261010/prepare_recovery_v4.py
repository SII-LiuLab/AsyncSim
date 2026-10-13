"""Prepare bounded diagnostics using the saved official evaluation image."""
import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import recovery_tools

ROOT = Path(__file__).resolve().parent
REMOTE = '/inspire/hdd3/project/agent-driven-world-model/ky26325'


def command(source):
    payload = base64.b64encode(source.encode()).decode()
    return 'bash -lc ' + shlex.quote(f'printf %s {shlex.quote(payload)} | base64 -d | bash')


def diagnostic():
    output = ROOT / 'recovery-v4'
    output.mkdir(exist_ok=True)
    spec = json.loads((ROOT / 'recovery-v3/openwam-official-recovery-v3-lane0-job.json').read_text())
    script = f'''#!/usr/bin/env bash
set -euo pipefail
source {REMOTE}/preconfigure_20261010/activate_robodojo.sh
export NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python - <<'PY'
import base64
from pathlib import Path
root = Path({REMOTE!r})
files = [root / 'preconfigure_20261010/probe_official_kit.py',
         root / 'preconfigure_20261010/eval_recovery_health.py',
         root / 'official_eval_20261010/openwam/deployment/run_eval.py']
for model, task in [('openwam', 'insert_key'), ('openwam', 'insert_tubes'), ('openwam', 'build_tower')]:
    directory = root / 'official_eval_20261010' / model / 'async_eval_result' / (model + '_official_serial_20261010') / task
    files.extend(sorted((directory / 'logs').glob('sim-*'), key=lambda p: p.stat().st_mtime)[-2:])
    files.extend(sorted((directory / 'logs').glob('model-*'), key=lambda p: p.stat().st_mtime)[-1:])
    files.extend(directory.glob('*.json'))
for file in files:
    if file.is_file():
        print('REMOTE_FILE', str(file.relative_to(root)), base64.b64encode(file.read_bytes()).decode(), flush=True)
PY
cd {REMOTE}/official_rebuild_20261010/RoboDojo
timeout 480 python {REMOTE}/preconfigure_20261010/probe_official_kit.py --application
'''
    (output / 'driver-570195-probe.sh').write_text(script)
    spec.update(name='official-kit-driver570195-probe-v4-20261010', command=command(script),
                max_running_time_ms='900000',
                description='Bounded official Kit camera diagnostic on R570.195.03; read existing failed eval logs; no model or dependency changes.')
    path = output / 'driver-570195-probe-job.json'
    path.write_text(json.dumps(spec, indent=2) + '\n')
    print(path)


def resubmit():
    output = ROOT / 'recovery-v4'
    probe = recovery_tools.logs('job-2acc6676-2334-4df0-8855-c98fd27621c1')
    assert 'OFFICIAL_KIT_REAL_CAMERA_PASSED' in probe and 'exit code 0' in probe
    resilient = (output / 'run_eval_resilient.py').read_text()
    receipt_path = ROOT / 'submission-record.json'
    receipt = json.loads(receipt_path.read_text())
    backup = ROOT / 'submission-record-before-recovery-v4.json'
    if not backup.exists():
        backup.write_text(json.dumps(receipt, indent=2) + '\n')
    for entry in receipt['jobs']:
        current = recovery_tools.summary(recovery_tools.call('GetJob', {'job_id': entry['job_id']}))
        entry['latest_state'] = current
        if current['status'] != 'job_failed':
            print('PRESERVED', entry['model'], entry['lane'], current['status'], flush=True)
            continue
        model, lane = entry['model'], entry['lane']
        name = f'{model}-official-recovery-v3-lane{lane}-job'
        script = (ROOT / 'recovery-v3' / (name + '.sh')).read_text()
        first = script.index("python -c 'import csv")
        end = script.index('\nmkdir deployment/full-eval-', first)
        parts = shlex.split(script[first:end])
        assert parts[:2] == ['python', '-c'] and len(parts) == 3
        gate = parts[2]
        old = 'assert actual and all(driver.strip() == expected for driver in actual), (actual, expected)'
        new = "assert actual and all(driver.strip() in {'570.124.06', '570.195.03'} for driver in actual), (actual, expected)"
        assert gate.count(old) == 1
        gate = gate.replace(old, new)
        gate = gate.replace("print('TRAIN_NODE_CANARY_AND_DRIVER_GATE_PASSED', expected, flush=True)",
                            "print('TRAIN_NODE_SOURCE_AND_DRIVER_CANDIDATE_PASSED', actual, flush=True)")
        camera = f'''
probe_log=$(mktemp)
(cd {REMOTE}/official_rebuild_20261010/RoboDojo && timeout 480 python {REMOTE}/preconfigure_20261010/probe_official_kit.py --application) 2>&1 | tee "$probe_log"
python -c 'from pathlib import Path; import sys; assert "OFFICIAL_KIT_REAL_CAMERA_PASSED" in Path(sys.argv[1]).read_text(); print("NODE_REAL_CAMERA_GATE_PASSED", flush=True)' "$probe_log"
rm "$probe_log"
'''
        script = script[:first] + 'python -c ' + shlex.quote(gate) + camera + script[end:]
        prefix = 'deployment/envs/runtime/bin/python deployment/run_eval.py --lane '
        assert prefix in script
        script = script.replace(prefix, 'deployment/envs/runtime/bin/python -c '
                                + shlex.quote(resilient) + ' deployment/run_eval.py --lane ')
        if model == 'openwam' and lane == 0:
            needle = 'printf \'OFFICIAL_FULL_EVAL_START'
            index = script.index(needle)
            script = script[:index] + "python -c 'from pathlib import Path; p=Path(\"async_eval_result/openwam_official_serial_20261010/insert_key/trial003/runner.log\"); print(\"PREVIOUS_UNSTABLE_RESET_LOG\"); print(p.read_text(errors=\"replace\")[-12000:] if p.exists() else \"missing\", flush=True)'\n" + script[index:]
        spec = json.loads((ROOT / 'recovery-v3' / (name + '.json')).read_text())
        spec['name'] = entry['name'].replace('recovery-v3', 'recovery-v4')
        spec['command'] = command(script)
        spec['description'] = ('Official saved image/config; per-node real camera gate before weights; '
                               'only unstable-layout resets retried twice at the same frozen layout; '
                               'existing completed episodes retained. ' + spec['description'])
        stem = f'{model}-official-recovery-v4-lane{lane}-job'
        (output / (stem + '.sh')).write_text(script)
        path = output / (stem + '.json')
        path.write_text(json.dumps(spec, indent=2) + '\n')
        result = recovery_tools.summary(recovery_tools.call('CreateJob', spec))
        (output / (stem + '.created.json')).write_text(json.dumps(result, indent=2) + '\n')
        entry.setdefault('history', []).append({'job_id': entry['job_id'], 'name': entry['name'],
                                               'state': current})
        entry.update(job_id=result['job_id'], name=result['name'], create_response=result,
                     supersedes_job_id=entry['job_id'], latest_state=result, recovery_version=4)
        receipt['checked_at'] = datetime.now(timezone.utc).isoformat()
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
        print('SUBMITTED', model, lane, result['job_id'], flush=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')


def libraries(pool='cuda12.8'):
    output = ROOT / 'recovery-v4'
    spec = json.loads((output / 'driver-570195-probe-job.json').read_text())
    source = (output / 'inspect_gpu_runtime.py').read_text()
    script = f'set -euo pipefail\nsource {REMOTE}/preconfigure_20261010/activate_robodojo.sh\npython -c ' + shlex.quote(source) + '\n'
    spec.update(name=f'official-gpu-loader-details-{pool.replace(".", "")}-v5-20261011', command=command(script),
                max_running_time_ms='300000', description='Read-only CUDA/Vulkan library and device visibility diagnostics; no installs, no weights.')
    if pool == 'cuda13.2':
        spec['logic_compute_group_id'] = 'lcg-9313dcbc-ad1e-4a90-b3f7-cd3c65a16152'
    spec['runtime_attributes'] = [{'key': 'compute-stack', 'values': [pool]}]
    path = output / f'gpu-loader-details-{pool}-job.json'
    path.write_text(json.dumps(spec, indent=2) + '\n')
    print(path)


def linker(pool):
    output = ROOT / 'recovery-v4'
    spec = json.loads((output / f'gpu-loader-details-{pool}-job.json').read_text())
    source = (output / 'probe_linker_cache.py').read_text()
    script = f'set -euo pipefail\nsource {REMOTE}/preconfigure_20261010/activate_robodojo.sh\npython -c ' + shlex.quote(source) + '\n'
    spec.update(name=f'official-linker-cache-{pool.replace(".", "")}-v5-20261011', command=command(script),
                max_running_time_ms='900000', description='Baseline versus standard ldconfig refresh; official real camera proof; no dependency or simulator changes.')
    path = output / f'linker-cache-{pool}-job.json'
    path.write_text(json.dumps(spec, indent=2) + '\n')
    print(path)


def collect(job_id, end_ms=None):
    filters = {'podNames': [job_id + '-worker-0']}
    if end_ms:
        filters['end_timestamp_ms'] = end_ms
    result = recovery_tools.call('GetJobLog', {'page_num': 1, 'page_size': 300, 'filter': filters})
    directory = ROOT / 'recovery-v4/remote-evidence'
    directory.mkdir(parents=True, exist_ok=True)
    output = []
    pending = None
    payloads = []
    def finish():
        if pending is None:
            return
        relative = Path(pending)
        assert not relative.is_absolute() and '..' not in relative.parts
        destination = directory / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        contents = base64.b64decode(''.join(payloads), validate=True)
        destination.write_bytes(contents)
        output.append(f'COLLECTED {pending} {len(contents)} bytes')
    for item in sorted(result.get('logs', []), key=recovery_tools.log_order):
        message = item.get('message', '')
        if message.startswith('REMOTE_FILE '):
            finish()
            _, pending, payload = message.split(' ', 2)
            payloads = [payload]
            if len(message) < 16384:
                finish()
                pending = None
                payloads = []
        elif pending is not None and re.fullmatch('[A-Za-z0-9+/=]+', message):
            payloads.append(message)
            if len(message) < 16384:
                finish()
                pending = None
                payloads = []
        else:
            finish()
            pending = None
            payloads = []
            output.append(message)
    finish()
    text = '\n'.join(output) + '\n'
    (ROOT / 'recovery-v4' / (job_id + '.stdout.log')).write_text(text)
    print(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('diagnostic', 'collect', 'resubmit', 'libraries', 'linker'))
    parser.add_argument('target', nargs='?')
    parser.add_argument('--end-ms')
    parser.add_argument('--pool', default='cuda12.8', choices=('cuda12.8', 'cuda13.2'))
    args = parser.parse_args()
    if args.operation == 'diagnostic':
        diagnostic()
    elif args.operation == 'resubmit':
        resubmit()
    elif args.operation == 'libraries':
        libraries(args.pool)
    elif args.operation == 'linker':
        linker(args.pool)
    else:
        collect(args.target, args.end_ms)
