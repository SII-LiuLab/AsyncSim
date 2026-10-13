"""Build scoped diagnostics and stability recovery jobs from existing receipts."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

import notebook_access
from prepare_recovery_v4 import command
import recovery_tools

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'recovery-v6'
REMOTE = '/inspire/hdd3/project/agent-driven-world-model/ky26325'
REPO = ROOT.parent.parent
REVISION = 2


def stop_old():
    receipt_path = ROOT / 'submission-record.json'
    receipt = json.loads(receipt_path.read_text())
    backup = OUTPUT / 'submission-record-before-v6.json'
    if not backup.exists():
        backup.write_text(json.dumps(receipt, indent=2) + '\n')
    for entry in receipt['jobs']:
        if entry.get('recovery_version') == 6 and entry.get('stability_revision', 1) >= REVISION:
            continue
        current = recovery_tools.summary(recovery_tools.call('GetJob', {'job_id': entry['job_id']}))
        if current['status'] not in {'job_failed', 'job_succeeded', 'job_stopped'}:
            try:
                recovery_tools.call('StopJob', {'job_id': entry['job_id']})
            except KeyError:
                pass
            current = recovery_tools.summary(recovery_tools.call('GetJob', {'job_id': entry['job_id']}))
        entry['latest_state'] = current
        print('OLD_STATE', entry['model'], entry['lane'], current['status'], flush=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')


def deploy():
    for name in ('deployment-report.jsonl', 'stability-manifest.json'):
        path = OUTPUT / name
        backup = OUTPUT / (name + f'.before-r{REVISION}')
        if path.exists() and not backup.exists():
            backup.write_bytes(path.read_bytes())
    receipt = json.loads((ROOT / 'submission-record.json').read_text())
    for entry in receipt['jobs']:
        state = recovery_tools.call('GetJob', {'job_id': entry['job_id']})['status']
        if state not in {'job_failed', 'job_succeeded', 'job_stopped'}:
            raise RuntimeError('Stop existing eval processes before shared-source deployment: ' + state)
    sources = {'async_server/robodojo.py': REPO / 'async_server/robodojo.py',
               'async_runtime/adapters/action_adapter.py': REPO / 'async_runtime/adapters/action_adapter.py',
               'deployment/run_eval_stable_v6.py': OUTPUT / 'run_eval_stable.py'}
    payload = {relative: base64.b64encode(path.read_bytes()).decode() for relative, path in sources.items()}
    manifest = {'version': 6, 'revision': REVISION,
                'scope': 'AsyncSim adapter and evaluation supervisor only; official RoboDojo unchanged',
                'files': {relative: hashlib.sha256(path.read_bytes()).hexdigest() for relative, path in sources.items()}}
    code = ('import base64, hashlib, json, subprocess\nfrom pathlib import Path\n'
            + 'payload = ' + repr(payload) + '\nmanifest = ' + repr(manifest) + '\n'
            + f'base = Path({REMOTE!r}) / "official_eval_20261010"\n'
            + '''for model in ('xr1', 'openwam'):
    root = base / model
    for relative, encoded in payload.items():
        path = root / relative
        backup = root / 'deployment/stability-v6-backup' / relative
        if path.exists() and not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(path.read_bytes())
        data = base64.b64decode(encoded)
        compile(data, str(path), 'exec')
        path.write_bytes(data)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['files'][relative]
    path = root / 'deployment/stability-v6-manifest.json'
    path.write_text(json.dumps(manifest, indent=2) + '\\n')
    official = subprocess.check_output(['git', '-C', str(root / 'RoboDojo'), 'diff',
                                       '--name-only', '--ignore-submodules=all', 'HEAD'], text=True)
    assert not official.strip(), 'Official RoboDojo tracked code was modified'
    submodules = {}
    for relative in ('XPolicyLab', 'third_party/curobo'):
        folder = root / 'RoboDojo' / relative
        assert not subprocess.check_output(['git', '-C', str(folder), 'diff', '--name-only', 'HEAD'], text=True).strip()
        submodules[relative] = subprocess.check_output(['git', '-C', str(folder), 'rev-parse', 'HEAD'], text=True).strip()
    print(json.dumps({'model': model, 'overlay_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'official_tracked_code_clean': True, 'retained_submodule_revisions': submodules,
                      'files': manifest['files']}))
''')
    result = notebook_access.execute(code)
    (OUTPUT / 'deployment-report.jsonl').write_text(result)
    (OUTPUT / 'stability-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(result)


def failed_parallel_worker(entry):
    if entry['model'] != 'xr1' or not entry.get('parallel_pilot'):
        return False
    result = recovery_tools.call('GetJobLog', {'page_num': 1, 'page_size': 300,
        'filter': {'podNames': [entry['job_id'] + '-worker-0'],
                   'start_timestamp_ms': str(int((time.time() - 180) * 1000))}})
    workers = []
    for item in sorted(result.get('logs', []), key=recovery_tools.log_order):
        try:
            event = json.loads(item.get('message', ''))
        except ValueError:
            continue
        if isinstance(event, dict) and event.get('event') == 'parallel_resource_sample':
            workers = event.get('workers', [])
    return any(worker.get('lane') == entry['lane'] and type(worker.get('returncode')) is int
               and worker['returncode'] != 0 for worker in workers)


def resubmit(model=None, lane=None, *, restart=False, failed_worker=False):
    if (model is None) != (lane is None):
        raise ValueError('Model and lane must be selected together')
    if restart and model is None:
        raise ValueError('Restart requires one explicitly selected model/lane')
    if failed_worker and (not restart or model != 'xr1'):
        raise ValueError('Failed-worker recovery requires one selected XR1 restart')
    if not (OUTPUT / 'deployment-report.jsonl').exists():
        raise RuntimeError('Deploy and verify stability overlay first')
    selector = (ROOT / 'recovery-v5/select_nvidia_icd.py').read_text()
    camera = (ROOT / 'recovery-v5/probe_nonblank_camera.py').read_text()
    receipt_path = ROOT / 'submission-record.json'
    receipt = json.loads(receipt_path.read_text())
    for entry in receipt['jobs']:
        if model is not None and (entry['model'], entry['lane']) != (model, lane):
            continue
        if not restart and entry.get('recovery_version') == 6 and entry.get('stability_revision', 1) >= REVISION:
            print('PRESERVED_V6', entry['model'], entry['lane'], entry['job_id'], flush=True)
            continue
        current = recovery_tools.summary(recovery_tools.call('GetJob', {'job_id': entry['job_id']}))
        detached = (failed_worker and current['status'] == 'job_running'
                    and failed_parallel_worker(entry))
        if detached and (current.get('project_id') != receipt['project_id']
                         or current.get('priority_name') != '10'):
            raise ValueError('Previous paired job project or priority changed')
        if restart and current['status'] not in {'job_failed', 'job_stopped'} and not detached:
            raise RuntimeError('Restart requires a failed/stopped lane; refuse active or completed evaluation')
        if current['status'] not in {'job_failed', 'job_stopped', 'job_succeeded'} and not detached:
            raise RuntimeError('Previous lane is still active; refuse duplicate evaluation')
        selected_model, selected_lane = entry['model'], entry['lane']
        old_stem = f'{selected_model}-official-recovery-v4-lane{selected_lane}-job'
        common_template = ROOT / 'recovery-v4' / f'{selected_model}-official-recovery-v4-lane3-job.sh'
        script = common_template.read_text().split('\nmkdir deployment/')[0]
        marker = f'source {REMOTE}/preconfigure_20261010/activate_robodojo.sh\n'
        assert script.count(marker) == 1
        script = script.replace(marker, marker +
            'export VK_ICD_FILENAMES="$(python -c ' + shlex.quote(selector) + ')"\n'
            'export VK_DRIVER_FILES="$VK_ICD_FILENAMES"\n')
        original_probe = 'python ' + REMOTE + '/preconfigure_20261010/probe_official_kit.py --application'
        assert script.count(original_probe) == 1
        script = script.replace(original_probe, 'python -c ' + shlex.quote(camera) + ' --application')
        script += ('\nprintf "STABILITY_V6_EVAL_START %s\\n" "$(date -Is)"\n'
                   'exec deployment/envs/runtime/bin/python -u deployment/run_eval_stable_v6.py --model '
                   + selected_model + ' --lane ' + str(selected_lane) + ' --episodes 100 --tasks '
                   + shlex.join(entry['tasks']) + '\n')
        subprocess.run(['bash', '-n'], input=script, text=True, check=True)
        spec_path = ROOT / 'recovery-v4' / (old_stem + '.json')
        if not spec_path.exists():
            spec_path = ROOT / 'recovery-v3' / (old_stem.replace('v4', 'v3') + '.json')
        spec = json.loads(spec_path.read_text())
        spec.update(name=f'{selected_model}-embodied-official-alltasks-8way-lane{selected_lane}-100-20261011-stability-v6r{REVISION}',
                    command=command(script), task_priority=10,
                    description='Stability v6: reuse tiled capture resources, official support-arm replay, '
                                'restart on articulation changes, bounded retries, retained completed episodes; '
                                'immutable official plans/checkpoints/settings, embodied-world-model, priority10.')
        stem = f'{selected_model}-official-stability-v6r{REVISION}-lane{selected_lane}-job'
        if restart:
            suffix = '-resume-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            spec['name'] += suffix
            stem += suffix
        (OUTPUT / (stem + '.sh')).write_text(script)
        (OUTPUT / (stem + '.json')).write_text(json.dumps(spec, indent=2) + '\n')
        created = OUTPUT / (stem + '.created.json')
        if created.exists():
            result = json.loads(created.read_text())
        else:
            result = recovery_tools.summary(recovery_tools.call('CreateJob', spec))
            created.write_text(json.dumps(result, indent=2) + '\n')
        entry.setdefault('history', []).append({'job_id': entry['job_id'], 'name': entry['name'], 'state': current})
        entry.update(job_id=result['job_id'], name=result['name'], supersedes_job_id=entry['job_id'],
                     latest_state=result, create_response=result, recovery_version=6, stability_revision=REVISION)
        entry.pop('parallel_pilot', None)
        receipt['checked_at'] = datetime.now(timezone.utc).isoformat()
        recovery_tools.atomic_json(receipt_path, receipt)
        print('SUBMITTED', selected_model, selected_lane, result['job_id'], flush=True)


def diagnostic():
    source = (OUTPUT / 'collect_diagnostics.py').read_text()
    script = ('set -euo pipefail\n'
              'source /inspire/hdd3/project/agent-driven-world-model/ky26325/preconfigure_20261010/activate_robodojo.sh\n'
              'export PYTHONUNBUFFERED=1\npython -c ' + shlex.quote(source) + '\n')
    spec = json.loads((ROOT / 'recovery-v5/xr1-official-recovery-v5-lane4-job.json').read_text())
    spec.update(name='official-eval-stability-diagnostics-v6-20261011', command=command(script),
                max_running_time_ms='900000', task_priority=10,
                description='Read-only owned episode failures and sources; no model/simulator changes.')
    path = OUTPUT / 'diagnostics-job.json'
    path.write_text(json.dumps(spec, indent=2) + '\n')
    created = path.with_suffix('.created.json')
    if created.exists():
        result = json.loads(created.read_text())
    else:
        result = recovery_tools.summary(recovery_tools.call('CreateJob', spec))
        created.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('diagnostic', 'stop-old', 'deploy', 'resubmit', 'restart'))
    parser.add_argument('--model', choices=('xr1', 'openwam'))
    parser.add_argument('--lane', type=int)
    parser.add_argument('--failed-worker', action='store_true')
    args = parser.parse_args()
    if args.operation == 'diagnostic':
        diagnostic()
    elif args.operation == 'stop-old':
        stop_old()
    elif args.operation == 'deploy':
        deploy()
    else:
        with recovery_tools.submission_lock():
            resubmit(args.model, args.lane, restart=args.operation == 'restart',
                     failed_worker=args.failed_worker)
