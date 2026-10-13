"""Additive recovery deployment: preserve live v6 sources and immutable results."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import notebook_access
from prepare_recovery_v4 import command
from prepare_recovery_v6 import failed_parallel_worker
import recovery_tools as recovery

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'recovery-v7'
REPO = ROOT.parent.parent
REMOTE = '/inspire/hdd3/project/agent-driven-world-model/ky26325/official_eval_20261010'
PROJECT = 'project-7e1061b9-ba1f-4cea-a850-9e0ec009aff9'


def deploy():
    source = (ROOT / 'recovery-v6/run_eval_stable.py').read_bytes()
    release = hashlib.sha256(source).hexdigest()
    payload = base64.b64encode(source).decode()
    simulator_sha = hashlib.sha256((REPO / 'async_server/robodojo.py').read_bytes()).hexdigest()
    layout_sha = hashlib.sha256((REPO / 'RoboDojo/env/scene_manager/layout_manager.py').read_bytes()).hexdigest()
    receipt = json.loads((ROOT / 'submission-record.json').read_text())
    lane_tasks = {e['model']: e['tasks'] for e in receipt['jobs']
                  if (e['model'], e['lane']) in (('xr1', 1), ('openwam', 0))}
    code = f'''from pathlib import Path
import base64, hashlib, json
base = Path({REMOTE!r})
source = base64.b64decode({payload!r})
release = {release!r}
lane_tasks = {lane_tasks!r}
expected = {{'async_server/robodojo.py': {simulator_sha!r},
             'RoboDojo/env/scene_manager/layout_manager.py': {layout_sha!r}}}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def put(path, data):
    if path.exists():
        assert path.read_bytes() == data, 'Refuse to overwrite a released file: ' + str(path)
    else:
        path.write_bytes(data)
reports = {{}}
for model, lane in (('xr1', 1), ('openwam', 0)):
    root = base / model
    for name, value in expected.items():
        assert sha(root / name) == value, 'Simulator source changed: ' + name
    folder = root / 'deployment/recovery-v7' / release
    folder.mkdir(parents=True, exist_ok=True)
    supervisor = folder / 'run_eval_stable.py'
    put(supervisor, source)
    config_dir = root / 'deployment/configs' / str(lane)
    profile = root / ('async_config/profiles/manimux_' + model + '_zero_delay.yml')
    if model == 'xr1':
        # Use the exact profile declared by the existing official driver.
        import ast
        tree = ast.parse((root / 'deployment/run_eval.py').read_text())
        assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == 'PROFILE' for t in node.targets))
        profile = root / assignment.value.right.value
    station = config_dir / 'station.yaml'
    deployment = hashlib.sha256(b''.join((root / 'deployment' / name).read_bytes() for name in
        ('source-manifest.json', 'eval-plan.json', 'checkpoint-manifest.json'))
        + station.read_bytes() + profile.read_bytes()).hexdigest()
    plan = json.loads((root / 'deployment/eval-plan.json').read_text())
    run = root / 'async_eval_result' / (model + '_official_serial_20261010')
    evidence, scopes = {{}}, {{}}
    for task in plan['tasks']:
        if task['name'] not in lane_tasks[model]:
            continue
        directory = run / task['name']
        candidates = []
        for episode in task['episodes'][:100]:
            trial = directory / ('trial%03d' % episode['trial'])
            if (trial / 'completed.json').exists():
                continue
            for path in trial.glob('attempt-*/failure.json'):
                record = json.loads(path.read_text())
                if (record.get('episode') == episode and record.get('stage') == 'rollout'
                        and record.get('error') == 'Benchmark exited with code 42'
                        and 'unstable_layout:' in record.get('runner_tail', '')):
                    candidates.append(path)
        if not candidates:
            continue
        experiment = sha(config_dir / (task['name'] + '.yaml'))
        records = list(directory.glob('trial*/completed.json'))
        assert records, 'Cannot establish historical configuration without a completed record'
        for completed in records:
            record = json.loads(completed.read_text())
            assert record['experiment_sha256'] == experiment and record['deployment_sha256'] == deployment
        scopes[task['name']] = dict(experiment_sha256=experiment, deployment_sha256=deployment,
                                   simulator_sources=expected)
        evidence.update({{str(path): sha(path) for path in candidates}})
    legacy = folder / 'legacy-evidence.json'
    # The first evidence snapshot stays immutable, even while a v6 job is still running.
    if not legacy.exists():
        put(legacy, (json.dumps(dict(files=evidence, task_scopes=scopes), indent=2) + '\\n').encode())
    files = dict(expected)
    files[str(supervisor.relative_to(root))] = release
    files[str(legacy.relative_to(root))] = sha(legacy)
    manifest = folder / 'manifest.json'
    put(manifest, (json.dumps(dict(version=7, files=files,
        scope='Supervisor only; official reset checks, plans, checkpoints and completed records unchanged'),
        indent=2) + '\\n').encode())
    reports[model] = dict(release=release, supervisor=str(supervisor.relative_to(root)),
                         manifest=str(manifest.relative_to(root)), legacy=str(legacy.relative_to(root)),
                         legacy_failures=len(json.loads(legacy.read_text())['files']))
    index = root / 'deployment/recovery-v7/supplement-index.json'
    if index.exists():
        info = json.loads(index.read_text())
        assert sha(root / info['path']) == info['sha256'], 'Supplement provenance changed'
        reports[model].update(supplement=info['path'], supplement_sha256=info['sha256'])
print(json.dumps(reports))
'''
    report = json.loads(notebook_access.execute(code, timeout=120))
    OUTPUT.mkdir(exist_ok=True)
    recovery.atomic_json(OUTPUT / 'deployment-report.json', report)
    print(json.dumps(report, indent=2), flush=True)


def restart(model, lanes, *, replace_active=False, failed_worker=False):
    if len(lanes) != len(set(lanes)) or not 1 <= len(lanes) <= 2:
        raise ValueError('Select one lane or two independent XR1 lanes')
    if len(lanes) == 2 and model != 'xr1':
        raise ValueError('OpenWAM lanes remain single-GPU jobs')
    report = json.loads((OUTPUT / 'deployment-report.json').read_text())[model]
    receipt_path = ROOT / 'submission-record.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt['project_id'] != PROJECT:
        raise ValueError('Unexpected evaluation project')
    entries = [e for e in receipt['jobs'] if e['model'] == model and e['lane'] in lanes]
    if len(entries) != len(lanes):
        raise ValueError('Unknown lane')
    states = {}
    for entry in entries:
        state = recovery.summary(recovery.call('GetJob', {'job_id': entry['job_id']}))
        states[entry['lane']] = state
        if (state['project_id'] != PROJECT or state['priority_name'] != '10'
                or state['framework_config'][0]['image'] != receipt['image']['address']):
            raise ValueError('Previous project, priority or image changed')
        detached = failed_worker and failed_parallel_worker(entry) and state['status'] == 'job_running'
        if state['status'] not in {'job_failed', 'job_stopped'} and not detached:
            if (not replace_active or len(entries) != 1 or entry.get('parallel_pilot')
                    or state['status'] not in {'job_running', 'job_queuing', 'job_pending'}):
                raise RuntimeError('Refuse to duplicate active/completed lanes or interrupt a paired peer')
            try:
                recovery.call('StopJob', {'job_id': entry['job_id']})
            except KeyError:
                # The platform's successful StopJob response can omit Result.
                pass
            state = recovery.summary(recovery.call('GetJob', {'job_id': entry['job_id']}))
            if state['status'] not in {'job_stopped', 'job_failed'}:
                raise RuntimeError('Wait for previous lane termination before submitting')
            states[entry['lane']] = state
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    stem = model + '-stability-v7-lanes' + '-'.join(map(str, lanes)) + '-' + stamp
    template = ROOT / f'recovery-v6/{model}-official-stability-v6r2-lane{entries[0]["lane"]}-job'
    script = template.with_suffix('.sh').read_text().split('\nprintf "STABILITY_V6_EVAL_START')[0]
    args = ['--skip-unstable', '--manifest', report['manifest'], '--legacy-evidence', report['legacy']]
    if report.get('supplement'):
        args += ['--supplement', report['supplement'], '--supplement-sha256', report['supplement_sha256']]
    launcher = ['deployment/envs/runtime/bin/python', '-u', report['supervisor'], '--model', model]
    if len(entries) == 1:
        entry = entries[0]
        script += '\nexec ' + shlex.join(launcher + ['--lane', str(entry['lane']), '--episodes', '100',
                                                    *args, '--tasks', *entry['tasks']]) + '\n'
    else:
        parallel = (ROOT / 'recovery-v6/run_eval_parallel.py').read_text()
        original = "str(root / 'deployment/run_eval_stable_v6.py'), '--model', model,"
        updated = 'str(root / ' + repr(report['supervisor']) + '), ' + ', '.join(map(repr, args)) + ", '--model', model,"
        if parallel.count(original) != 1:
            raise ValueError('Parallel launcher changed; revalidate before pairing')
        parallel = parallel.replace(original, updated)
        script += '\nexec deployment/envs/runtime/bin/python -u -c ' + shlex.quote(parallel)
        script += ' --root ' + shlex.quote(REMOTE + '/' + model) + ' --model ' + model
        script += ' --workers-json ' + shlex.quote(json.dumps([{k: e[k] for k in ('lane', 'tasks')} for e in entries]))
        script += ' --output ' + shlex.quote(REMOTE + '/' + model + '/deployment/parallel-pilots/' + stem) + '\n'
    subprocess.run(['bash', '-n'], input=script, text=True, check=True)
    spec = json.loads(template.with_suffix('.json').read_text())
    spec.update(name=stem, command=command(script), task_priority=10,
                description='Scoped persistent reset-failure quarantine; resume valid outcomes, unchanged official '
                            'checkpoints/settings, embodied-world-model, priority10; additive v7 deployment.')
    spec['framework_config'][0]['image'] = receipt['image']['address']
    recovery.atomic_json(OUTPUT / (stem + '.json'), spec)
    (OUTPUT / (stem + '.sh')).write_text(script)
    recovery.atomic_json(OUTPUT / (stem + '-previous-receipt.json'), receipt)
    # Persist an uncertainty guard before requesting a billable allocation.
    intent = OUTPUT / f'{model}-lanes{"-".join(map(str, lanes))}-intent.json'
    if intent.exists() and json.loads(intent.read_text()).get('status') == 'submitting':
        raise RuntimeError('Prior submission outcome is uncertain; reconcile before resubmitting')
    recovery.atomic_json(intent, dict(status='submitting', stem=stem))
    result = recovery.summary(recovery.call('CreateJob', spec))
    recovery.atomic_json(OUTPUT / (stem + '.created.json'), result)
    for entry in entries:
        old = entry['job_id']
        entry.setdefault('history', []).append(dict(job_id=old, name=entry['name'], state=states[entry['lane']]))
        entry.update(job_id=result['job_id'], name=result['name'], supersedes_job_id=old,
                     latest_state=result, create_response=result, recovery_version=7,
                     recovery_release=report['release'])
        entry.pop('parallel_pilot', None)
        if len(entries) == 2:
            entry['parallel_pilot'] = dict(workers=[{k: e[k] for k in ('lane', 'tasks')} for e in entries],
                output=REMOTE + '/' + model + '/deployment/parallel-pilots/' + stem)
    receipt['checked_at'] = datetime.now(timezone.utc).isoformat()
    recovery.atomic_json(receipt_path, receipt)
    recovery.atomic_json(intent, dict(status='submitted', job_id=result['job_id']))
    print('SUBMITTED', model, lanes, result['job_id'], flush=True)


def supplement():
    """Publish shared, deterministic unused official-layout queues after reset preflight."""
    report = json.loads((OUTPUT / 'deployment-report.json').read_text())
    code = f'''from pathlib import Path
import hashlib, json
base = Path({REMOTE!r})
probe = base / 'openwam/deployment/recovery-v7'
tasks = {{'fill_egg_holder': (0,28,84,0,27), 'general_pickup': (1,5,16,1,4)}}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
plans = {{model: json.loads((base/model/'deployment/eval-plan.json').read_text()) for model in ('xr1','openwam')}}
queues, excluded, evidence = {{}}, {{}}, {{}}
for task, (seed, layout, trial, control_seed, control_layout) in tasks.items():
    official = probe / ('probes-r3/' + task + '-s%d-l%d-official.json' % (seed,layout))
    asynchronous = probe / ('probes-r4/' + task + '-s%d-l%d-async.json' % (seed,layout))
    control = probe / ('probes-r4/' + task + '-s%d-l%d-official.json' % (control_seed,control_layout))
    candidate = probe / ('probes-r4/' + task + '-s0-l34-official.json')
    for path, mode in ((official,'official'),(asynchronous,'async')):
        result = json.loads(path.read_text())
        assert (result['task'],result['eval_seed'],result['layout_id'],result['mode']) == (task,seed,layout,mode)
        assert result['stable'] is False and result['error_type'] in ('UnStableError','UnstableLayoutError')
        assert result.get('actors') and not result.get('setup_error'), 'Not a physical stability diagnosis'
    for path in (control,candidate):
        result = json.loads(path.read_text())
        assert result['stable'] is True and not result.get('error') and not result.get('setup_error')
    selected = next(t for t in plans['openwam']['tasks'] if t['name'] == task)['episodes'][:100]
    peer = next(t for t in plans['xr1']['tasks'] if t['name'] == task)['episodes'][:100]
    assert selected == peer, 'Both models must share original trial identities'
    episode = next(e for e in selected if e['trial'] == trial)
    assert (episode['eval_seed'],episode['layout_id']) == (seed,layout)
    for model in ('xr1','openwam'):
        run = base/model/'async_eval_result'/(model+'_official_serial_20261010')/task
        assert not (run/('trial%03d' % trial)/'completed.json').exists(), 'Never discard a valid policy result'
    used = {{(e['eval_seed'],e['layout_id']) for e in selected}}
    available = []
    for new_seed in (0,1,2):
        folder = base/'openwam/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5'/str(new_seed)
        for path in folder.glob(task + '_*.json'):
            layout_id = int(path.stem.rsplit('_',1)[1])
            if (new_seed,layout_id) not in used:
                available.append((new_seed,layout_id,path))
    available.sort()
    assert available and available[0][:2] == (0,34), 'The preflight must test the first deterministic replacement'
    queues[task] = []
    for number, (new_seed,layout_id,path) in enumerate(available,100):
        peer_path = base/'xr1/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5'/str(new_seed)/path.name
        assert sha(path) == sha(peer_path), 'Replacement assets differ between models'
        queues[task].append(dict(trial=number,eval_seed=new_seed,layout_id=layout_id,layout_sha256=sha(path)))
    excluded[task] = [dict(episode=episode,reason='official_reset_unstable',
                          diagnosis_sha256=sha(official),async_diagnosis_sha256=sha(asynchronous))]
    evidence[task] = {{str(path.relative_to(base)): sha(path) for path in (official,asynchronous,control,candidate)}}
result = {{}}
for model in ('xr1','openwam'):
    root = base/model
    data = dict(version=1,original_plan_sha256=sha(root/'deployment/eval-plan.json'),
        tasks=queues,excluded=excluded,reset_preflight_evidence=evidence,
        sampling_policy='Finish runnable original trials, then unused official layouts sorted by eval_seed/layout_id; '
                        'skip solely on pre-action official physical stability checks, stop at 100 valid outcomes; '
                        'identical queues/exclusions for both models, never filter policy failures.')
    raw = (json.dumps(data,indent=2)+'\\n').encode()
    identity = hashlib.sha256(raw).hexdigest()
    path = root/'deployment/recovery-v7'/('supplement-'+identity+'.json')
    if path.exists():
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    index = root/'deployment/recovery-v7/supplement-index.json'
    info = dict(path=str(path.relative_to(root)),sha256=identity)
    if index.exists():
        assert json.loads(index.read_text()) == info, 'Do not silently replace an active supplemental plan'
    else:
        temporary = index.with_suffix('.tmp')
        temporary.write_text(json.dumps(info,indent=2)+'\\n')
        temporary.replace(index)
    result[model] = info
print(json.dumps(result))
'''
    result = json.loads(notebook_access.execute(code, timeout=180))
    for model, info in result.items():
        report[model]['supplement'] = info['path']
        report[model]['supplement_sha256'] = info['sha256']
    recovery.atomic_json(OUTPUT / 'deployment-report.json', report)
    recovery.atomic_json(OUTPUT / 'supplement-deployment.json', result)
    print(json.dumps(result, indent=2), flush=True)


def archive_probes():
    code = f'''from pathlib import Path
import hashlib, json
root = Path({REMOTE!r})/'openwam'
folder = root/'deployment/recovery-v7'
reports = {{}}
for relative in ('probes-r3/fill_egg_holder-s0-l28-official.json',
                 'probes-r3/general_pickup-s1-l5-official.json'):
    path = folder/relative
    reports[relative] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            report=json.loads(path.read_text()))
for path in sorted((folder/'probes-r4').glob('*.json')):
    reports[str(path.relative_to(folder))] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                                report=json.loads(path.read_text()))
sources = {{}}
for relative in ('deployment/layout_probe_v7.py','deployment/layout_probe_v7_r4.py',
                 'async_server/robodojo.py','RoboDojo/src/eval_client/eval_env.py',
                 'RoboDojo/env/scene_manager/layout_manager.py'):
    sources[relative] = hashlib.sha256((root/relative).read_bytes()).hexdigest()
print(json.dumps(dict(reports=reports,source_sha256=sources)))
'''
    evidence = json.loads(notebook_access.execute(code, timeout=120))
    evidence['archived_at'] = datetime.now(timezone.utc).isoformat()
    recovery.atomic_json(OUTPUT / 'reset-probe-evidence.json', evidence)
    print('ARCHIVED_RESET_REPORTS', len(evidence['reports']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('deploy', 'restart', 'supplement', 'archive'))
    parser.add_argument('--model', choices=('xr1', 'openwam'))
    parser.add_argument('--lane', type=int)
    parser.add_argument('--lanes', type=int, nargs=2)
    parser.add_argument('--replace-active', action='store_true')
    parser.add_argument('--failed-worker', action='store_true')
    args = parser.parse_args()
    with recovery.submission_lock():
        if args.operation == 'deploy':
            deploy()
        elif args.operation == 'supplement':
            supplement()
        elif args.operation == 'archive':
            archive_probes()
        else:
            if not args.model or (args.lane is None) == (args.lanes is None):
                parser.error('Select model and exactly one of --lane / --lanes')
            restart(args.model, [args.lane] if args.lane is not None else args.lanes,
                    replace_active=args.replace_active, failed_worker=args.failed_worker)
