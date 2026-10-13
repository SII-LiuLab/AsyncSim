"""Hourly, guarded recovery of the owned official QZ evaluation lanes."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parent
REPO = ROOT.parent.parent
sys.path.insert(0, str(ROOT))
import recovery_tools as recovery

PROJECT = 'project-7e1061b9-ba1f-4cea-a850-9e0ec009aff9'
RESTARTABLE = {'job_failed', 'job_stopped'}


def lane_key(entry):
    return f'{entry["model"]}:{entry["lane"]}'


def restart_groups(entries, states, completed, failed_workers=(), deferred=()):
    pending = [e for e in entries if states[e['job_id']]['status'] in RESTARTABLE
               and lane_key(e) not in completed and lane_key(e) not in deferred]
    xr1 = sorted((e for e in pending if e['model'] == 'xr1'), key=lambda e: e['lane'])
    # Preserve a previous pairing when possible; pair the remaining stopped lanes.
    groups = []
    for job_id in dict.fromkeys(e['job_id'] for e in xr1):
        pair = [e for e in xr1 if e['job_id'] == job_id]
        if len(pair) == 2:
            groups.append(pair)
            xr1 = [e for e in xr1 if e not in pair]
    groups.extend(xr1[index:index + 2] for index in range(0, len(xr1), 2))
    groups.extend([e] for e in pending if e['model'] == 'openwam')
    groups.extend([e] for e in entries if states[e['job_id']]['status'] == 'job_running'
                  and lane_key(e) in failed_workers and lane_key(e) not in completed
                  and lane_key(e) not in deferred)
    return groups


def restart_command(group, *, failed_worker=False):
    model = group[0]['model']
    if (ROOT / 'recovery-v7/deployment-report.json').exists():
        command = [sys.executable, str(ROOT / 'prepare_recovery_v7.py'), 'restart', '--model', model]
        command += (['--lanes', *(str(e['lane']) for e in group)] if len(group) == 2
                    else ['--lane', str(group[0]['lane'])])
        return command + (['--failed-worker'] if failed_worker else [])
    if len(group) == 2:
        return [sys.executable, str(OUTPUT / 'submit_parallel_pilot.py'), '--model', model,
                '--lanes', *(str(e['lane']) for e in group), '--submit']
    command = [sys.executable, str(ROOT / 'prepare_recovery_v6.py'), 'restart',
               '--model', model, '--lane', str(group[0]['lane'])]
    return command + (['--failed-worker'] if failed_worker else [])


def action_key(group):
    return '|'.join(sorted(lane_key(e) + ':' + e['job_id'] for e in group))


def uncertain_submission(group, attempts):
    selected = {(lane_key(e), e['job_id']) for e in group}
    for attempt in attempts.values():
        if attempt.get('status') in ('submitting', 'uncertain'):
            if selected.intersection(zip(attempt['lanes'], attempt['previous_jobs'])):
                return True
    return False


def inspect_logs(job_id, state, entries, completed):
    end = int(state.get('finished_at') or int(time.time() * 1000))
    result = recovery.call('GetJobLog', {'page_num': 1, 'page_size': 300,
        'filter': {'podNames': [job_id + '-worker-0'],
                   'start_timestamp_ms': str(end - 300000)}})
    observations, workers = {}, []
    for item in sorted(result.get('logs', []), key=recovery.log_order):
        message = item.get('message', '')
        start = message.find('{')
        if start < 0:
            continue
        try:
            event = json.loads(message[start:])
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get('event') == 'parallel_resource_sample':
            workers = event.get('workers', [])
        elif 'lane' in event:
            observations[str(event['lane'])] = {key: event.get(key) for key in (
                'event', 'task', 'completed', 'target', 'trial', 'model_alive', 'sim_alive', 'time_ns', 'error')}
    for worker in workers:
        entry = next((e for e in entries if e['lane'] == worker['lane']), None)
        if entry is not None and worker.get('returncode') == 0:
            completed[lane_key(entry)] = {'job_id': job_id, 'tasks': entry['tasks'],
                                         'evidence': 'parallel_worker_returncode_0'}
    return {'lanes': observations, 'workers': workers}


def verify_results(entries):
    import notebook_access
    source = (OUTPUT / 'aggregate_eval_results.py').read_text()
    code = "import json\nnamespace = {'__name__': 'result_verification'}\nexec(" + repr(source) + ", namespace)\n"
    selected = [{key: entry[key] for key in ('model', 'lane', 'tasks')} for entry in entries]
    code += "report = namespace['collect']()\nlanes = {}\nentries = " + repr(selected) + "\n"
    code += '''for entry in entries:
    model = report['models'][entry['model']]
    rows = [row for row in model['tasks'] if row['task'] in entry['tasks']]
    complete = len(rows) == len(entry['tasks']) and all(row['completed'] == row['target'] for row in rows)
    pending = [row for row in rows if row['completed'] < row['target']]
    layout_only = bool(pending) and all(
        row.get('progress', {}).get('event') == 'task_needs_layout_resolution'
        and row.get('supplemental_pending', 0) == 0 for row in pending)
    lanes[entry['model'] + ':' + str(entry['lane'])] = dict(complete=complete,
        deferred_layouts=layout_only, completed=sum(row['completed'] for row in rows),
        target=sum(row['target'] for row in rows),
        pending=[{key: row.get(key) for key in ('task','completed','target','unstable_layouts','progress')}
                 for row in pending])
print(json.dumps(dict(lanes=lanes, invalid_records={name: model['invalid_records']
                                                 for name, model in report['models'].items()})))
'''
    return json.loads(notebook_access.execute(code, timeout=120))


def run_once(restart=False):
    folder = OUTPUT / 'watchdog'
    folder.mkdir(exist_ok=True)
    with (folder / 'watchdog.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another watchdog is already running', flush=True)
            return 0
        state_path = folder / 'state.json'
        memory = json.loads(state_path.read_text()) if state_path.exists() else {}
        completed = memory.setdefault('completed', {})
        attempts = memory.setdefault('attempts', {})
        report = {'checked_at': datetime.now(timezone.utc).isoformat(), 'restart_enabled': restart,
                  'jobs': {}, 'health': {}, 'actions': [], 'alerts': [], 'errors': []}
        try:
            with recovery.submission_lock():
                receipt = json.loads((ROOT / 'submission-record.json').read_text())
            if receipt['project_id'] != PROJECT:
                raise ValueError('Unexpected project; refuse recovery')
            entries = receipt['jobs']
            failed_workers = set()
            if any(e['model'] not in ('xr1', 'openwam') for e in entries):
                raise ValueError('Unexpected model; refuse recovery')
            verification = verify_results(entries)
            report['verification'] = verification
            if any(verification['invalid_records'].values()):
                raise ValueError('Invalid evaluation records; refuse automated recovery until inspected')
            deferred = {key for key, value in verification['lanes'].items() if value['deferred_layouts']}
            for job_id in dict.fromkeys(e['job_id'] for e in entries):
                state = recovery.summary(recovery.call('GetJob', {'job_id': job_id}))
                if (state.get('project_id') != PROJECT or state.get('priority_name') != '10'
                        or state.get('framework_config', [{}])[0].get('image') != receipt['image']['address']):
                    raise ValueError('Project, priority or image changed; refuse recovery')
                report['jobs'][job_id] = state
            for job_id, state in report['jobs'].items():
                owned = [e for e in entries if e['job_id'] == job_id]
                if state['status'] == 'job_succeeded':
                    for e in owned:
                        completed[lane_key(e)] = {'job_id': job_id, 'tasks': e['tasks'],
                                                 'evidence': 'job_succeeded'}
                paired = any(e.get('parallel_pilot') for e in owned)
                if state['status'] == 'job_running' or (paired and state['status'] in RESTARTABLE):
                    try:
                        health = inspect_logs(job_id, state, owned, completed)
                        report['health'][job_id] = health
                        for worker in health['workers']:
                            failed = next((e for e in owned if e['lane'] == worker.get('lane')
                                           and e['model'] == 'xr1' and e.get('parallel_pilot')), None)
                            if failed and type(worker.get('returncode')) is int and worker['returncode'] != 0:
                                failed_workers.add(lane_key(failed))
                                report['alerts'].append({'lane': lane_key(failed), 'job_id': job_id,
                                                          'worker_returncode': worker['returncode']})
                    except Exception as error:
                        report['errors'].append({'job_id': job_id, 'stage': 'logs', 'error': str(error)})
                        # A stopped pair needs per-worker completion evidence before recovery.
                        if paired and state['status'] in RESTARTABLE:
                            raise
            completed = {key: value for key, value in completed.items()
                         if any(lane_key(e) == key and e['tasks'] == value['tasks'] for e in entries)
                         and verification['lanes'][key]['complete']}
            for entry in entries:
                if verification['lanes'][lane_key(entry)]['complete']:
                    completed[lane_key(entry)] = dict(job_id=entry['job_id'], tasks=entry['tasks'],
                                                     evidence='valid_episode_targets_verified')
                elif report['jobs'][entry['job_id']]['status'] == 'job_succeeded':
                    report['alerts'].append(dict(lane=lane_key(entry), job_id=entry['job_id'],
                        reason='Process succeeded but valid episode targets are not yet verified'))
            memory['completed'] = completed
            memory['deferred_layouts'] = sorted(deferred)
            report['deferred_layouts'] = sorted(deferred)
            report['lane_counts'] = dict(Counter(
                e['model'] + ':' + ('complete' if lane_key(e) in completed
                                   else 'worker_failed' if lane_key(e) in failed_workers
                                   else report['jobs'][e['job_id']]['status']) for e in entries))
            groups = restart_groups(entries, report['jobs'], completed, failed_workers, deferred)
            report['planned'] = [[lane_key(e) for e in group]
                                 for group in groups]
            for group in groups:
                key = action_key(group)
                action = {'lanes': [lane_key(e) for e in group], 'previous_jobs': [e['job_id'] for e in group]}
                if not restart:
                    action['status'] = 'dry_run'
                elif uncertain_submission(group, attempts):
                    action['status'] = 'needs_reconciliation'
                    report['errors'].append(dict(action, error='Prior submission outcome is uncertain; no duplicate submitted'))
                else:
                    # Persist the intent before CreateJob, so a crash cannot cause blind duplicate submissions.
                    attempts[key] = dict(action, status='submitting', checked_at=report['checked_at'])
                    recovery.atomic_json(state_path, memory)
                    try:
                        process = subprocess.run(restart_command(group, failed_worker=
                            report['jobs'][group[0]['job_id']]['status'] == 'job_running'), cwd=REPO, text=True,
                                                 capture_output=True, timeout=600, check=True)
                        with recovery.submission_lock():
                            updated = json.loads((ROOT / 'submission-record.json').read_text())
                        current = [e for e in updated['jobs'] if lane_key(e) in action['lanes']]
                        if len(current) != len(group) or any(e['job_id'] in action['previous_jobs'] for e in current):
                            raise RuntimeError('Submission did not update the lane receipt')
                        action.update(status='submitted', new_jobs=list(dict.fromkeys(e['job_id'] for e in current)),
                                      output=process.stdout[-6000:])
                    except Exception as error:
                        action.update(status='uncertain', error=str(error))
                        if isinstance(error, subprocess.CalledProcessError):
                            action['output'] = (error.stdout + error.stderr)[-6000:]
                        report['errors'].append(action.copy())
                    attempts[key] = action.copy()
                    recovery.atomic_json(state_path, memory)
                report['actions'].append(action)
        except Exception as error:
            report['errors'].append({'stage': 'snapshot', 'error': str(error)})
        recovery.atomic_json(state_path, memory)
        recovery.atomic_json(folder / 'latest.json', report)
        with (folder / 'history.jsonl').open('a') as handle:
            handle.write(json.dumps(report) + '\n')
        print(json.dumps(report, indent=2), flush=True)
        return int(bool(report['errors']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--restart', action='store_true')
    args = parser.parse_args()
    raise SystemExit(run_once(args.restart))
