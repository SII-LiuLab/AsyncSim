#!/usr/bin/env python3
"""Hourly, bounded recovery of an explicitly authorized frozen QZ eval roster."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import http.server
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


TERMINAL = {'job_failed', 'job_stopped', 'job_succeeded'}
ACTIVE = {'job_running', 'job_queuing', 'job_pending', 'job_creating', 'job_scheduling'}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path: Path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class QZ:
    def __init__(self, config):
        self.binary = config['qz_binary']
        self.auth = Path(config['auth_directory'])
        self.env = os.environ.copy()
        for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
            self.env.pop(key, None)
        self.env['QZ_CLI_CONFIG_DIR'] = str(self.auth)

    def call(self, action, body):
        result = subprocess.run([self.binary, 'train', action, '--data', json.dumps(body)],
            capture_output=True, text=True, env=self.env, timeout=100, check=True)
        response = json.loads(result.stdout)
        error = response.get('ResponseMetadata', {}).get('Error')
        if error:
            raise RuntimeError('QZ API error: ' + str(error))
        return response.get('Result', {})

    def create(self, request, probe_id):
        self.call('GetJob', {'job_id': probe_id})
        discovery = read(self.auth / 'cache/discovery-887aac214726.json')['result']

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def handle_request(self):
                self.server.forward_headers = dict(self.headers.items())
                self.rfile.read(int(self.headers.get('Content-Length', '0')))
                data = {'Result': discovery} if 'discovery' in self.path.lower() else {'Result': {}}
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())

            do_GET = handle_request
            do_POST = handle_request

        server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        server.forward_headers = {}
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            subprocess.run([self.binary, 'train', 'GetJob', '--server',
                f'http://127.0.0.1:{server.server_port}', '--data', json.dumps({'job_id': probe_id})],
                capture_output=True, env=self.env, timeout=40, check=True)
            headers = {k: v for k, v in server.forward_headers.items()
                if k.lower() not in {'host', 'content-length', 'accept-encoding'}}
            if not {'authorization', 'x-inspire-client-source'} <= {k.lower() for k in headers}:
                raise RuntimeError('CLI credential forwarding failed')
        finally:
            server.shutdown()
            server.server_close()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request('https://qz.sii.edu.cn/api/v2/train?Action=CreateJobConsole',
            data=json.dumps(request).encode(), headers=headers, method='POST')
        with opener.open(req, timeout=90) as response:
            body = json.load(response)
        if body.get('ResponseMetadata', {}).get('Error'):
            raise RuntimeError('CreateJobConsole rejected request')
        created = body.get('Result', {})
        if not created.get('job_id'):
            raise RuntimeError('CreateJobConsole returned no job ID; reconcile before retry')
        return created


def decision(job: dict, *, allow_stopped=False) -> str:
    if job['status'] in ACTIVE:
        return 'leave_active_untouched'
    if job['status'] == 'job_stopped' and not allow_stopped:
        return 'stopped_requires_authorization'
    if job['status'] in TERMINAL:
        return 'inspect_terminal_artifacts'
    return 'unknown_state_no_action'


def stopped_job_evidence(qz, job):
    events = []
    for page in range(1, 21):
        result = qz.call('ListJobEvents', {'page_number': page, 'page_size': 100,
            'filter': {'object_ids': [job['job_id']], 'object_type': 'job'}})
        entries = result.get('events', [])
        events.extend(entries)
        total = result.get('total')
        if not entries or (total is not None and len(events) >= int(total)) or len(entries) < 100:
            if total is not None and len(events) < int(total):
                raise ValueError('Incomplete stopped-job event history')
            break
    else:
        raise ValueError('Stopped-job event history exceeded pagination limit')
    stops = [event for event in events if event.get('object_id') == job['job_id']
        and event.get('object_type') == 'job' and event.get('reason') == 'StopJob']
    evidence = {'job_id': job['job_id'], 'checked_at': now(), 'pages_read': page,
        'event_total': len(events), 'classification': 'unconfirmed_stop', 'stop_events': stops}
    if not stops:
        return evidence
    try:
        timestamps = [int(event.get('last_timestamp') or event['first_timestamp']) for event in stops]
    except (KeyError, TypeError, ValueError):
        return evidence
    # Earlier automatic stops must never override a later manual cancellation.
    latest = [event for event, stamp in zip(stops, timestamps) if stamp == max(timestamps)]
    evidence['stop_events'] = latest
    message = 'the train job is stopping because its cpu/gpu/mem usage has not met '
    message += 'the auto-recycle rules set by the manager.'
    if all(event.get('from') == 'inspire-studio-backend'
            and event.get('message', '').strip().lower() == message for event in latest):
        evidence['classification'] = 'platform_auto_recycle'
    return evidence


def check_owned(job, row, project):
    template = row['request_template']
    for field in ('project_id', 'workspace_id', 'dataset_info'):
        if job.get(field) != template[field]:
            raise ValueError('Ownership/dataset mismatch: ' + field)
    if job['project_id'] != project or job['gpu_count'] != row['gpus'] or job['priority_name'] != '10':
        raise ValueError('Ownership/resources/priority changed')
    if job['command'] != row['current_command']:
        raise ValueError('Job command differs from authorized receipt')


def cpu_run(row, command, log):
    root = Path(row['recovery_root'])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu',
        PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', PYTHONPATH=f'{root}/manimux:{root}:{root}/scripts')
    result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=900)
    save(log, {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr[-8000:]})
    if result.returncode:
        raise RuntimeError('Artifact validation/migration failed: ' + str(log))
    return json.loads(result.stdout.splitlines()[-1])


def migrate(row, destination: Path, evidence: Path):
    root = Path(row['recovery_root'])
    source = Path(row['result_root'])
    if row['mode'] == 'native_sync':
        command = [row['runtime_python'], '-u', str(root / 'scripts/migrate_native_eval_results.py'),
            '--source', str(source), '--destination', str(destination), '--plan', row['recovery_plan'],
            '--checkpoint', row['checkpoint_root'], '--num-envs', str(row['num_envs']),
            '--predecessor-job-id', row['job_id']]
    else:
        command = [row['runtime_python'], '-u', str(root / 'scripts/migrate_async_eval_results.py'),
            '--model', row['model'], '--source', str(source), '--destination', str(destination),
            '--plan', row['recovery_plan'], '--checkpoint-base', row['checkpoint_base'],
            '--num-envs', str(row['num_envs']), '--gpus', str(row['gpus']),
            '--policy-gpus', *map(str, row['policy_gpus']), '--predecessor-job-id', row['job_id']]
    return cpu_run(row, command, evidence / 'migration.json')


def collect_failure(qz, row, evidence):
    entries = []
    result = qz.call('GetJobLog', {'page_num': 1, 'page_size': 300,
        'filter': {'podNames': [row['job_id'] + '-worker-0']}})
    entries.extend(result.get('logs', []))
    save(evidence / 'platform-logs.json', result)
    output = Path(row['result_root'])
    gate = read(output / 'node-gate/node-gate.json')
    summary = read(output / 'campaign-summary.json')
    texts = [str(e.get('message', '')) for e in entries]
    patterns = ('out of memory', 'oomkilled', 'incompatible_driver', 'jax device execution failed',
        'native policy exited', 'unstable', 'connectionrefused', 'timeout', 'reclaim', 'preempt')
    matches = sorted({p for p in patterns if p in '\n'.join(texts).lower()})
    stop_evidence = row.get('stop_evidence', {})
    auto_recycled = (stop_evidence.get('job_id') == row['job_id']
        and stop_evidence.get('classification') == 'platform_auto_recycle')
    label = 'platform_auto_recycle' if auto_recycled else (
        ','.join(matches) or ('node_gate' if gate and not gate.get('passed') else 'incomplete_eval'))
    report = {'label': label, 'node_gate': gate, 'summary': summary,
        'platform_status': row.get('latest_status'), 'captured_at': now(), 'stop_evidence': stop_evidence}
    save(evidence / 'failure.json', report)
    return label


def request_for(row, generation):
    root = row['recovery_root']
    destination = f'{root}/recoveries/{row["key"]}/g{generation:03d}'
    launcher = 'run_pi05_eval_campaign.py' if row['model'] == 'pi05' else 'run_openwam_eval_campaign.py'
    argv = [row['runtime_python'], '-u', f'scripts/{launcher}', '--mode', row['mode'],
        '--gpus', str(row['gpus']), '--num-envs', str(row['num_envs']), '--policy-gpus',
        *map(str, row['policy_gpus']), '--plan', row['recovery_plan'], '--output', destination]
    shell = '\n'.join(['set -euo pipefail',
        f'source {shlex.quote(row["shared_base"] + "/preconfigure_20261010/activate_robodojo.sh")}',
        f'export PYTHONPATH={shlex.quote(root + "/manimux:" + root)}',
        'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false',
        'cd ' + shlex.quote(root), 'exec ' + shlex.join(argv)])
    request = {**row['request_template'], 'task_priority': 10, 'max_running_time_ms': '604800000',
        'name': f'{row["model"]}-own-{row["key"]}-hourly-20261019-g{generation:03d}',
        'command': 'bash -lc ' + shlex.quote(shell),
        'description': 'Authorized hourly recovery. Own trained checkpoint; native sync or async serial/no RTC. '
            'One visit per official layout, 100 valid or candidate exhaustion. Explicit unstable excluded '
            'from scoring. Validated predecessor results retained. RoboDojo source unchanged. Mounted v1.'}
    return request, destination


def recover(qz, config, row, directory):
    generation = row.get('generation', 0) + 1
    evidence = directory / 'attempts' / row['model'] / row['key'] / f'g{generation:03d}'
    evidence.mkdir(parents=True, exist_ok=True)
    request, destination = request_for(row, generation)
    migration = migrate(row, Path(destination), evidence)
    if migration['passed']:
        row.update(state='completed', completion=migration, checked_at=now())
        return
    label = collect_failure(qz, row, evidence)
    previous = row.get('last_failure', {})
    unchanged = previous.get('label') == label and migration['completed'] <= previous.get('completed', -1)
    count = previous.get('consecutive', 0) + 1 if unchanged else 1
    row['last_failure'] = {'label': label, 'completed': migration['completed'], 'consecutive': count}
    if count > config['same_failure_retry_limit']:
        row.update(state='blocked_repeated_failure', checked_at=now())
        return
    # Persist an intent before the API call; a timeout is reconciled by name, never blind retry.
    path = evidence / 'request.json'
    if path.exists() and read(path) != request:
        raise ValueError('Submission intent changed')
    save(path, request)
    listing = qz.call('ListJobs', {'workspace_id': request['workspace_id'],
        'project_ids': [config['project_id']], 'scope': 'TASK_LIST_SCOPE_MINE',
        'keyword': request['name'], 'page_size': 100, 'PageNumber': 1})
    matches = [j for j in listing.get('jobs', []) if j['name'] == request['name']]
    if len(matches) > 1:
        raise ValueError('Duplicate submission names require manual reconciliation')
    created_file = evidence / 'created.json'
    if matches:
        if matches[0]['command'] != request['command']:
            raise ValueError('Existing submission command differs')
        created = {'job_id': matches[0]['job_id'], 'reconciled': True}
    elif created_file.exists():
        created = read(created_file)
    else:
        intent = evidence / 'submission-attempt.json'
        if intent.exists():
            raise RuntimeError('Ambiguous submission; no automatic duplicate')
        save(intent, {'name': request['name'], 'at': now()})
        created = qz.create(request, row['job_id'])
        save(created_file, created)
    job = qz.call('GetJob', {'job_id': created['job_id']})
    updated = {**row, 'job_id': job['job_id'], 'current_command': request['command']}
    check_owned(job, updated, config['project_id'])
    save(evidence / 'verified-job.json', job)
    row.setdefault('history', []).append({k: row.get(k) for k in
        ('job_id', 'result_root', 'source_root', 'generation', 'last_failure')})
    row.update(job_id=job['job_id'], current_command=request['command'], generation=generation,
        result_root=destination, source_root=row['recovery_root'], plan=row['recovery_plan'],
        latest_status=job['status'], state='resubmitted', checked_at=now(), migration=migration)
    print(json.dumps({'event': 'eval_resubmitted', 'model': row['model'], 'key': row['key'],
        'job_id': job['job_id'], 'status': job['status'], 'completed_reused': migration['completed'],
        'skipped': migration['skipped']}), flush=True)


def tick(directory: Path, qz, config, state):
    for row in state['jobs']:
        try:
            if (directory / 'STOP').exists():
                return
            if row.get('state') in {'completed', 'blocked_repeated_failure'}:
                continue
            job = qz.call('GetJob', {'job_id': row['job_id']})
            check_owned(job, row, config['project_id'])
            row.update(latest_status=job['status'], checked_at=now())
            allow_stopped = row['job_id'] in config['authorized_stopped_job_ids']
            if job['status'] == 'job_stopped' and config.get('recover_platform_auto_recycle', False):
                row['stop_evidence'] = stopped_job_evidence(qz, job)
                allow_stopped |= row['stop_evidence']['classification'] == 'platform_auto_recycle'
            action = decision(job, allow_stopped=allow_stopped)
            row['state'] = action
            if action == 'inspect_terminal_artifacts':
                confirmed = qz.call('GetJob', {'job_id': row['job_id']})
                if confirmed['status'] != job['status']:
                    row['state'] = 'terminal_state_changed_wait'
                else:
                    recover(qz, config, row, directory)
            row.pop('monitor_error', None)
        except Exception as error:
            # Do not emit CLI stdout/stderr: credential helpers may include sensitive responses.
            row.update(monitor_error=type(error).__name__ + ': ' + str(error)[:500], error_at=now())
        state.update(checked_at=now(), next_check_at_epoch=time.time() + config['interval_seconds'])
        save(directory / 'state.json', state)
    save(directory / 'checks' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.json'), state)
    print(json.dumps({'event': 'hourly_check_complete', 'checked_at': state['checked_at'],
        'jobs': [{'model': r['model'], 'key': r['key'], 'job_id': r['job_id'],
            'platform': r.get('latest_status'), 'state': r.get('state'), 'error': r.get('monitor_error')}
            for r in state['jobs']]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    config = read(args.control / 'config.json')
    qz = QZ(config)
    if args.probe:
        first = read(args.control / 'state.json')['jobs'][0]
        job = qz.call('GetJob', {'job_id': first['job_id']})
        check_owned(job, first, config['project_id'])
        print(json.dumps({'api_access_verified': True, 'job_id': job['job_id'], 'status': job['status']}))
        return
    with (args.control / '.monitor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (args.control / 'STOP').exists():
            state = read(args.control / 'state.json')
            tick(args.control, qz, config, state)
            if args.once or all(r.get('state') == 'completed' for r in state['jobs']):
                return
            for _ in range(config['interval_seconds']):
                if (args.control / 'STOP').exists():
                    return
                time.sleep(1)


if __name__ == '__main__':
    main()
