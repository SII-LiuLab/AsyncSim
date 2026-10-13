"""Query and submit owned evaluation jobs, preserving sanitized evidence."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent


@contextmanager
def submission_lock():
    with (ROOT / '.submission.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def call(action, body, service='train'):
    env = os.environ.copy()
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        env.pop(key, None)
    response = subprocess.run(['/home/jw/.local/bin/qz', service, action, '--data', json.dumps(body)],
                              env=env, capture_output=True, text=True, check=True, timeout=90)
    data = json.loads(response.stdout)
    error = data.get('ResponseMetadata', {}).get('Error')
    if error:
        raise RuntimeError(error)
    return data['Result']


def summary(result):
    fields = ('job_id', 'name', 'status', 'node_infos', 'gpu_count', 'task_priority',
              'priority_name', 'project_id', 'project_en_name', 'logic_compute_group_id',
              'logic_compute_group_name', 'created_at', 'finished_at', 'max_running_time_ms')
    result = {key: value for key, value in result.items() if key in fields or key == 'framework_config'}
    if 'framework_config' in result:
        result['framework_config'] = [{key: item[key] for key in ('image', 'image_type', 'instance_count')
                                        if key in item} for item in result['framework_config']]
    return result


def logs(job_id):
    entries = {}
    for page in range(1, 11):
        result = call('GetJobLog', {'page_num': page, 'page_size': 300,
                                  'filter': {'podNames': [job_id + '-worker-0']}})
        for item in result.get('logs', []):
            entries[item.get('log_id', item.get('time', '') + item.get('message', ''))] = item
        if page * 300 >= result.get('total', 0) or not result.get('logs'):
            break
    lines = sorted(entries.values(), key=log_order)
    return '\n'.join(re.sub(r'https?://[^\s"\\]+', '[redacted-url]', item.get('message', ''))
                     for item in lines)


def log_order(item):
    timestamp = item.get('time', '')
    if '.' in timestamp:
        seconds, fraction = timestamp.split('.', 1)
        return seconds, re.split('[+Z-]', fraction)[0].ljust(9, '0')
    return item.get('timestamp_str', ''), ''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('snapshot', 'logs', 'create', 'job', 'events'))
    parser.add_argument('target', nargs='?')
    args = parser.parse_args()
    if args.operation == 'snapshot':
        path = ROOT / 'submission-record.json'
        receipt = json.loads(path.read_text())
        for entry in receipt['jobs']:
            current = summary(call('GetJob', {'job_id': entry['job_id']}))
            assert current['project_id'] == receipt['project_id']
            assert current['priority_name'] == '10' and current['gpu_count'] == 1
            assert current['framework_config'][0]['image'] == receipt['image']['address']
            entry['latest_state'] = current
            print('JOB', entry['model'], entry['lane'], json.dumps(current), flush=True)
        receipt['checked_at'] = datetime.now(timezone.utc).isoformat()
        atomic_json(path, receipt)
    elif args.operation == 'logs':
        output = logs(args.target)
        (ROOT / 'recovery-v3' / (args.target + '.stdout.log')).write_text(output + '\n')
        print(output)
    elif args.operation == 'job':
        print(json.dumps(summary(call('GetJob', {'job_id': args.target})), indent=2))
    elif args.operation == 'create':
        path = Path(args.target)
        job = json.loads(path.read_text())
        assert job['project_id'] == 'project-7e1061b9-ba1f-4cea-a850-9e0ec009aff9'
        assert job['task_priority'] == 10
        result = summary(call('CreateJob', job))
        path.with_suffix('.created.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
    else:
        result = call('ListJobEvents', {'page_number': 1, 'page_size': 30,
                                      'filter': {'object_ids': [args.target], 'object_type': 'job'}})
        for event in result.get('events', []):
            print(json.dumps({key: event[key] for key in ('reason', 'message', 'first_timestamp', 'last_timestamp')
                              if key in event}))


if __name__ == '__main__':
    with submission_lock():
        main()
