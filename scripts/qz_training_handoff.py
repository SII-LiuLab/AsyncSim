"""Validate an owned training-job handoff before stopping its predecessor."""
import hashlib

TERMINAL = {'job_stopped', 'job_failed', 'job_succeeded'}


def handoff_ready(baseline, candidate, evidence, plan):
    if plan['baseline_job_id'] == plan['candidate_job_id']:
        raise ValueError('Baseline and candidate must be different jobs')
    for label, job in [('baseline', baseline), ('candidate', candidate)]:
        if job['job_id'] != plan[label + '_job_id'] or job['project_id'] != plan['project_id']:
            raise ValueError('Unexpected ' + label + ' ownership')
        digest = hashlib.sha256(job['command'].encode()).hexdigest()
        if digest != plan[label + '_command_sha256']:
            raise ValueError('Unexpected ' + label + ' command')
    if candidate['workspace_id'] != plan['workspace_id'] or candidate['gpu_count'] != 8:
        raise ValueError('Candidate workspace/GPU topology mismatch')
    if candidate['dataset_info'] != plan['dataset_info'] or candidate['priority_name'] != '4':
        raise ValueError('Candidate dataset/priority mismatch')
    if candidate['status'] != 'job_running' or not candidate.get('node_infos'):
        return False
    hostname = candidate['job_id'] + '-worker-0'
    probe = evidence.get('world-model-node-preflight.json') or {}
    mount = evidence.get('distributed-dataset-mount.json') or {}
    if probe.get('hostname') != hostname or mount.get('hostname') != hostname:
        return False
    created_at = int(candidate['created_at']) / 1000
    if min(probe.get('checked_at', 0), mount.get('checked_at', 0)) < created_at:
        return False
    devices = probe.get('devices', [])
    allocation = probe.get('allocation', [])
    if not probe.get('passed') or len(devices) != 8 or len(allocation) != 8:
        return False
    if {item.get('index') for item in devices} != set(range(8)):
        return False
    if any(not item.get('bf16_matmul_passed') or 'H200' not in item.get('name', '') for item in devices):
        return False
    if any('H200' not in line for line in allocation):
        return False
    filesystems = mount.get('mount', {}).get('filesystems', [])
    readonly = any(item.get('target') == '/inspire/dataset/robodojo/v1'
                   and 'ro' in item.get('options', '').split(',') for item in filesystems)
    return mount.get('phase') == 'mounted' and mount.get('episodes') == 3500 and readonly
