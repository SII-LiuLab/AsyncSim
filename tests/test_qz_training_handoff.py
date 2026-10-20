import copy
import hashlib
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('qz_training_handoff', Path(__file__).resolve().parents[1] / 'scripts/qz_training_handoff.py')
handoff = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(handoff)


def state():
    baseline = {'job_id': 'old', 'project_id': 'project', 'command': 'train batch4', 'status': 'job_running'}
    candidate = {'job_id': 'new', 'project_id': 'project', 'command': 'train batch8', 'status': 'job_running',
                 'workspace_id': 'workspace', 'gpu_count': 8, 'dataset_info': [{'dataset_id': 'robodojo'}],
                 'priority_name': '4', 'node_infos': [{'node_name': 'gpu-node'}], 'created_at': '1000000'}
    evidence = {'world-model-node-preflight.json': {
                    'hostname': 'new-worker-0', 'passed': True, 'checked_at': 1001,
                    'allocation': ['NVIDIA H200'] * 8,
                    'devices': [{'index': i, 'name': 'NVIDIA H200', 'bf16_matmul_passed': True} for i in range(8)]},
                'distributed-dataset-mount.json': {
                    'hostname': 'new-worker-0', 'checked_at': 1001, 'phase': 'mounted', 'episodes': 3500,
                    'mount': {'filesystems': [{'target': '/inspire/dataset/robodojo/v1', 'options': 'ro,relatime'}]}}}
    plan = {'baseline_job_id': 'old', 'candidate_job_id': 'new', 'project_id': 'project',
            'workspace_id': 'workspace', 'dataset_info': candidate['dataset_info'],
            'baseline_command_sha256': hashlib.sha256(baseline['command'].encode()).hexdigest(),
            'candidate_command_sha256': hashlib.sha256(candidate['command'].encode()).hexdigest()}
    return baseline, candidate, evidence, plan


def test_handoff_requires_verified_allocation_and_mount():
    baseline, candidate, evidence, plan = state()
    original = copy.deepcopy((baseline, candidate, evidence, plan))
    assert handoff.handoff_ready(baseline, candidate, evidence, plan)
    assert (baseline, candidate, evidence, plan) == original


@pytest.mark.parametrize('status', ['job_queuing', 'job_pending', 'job_failed', 'job_stopped'])
def test_queued_or_failed_candidate_does_not_authorize_stopping_baseline(status):
    baseline, candidate, evidence, plan = state()
    candidate['status'] = status
    assert not handoff.handoff_ready(baseline, candidate, evidence, plan)


@pytest.mark.parametrize('case', ['no_node', 'no_probe', 'stale_probe', 'wrong_pod', 'gpu_failure',
                                'missing_gpu', 'duplicate_gpu', 'no_mount', 'writable_mount', 'wrong_episode_count'])
def test_incomplete_node_checks_keep_baseline_running(case):
    baseline, candidate, evidence, plan = state()
    probe = evidence['world-model-node-preflight.json']
    mount = evidence['distributed-dataset-mount.json']
    if case == 'no_node': candidate['node_infos'] = []
    if case == 'no_probe': evidence.pop('world-model-node-preflight.json')
    if case == 'stale_probe': probe['checked_at'] = 999
    if case == 'wrong_pod': probe['hostname'] = 'unrelated-worker-0'
    if case == 'gpu_failure': probe['devices'][3]['bf16_matmul_passed'] = False
    if case == 'missing_gpu': probe['devices'].pop()
    if case == 'duplicate_gpu': probe['devices'][3]['index'] = 0
    if case == 'no_mount': evidence.pop('distributed-dataset-mount.json')
    if case == 'writable_mount': mount['mount']['filesystems'][0]['options'] = 'rw,relatime'
    if case == 'wrong_episode_count': mount['episodes'] = 3499
    assert not handoff.handoff_ready(baseline, candidate, evidence, plan)


@pytest.mark.parametrize('case', ['same_job', 'wrong_baseline', 'wrong_project', 'wrong_command',
                                'wrong_workspace', 'wrong_gpu_count', 'wrong_dataset', 'wrong_priority'])
def test_identity_changes_fail_closed(case):
    baseline, candidate, evidence, plan = state()
    if case == 'same_job': plan['candidate_job_id'] = 'old'
    if case == 'wrong_baseline': baseline['job_id'] = 'unrelated'
    if case == 'wrong_project': candidate['project_id'] = 'unrelated'
    if case == 'wrong_command': baseline['command'] = 'unrelated'
    if case == 'wrong_workspace': candidate['workspace_id'] = 'unrelated'
    if case == 'wrong_gpu_count': candidate['gpu_count'] = 4
    if case == 'wrong_dataset': candidate['dataset_info'] = []
    if case == 'wrong_priority': candidate['priority_name'] = '10'
    with pytest.raises(ValueError):
        handoff.handoff_ready(baseline, candidate, evidence, plan)
