#!/usr/bin/env python3
"""Run a frozen fresh/paused ablation using the existing native campaign."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

from async_runtime.adapters.native_eef import NativeJointActionAdapter

from validate_native_atomic import EXECUTION, validate_atomic_audit, validate_chunk_audit
from async_runtime.action_chunk import CHUNK_EXECUTION

import run_native_control_campaign as native
from eval_layout_progress import campaign_outcome

ROOT = Path(__file__).resolve().parents[1]
MODES = ('stream_async', 'fresh_async', 'stream_paused', 'fresh_paused')
PAUSED = {'stream_paused', 'fresh_paused'}
FRESH = {'fresh_async', 'fresh_paused'}


def validate_ablation_audit(audit, action_space, mode):
    if mode not in MODES:
        raise ValueError('Unsupported native ablation mode')
    native.validate_native_audit(audit, action_space, physics_during_inference=mode not in PAUSED)
    if action_space == 'joint_position':
        expected = NativeJointActionAdapter.gripper_state_source
        if audit['execution_contract'].get('gripper_state_source') != expected:
            raise ValueError('Pi05 gripper state is not the native normalized command')
    validate_atomic_audit(audit)
    validate_chunk_audit(audit)
    requests = [e for e in audit['manimux_events'] if e['kind'] == 'inference_submitted']
    if not requests:
        raise ValueError('No real inference requests')
    for request in requests:
        if request['ablation_mode'] != mode:
            raise ValueError('Inference ablation mode mismatch')
        if mode in FRESH:
            times = [v['capture_ts'] for v in request['input_streams'].values()]
            if not times or any(abs(t - request['input_snapshot_ts']) > 1e-9 for t in times):
                raise ValueError('Fresh image/state timestamps are not aligned')
    pauses = audit.get('ablation', {}).get('events', [])
    if mode in PAUSED:
        if not pauses or any(abs(e['sim_elapsed_s']) > 1e-9 for e in pauses):
            raise ValueError('Physics advanced during an inference pause')
    elif pauses:
        raise ValueError('Unexpected pause in advancing-physics condition')


class AblationMixin:
    ablation_mode = None

    def __init__(self, args):
        super().__init__(args)
        self.binding.update(chunk_execution=CHUNK_EXECUTION, interpolation_execution=EXECUTION,
            ablation_mode=self.ablation_mode,
            physics_during_inference=self.ablation_mode not in PAUSED,
            aligned_inference_observation=self.ablation_mode in FRESH)
        if self.action_space == 'joint_position':
            self.binding['gripper_state_source'] = NativeJointActionAdapter.gripper_state_source

    def configurations(self, task, output):
        experiment, stations = super().configurations(task, output)
        cfg = yaml.safe_load(experiment.read_text())
        cfg['run']['ablation_mode'] = self.ablation_mode
        cfg['run']['native_chunk_execution'] = True
        experiment.write_text(yaml.safe_dump(cfg, sort_keys=False))
        return experiment, stations

    def start(self, command, log, *, gpu=None):
        if any(Path(str(p)).name == 'run_async_benchmark.py' for p in command):
            command = [*command, '--ablation-mode', self.ablation_mode]
        return super().start(command, log, gpu=gpu)

    def completed(self, output, episode):
        record = super().completed(output, episode)
        if record is not None:
            audit = json.loads(Path(record['result_file']).with_name('_audit.json').read_text())
            validate_ablation_audit(audit, self.action_space, self.ablation_mode)
        return record

    def save_results(self, task, batch, attempt, output, elapsed, returncode):
        for path in attempt.glob('*/_result.json'):
            result = json.loads(path.read_text())
            if result.get('termination_reason') in {'succeeded', 'failed', 'finished'}:
                if result.get('extra', {}).get('ablation_mode') != self.ablation_mode:
                    raise ValueError('Saved result mode differs from selected condition')
                validate_ablation_audit(json.loads(path.with_name('_audit.json').read_text()),
                    self.action_space, self.ablation_mode)
        return native.parallel.Evaluation.save_results(self, task, batch, attempt, output, elapsed, returncode)


def evaluation_type(model, mode):
    if mode not in MODES or model not in {'pi05', 'openwam'}:
        raise ValueError('Unsupported ablation model/mode')
    base = native.NativePi05Evaluation if model == 'pi05' else native.NativeOpenWAMEvaluation

    class ConfiguredEvaluation(AblationMixin, base):
        ablation_mode = mode

    return ConfiguredEvaluation


def preflight(args):
    from async_benchmark import load_profile
    from manimux.cli import load_config
    from manimux.runtime.asyncsim import AsyncSimRuntime
    evaluation = evaluation_type(args.model, args.ablation_mode)(native.arguments(args, args.output))
    for task in evaluation.plan['tasks']:
        experiment, stations = evaluation.configurations(task['name'], evaluation.output / task['name'])
        cfg = load_config(experiment, local=stations[0])
        runtime = AsyncSimRuntime(cfg, client=object())
        assert cfg['run']['ablation_mode'] == args.ablation_mode
        assert runtime._native_chunk_execution and cfg['run']['native_chunk_execution'] is True
        assert cfg['robot']['control_hz'] == 25 and cfg['inference']['algorithm'] == 'serial'
        assert cfg['run']['max_control_steps'] == native.parallel.step_limit(task['name'])
        assert runtime.robot.command_action_space == evaluation.action_space
        if args.model == 'openwam':
            assert runtime.adapter.kinematics is None
        else:
            assert cfg['policy']['options']['action_format'] == 'joint'
        profile = load_profile(evaluation.profile)
        required = set(runtime.streams)
        assert all(profile.streams[name].rate_hz == (25 if name.startswith('camera.') else 250)
                   for name in required if name.startswith(('camera.', 'proprio.')))
    return {'passed': True, 'model': args.model, 'ablation_mode': args.ablation_mode,
        'tasks': len(evaluation.plan['tasks']), 'control_chain': evaluation.control_chain,
        'physics_during_inference': args.ablation_mode not in PAUSED,
        'aligned_observation': args.ablation_mode in FRESH, 'policy_hz': 25, 'physics_hz': 250}


def migrate(args):
    evaluation = evaluation_type(args.model, args.ablation_mode)(native.arguments(args, args.destination))
    for task in evaluation.plan['tasks']:
        source = args.source / 'results' / task['name']
        target = args.destination / 'results' / task['name']
        for episode in task['episodes']:
            for kind, validate in (('completed', evaluation.completed), ('skipped', evaluation.skipped)):
                marker = source / f"trial{episode['trial']:03d}" / (kind + '.json')
                if not marker.is_file():
                    continue
                record = validate(source, episode)
                if record is None:
                    raise ValueError('Invalid ablation predecessor completion')
                native.parallel.write_json(target / marker.parent.name / marker.name, {**record,
                    'migrated_from': {'job_id': args.predecessor_job_id, 'marker': str(marker),
                        'marker_sha256': native.parallel.digest(marker), 'videos_referenced_in_place': True}})
    result = campaign_outcome(evaluation.plan, args.destination / 'results')
    native.parallel.write_json(args.destination / 'migration.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('pi05', 'openwam'), required=True)
    parser.add_argument('--ablation-mode', choices=MODES, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--num-envs', type=int, default=1)
    parser.add_argument('--policy-gpus', type=int, nargs='+', default=[0])
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--migrate', action='store_true')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--predecessor-job-id')
    args = parser.parse_args()
    if args.check or args.migrate:
        print(json.dumps(migrate(args) if args.migrate else preflight(args)), flush=True)
        return 0
    from qz_startup import isolate_startup
    import os
    os.environ.update(isolate_startup(dict(os.environ)))
    campaign = native.pi05 if args.model == 'pi05' else native.openwam
    selected = evaluation_type(args.model, args.ablation_mode)
    if args.model == 'pi05':
        campaign.Evaluation = selected
    else:
        campaign.OpenWAMEvaluation = selected
    sys.argv = [sys.argv[0], '--mode', 'async_serial', '--plan', str(args.plan), '--output', str(args.output),
        '--gpus', str(args.gpus), '--num-envs', str(args.num_envs), '--policy-gpus', *map(str, args.policy_gpus)]
    return campaign.main()


if __name__ == '__main__':
    raise SystemExit(main())
