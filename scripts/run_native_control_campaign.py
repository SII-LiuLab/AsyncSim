#!/usr/bin/env python3
"""Frozen QZ campaigns: original Pi05 joints or OpenWAM EEF, native control."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import yaml

import run_pi05_parallel_eval as parallel
import run_pi05_eval_campaign as pi05
import run_openwam_eval_campaign as openwam
from eval_layout_progress import campaign_outcome

ROOT = Path(__file__).resolve().parents[1]


def validate_native_audit(audit, action_space, *, physics_during_inference=True):
    contract = audit['execution_contract']
    if (contract['action_space'] != action_space or contract['manimux_ik']
            or contract['manimux_interpolation'] or not contract['robodojo_interpolation']
            or contract['physics_during_inference'] is not physics_during_inference
            or contract['planner'] != 'src.eval_client.eval_env.EvalEnv.take_action'):
        raise ValueError('Wrong native control execution contract')
    plans = {e['plan_id']: e['groups'] for e in audit['manimux_events'] if e['kind'] == 'plan_committed'}
    if not contract['commands']:
        raise ValueError('No native commands executed')
    for command in contract['commands']:
        if command['native_interpolation_ticks'] != 10:
            raise ValueError('Native control must generate ten physics targets')
        source = plans[command['plan_id']]
        for group, vector in command['groups'].items():
            rows = np.asarray(source[group], dtype=float)
            if not np.any(np.all(np.isclose(rows, vector, rtol=0, atol=1e-10), axis=1)):
                raise ValueError('Native command is not an original policy action row')


class NativeControlMixin:
    control_chain = None
    action_space = None

    def __init__(self, args):
        if args.num_envs != 1:
            raise ValueError('Native control campaigns require one env per shard')
        super().__init__(args)
        self.binding['control_chain'] = self.control_chain
        self.binding['command_action_space'] = self.action_space
        self.binding['physics_during_inference'] = True

    def configurations(self, task, output):
        experiment, stations = super().configurations(task, output)
        cfg = yaml.safe_load(experiment.read_text())
        cfg['run'].update(control_period_alignment='plan', ablation_mode='stream_async')
        if self.control_chain == 'native_eef':
            cfg['robot'].update(config=None, group_dims={'left_arm': 8, 'right_arm': 8})
            cfg['robot']['options'].update(state_stream='proprio.canonical_eef_state', command_action_space='eef_pose')
            cfg['policy']['adapter']['type'] = 'manimux.policy_adapter.openwam.native_eef:OpenWAMNativeEEFAdapter'
        else:
            cfg['robot']['options']['command_action_space'] = 'joint_position'
        experiment.write_text(yaml.safe_dump(cfg, sort_keys=False))
        return experiment, stations

    def start(self, command, log, *, gpu=None):
        if any(Path(str(part)).name == 'run_robodojo_async_server.py' for part in command):
            command = [*command, '--control-chain', self.control_chain,
                       '--native-policy-port', str(self.args.policy_port)]
        return super().start(command, log, gpu=gpu)

    def save_results(self, task, batch, attempt, output, elapsed, returncode):
        for path in attempt.glob('*/_result.json'):
            result = json.loads(path.read_text())
            if result.get('termination_reason') in {'succeeded', 'failed', 'finished'}:
                validate_native_audit(json.loads(path.with_name('_audit.json').read_text()), self.action_space)
        return super().save_results(task, batch, attempt, output, elapsed, returncode)


class NativePi05Evaluation(NativeControlMixin, parallel.Evaluation):
    control_chain = 'native_joint'
    action_space = 'joint_position'


class NativeOpenWAMEvaluation(NativeControlMixin, openwam.OpenWAMEvaluation):
    control_chain = 'native_eef'
    action_space = 'eef_pose'
    profile_name = 'manimux_openwam_native_control.yml'


def evaluation_for(model, args):
    return (NativePi05Evaluation if model == 'pi05' else NativeOpenWAMEvaluation)(args)


def arguments(args, destination):
    manifest = json.loads((ROOT / 'deployment/checkpoint-manifest.json').read_text())
    return SimpleNamespace(algorithm='serial', num_envs=args.num_envs, policy_gpus=args.policy_gpus,
        gpu_count=args.gpus, output=destination / 'results', plan=args.plan,
        checkpoint_base=ROOT / 'model-assets/Pi_05' if args.model == 'pi05' else Path(manifest['root']),
        sim_python=pi05.SIM, model_python=pi05.MODEL if args.model == 'pi05' else openwam.MODEL,
        runner_python=pi05.RUNTIME if args.model == 'pi05' else openwam.RUNTIME,
        sim_port=20765 if args.model == 'pi05' else 22765,
        policy_port=20766 if args.model == 'pi05' else 22766, episodes=100)


def preflight(args):
    from manimux.cli import load_config
    from manimux.runtime.asyncsim import AsyncSimRuntime
    evaluation = evaluation_for(args.model, arguments(args, args.output))
    for task in evaluation.plan['tasks']:
        experiment, stations = evaluation.configurations(task['name'], evaluation.output / task['name'])
        cfg = load_config(experiment, local=stations[0])
        runtime = AsyncSimRuntime(cfg, client=object())
        assert runtime.robot.command_action_space == evaluation.action_space
        assert cfg['inference']['algorithm'] == 'serial' and cfg['robot']['control_hz'] == 25
        assert cfg['run']['ablation_mode'] == 'stream_async'
        assert cfg['run']['max_control_steps'] == parallel.step_limit(task['name'])
        if args.model == 'openwam':
            assert runtime.adapter.kinematics is None
        else:
            assert cfg['policy']['options']['action_format'] == 'joint'
    return {'passed': True, 'model': args.model, 'control_chain': evaluation.control_chain,
            'tasks': len(evaluation.plan['tasks']), 'new_results_only': True,
            'policy_command_hz': 25, 'physics_hz': 250, 'physics_during_inference': True}


def migrate(args):
    evaluation = evaluation_for(args.model, arguments(args, args.destination))
    for task in evaluation.plan['tasks']:
        old = args.source / 'results' / task['name']
        target = args.destination / 'results' / task['name']
        for episode in task['episodes']:
            for kind, validate in (('completed', evaluation.completed), ('skipped', evaluation.skipped)):
                marker = old / ('trial{:03d}'.format(episode['trial'])) / (kind + '.json')
                if not marker.exists():
                    continue
                record = validate(old, episode)
                if record is None:
                    raise ValueError('Invalid native predecessor completion')
                if kind == 'completed':
                    validate_native_audit(json.loads(Path(record['result_file']).with_name('_audit.json').read_text()),
                                          evaluation.action_space)
                parallel.write_json(target / marker.parent.name / marker.name, {
                    **record, 'migrated_from': {'job_id': args.predecessor_job_id,
                        'marker': str(marker), 'marker_sha256': parallel.digest(marker)}})
    report = campaign_outcome(evaluation.plan, args.destination / 'results')
    parallel.write_json(args.destination / 'migration.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('pi05', 'openwam'), required=True)
    parser.add_argument('--mode', choices=('async_serial',), default='async_serial')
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
    os.environ.update(isolate_startup(dict(os.environ)))
    campaign = pi05 if args.model == 'pi05' else openwam
    if args.model == 'pi05':
        campaign.Evaluation = NativePi05Evaluation
    else:
        campaign.OpenWAMEvaluation = NativeOpenWAMEvaluation
    sys.argv = [sys.argv[0], '--mode', 'async_serial', '--plan', str(args.plan), '--output', str(args.output),
                '--gpus', str(args.gpus), '--num-envs', str(args.num_envs), '--policy-gpus', *map(str, args.policy_gpus)]
    return campaign.main()


if __name__ == '__main__':
    raise SystemExit(main())
