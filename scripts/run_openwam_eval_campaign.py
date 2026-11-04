#!/usr/bin/env python3
"""Evaluate a frozen, locally trained OpenWAM checkpoint on QZ only."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from types import SimpleNamespace

import yaml

from run_pi05_parallel_eval import Evaluation, digest, event, port_open, step_limit, stop, write_json
from eval_layout_progress import campaign_outcome

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/inspire/hdd3/project/agent-driven-world-model/ky26325')
SIM = BASE / 'official_rebuild_20261010/home/miniconda3/envs/RoboDojo/bin/python'
MODEL = BASE / 'official_eval_20261010/openwam/deployment/envs/model/bin/python'
RUNTIME = BASE / 'official_eval_20261010/openwam/deployment/envs/runtime/bin/python'
CHECKPOINT_NAME = 'own-foundation154000-finetuned60000-micro240000'


def validate_gpu_placement(mode: str, gpus: int, num_envs: int, policy_gpus) -> None:
    if not 1 <= num_envs <= 8 or not 1 <= gpus <= 8:
        raise ValueError('Invalid GPU or environment count')
    if mode not in {'async_serial', 'native_sync'}:
        raise ValueError('Unsupported evaluation mode')
    if mode == 'async_serial' and gpus == 1 and num_envs == 1 and list(policy_gpus) == [0]:
        return
    services = num_envs if mode == 'async_serial' else 1
    if (gpus < 2 or len(policy_gpus) != services or 0 in policy_gpus
            or len(set(policy_gpus)) != services or {0, *policy_gpus} != set(range(gpus))):
        raise ValueError('Use dedicated policy GPUs, or one colocated GPU for a single async environment')


def stream_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_checkpoint(manifest: dict) -> None:
    root = Path(manifest['root'])
    if {p.name for p in root.glob('checkpoint_step_*.safetensors')} != {'checkpoint_step_240000.safetensors'}:
        raise ValueError('Inference view must contain exactly the final trained weight')
    for row in manifest['files']:
        path = root / row['relative']
        if path.stat().st_size != row['bytes'] or stream_digest(path) != row['sha256']:
            raise ValueError('Changed trained checkpoint: ' + str(path))
    cfg = yaml.safe_load((root / 'config.yaml').read_text())
    data = cfg['dataloader']
    for key, value in dict(embodiment='arx_x5', variant='sim', action_mode='eef',
                           num_frames=33, video_stride=4, normalize_mode='min-max').items():
        if data[key] != value:
            raise ValueError(f'Incompatible trained checkpoint dataloader.{key}')


def policy_config(task: str, checkpoint: Path, manifest: dict, port: int) -> dict:
    hashes = {r['relative']: r['sha256'] for r in manifest['files']}
    return dict(policy_name='OpenWAM', protocol='ws', host='127.0.0.1', port=port,
        bench_name='RoboDojo', task_name=task, env_cfg_type='arx_x5', action_type='ee',
        observation_profile='arx_x5_sim', seed=42, eval_batch=True, num_envs=1,
        robot_action_dim_info={'arm_dim': [6, 6], 'ee_dim': [1, 1]},
        ckpt_dir=str(checkpoint), checkpoint_source='local-training:openwam-foundation-step154000',
        checkpoint_variant=CHECKPOINT_NAME, action_horizon=32, replan_steps=32,
        device='cuda:0', allow_dummy_policy=False, compile_enabled=False, dit_cache_enabled=False,
        expected_artifacts={'checkpoint_file': 'checkpoint_step_240000.safetensors',
            'checkpoint_sha256': hashes['checkpoint_step_240000.safetensors'],
            'training_config_sha256': hashes['config.yaml'],
            'norm_stats_sha256': hashes['normalization_stats.npy']})


class OpenWAMEvaluation(Evaluation):
    policy_name = 'OpenWAM'
    checkpoint_name = CHECKPOINT_NAME
    profile_name = 'manimux_openwam_zero_delay.yml'

    def __init__(self, args):
        super().__init__(args)
        self.env['PYTHONPATH'] = f'{ROOT}/manimux:{ROOT}/manimux/XPolicyLab:{ROOT}'
        self.manifest = json.loads((ROOT / 'deployment/checkpoint-manifest.json').read_text())
        self.binding['checkpoint_manifest_sha256'] = digest(ROOT / 'deployment/checkpoint-manifest.json')

    def configurations(self, task: str, output: Path) -> tuple[Path, list[Path]]:
        template = ROOT / 'manimux/manimux/configs/experiments/asyncsim/robodojo_openwam_insert_key.yaml'
        cfg = yaml.safe_load(template.read_text())
        cfg['robot']['config'] = str((template.parent / cfg['robot']['config']).resolve())
        cfg['run'].update(task=task, output_dir=str(output), max_control_steps=step_limit(task),
                          max_command_submissions=2 * step_limit(task))
        cfg['policy_server'] = policy_config(task, self.args.checkpoint_base, self.manifest, self.args.policy_port)
        cfg['policy_server']['backend_identity'] = {'fields': [
            'policy_name', 'task_name', 'checkpoint_source', 'checkpoint_variant', 'action_horizon', 'action_type']}
        directory = output / 'configs'
        directory.mkdir(parents=True, exist_ok=True)
        experiment = directory / 'experiment.yaml'
        experiment.write_text(yaml.safe_dump(cfg, sort_keys=False))
        stations = []
        for i in range(self.args.num_envs):
            station = directory / f'env{i}.yaml'
            station.write_text(yaml.safe_dump({'services': {'policy': {'endpoint': self.policy_url(i)}}}))
            server = policy_config(task, self.args.checkpoint_base, self.manifest, self.args.policy_port + i)
            (directory / f'policy{i}.yaml').write_text(yaml.safe_dump(server, sort_keys=False))
            stations.append(station)
        return experiment, stations

    def warmup(self, index: int, task: str) -> dict:
        import numpy as np
        from manimux.policies.xpolicylab.codec import GroupLayout, decode_policy_actions
        from manimux.policies.xpolicylab.ws_client import XPolicyLabWsClient

        identity = f'openwam-warmup-{task}-{index}-{time.time_ns()}'
        client = XPolicyLabWsClient(url=self.policy_url(index), evaluation_id=identity,
                                    trial_id=identity, request_timeout_s=1200)
        try:
            client.connect()
            metadata = client.backend_metadata
            model = metadata.get('model', {})
            hashes = {r['relative']: r['sha256'] for r in self.manifest['files']}
            if (model.get('allow_dummy_policy') is not False
                    or model.get('checkpoint_sha256') != hashes['checkpoint_step_240000.safetensors']
                    or model.get('action_horizon') != 32):
                raise RuntimeError('OpenWAM service identity does not match trained weights')
            client.reset()
            state = {}
            for arm in ('left', 'right'):
                state[arm + '_ee_pose'] = np.array([0, 0, 1, 1, 0, 0, 0], dtype=np.float32)
                state[arm + '_ee_joint_state'] = np.array([0.5], dtype=np.float32)
            observation = {'vision': {name: {'color': np.zeros((480, 640, 3), dtype=np.uint8)}
                for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')},
                'state': state, 'instruction': task, 'env_idx': 0, 'data_format_version': 'v1.0'}
            actions = client.infer(observation, sampling={'mode': 'default'})
            decoded = decode_policy_actions(actions, layouts=tuple(
                GroupLayout(arm + '_arm', arm, 6, 1) for arm in ('left', 'right')), format='pose')
            if any(a.shape != (32, 8) or not np.isfinite(a).all() for a in decoded['actions'].values()):
                raise RuntimeError('OpenWAM warmup returned invalid pose actions')
            client.reset()
            return {'env_index': index, 'gpu': self.policy_gpus[index], 'backend': metadata,
                    'sampling_modes_exercised': ['default']}
        finally:
            client.close()

    def start_models(self, task: str, experiment: Path, stations: list[Path]) -> None:
        if self.models:
            return
        validate_gpu_placement('async_serial', self.gpu_count, self.args.num_envs, self.policy_gpus)
        stamp = time.time_ns()
        if any(port_open(self.args.policy_port + i) for i in range(self.args.num_envs)):
            raise RuntimeError('Policy port occupied; no existing service stopped')

        def start_one(index):
            log = self.output / task / 'logs' / f'policy{index}-{stamp}.log'
            process = self.start([str(self.args.model_python), '-u',
                str(ROOT / 'manimux/XPolicyLab/setup_policy_server.py'), '--config_path',
                str(experiment.parent / f'policy{index}.yaml')], log, gpu=self.policy_gpus[index])
            self.models.append(process)
            self.ready(process, self.args.policy_port + index, log)
            report = self.warmup(index, task)
            event('model_ready', task=task, env_index=index, gpu=self.policy_gpus[index])
            return report

        with ThreadPoolExecutor(max_workers=self.args.num_envs) as pool:
            metadata = list(pool.map(start_one, range(self.args.num_envs)))
        if len({row['backend']['server_instance_id'] for row in metadata}) != self.args.num_envs:
            raise RuntimeError('OpenWAM model services are not independent')
        write_json(self.output / task / f'warmup-{stamp}.json', metadata)
        event('policy_warmup_complete', task=task, services=len(metadata), synthetic_warmup_only=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('native_sync', 'async_serial'), required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, required=True)
    parser.add_argument('--num-envs', type=int, required=True)
    parser.add_argument('--policy-gpus', type=int, nargs='+', required=True)
    args = parser.parse_args()
    if not ROOT.is_relative_to(BASE):
        raise RuntimeError('GPU evaluation is restricted to QZ')
    try:
        validate_gpu_placement(args.mode, args.gpus, args.num_envs, args.policy_gpus)
    except ValueError as error:
        parser.error(str(error))
    services = args.num_envs if args.mode == 'async_serial' else 1
    args.output.mkdir(parents=True, exist_ok=True)
    if not Path('/inspire/dataset/robodojo/v1/data').is_dir():
        raise RuntimeError('RoboDojo v1 dataset mount missing')
    for row in json.loads((ROOT / 'deployment/source-manifest.json').read_text())['files']:
        if digest(ROOT / row['path']) != row['sha256']:
            raise RuntimeError('Frozen source changed: ' + row['path'])
    manifest = json.loads((ROOT / 'deployment/checkpoint-manifest.json').read_text())
    env = os.environ.copy()
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        env.pop(key, None)
    env.update(PYTHONPATH=f'{ROOT}/manimux:{ROOT}', PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1',
        PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HOME=str(ROOT / 'cache/hf'),
        OMNI_KIT_ACCEPT_EULA='YES', NVIDIA_DRIVER_CAPABILITIES='compute,utility,graphics,display',
        NO_PROXY='localhost,127.0.0.1,::1', no_proxy='localhost,127.0.0.1,::1')
    os.environ.clear()
    os.environ.update(env)
    shutdown = threading.Event()

    def sample():
        while not shutdown.is_set():
            try:
                result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                    '--format=csv,noheader'], text=True, capture_output=True, timeout=20)
                with (args.output / 'gpu-samples.jsonl').open('a') as handle:
                    handle.write(json.dumps({'wall_time': time.time(), 'gpus': result.stdout.strip()}) + '\n')
                event('campaign_heartbeat', mode=args.mode)
            except (OSError, subprocess.TimeoutExpired) as error:
                event('gpu_sample_error', error=repr(error))
            shutdown.wait(15)

    threading.Thread(target=sample, daemon=True).start()
    process = evaluation = None

    def cleanup(*_):
        shutdown.set()
        stop(process)
        if evaluation is not None:
            evaluation.close()
        if _:
            raise SystemExit(143)

    signal.signal(signal.SIGTERM, cleanup)
    signal.signal(signal.SIGINT, cleanup)
    started = time.monotonic()
    try:
        verify_checkpoint(manifest)
        subprocess.run([str(RUNTIME), str(ROOT / 'scripts/probe_qz_robodojo_node.py'),
            '--sim-python', str(SIM), '--expected-gpus', str(args.gpus),
            '--output', str(args.output / 'node-gate')], env=env, cwd=ROOT, check=True)
        gate = json.loads((args.output / 'node-gate/node-gate.json').read_text())
        env.update(VK_DRIVER_FILES=gate['icd']['path'], VK_ICD_FILENAMES=gate['icd']['path'])
        os.environ.update(env)
        write_json(args.output / 'topology.json', {'mode': args.mode, 'simulator_instances': 1,
            'sim_gpu': 0, 'num_envs': args.num_envs, 'model_services': services,
            'policy_gpus': args.policy_gpus, 'algorithm': 'serial', 'action_horizon': 32,
            'denoising_steps': 10, 'checkpoint': manifest['root'], 'plan_sha256': digest(args.plan)})
        if args.mode == 'native_sync':
            command = [str(RUNTIME), '-u', str(ROOT / 'scripts/run_pi05_native_sync_eval.py'),
                '--policy', 'OpenWAM', '--plan', str(args.plan), '--checkpoint', manifest['root'],
                '--model-python', str(MODEL), '--sim-python', str(SIM), '--num-envs', str(args.num_envs),
                '--policy-gpu', str(args.policy_gpus[0]), '--output', str(args.output / 'results')]
            process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
            code = process.wait()
        else:
            arguments = SimpleNamespace(algorithm='serial', num_envs=args.num_envs, policy_gpus=args.policy_gpus,
                gpu_count=args.gpus, output=args.output / 'results', plan=args.plan,
                checkpoint_base=Path(manifest['root']), sim_python=SIM, model_python=MODEL,
                runner_python=RUNTIME, sim_port=22765, policy_port=22766, episodes=100)
            evaluation = OpenWAMEvaluation(arguments)
            summaries = [evaluation.evaluate(task) for task in evaluation.plan['tasks']]
            write_json(args.output / 'async-summary.json', summaries)
            code = int(any(not s['passed'] for s in summaries))
        plan = json.loads(args.plan.read_text())
        outcome = campaign_outcome(plan, args.output / 'results')
        write_json(args.output / 'campaign-summary.json', {'mode': args.mode, 'num_envs': args.num_envs,
            **outcome, 'returncode': code,
            'wall_s': time.monotonic() - started, 'gpu_count': args.gpus,
            'excluded_from_formal_results': plan.get('pilot_only', False),
            'passed': code == 0 and outcome['passed']})
        return int(code != 0 or not outcome['passed'])
    finally:
        cleanup()


if __name__ == '__main__':
    raise SystemExit(main())
