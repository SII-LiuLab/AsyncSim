#!/usr/bin/env python3
"""Prepare native RoboDojo inputs and launch original-Foundation OpenWAM SFT."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

DATASET = Path('/inspire/dataset/robodojo/v1/data/RoboDojo')
BASE = Path('/inspire/hdd3/project/agent-driven-world-model/ky26325/checkpoints/pretrained/openwam-alpha-pretrain-foundation')
GLOBAL_BATCH = 256
OPTIMIZER_STEPS = 60000
SAVE_OPTIMIZER_STEPS = 2000


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def state(root, phase, **kwargs):
    record = {'phase': phase, 'checked_at': time.time(), 'pid': os.getpid(), **kwargs}
    dump(root / 'deployment/training-state.json', record)
    print('OPENWAM_TRAINING_STATE', json.dumps(record), flush=True)


def configure(root):
    source = root / 'RoboDojo/XPolicyLab/policy/OpenWAM/OpenWAM'
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(root / 'RoboDojo'))
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', WANDB_MODE='offline',
                      TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      PYTHONDONTWRITEBYTECODE='1')
    return source


def verify_source(root):
    manifest = json.loads((root / 'deployment/source-manifest.json').read_text())
    for item in manifest['files']:
        if hashlib.sha256((root / item['path']).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Source hash changed: ' + item['path'])


def batch_plan(gpus, per_gpu_batch=4):
    if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus <= 0:
        raise ValueError('GPU count must be a positive integer')
    if isinstance(per_gpu_batch, bool) or not isinstance(per_gpu_batch, int) or per_gpu_batch <= 0:
        raise ValueError('Per-GPU batch must be a positive integer')
    if GLOBAL_BATCH % (per_gpu_batch * gpus):
        raise ValueError('GPU count times per-GPU batch must divide global batch 256')
    accumulation = GLOBAL_BATCH // (per_gpu_batch * gpus)
    return {'gpus': gpus, 'global_batch': GLOBAL_BATCH, 'per_gpu_batch': per_gpu_batch,
            'gradient_accumulation': accumulation, 'steps': OPTIMIZER_STEPS,
            'optimizer_steps': OPTIMIZER_STEPS, 'micro_steps': OPTIMIZER_STEPS * accumulation,
            'save_optimizer_steps': SAVE_OPTIMIZER_STEPS,
            'save_micro_steps': SAVE_OPTIMIZER_STEPS * accumulation}


def effective_config(reference, root, gpus=8, per_gpu_batch=4):
    config = copy.deepcopy(reference)
    t = config['training']
    expected = {'max_steps': 60000, 'num_epochs': None, 'batch_size': 4,
                'gradient_accumulation_steps': 1, 'learning_rate': 0.0001, 'save_steps': 2000}
    if any(t.get(k) != v for k, v in expected.items()) or config['project']['seed'] != 42:
        raise ValueError('Unexpected official RoboDojo SFT recipe')
    plan = batch_plan(gpus, per_gpu_batch)
    config['dataloader']['dataset_dir'] = str(DATASET)
    config['dataloader']['normalization_stats_path'] = str(root / 'assets/robodojo_normalization_stats.npy')
    t.update(finetune_ckpt_path=str(BASE), resume_ckpt_path=None, output_path=str(root / 'checkpoints'),
             save_full_states_for_resume=True, batch_size=plan['per_gpu_batch'],
             gradient_accumulation_steps=plan['gradient_accumulation'],
             max_steps=plan['micro_steps'], save_steps=plan['save_micro_steps'],
             sync_with_dataloader=False)
    config['project'].update(output_dir=str(root / 'runs'))
    return config


def verify_checkpoint():
    marker = json.loads((BASE / '.base-checkpoint-ready.json').read_text())
    if marker['initialization'] != 'original_pretrained_not_robodojo_finetuned':
        raise ValueError('Training may initialize only from original Foundation pretraining')
    for row in marker['files']:
        stat = (BASE / row['item']['path']).stat()
        if stat.st_size != row['item']['bytes'] or stat.st_mtime_ns != row['mtime_ns']:
            raise ValueError('Previously verified checkpoint file changed')


def prepare(root, gpus=8, per_gpu_batch=4):
    configure(root)
    verify_source(root)
    if not os.statvfs(DATASET).f_flag & os.ST_RDONLY:
        raise ValueError('Expected a read-only public dataset mount')
    files = sorted(DATASET.glob('*/arx_x5/data/episode_*.hdf5'))
    if len(files) != 3500:
        raise ValueError(f'Expected 3500 native simulation episodes, found {len(files)}')
    from omegaconf import OmegaConf
    from openwam.dataloader.robodojo import MultiTaskRoboDojoDataset
    from openwam.dataloader.utils.stats_computation.robodojo_stats_computation import build_and_save_robodojo_stats
    reference = OmegaConf.to_container(OmegaConf.load(root / 'deployment/official-sft-config.yaml'), resolve=False)
    config = effective_config(reference, root, gpus, per_gpu_batch)
    target = root / 'deployment/effective-training.yaml'
    OmegaConf.save(OmegaConf.create(config), target)
    stats = root / 'assets/robodojo_normalization_stats.npy'
    state(root, 'preparing_normalization', episodes=len(files))
    if not stats.exists():
        build_and_save_robodojo_stats(DATASET, stats, embodiment='arx_x5', variant='sim', action_mode='eef')
    state(root, 'cpu_sample_preflight')
    dataset = MultiTaskRoboDojoDataset.from_config(OmegaConf.create(config['dataloader']))
    import numpy as np
    sample = dataset[0]
    action = sample['action'].numpy()
    proprio = sample['proprio'].numpy()
    if action.shape != (32, 80) or proprio.shape != (1, 80):
        raise ValueError('Unexpected action/proprio dimensions')
    if not np.isfinite(action).all() or not np.isfinite(proprio).all():
        raise ValueError('Nonfinite normalized data')
    images = [np.asarray(frame) for frame in sample['video']]
    if len(images) != 9 or any(image.shape != (384, 320, 3) for image in images):
        raise ValueError('Unexpected video dimensions')
    if not sample['prompt'] or not any(image.std() > 2 for image in images):
        raise ValueError('Missing prompt or blank camera data')
    report = {'episodes': len(files), 'tasks': len(dataset.tasks), 'samples': len(dataset),
              'action_shape': list(action.shape), 'proprio_shape': list(proprio.shape),
              'video_frames': len(images), 'video_shape': list(images[0].shape),
              'config_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
              'stats_sha256': hashlib.sha256(stats.read_bytes()).hexdigest(),
              'initialization': str(BASE), **batch_plan(gpus, per_gpu_batch), 'seed': 42, 'checked_at': time.time(),
              'differences': ['Full optimizer/RNG state saved for recovery',
                              'User-confirmed global batch 256 implemented using gradient accumulation',
                              'Micro-step limits/save intervals scaled to preserve optimizer-step budgets',
                              'Accumulate across epoch boundaries to keep each update at global batch 256']}
    dump(root / 'deployment/cpu-preflight-ready.json', report)
    state(root, 'cpu_ready', **{'readiness': report})


def train(root, gpus, per_gpu_batch=4):
    source = configure(root)
    verify_source(root)
    verify_checkpoint()
    ready = json.loads((root / 'deployment/cpu-preflight-ready.json').read_text())
    plan = batch_plan(gpus, per_gpu_batch)
    if any(ready.get(key) != value for key, value in plan.items()):
        raise ValueError('GPU topology or batch/step plan differs from CPU preflight')
    config = root / 'deployment/effective-training.yaml'
    if hashlib.sha256(config.read_bytes()).hexdigest() != ready['config_sha256']:
        raise ValueError('Training configuration changed after preflight')
    if hashlib.sha256((root / 'assets/robodojo_normalization_stats.npy').read_bytes()).hexdigest() != ready['stats_sha256']:
        raise ValueError('Normalization changed after preflight')
    from omegaconf import OmegaConf
    actual = OmegaConf.to_container(OmegaConf.load(config), resolve=False)
    reference = OmegaConf.to_container(OmegaConf.load(root / 'deployment/official-sft-config.yaml'), resolve=False)
    if actual != effective_config(reference, root, gpus, per_gpu_batch):
        raise ValueError('Training configuration does not match the global-batch-256 recipe')
    records = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                                       '--format=csv,noheader'], text=True).strip().splitlines()
    if len(records) != gpus or any('H200' not in row for row in records):
        raise ValueError('Unexpected GPU allocation: ' + repr(records))
    env = os.environ.copy()
    env['PYTHONPATH'] = str(source) + os.pathsep + str(root / 'RoboDojo')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               f'--nproc_per_node={gpus}', 'scripts/train.py',
               '--config-path', str(root / 'deployment'), '--config-name', 'effective-training']
    with (root / 'deployment/training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state(root, 'training', allocation=records, **plan, command=command)
        subprocess.run(command, cwd=source, env=env, check=True)
        state(root, 'complete', **plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'train'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpus', type=int, default=8)
    parser.add_argument('--per-gpu-batch', type=int, default=4)
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            prepare(args.root, args.gpus, args.per_gpu_batch)
        else:
            train(args.root, args.gpus, args.per_gpu_batch)
    except BaseException as error:
        state(args.root, 'failed', error=f'{type(error).__name__}: {error}')
        raise
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
