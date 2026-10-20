#!/usr/bin/env python3
"""Run the official RoboDojo Pi0.5 JAX recipe with pinned, local assets on QZ."""
import argparse
import dataclasses
import fcntl
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import re
import signal
import sys
import sysconfig
import time


RECIPE = 'pi05_base_aloha_full_sim_arx-x5_seed_0'
DATASET = Path('/inspire/dataset/robodojo/v1/data/RoboDojo_lerobot_v30_video')
BASE = Path('/inspire/hdd3/project/agent-driven-world-model/ky26325/checkpoints/pretrained/pi05-base-jax')
NORM_SHA256 = 'ad7dea3e3d2bcdb348945fe03422ab1adccd03baf67318b1a1d153dfe8694db5'


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, default=str) + '\n')
    temporary.replace(path)


def state(root, phase, **kwargs):
    data = {'phase': phase, 'checked_at': time.time(), 'pid': os.getpid(), **kwargs}
    dump(root / 'deployment/training-state.json', data)
    print('PI05_TRAINING_STATE', json.dumps(data), flush=True)


def validate_recipe(config):
    expected = {'batch_size': 256, 'num_train_steps': 60000, 'seed': 0, 'fsdp_devices': 2}
    for key, value in expected.items():
        if getattr(config, key) != value:
            raise ValueError(f'Official recipe invariant changed: {key}')
    if not config.model.pi05 or config.pytorch_weight_path is not None:
        raise ValueError('Expected original Pi0.5 JAX initialization')
    if Path(config.weight_loader.params_path) != BASE / 'params':
        raise ValueError('Only the downloaded original pi05_base checkpoint may initialize this run')


def configure_environment(root, *, cpu):
    os.environ.update(
        HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', WANDB_MODE='offline',
        HF_LEROBOT_HOME=str(root / 'cache/lerobot'),
        OPENPI_DATA_HOME=str(root / 'cache/openpi'),
        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        XLA_PYTHON_CLIENT_MEM_FRACTION='0.9', PYTHONDONTWRITEBYTECODE='1',
    )
    local = Path('/tmp') / ('pi05-train-' + root.name)
    for key, suffix in [('HF_DATASETS_CACHE', 'datasets'), ('JAX_COMPILATION_CACHE_DIR', 'jax')]:
        path = local / suffix
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    if cpu:
        os.environ.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0, str(root / 'openpi/src'))
    sys.path.insert(0, str(root / 'openpi/packages/openpi-client/src'))


def validate_import_paths(paths):
    spec = importlib.machinery.PathFinder.find_spec('typing', paths)
    expected = Path(sysconfig.get_path('stdlib')) / 'typing.py'
    if spec is None or Path(spec.origin).resolve() != expected.resolve():
        raise RuntimeError('Standard-library typing is shadowed by a third-party search path')
    if any(Path(path).name == 'cv2' for path in paths):
        raise RuntimeError('OpenCV bootstrap leaked its private directory into sys.path')


def verify_environment():
    validate_import_paths(sys.path)
    import cv2
    validate_import_paths(sys.path)
    if not Path(cv2.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError('OpenCV must come from the isolated training environment')
    version = importlib.metadata.version('opencv-python-headless')
    if version != '4.11.0.86' or cv2.__version__ != '4.11.0':
        raise RuntimeError('Unexpected headless OpenCV version')
    try:
        importlib.metadata.version('opencv-python')
    except importlib.metadata.PackageNotFoundError:
        pass
    else:
        raise RuntimeError('Conflicting GUI OpenCV distribution is installed')
    if not re.search(r'^\s*GUI:\s+NONE\s*$', cv2.getBuildInformation(), re.MULTILINE):
        raise RuntimeError('OpenCV was not built without GUI dependencies')
    return {'python': sys.executable, 'opencv_file': cv2.__file__,
            'opencv_version': version, 'headless': True, 'typing_resolution': 'stdlib'}


def verify_assets(root):
    source = json.loads((root / 'deployment/source-manifest.json').read_text())
    for item in source['files']:
        path = root / item['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Staged source changed: ' + item['path'])
    marker = json.loads((BASE / '.base-checkpoint-ready.json').read_text())
    if marker.get('initialization') != 'original_pretrained_not_robodojo_finetuned':
        raise ValueError('Original pretrained verification marker is missing')
    for item in marker['files']:
        path = BASE / item['item']['path']
        stat = path.stat()
        if stat.st_size != item['item']['bytes'] or stat.st_mtime_ns != item['mtime_ns']:
            raise ValueError('Previously verified checkpoint file changed: ' + str(path))
    info = json.loads((DATASET / 'meta/info.json').read_text())
    if info.get('total_episodes') != 3500 or info.get('codebase_version') != 'v3.0':
        raise ValueError('Expected the mounted 3500-episode RoboDojo LeRobot v3.0 dataset')
    norm = root / 'assets/arx_x5_sim/norm_stats.json'
    if hashlib.sha256(norm.read_bytes()).hexdigest() != NORM_SHA256:
        raise ValueError('Official RoboDojo normalization statistics changed')
    if (root / 'cache/lerobot/RoboDojo_sim_arx-x5_v30').resolve() != DATASET:
        raise ValueError('LeRobot repo alias must resolve to the public mount')
    return info


def make_config(root):
    from openpi.training import config, weight_loaders
    official = config.get_config(RECIPE)
    actual = dataclasses.replace(
        official,
        exp_name='pi05-robodojo-base-h200x4-s0',
        data=dataclasses.replace(
            official.data, assets=config.AssetsConfig(assets_dir=str(root / 'assets'), asset_id='arx_x5_sim')
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(BASE / 'params')),
        checkpoint_dir_override=str(root / 'checkpoints'),
        assets_base_dir=str(root / 'assets'),
    )
    validate_recipe(actual)
    return actual


def trainer_module(root):
    path = root / 'openpi/scripts/train.py'
    spec = importlib.util.spec_from_file_location('official_openpi_training', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cpu_preflight(root):
    configure_environment(root, cpu=True)
    environment = verify_environment()
    info = verify_assets(root)
    config = make_config(root)
    from openpi.training import data_loader
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    dataset = data_loader.transform_dataset(dataset, data_config)
    import numpy as np
    sample = dataset[0]
    if not np.isfinite(sample['state']).all() or not np.isfinite(sample['actions']).all():
        raise ValueError('Nonfinite transformed state/actions')
    image_shapes = {key: list(value.shape) for key, value in sample['image'].items()}
    if any(shape != [224, 224, 3] for shape in image_shapes.values()):
        raise ValueError('Unexpected transformed camera dimensions')
    if tuple(sample['actions'].shape) != (config.model.action_horizon, config.model.action_dim):
        raise ValueError('Unexpected action chunk dimensions')
    dump(root / 'deployment/effective-config.json', dataclasses.asdict(config))
    report = {'recipe': RECIPE, 'episodes': info['total_episodes'], 'frames': info['total_frames'],
              'sample_images': image_shapes, 'sample_actions': list(sample['actions'].shape),
              'sample_state': list(sample['state'].shape), 'normalization_sha256': NORM_SHA256,
              'initialization': str(BASE / 'params'), 'batch_size': config.batch_size,
              'fsdp_devices': config.fsdp_devices, 'steps': config.num_train_steps,
              'seed': config.seed, 'environment': environment, 'checked_at': time.time()}
    dump(root / 'deployment/cpu-preflight-ready.json', report)
    print('PI05_CPU_PREFLIGHT_PASSED', json.dumps(report), flush=True)


def loader_preflight(root):
    configure_environment(root, cpu=True)
    environment = verify_environment()
    verify_assets(root)
    config = make_config(root)
    from openpi.training import data_loader
    import numpy as np
    validate_import_paths(sys.path)
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    dataset = data_loader.transform_dataset(dataset, data_config)
    loader = data_loader.TorchDataLoader(dataset, local_batch_size=8, num_batches=2,
                                        num_workers=config.num_workers, seed=config.seed,
                                        shuffle=True, framework='pytorch')
    started = time.monotonic()
    batches = []
    for batch in loader:
        images = {name: list(value.shape) for name, value in batch['image'].items()}
        if len(images) != 3 or any(shape != [8, 224, 224, 3] for shape in images.values()):
            raise ValueError('Spawned DataLoader returned unexpected camera dimensions')
        if list(batch['actions'].shape) != [8, config.model.action_horizon, config.model.action_dim]:
            raise ValueError('Spawned DataLoader returned unexpected action dimensions')
        if not all(np.isfinite(batch[key].numpy()).all() for key in ['state', 'actions']):
            raise ValueError('Spawned DataLoader returned nonfinite values')
        batches.append({'image_shapes': images, 'actions_shape': list(batch['actions'].shape)})
    del loader
    if len(batches) != 2:
        raise ValueError('Expected two real-data batches from spawned workers')
    report = {'passed': True, 'device': 'cpu', 'workers': config.num_workers,
              'diagnostic_batch_size': 8, 'official_batch_size': config.batch_size,
              'batches': batches, 'seconds': time.monotonic() - started,
              'environment': environment, 'checked_at': time.time()}
    dump(root / 'deployment/dataloader-preflight-ready.json', report)
    print('PI05_DATALOADER_PREFLIGHT_PASSED', json.dumps(report), flush=True)


def gpu_gate(root):
    records = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'],
        text=True,
    ).strip().splitlines()
    if len(records) != 4 or any('H200' not in row for row in records):
        raise ValueError('This job requires exactly four H200 GPUs: ' + repr(records))
    import jax
    import jax.numpy as jnp
    devices = jax.devices('gpu')
    if len(devices) != 4 or any('H200' not in device.device_kind for device in devices):
        raise ValueError('JAX did not initialize all four H200 devices')
    for device in devices:
        result = jax.jit(lambda x: jnp.sum(x * x), device=device)(jnp.arange(16, dtype=jnp.float32))
        if float(result) != 1240.0:
            raise ValueError('JAX GPU computation failed')
    dump(root / 'deployment/gpu-ready.json', {'gpus': records, 'jax': jax.__version__,
                                             'devices': [str(x) for x in devices], 'checked_at': time.time()})


def train(root, *, smoke):
    configure_environment(root, cpu=False)
    verify_environment()
    verify_assets(root)
    config = make_config(root)
    validate_import_paths(sys.path)
    gpu_gate(root)
    if smoke:
        config = dataclasses.replace(config, num_train_steps=3, log_interval=1,
                                     checkpoint_dir_override=str(root / 'smoke-checkpoints'), wandb_enabled=False)
    else:
        smoke_marker = root / 'deployment/smoke-ready.json'
        if not smoke_marker.is_file() or not json.loads(smoke_marker.read_text()).get('finite_metrics'):
            raise RuntimeError('Four-GPU real-data smoke training has not passed')
        config = dataclasses.replace(config, resume=(root / 'checkpoints').exists())
    state(root, 'smoke_training' if smoke else 'training', global_batch=config.batch_size,
          steps=config.num_train_steps, fsdp_devices=config.fsdp_devices)
    trainer = trainer_module(root)
    trainer.main(config)
    import wandb
    wandb.finish()
    if smoke:
        checkpoint = root / 'smoke-checkpoints/2'
        if not checkpoint.is_dir():
            raise RuntimeError('Smoke did not write its final checkpoint')
        dump(root / 'deployment/smoke-ready.json', {'steps': 3, 'global_batch': 256, 'gpus': 4,
                                                   'checkpoint': str(checkpoint), 'checked_at': time.time()})
    state(root, 'smoke_complete' if smoke else 'complete')


def terminate_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=10)


def supervise_process(command, log_path, *, startup_timeout=1800, stall_timeout=1800, poll_seconds=5):
    started = time.monotonic()
    last_progress = started
    step = None
    remainder = ''
    with log_path.open('w') as output, log_path.open() as reader:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                text = reader.read(262144)
                if text:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    joined = remainder + text
                    for match in re.finditer(r'Step (\d+):', joined):
                        current = int(match.group(1))
                        if step is None or current > step:
                            step = current
                            last_progress = time.monotonic()
                    remainder = joined[-128:]
                result = process.poll()
                if result is not None:
                    if text:
                        continue
                    if result:
                        raise subprocess.CalledProcessError(result, command)
                    return
                now = time.monotonic()
                if step is None and now - started > startup_timeout:
                    raise TimeoutError('Training did not reach its first optimizer step within the startup budget')
                if step is not None and now - last_progress > stall_timeout:
                    raise TimeoutError('Training optimizer progress stopped advancing')
                time.sleep(poll_seconds)
        finally:
            terminate_process_group(process)


def supervise(root, phase):
    with (root / 'deployment/training.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        command = [sys.executable, '-u', str(Path(__file__).resolve()), phase, '--root', str(root)]
        supervise_process(command, root / 'deployment' / (phase + '.log'))


def validate_smoke(root):
    marker = root / 'deployment/smoke-ready.json'
    report = json.loads(marker.read_text())
    text = (root / 'deployment/smoke.log').read_text()
    metrics = {}
    for match in re.finditer(r'Step (\d+): ([^\r\n]+)', text):
        fields = dict(re.findall(r'\b(loss|grad_norm|param_norm)=([^,\s]+)', match.group(2)))
        if set(fields) != {'loss', 'grad_norm', 'param_norm'}:
            raise ValueError('Smoke training log is missing required metrics')
        values = [float(fields[name]) for name in ['loss', 'grad_norm', 'param_norm']]
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Smoke training produced nonfinite loss/gradients/parameters')
        metrics[int(match.group(1))] = values
    if set(metrics) != {0, 1, 2}:
        raise ValueError('Missing optimizer steps in smoke training log')
    report.update(finite_metrics=True, metrics=metrics)
    dump(marker, report)
    print('PI05_SMOKE_VALIDATED', json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['cpu-preflight', 'loader-preflight', 'smoke', 'validate-smoke', 'train', 'supervise'])
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--phase', choices=['smoke', 'train'])
    args = parser.parse_args()
    try:
        if args.action == 'cpu-preflight':
            cpu_preflight(args.root)
        elif args.action == 'loader-preflight':
            loader_preflight(args.root)
        elif args.action == 'supervise':
            if args.phase is None:
                parser.error('supervise requires --phase')
            supervise(args.root, args.phase)
        elif args.action == 'validate-smoke':
            validate_smoke(args.root)
        else:
            train(args.root, smoke=args.action == 'smoke')
    except BaseException as error:
        state(args.root, 'failed', action=args.action, error=f'{type(error).__name__}: {error}')
        raise
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    # Checkpoint and log writers are joined above; avoid the shared environment's native teardown hang.
    os._exit(0)


if __name__ == '__main__':
    main()
