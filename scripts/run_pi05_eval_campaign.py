#!/usr/bin/env python3
"""Gate one QZ allocation and run one simulator with the selected Pi05 pipeline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from run_pi05_async_eval import Evaluation, digest, stop, write_json
from eval_layout_progress import campaign_outcome
from qz_startup import isolate_startup, run_logged_probe

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/inspire/hdd3/project/agent-driven-world-model/ky26325')
SIM = BASE / 'official_rebuild_20261010/home/miniconda3/envs/RoboDojo/bin/python'
MODEL = BASE / 'pi05_rtc_parallel_20261014_v3/deployment/envs/model/bin/python'
RUNTIME = BASE / 'official_eval_20261010/xr1/deployment/envs/runtime/bin/python'


def probe_jax_devices(devices: list[int], output: Path, env: dict) -> None:
    """A Torch allocation does not exercise the JAX kernel path used by Pi05."""
    code = '''import json,time,faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(120,repeat=True)
def phase(name):print(json.dumps({'phase':name,'at':time.time()}),flush=True)
phase('import_jax')
import jax,jax.numpy as jnp,numpy as np
phase('discover_devices')
devices=jax.devices()
assert devices and all(d.platform=='gpu' for d in devices),devices
phase('compile_and_execute')
x=np.arange(1024*1024,dtype=np.float32).reshape(1024,1024)/1e6
y=np.asarray(jax.jit(lambda a:a@a)(jnp.asarray(x)))
phase('numerical_check')
assert np.isfinite(y).all() and np.allclose(y,x@x,rtol=1e-3,atol=0.05)
print(json.dumps({'passed':True,'devices':[str(d) for d in devices]}),flush=True)
'''
    output.mkdir(parents=True, exist_ok=True)
    for gpu in sorted(set(devices)):
        device_env = dict(env, CUDA_VISIBLE_DEVICES=str(gpu))
        record = {'gpu': gpu, **run_logged_probe([str(MODEL), '-u', '-c', code],
            env=device_env, cwd=ROOT, log=output / f'gpu{gpu}.log', timeout=900)}
        write_json(output / f'gpu{gpu}.json', record)
        try:
            passed = json.loads(record['stdout'].splitlines()[-1]).get('passed') is True
        except (ValueError, IndexError, AttributeError):
            passed = False
        if record['timed_out'] or record['returncode'] != 0 or not passed:
            raise RuntimeError(f'JAX device execution failed on GPU{gpu}; see {output}')
        print(json.dumps({'event': 'node_jax_passed', 'gpu': gpu}), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('async_serial', 'native_sync'), required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, required=True)
    parser.add_argument('--num-envs', type=int, required=True)
    parser.add_argument('--policy-gpus', type=int, nargs='+', required=True)
    args = parser.parse_args()
    if not 1 <= args.gpus <= 8 or not 1 <= args.num_envs <= 8:
        parser.error('gpus and num-envs must be 1..8')
    if args.mode == 'async_serial' and args.num_envs != 1:
        parser.error('Async evaluation supports only --num-envs 1')
    services = 1
    if len(args.policy_gpus) != services or {0, *args.policy_gpus} != set(range(args.gpus)):
        parser.error('Every allocated GPU must host the simulator or selected model services')
    if not ROOT.is_relative_to(BASE):
        raise RuntimeError('GPU evaluation is restricted to QZ')
    args.output.mkdir(parents=True, exist_ok=True)
    if not Path('/inspire/dataset/robodojo/v1/data').is_dir():
        raise RuntimeError('RoboDojo v1 dataset is not mounted')
    for row in json.loads((ROOT / 'deployment/source-manifest.json').read_text())['files']:
        if digest(ROOT / row['path']) != row['sha256']:
            raise RuntimeError('Frozen source changed: ' + row['path'])
    checkpoint_manifest = json.loads((ROOT / 'deployment/checkpoint-manifest.json').read_text())
    for row in checkpoint_manifest['files']:
        path = Path(checkpoint_manifest['root']) / row['relative']
        if path.stat().st_size != row['bytes']:
            raise RuntimeError('Trained checkpoint size changed: ' + str(path))
        if row['bytes'] < 1048576 and digest(path) != row['sha256']:
            raise RuntimeError('Trained checkpoint metadata changed: ' + str(path))
    env = os.environ.copy()
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        env.pop(key, None)
    env.update(PYTHONPATH=f'{ROOT}/manimux:{ROOT}', PYTHONNOUSERSITE='1',
        PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
        XLA_PYTHON_CLIENT_PREALLOCATE='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        HF_HOME=str(ROOT / 'cache/hf'), OPENPI_DATA_HOME=str(ROOT / 'cache/openpi'),
        JAX_COMPILATION_CACHE_DIR=str(args.output / 'jax-cache'), JAX_PLATFORMS='cuda',
        OMNI_KIT_ACCEPT_EULA='YES', NVIDIA_DRIVER_CAPABILITIES='compute,utility,graphics,display',
        NO_PROXY='localhost,127.0.0.1,::1', no_proxy='localhost,127.0.0.1,::1')
    env = isolate_startup(env)
    os.environ.clear()
    os.environ.update(env)
    shutdown = threading.Event()

    def sample():
        while not shutdown.is_set():
            try:
                result = subprocess.run(['nvidia-smi',
                    '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu', '--format=csv,noheader'],
                    text=True, capture_output=True, timeout=20)
                with (args.output / 'gpu-samples.jsonl').open('a') as handle:
                    handle.write(json.dumps({'wall_time': time.time(), 'gpus': result.stdout.strip()}) + '\n')
            except (OSError, subprocess.TimeoutExpired) as error:
                print('GPU_SAMPLE_ERROR', repr(error), flush=True)
            shutdown.wait(5)

    threading.Thread(target=sample, daemon=True).start()
    process = None
    evaluation = None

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
        probe_jax_devices(args.policy_gpus, args.output / 'jax-device-gate', env)
        subprocess.run([str(RUNTIME), str(ROOT / 'scripts/probe_qz_robodojo_node.py'),
            '--sim-python', str(SIM), '--expected-gpus', str(args.gpus),
            '--output', str(args.output / 'node-gate')], env=env, cwd=ROOT, check=True)
        gate = json.loads((args.output / 'node-gate/node-gate.json').read_text())
        env.update(VK_DRIVER_FILES=gate['icd']['path'], VK_ICD_FILENAMES=gate['icd']['path'])
        os.environ.update(env)
        write_json(args.output / 'topology.json', {'mode': args.mode, 'simulator_instances': 1,
            'sim_gpu': 0, 'num_envs': args.num_envs, 'model_services': services,
            'policy_gpus': args.policy_gpus, 'algorithm': 'serial',
            'checkpoint': checkpoint_manifest['root'], 'plan_sha256': digest(args.plan)})
        if args.mode == 'native_sync':
            command = [str(RUNTIME), '-u', str(ROOT / 'scripts/run_pi05_native_sync_eval.py'),
                '--plan', str(args.plan), '--checkpoint', checkpoint_manifest['root'],
                '--model-python', str(MODEL), '--sim-python', str(SIM),
                '--num-envs', str(args.num_envs), '--policy-gpu', str(args.policy_gpus[0]),
                '--output', str(args.output / 'results')]
            process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
            while process.poll() is None:
                print(json.dumps({'event': 'native_sync_running', 'elapsed_s': time.monotonic() - started}), flush=True)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            code = process.returncode
        else:
            arguments = SimpleNamespace(algorithm='serial', num_envs=args.num_envs,
                policy_gpus=args.policy_gpus, gpu_count=args.gpus, output=args.output / 'results',
                plan=args.plan, checkpoint_base=ROOT / 'model-assets/Pi_05',
                sim_python=SIM, model_python=MODEL, runner_python=RUNTIME,
                sim_port=20765, policy_port=20766, episodes=100)
            evaluation = Evaluation(arguments)
            evaluation.env['JAX_COMPILATION_CACHE_DIR'] = env['JAX_COMPILATION_CACHE_DIR']
            summaries = [evaluation.evaluate(task) for task in evaluation.plan['tasks']]
            write_json(args.output / 'async-summary.json', summaries)
            code = int(any(not s['passed'] for s in summaries))
        plan = json.loads(args.plan.read_text())
        outcome = campaign_outcome(plan, args.output / 'results')
        elapsed = time.monotonic() - started
        write_json(args.output / 'campaign-summary.json', {'mode': args.mode, 'num_envs': args.num_envs,
            **outcome, 'returncode': code, 'wall_s': elapsed,
            'gpu_count': args.gpus, 'episodes_per_hour_including_startup': 3600 * outcome['newly_completed'] / elapsed,
            'excluded_from_formal_results': plan.get('pilot_only', False),
            'passed': code == 0 and outcome['passed']})
        return int(code != 0 or not outcome['passed'])
    finally:
        cleanup()


if __name__ == '__main__':
    raise SystemExit(main())
