"""Deployment-only cold-start isolation and bounded, logged process probes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import time


def _cpu_threads(env: dict[str, str]) -> int | None:
    value = env.get('ASYNCSIM_CPU_THREADS')
    if value is None:
        return None
    try:
        threads = int(value)
    except ValueError as exc:
        raise ValueError('ASYNCSIM_CPU_THREADS must be a positive integer') from exc
    if threads <= 0:
        raise ValueError('ASYNCSIM_CPU_THREADS must be a positive integer')
    return threads


def isolate_startup(env: dict[str, str]) -> dict[str, str]:
    env = env.copy()
    threads = _cpu_threads(env)
    if threads is not None:
        cpus = sorted(os.sched_getaffinity(0))[:threads]
        os.sched_setaffinity(0, cpus)
        env['ASYNCSIM_CPU_THREADS'] = str(len(cpus))
        print(json.dumps({'event': 'bounded_cpu_affinity', 'cpus': cpus}), flush=True)
    root = Path(tempfile.mkdtemp(prefix='asyncsim-startup-', dir='/tmp'))
    paths = {'HOME': 'home', 'XDG_CACHE_HOME': 'cache', 'XDG_CONFIG_HOME': 'config',
             'XDG_DATA_HOME': 'data', 'CUDA_CACHE_PATH': 'cuda',
             '__GL_SHADER_DISK_CACHE_PATH': 'shader', 'JAX_COMPILATION_CACHE_DIR': 'jax'}
    for key, name in paths.items():
        path = root / name
        path.mkdir()
        env[key] = str(path)
    env['ASYNCSIM_STARTUP_ROOT'] = str(root)
    print(json.dumps({'event': 'private_startup_cache', 'root': str(root)}), flush=True)
    return env


def isolate_kit(args) -> None:
    threads = _cpu_threads(os.environ)
    if threads is not None:
        args.kit_args = (getattr(args, 'kit_args', '')
                         + f' --/plugins/carb.tasking.plugin/threadCount={threads}'
                         + f' --/plugins/omni.tbb.globalcontrol/maxThreadCount={threads}').strip()
    root = os.environ.get('ASYNCSIM_STARTUP_ROOT')
    if root:
        path = Path(root) / f'kit-{os.getpid()}'
        path.mkdir(parents=True, exist_ok=True)
        args.kit_args = (getattr(args, 'kit_args', '') + f' --portable-root {path}').strip()
    for folder in filter(None, os.environ.get('ASYNCSIM_KIT_EXT_FOLDERS', '').split(os.pathsep)):
        path = Path(folder)
        if not path.is_dir():
            raise ValueError(f'Prepared Kit extension folder does not exist: {path}')
        if any(character.isspace() for character in str(path)):
            raise ValueError(f'IsaacLab kit_args cannot preserve whitespace in an extension folder: {path}')
        args.kit_args = (getattr(args, 'kit_args', '') + ' --ext-folder ' + str(path)).strip()
    if os.environ.get('ASYNCSIM_KIT_OFFLINE') == '1':
        if not os.environ.get('ASYNCSIM_KIT_EXT_FOLDERS'):
            raise ValueError('Offline Kit startup requires an explicit prepared extension folder')
        args.kit_args = (getattr(args, 'kit_args', '') + ' --/app/extensions/registryEnabled=false').strip()


def run_logged_probe(command, *, env, cwd, log: Path, timeout: float) -> dict:
    """Retain live phase logs, including timeout evidence, and reap owned children."""
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    done = threading.Event()
    with log.open('w') as handle:
        process = subprocess.Popen(command, env=env, cwd=cwd, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True)

        def heartbeat():
            while not done.wait(30):
                lines = log.read_text(errors='replace').splitlines()
                print(json.dumps({'event': 'startup_probe_waiting', 'log': str(log),
                    'elapsed_s': time.monotonic() - started,
                    'last_line': lines[-1][-1000:] if lines else ''}), flush=True)

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            done.set()
            thread.join(timeout=2)
    return {'returncode': process.returncode, 'timed_out': timed_out,
            'timeout_s': timeout, 'wall_s': time.monotonic() - started,
            'stdout': log.read_text(errors='replace'), 'log': str(log)}
