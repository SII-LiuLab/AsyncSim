#!/usr/bin/env python3
"""Schedule frozen layouts through the unchanged native RoboDojo Pi05 entry."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import yaml

from run_pi05_parallel_eval import digest, port_open, stop, write_json
from eval_layout_progress import save_skips, skipped_record, task_outcome

ROOT = Path(__file__).resolve().parents[1]


class PhysicsProcessError(RuntimeError):
    """The native simulator needs a fresh allocation, not another in-process reset."""


FATAL_PHYSICS = re.compile(
    r'PhysX Internal CUDA error|cudaErrorIllegalAddress|CUDA error 700|'
    r'PhysX ABORT error|fail to launch kernel', re.IGNORECASE)


def progress(log: Path) -> dict:
    if not log.is_file():
        return {'bytes': 0, 'control_step': None}
    with log.open('rb') as stream:
        size = log.stat().st_size
        stream.seek(max(0, size - 65536))
        tail = stream.read().decode(errors='replace')
    steps = re.findall(r'env\d+ step:\s*(?:\x1b\[[0-9;]*m)?(\d+)\s*/\s*(\d+)', tail)
    fatal = FATAL_PHYSICS.search(tail)
    return {'bytes': size, 'control_step': int(steps[-1][0]) if steps else None,
        'step_limit': int(steps[-1][1]) if steps else None,
        'fatal_physics': fatal.group(0) if fatal else None,
        'invalid_transform': 'Invalid PhysX transform detected' in tail}


class ProgressWatchdog:
    def __init__(self, started: float):
        self.started = started
        self.last_progress = started
        self.last_step = None
        self.saw_step = False
        self.invalid_since = None

    def observe(self, current: dict, now: float) -> None:
        if current.get('fatal_physics'):
            raise PhysicsProcessError('Fatal simulator error: ' + current['fatal_physics'])
        step = current.get('control_step')
        advanced = step is not None and step != self.last_step
        if advanced:
            self.last_progress = now
            self.last_step = step
            self.saw_step = True
            self.invalid_since = None
        if current.get('invalid_transform') and not advanced:
            if self.invalid_since is None:
                self.invalid_since = now
            elif now - self.invalid_since >= 120:
                raise PhysicsProcessError('Persistent invalid PhysX transforms without evaluation progress')
        else:
            self.invalid_since = None
        if self.saw_step and now - self.last_progress > 600:
            raise TimeoutError('Native evaluation steps stopped advancing despite simulator log output')
        if not self.saw_step and now - self.started > 1800:
            raise TimeoutError('Native simulator never reached an evaluation step')


def native_batches(task: dict, robodojo: Path, *, isolate=False) -> list[list[dict]]:
    config = yaml.safe_load((robodojo / 'task/RoboDojo/config/_task.yml').read_text())
    limit = int(config['tasks'].get(task['name'], {}).get('eval_nums', config['common']['eval_nums']))
    if limit <= 0:
        raise ValueError('Invalid native evaluation limit')
    if isolate:
        limit = 1
    groups = defaultdict(list)
    for episode in task['episodes']:
        groups[episode['eval_seed']].append(episode)
    return [rows[start:start + limit] for _, rows in sorted(groups.items())
            for start in range(0, len(rows), limit)]


def layout_view(source: Path, destination: Path, task: str, episodes: list[dict]) -> list[dict]:
    """Filter assets only; native seed indices map back to original frozen layouts."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    for child in source.iterdir():
        if child.name not in {'Assets', 'eval_result', '__pycache__', '.git'}:
            (destination / child.name).symlink_to(child, target_is_directory=child.is_dir())
    assets = destination / 'Assets'
    assets.mkdir()
    for child in (source / 'Assets').iterdir():
        if child.name != 'Eval_Layout':
            (assets / child.name).symlink_to(child, target_is_directory=child.is_dir())
    seeds = {e['eval_seed'] for e in episodes}
    if len(seeds) != 1:
        raise ValueError('A native batch must use one Eval_Layout seed directory')
    folder = assets / 'Eval_Layout/RoboDojo/arx_x5' / str(next(iter(seeds)))
    folder.mkdir(parents=True)
    originals = sorted((p for p in (source / 'Assets/Eval_Layout/RoboDojo/arx_x5' /
                        str(next(iter(seeds)))).glob(task + '_*.json')
                        if re.fullmatch(re.escape(task) + r'_\d+\.json', p.name)),
                       key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    for original in originals:
        (folder / original.name).symlink_to(original)
    mapping = []
    for episode in sorted(episodes, key=lambda e: e['layout_id']):
        name = f"{task}_{episode['layout_id']}.json"
        original = source / 'Assets/Eval_Layout/RoboDojo/arx_x5' / str(episode['eval_seed']) / name
        if digest(original) != episode['layout_sha256']:
            raise ValueError(f'Frozen layout changed: {original}')
        index = originals.index(original)
        if index != episode['layout_id']:
            raise ValueError('Native layout enumeration differs from frozen layout id')
        mapping.append({'native_layout_id': index, 'episode': episode, 'layout_file': str(original)})
    write_json(destination / 'layout-map.json', mapping)
    return mapping


def environment(view: Path, python: Path) -> dict:
    env = os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join(map(str, (
        view, view / 'XPolicyLab', view / 'XPolicyLab/policy/Pi_05/openpi/src'))),
        PATH=str(python.parent) + os.pathsep + env.get('PATH', ''),
        PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1', JAX_PLATFORMS='cuda',
        XLA_PYTHON_CLIENT_PREALLOCATE='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        EVAL_ENV_TYPE='sim', EVAL_NUM='native', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
        NO_PROXY='localhost,127.0.0.1,::1', no_proxy='localhost,127.0.0.1,::1')
    return env


def server_command(args, view: Path, task: str) -> list[str]:
    if getattr(args, 'policy', 'Pi_05') == 'OpenWAM':
        return [str(args.model_python), '-u', str(view / 'XPolicyLab/setup_policy_server.py'),
            '--config_path', str(view / 'XPolicyLab/policy/OpenWAM/deploy.yml'), '--overrides',
            'policy_name=OpenWAM', 'bench_name=RoboDojo', f'task_name={task}', 'env_cfg_type=arx_x5',
            'action_type=ee', 'seed=42', f'ckpt_dir={args.checkpoint}', 'replan_steps=32',
            f'openwam_root={ROOT / "manimux/XPolicyLab/policy/OpenWAM/OpenWAM"}',
            'allow_dummy_policy=False', 'eval_batch=True', 'device=cuda:0',
            'host=127.0.0.1', f'port={args.port}']
    return [str(args.model_python), '-u', str(view / 'XPolicyLab/setup_policy_server.py'),
        '--config_path', str(view / 'XPolicyLab/policy/Pi_05/deploy.yml'), '--overrides',
        'policy_name=Pi_05', 'bench_name=RoboDojo', f'task_name={task}', 'env_cfg_type=arx_x5',
        'action_type=joint', 'seed=0', f'model_path={args.checkpoint}', 'checkpoint_num=59999',
        'train_config_name=pi05_base_aloha_full_sim_arx-x5_seed_0', 'repo_id=arx_x5_sim',
        'host=127.0.0.1', f'port={args.port}']


def client_command(args, view: Path, task: str, seed: int) -> list[str]:
    policy = getattr(args, 'policy', 'Pi_05')
    tag = 'own240000-native-sync' if policy == 'OpenWAM' else 'own59999-native-sync'
    num_envs = 1 if task in getattr(args, 'isolate_tasks', ()) else args.num_envs
    return [str(args.sim_python), '-u', str(view / 'src/eval_client/main.py'),
        '--task_name', task, '--env_cfg_type', 'arx_x5', '--num_envs', str(num_envs),
        '--device_id', '0', '--policy_name', policy, '--host', '127.0.0.1', '--port', str(args.port),
        '--protocol', 'ws', '--seed', str(seed), '--additional_info', tag,
        '--headless', '--enable_cameras', '--kit_args',
        '--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera '
        '--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false']


def collect(view: Path, mapping: list[dict], output: Path, task: str, binding: dict,
            *, preserve_existing=False) -> list[int]:
    records = []
    by_native = {row['native_layout_id']: row for row in mapping}
    seen = set()
    for path in (view / 'eval_result').rglob('_result.json'):
        native = json.loads(path.read_text())
        if len(native.get('details', {})) != native.get('eval_time'):
            raise ValueError(f'Native result count mismatch: {path}')
        for detail in native.get('details', {}).values():
            row = by_native[int(detail['layout_id'])]
            episode = row['episode']
            if episode['trial'] in seen:
                raise ValueError('Duplicate native result for one frozen layout')
            seen.add(episode['trial'])
            if digest(Path(row['layout_file'])) != episode['layout_sha256']:
                raise ValueError('Layout changed during native evaluation')
            if preserve_existing and completed_record(output, episode, binding) is not None:
                records.append(episode['trial'])
                continue
            score = float(detail['score']) * 100
            if not math.isfinite(score) or not 0 <= score <= 100:
                raise ValueError('Invalid native score')
            record = {'episode': episode, 'binding': binding, 'task': task,
                'mode': 'official_native_synchronous', 'native_result': str(path),
                'native_result_sha256': digest(path), 'layout_file': row['layout_file'],
                'success_rate': float(detail['success']), 'score': score,
                'checkpoint': str(binding['checkpoint']), 'completed_at': time.time()}
            write_json(output / f"trial{episode['trial']:03d}/completed.json", record)
            records.append(episode['trial'])
    return records


def collect_unstable(view: Path, mapping: list[dict], output: Path, task: str, binding: dict,
                     *, events_directory=None) -> list[int]:
    """Only infer omitted layout IDs when a clean native exit accounts for every one."""
    attempt = view.parent
    exit_file, log_file = attempt / 'exit.json', attempt / 'sim.log'
    if not exit_file.is_file() or not log_file.is_file():
        return []
    exit_status = json.loads(exit_file.read_text())
    if exit_status['returncode'] != 0 or (attempt / 'failure.json').exists():
        return []
    text = log_file.read_text(errors='replace')
    counts = re.findall(r'Success nums:\s*(\d+),\s*Fail nums:\s*(\d+),\s*Unstable nums:\s*(\d+)', text)
    if not counts or 'No more seeds to run, exiting.' not in text:
        return []
    successes, failures, unstable = map(int, counts[-1])
    completed = set()
    for path in (view / 'eval_result').rglob('_result.json'):
        native = json.loads(path.read_text())
        if len(native.get('details', {})) != native.get('eval_time'):
            raise ValueError('Native result count mismatch while identifying unstable layouts')
        completed.update(int(d['layout_id']) for d in native.get('details', {}).values())
    expected = {r['native_layout_id'] for r in mapping}
    missing = expected - completed
    if (not completed <= expected or successes + failures != len(completed)
            or unstable != len(missing) or not missing):
        return []
    events = events_directory or attempt / 'unstable-events'
    for row in mapping:
        if row['native_layout_id'] not in missing:
            continue
        episode = row['episode']
        write_json(events / f"trial{episode['trial']:03d}.json", {
            'event': 'layout_skipped', 'reason': 'unstable_layout', 'task': task,
            'eval_seed': episode['eval_seed'], 'layout_id': episode['layout_id'],
            'detail': 'Clean native exit: omitted layouts exactly match native unstable counter',
            'native_log': str(log_file), 'native_log_sha256': digest(log_file),
            'native_exit': str(exit_file), 'native_exit_sha256': digest(exit_file),
            'native_counts': {'success': successes, 'failed': failures, 'unstable': unstable}})
    eligible = [r['episode'] for r in mapping
                if not (output / f"trial{r['episode']['trial']:03d}/completed.json").exists()]
    return save_skips(events, output, task, eligible, binding,
                      ROOT / 'RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5')


def binding_for(plan: Path, checkpoint: Path, num_envs: int) -> dict:
    return {'plan_sha256': digest(plan), 'checkpoint': str(checkpoint.resolve()),
        'checkpoint_manifest_sha256': digest(ROOT / 'deployment/checkpoint-manifest.json'),
        'source_manifest_sha256': digest(ROOT / 'deployment/source-manifest.json'),
        'num_envs': num_envs, 'mode': 'official_native_synchronous',
        'unstable_layout_policy': 'skip_without_score', 'valid_results_per_task': 100}


def completed_record(output: Path, episode: dict, binding: dict) -> dict | None:
    marker = output / f"trial{episode['trial']:03d}/completed.json"
    if not marker.is_file():
        return None
    if (marker.parent / 'skipped.json').exists():
        raise ValueError('A native layout cannot be both completed and skipped')
    record = json.loads(marker.read_text())
    if record['binding'] != binding or record['episode'] != episode:
        raise ValueError(f'Changed native result binding: {marker}')
    if (digest(Path(record['native_result'])) != record['native_result_sha256']
            or digest(Path(record['layout_file'])) != episode['layout_sha256']):
        raise ValueError(f'Changed native result artifact: {marker}')
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--model-python', type=Path, required=True)
    parser.add_argument('--sim-python', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--num-envs', type=int, default=2)
    parser.add_argument('--policy-gpu', type=int, default=0)
    parser.add_argument('--port', type=int, default=21666)
    parser.add_argument('--policy', choices=('Pi_05', 'OpenWAM'), default='Pi_05')
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--isolate-tasks', nargs='*')
    args = parser.parse_args()
    if args.isolate_tasks is None:
        try:
            args.isolate_tasks = json.loads(os.environ.get('ROBODOJO_NATIVE_ISOLATE_TASKS', '[]'))
        except json.JSONDecodeError:
            parser.error('ROBODOJO_NATIVE_ISOLATE_TASKS must be a JSON list of task names')
    if not isinstance(args.isolate_tasks, list) or any(
            not isinstance(name, str) or not name for name in args.isolate_tasks):
        parser.error('isolate-tasks must contain task names')
    if not 1 <= args.num_envs <= 8:
        parser.error('num-envs must be 1..8')
    if args.policy == 'Pi_05' and not (args.checkpoint / 'params').is_dir():
        raise FileNotFoundError(args.checkpoint / 'params')
    if args.policy == 'OpenWAM' and not (args.checkpoint / 'checkpoint_step_240000.safetensors').is_file():
        raise FileNotFoundError(args.checkpoint / 'checkpoint_step_240000.safetensors')
    plan = json.loads(args.plan.read_text())
    if set(args.isolate_tasks) - {task['name'] for task in plan['tasks']}:
        parser.error('Every isolated task must exist in the frozen plan')
    binding = binding_for(args.plan, args.checkpoint, args.num_envs)
    write_json(args.output / 'native-execution.json', {
        'requested_num_envs': args.num_envs, 'isolated_tasks': args.isolate_tasks,
        'isolated_num_envs': 1, 'isolated_layouts_per_process': 1,
        'native_entry_unchanged': True})
    processes = []

    def cleanup(*_):
        for process in processes:
            stop(process)
        if _:
            raise SystemExit(143)

    signal.signal(signal.SIGTERM, cleanup)
    signal.signal(signal.SIGINT, cleanup)
    failures = []
    summaries = []
    try:
        for task in plan['tasks']:
            name = task['name']
            if args.tasks is not None and name not in args.tasks:
                continue
            output = args.output / name
            output.mkdir(parents=True, exist_ok=True)
            pending = []
            completed_ids, skipped_ids = set(), set()
            for episode in task['episodes']:
                if completed_record(output, episode, binding) is not None:
                    completed_ids.add(episode['trial'])
                elif skipped_record(output, episode, binding) is not None:
                    skipped_ids.add(episode['trial'])
                else:
                    pending.append(episode)
            while pending and not task_outcome(task, completed_ids, skipped_ids)['passed']:
                need = task_outcome(task, completed_ids, skipped_ids)['target'] - len(completed_ids)
                batch = native_batches({'name': name, 'episodes': pending}, ROOT / 'RoboDojo',
                    isolate=name in args.isolate_tasks)[0][:need]
                selected_trials = {e['trial'] for e in batch}
                pending = [e for e in pending if e['trial'] not in selected_trials]
                remaining = batch
                for retry in range(3):
                    fatal_physics = None
                    attempt = output / 'attempts' / str(time.time_ns())
                    view = attempt / 'RoboDojo'
                    mapping = layout_view(ROOT / 'RoboDojo', view, name, remaining)
                    env = environment(view, args.model_python)
                    env['CUDA_VISIBLE_DEVICES'] = str(args.policy_gpu)
                    env['ROBODOJO_RUN_ID'] = f'own-sync-{attempt.name}'
                    commands = {'model': server_command(args, view, name),
                                'sim': client_command(args, view, name, remaining[0]['eval_seed']),
                                'isolate_layout': name in args.isolate_tasks}
                    seed = remaining[0]['eval_seed']
                    count = len([p for p in (view / 'Assets/Eval_Layout/RoboDojo/arx_x5' / str(seed)).glob(name + '_*.json')
                                 if re.fullmatch(re.escape(name) + r'_\d+\.json', p.name)])
                    selected = {row['native_layout_id'] for row in mapping}
                    tag = 'own240000-native-sync' if args.policy == 'OpenWAM' else 'own59999-native-sync'
                    result_base = view / f'eval_result/RoboDojo/{name}/{args.policy}/arx_x5/{seed}_{tag}'
                    # Native resume exclusion selects this partition without changing layout ids or scores.
                    write_json(result_base / f"_resume_{env['ROBODOJO_RUN_ID']}.json", {
                        'success_nums': 0, 'fail_nums': 0, 'total_score': 0, 'details': {},
                        'abandoned_layout_ids': [i for i in range(count) if i not in selected],
                        'restart_count': 0, 'partition_selection_only': True})
                    write_json(attempt / 'commands.json', commands)
                    start = time.monotonic()
                    if port_open(args.port):
                        raise RuntimeError('Policy port occupied; no existing process was stopped')
                    try:
                        with (attempt / 'model.log').open('w') as log:
                            model = subprocess.Popen(commands['model'], cwd=view, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
                        processes.append(model)
                        deadline = time.monotonic() + 1200
                        while not port_open(args.port):
                            if model.poll() is not None:
                                raise RuntimeError(f'Native policy exited: {attempt / "model.log"}')
                            if time.monotonic() > deadline:
                                raise TimeoutError('Native policy startup timed out')
                            time.sleep(2)
                        with (attempt / 'sim.log').open('w') as log:
                            sim_env = environment(view, args.sim_python)
                            sim_env['CUDA_VISIBLE_DEVICES'] = '0'
                            sim_env['ROBODOJO_RUN_ID'] = env['ROBODOJO_RUN_ID']
                            sim = subprocess.Popen(commands['sim'], cwd=view, env=sim_env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        processes.append(sim)
                        watchdog = ProgressWatchdog(time.monotonic())
                        while sim.poll() is None:
                            current = progress(attempt / 'sim.log')
                            print(json.dumps({'event': 'native_progress', 'task': name,
                                'elapsed_s': time.monotonic() - start, **current}), flush=True)
                            watchdog.observe(current, time.monotonic())
                            if model.poll() is not None:
                                raise RuntimeError('Native policy exited during simulation')
                            try:
                                sim.wait(timeout=30)
                            except subprocess.TimeoutExpired:
                                pass
                        write_json(attempt / 'exit.json', {'returncode': sim.returncode,
                            'wall_s': time.monotonic() - start, 'retry': retry})
                        fatal_physics = progress(attempt / 'sim.log').get('fatal_physics')
                    except Exception as error:
                        write_json(attempt / 'failure.json', {'error': repr(error), 'retry': retry})
                        if isinstance(error, PhysicsProcessError):
                            fatal_physics = str(error)
                    finally:
                        cleanup()
                        processes.clear()
                    saved = set(collect(view, mapping, output, name, binding))
                    skipped = set(collect_unstable(view, mapping, output, name, binding))
                    completed_ids.update(saved)
                    skipped_ids.update(skipped)
                    remaining = [e for e in remaining if e['trial'] not in saved | skipped]
                    print(json.dumps({'event': 'native_batch_complete', 'task': name,
                        'saved': len(saved), 'skipped_unstable': len(skipped),
                        'pending': len(remaining), 'wall_s': time.monotonic() - start}), flush=True)
                    if fatal_physics:
                        write_json(args.output / 'physics-failure.json', {
                            'task': name, 'attempt': str(attempt), 'error': fatal_physics,
                            'pending_episodes': remaining, 'requires_fresh_allocation': True,
                            'excluded_from_scores': True})
                        return 1
                    if not remaining:
                        break
                if remaining:
                    failures.append({'task': name, 'episodes': remaining})
            summary = {'task': name, **task_outcome(task, completed_ids, skipped_ids)}
            write_json(output / 'task-summary.json', summary)
            summaries.append(summary)
            write_json(args.output / 'pending.json', failures)
    finally:
        cleanup()
    return int(any(not s['passed'] for s in summaries))


if __name__ == '__main__':
    raise SystemExit(main())
