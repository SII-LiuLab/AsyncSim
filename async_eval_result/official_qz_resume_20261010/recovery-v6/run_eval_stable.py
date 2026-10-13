"""Supervise immutable official evaluation plans with scoped AsyncSim fixes."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, data):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def persistent_asset_signature(layout):
    # CPU scene reset respawns rigid bodies, but cannot spawn new articulations.
    items = []
    for category, objects in sorted(layout.get('Articulation', {}).items()):
        for obj in objects:
            items.append((category, {key: obj.get(key) for key in
                          ('category', 'category_idx', 'label', 'group', 'scale', 'physics', 'visual')}))
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def sim_restart_reason(sim_alive, seed_changed, assets_changed, articulated, episodes, recycle_every):
    if not sim_alive:
        return 'not_running'
    if seed_changed:
        return 'eval_seed_changed'
    if assets_changed:
        return 'articulation_asset_changed'
    if articulated and episodes:
        # load_saved_layout assigns fresh instance names, even for the same asset.
        return 'articulation_scene_reset'
    if episodes >= recycle_every:
        return 'bounded_process_lifetime'
    return None


def validate_completed(record, episode, experiment_sha, deployment_sha):
    if (record['episode'] != episode or record['experiment_sha256'] != experiment_sha
            or record['deployment_sha256'] != deployment_sha):
        raise ValueError('Previous episode does not match the immutable plan/config')
    result = record['result']
    if result.get('episode_count') != 1 or result.get('termination_reason') not in {'succeeded', 'failed', 'finished'}:
        raise ValueError('Previous record is not a complete episode')


def retryable(text, timed_out=False):
    if any(marker in text for marker in ('AttributeError:', 'ModuleNotFoundError:',
                                         'FileNotFoundError:', 'support-arm controls must not')):
        return False
    return timed_out or any(marker in text for marker in (
        'UnstableLayoutError', 'saved scene is unstable', 'ConnectionClosed',
        'ConnectionRefusedError', 'TimeoutError', 'timed out', 'CaptureRestartRequired',
        'Service exited', 'Service readiness timeout', 'Segmentation fault',
    ))


def tail(path, length=16000):
    if path is None or not path.exists():
        return ''
    with path.open('rb') as handle:
        handle.seek(max(0, path.stat().st_size - length))
        return handle.read().decode(errors='replace')


@contextmanager
def lane_lock(path):
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def evaluate(base, task_plan, args, overlay_sha):
    task = task_plan['name']
    output = base.ROOT / 'async_eval_result' / args.run_name / task
    output.mkdir(parents=True, exist_ok=True)
    logs = output / 'logs'
    logs.mkdir(exist_ok=True)
    experiment, station = base.config(task, args.lane, output)
    import yaml
    sim_port = urlsplit(yaml.safe_load(experiment.read_text())['robot']['options']['endpoint']).port
    model_port = urlsplit(yaml.safe_load(station.read_text())['services']['policy']['endpoint']).port
    experiment_sha = digest(experiment)
    deployment_sha = hashlib.sha256(b''.join(
        (base.ROOT / 'deployment' / name).read_bytes()
        for name in ('source-manifest.json', 'eval-plan.json', 'checkpoint-manifest.json')
    ) + station.read_bytes() + base.PROFILE.read_bytes()).hexdigest()
    selected = sorted(task_plan['episodes'][:args.episodes], key=lambda e: (e['eval_seed'], e['trial']))
    completed, pending = [], []
    for episode in selected:
        saved = output / f'trial{episode["trial"]:03d}' / 'completed.json'
        if saved.exists():
            record = json.loads(saved.read_text())
            validate_completed(record, episode, experiment_sha, deployment_sha)
            completed.append(record)
        else:
            pending.append(episode)
    state = output / 'stability-progress.json'

    def emit(event, **details):
        record = dict(event=event, task=task, model=args.model, lane=args.lane,
                      completed=len(completed), target=args.episodes,
                      time_ns=time.time_ns(), overlay_sha256=overlay_sha, **details)
        atomic_json(state, record)
        print(json.dumps(record), flush=True)

    emit('resume_checked', retained=len(completed), pending=len(pending))
    model = sim = runner = None
    model_log = sim_log = None
    active_signature = active_seed = None
    sim_episodes = 0
    new_count = 0
    try:
        for episode in pending:
            trial = output / f'trial{episode["trial"]:03d}'
            trial.mkdir(exist_ok=True)
            seed = episode['eval_seed']
            layout = (base.ROOT / 'RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5'
                      / str(seed) / f'{task}_{episode["layout_id"]}.json')
            if digest(layout) != episode['layout_sha256']:
                raise ValueError('Layout content does not match the immutable plan')
            scene = json.loads(layout.read_text())
            signature = persistent_asset_signature(scene)
            articulated = any(scene.get('Articulation', {}).values())
            for attempt_index in range(args.retries + 1):
                attempt = trial / f'attempt-{time.time_ns()}'
                attempt.mkdir()
                runner_log = attempt / 'runner.log'
                start_time = time.monotonic()
                stage = 'model_start'
                timed_out = False
                try:
                    if model is None or model.poll() is not None:
                        base.stop(sim)
                        sim = None
                        for port in (model_port, sim_port):
                            with socket.socket() as sock:
                                if sock.connect_ex(('127.0.0.1', port)) == 0:
                                    raise ValueError(f'Port {port} already occupied; no unowned process stopped')
                        model_log = logs / f'model-v6-{time.time_ns()}.log'
                        python = str(base.ROOT / 'deployment/envs/model/bin/python')
                        launcher = (['-m', 'manimux.servers.asyncsim_xr1'] if args.model == 'xr1'
                                    else [str(base.ROOT / 'deployment/launch_openwam.py')])
                        model = base.start([python, *launcher, '--experiment', str(experiment),
                                            '--local', str(station)], model_log)
                        emit('model_start', pid=model.pid, trial=episode['trial'], log=str(model_log))
                        base.wait_ready(model, model_port, 1200, model_log)
                    stage = 'sim_start'
                    restart_reason = sim_restart_reason(
                        sim is not None and sim.poll() is None, seed != active_seed,
                        signature != active_signature, articulated, sim_episodes, args.recycle_every)
                    if restart_reason:
                        base.stop(sim)
                        sim = None
                        sim_log = logs / f'sim-v6-seed{seed}-{time.time_ns()}.log'
                        sim = base.start([str(base.ROOT / 'deployment/envs/sim/bin/python'),
                            'scripts/run_robodojo_async_server.py', '--task-name', task,
                            '--env-cfg', 'arx_x5', '--profile', str(base.PROFILE), '--eval-seed', str(seed),
                            '--num-envs', '1', '--device-id', str(args.sim_gpu), '--host', '127.0.0.1',
                            '--port', str(sim_port), '--tick-interval', '0.004', '--recording-root', str(output),
                            '--headless', '--enable_cameras'], sim_log)
                        emit('sim_start', trial=episode['trial'], seed=seed, log=str(sim_log),
                             reason=restart_reason, pid=sim.pid)
                        base.wait_ready(sim, sim_port, 1200, sim_log, '[AsyncSim] ready')
                        active_seed, active_signature, sim_episodes = seed, signature, 0
                    stage = 'rollout'
                    timeout = 900 if args.model == 'xr1' else 1800
                    command = [str(base.ROOT / 'deployment/envs/runtime/bin/python'),
                        'scripts/run_async_benchmark.py', '--experiment', str(experiment), '--local', str(station),
                        '--task', task, '--policy', 'Xiaomi_Robotics_1' if args.model == 'xr1' else 'OpenWAM',
                        '--checkpoint', base.CHECKPOINT, '--profile', str(base.PROFILE),
                        '--seeds', str(episode['layout_id']), '--timeout', str(timeout), '--output', str(attempt)]
                    runner = base.start(command, runner_log)
                    emit('episode_start', trial=episode['trial'], layout_id=episode['layout_id'],
                         attempt_index=attempt_index, attempt=str(attempt), pid=runner.pid)
                    rollout_start = time.monotonic()
                    while runner.poll() is None:
                        if time.monotonic() - rollout_start > timeout + 300:
                            timed_out = True
                            base.stop(runner)
                            raise TimeoutError('Bounded episode watchdog expired')
                        emit('rollout_heartbeat', trial=episode['trial'], attempt_index=attempt_index,
                             elapsed_s=round(time.monotonic() - rollout_start, 1),
                             runner_log_bytes=runner_log.stat().st_size,
                             sim_alive=sim.poll() is None, model_alive=model.poll() is None)
                        try:
                            runner.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            pass
                    if runner.returncode:
                        raise RuntimeError(f'Benchmark exited with code {runner.returncode}')
                    results = list(attempt.glob('*/_result.json'))
                    if len(results) != 1:
                        raise ValueError('Benchmark did not produce exactly one original task result')
                    outcome = json.loads(results[0].read_text())
                    record = dict(episode=episode, result_file=str(results[0]), result=outcome,
                                  experiment_sha256=experiment_sha, deployment_sha256=deployment_sha,
                                  stability_overlay_sha256=overlay_sha,
                                  wall_elapsed_s=round(time.monotonic() - start_time, 3))
                    validate_completed(record, episode, experiment_sha, deployment_sha)
                    atomic_json(trial / 'completed.json', record)
                    completed.append(record)
                    sim_episodes += 1
                    new_count += 1
                    emit('episode_complete', trial=episode['trial'], success_rate=outcome['success_rate'],
                         action_count=outcome.get('action_count'), wall_elapsed_s=record['wall_elapsed_s'],
                         sim_episodes=sim_episodes, result_file=str(results[0]))
                    break
                except (RuntimeError, TimeoutError) as error:
                    text = str(error) + '\n' + tail(runner_log) + '\n' + tail(sim_log) + '\n' + tail(model_log)
                    can_retry = attempt_index < args.retries and retryable(text, timed_out)
                    failure = dict(episode=episode, stage=stage, error=str(error), attempt=str(attempt),
                                   attempt_index=attempt_index, retry=can_retry, counted_as_episode=False,
                                   runner_tail=tail(runner_log), sim_tail=tail(sim_log), model_tail=tail(model_log))
                    atomic_json(attempt / 'failure.json', failure)
                    atomic_json(trial / 'failure.json', failure)
                    emit('episode_retry' if can_retry else 'episode_blocked', trial=episode['trial'],
                         attempt_index=attempt_index, stage=stage, error=str(error), counted_as_episode=False)
                    base.stop(runner)
                    runner = None
                    base.stop(sim)
                    sim = None
                    if model is not None and (model.poll() is not None or stage == 'model_start'):
                        base.stop(model)
                        model = None
                    if not can_retry:
                        raise
                    time.sleep(5 * (attempt_index + 1))
            if args.max_new_episodes and new_count >= args.max_new_episodes:
                emit('canary_limit_reached', new_episodes=new_count)
                return
        atomic_json(output / 'task-summary.json', dict(
            task=task, completed=len(completed), target=args.episodes,
            mean_success_rate=sum(r['result']['success_rate'] for r in completed) / len(completed),
            distinct_layouts=len({(r['episode']['eval_seed'], r['episode']['layout_id']) for r in completed}),
            stability_overlay_sha256=overlay_sha))
        emit('task_complete')
    finally:
        base.stop(runner)
        base.stop(sim)
        base.stop(model)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('xr1', 'openwam'), required=True)
    parser.add_argument('--tasks', nargs='+', required=True)
    parser.add_argument('--lane', type=int, required=True)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--sim-gpu', type=int, default=0)
    parser.add_argument('--run-name')
    parser.add_argument('--max-new-episodes', type=int, default=0)
    parser.add_argument('--retries', type=int, default=2)
    parser.add_argument('--recycle-every', type=int, default=25)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 100 or not 0 <= args.retries <= 2 or args.recycle_every <= 0:
        parser.error('Invalid bounded evaluation settings')
    args.run_name = args.run_name or args.model + '_official_serial_20261010'
    root = Path.cwd()
    manifest_path = root / 'deployment/stability-v6-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest['files'].items():
        if digest(root / relative) != expected:
            raise ValueError('Stability overlay file changed: ' + relative)
    overlay_sha = digest(manifest_path)
    specification = importlib.util.spec_from_file_location('official_driver', root / 'deployment/run_eval.py')
    base = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(base)
    plans = {task['name']: task for task in json.loads((root / 'deployment/eval-plan.json').read_text())['tasks']}
    if len(set(args.tasks)) != len(args.tasks) or any(task not in plans for task in args.tasks):
        parser.error('Duplicate or unknown task')
    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    blocked = []
    with lane_lock(root / f'deployment/stability-v6-lane{args.lane}.lock'):
        for task in args.tasks:
            try:
                evaluate(base, plans[task], args, overlay_sha)
            except (RuntimeError, TimeoutError) as error:
                blocked.append({'task': task, 'error': str(error)})
                print(json.dumps(dict(event='task_blocked_continuing_lane', task=task, error=str(error))), flush=True)
        atomic_json(root / f'deployment/stability-v6-lane{args.lane}-summary.json',
                    dict(tasks=args.tasks, blocked=blocked, complete=not blocked and not args.max_new_episodes,
                         overlay_sha256=overlay_sha))
    if blocked:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
