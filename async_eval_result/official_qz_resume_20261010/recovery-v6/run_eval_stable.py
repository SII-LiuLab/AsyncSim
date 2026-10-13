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


def unstable_failure(code, text):
    return code == 42 and 'unstable_layout:' in text


class LayoutResolutionRequired(RuntimeError):
    pass


def unstable_evidence(trial, episode, scope, legacy_evidence=None):
    evidence = []
    for previous in sorted(trial.glob('attempt-*/failure.json')):
        record = json.loads(previous.read_text())
        if record.get('episode') != episode:
            continue
        recorded_scope = record.get('recovery_scope')
        if recorded_scope != scope:
            if recorded_scope is not None or (legacy_evidence or {}).get(str(previous)) != digest(previous):
                continue
        if record.get('error') == 'Benchmark exited with code 42' and unstable_failure(42, record.get('runner_tail', '')):
            evidence.append(str(previous))
    return evidence


def quarantine(trial, episode, scope, limit, legacy_evidence=None):
    """Keep reset-failure budgets across restarts, never policy outcomes."""
    path = trial / 'unstable-layout.json'
    if path.exists():
        record = json.loads(path.read_text())
        if record['episode'] != episode:
            raise ValueError('Quarantined layout does not match the immutable episode')
        if record['scope'] == scope:
            return record
    evidence = unstable_evidence(trial, episode, scope, legacy_evidence)
    if len(evidence) >= limit:
        record = dict(episode=episode, scope=scope, attempts=len(evidence), evidence=evidence,
                      status='unstable_pending_diagnosis', counted_as_episode=False)
        atomic_json(path, record)
        return record
    return None


def validate_supplement(supplement, plans, plan_sha):
    if supplement['original_plan_sha256'] != plan_sha:
        raise ValueError('Supplement targets a different original immutable plan')
    tasks = supplement['tasks']
    if set(tasks) - set(plans):
        raise ValueError('Supplement contains an unknown task')
    for task, exclusions in supplement.get('excluded', {}).items():
        if task not in plans or task not in tasks:
            raise ValueError('Unknown excluded task or no replacement queue')
        for exclusion in exclusions:
            if (exclusion['episode'] not in plans[task]['episodes'][:100]
                    or exclusion['reason'] != 'official_reset_unstable'
                    or not exclusion.get('diagnosis_sha256')):
                raise ValueError('Invalid original-layout exclusion provenance')
    for task, episodes in tasks.items():
        original = plans[task]['episodes'][:100]
        trials = {e['trial'] for e in original}
        layouts = {(e['eval_seed'], e['layout_id']) for e in original}
        for episode in episodes:
            if (set(episode) != {'trial', 'eval_seed', 'layout_id', 'layout_sha256'}
                    or any(type(episode[key]) is not int or episode[key] < 0
                           for key in ('trial', 'eval_seed', 'layout_id'))
                    or episode['eval_seed'] not in (0, 1, 2)
                    or not isinstance(episode['layout_sha256'], str)
                    or len(episode['layout_sha256']) != 64):
                raise ValueError('Invalid supplemental episode')
            identity = episode['eval_seed'], episode['layout_id']
            if episode['trial'] in trials or identity in layouts:
                raise ValueError('Duplicate original/supplemental trial or layout')
            trials.add(episode['trial'])
            layouts.add(identity)
    return tasks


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
    original = task_plan['episodes'][:args.episodes]
    supplemental = getattr(args, 'supplemental_tasks', {}).get(task, [])
    selected = sorted(original, key=lambda e: (e['eval_seed'], e['trial'])) + supplemental
    supplemental_trials = {e['trial'] for e in supplemental}
    exclusions = {e['episode']['trial']: e for e in getattr(args, 'excluded_tasks', {}).get(task, [])}
    if len({e['trial'] for e in selected}) != len(selected):
        raise ValueError('Duplicate original/supplemental trial')

    def trial_directory(episode):
        if episode['trial'] in supplemental_trials:
            return output / 'supplemental' / args.supplement_sha / f'trial{episode["trial"]:03d}'
        return output / f'trial{episode["trial"]:03d}'
    completed, pending = [], []
    for episode in selected:
        saved = trial_directory(episode) / 'completed.json'
        if saved.exists():
            record = json.loads(saved.read_text())
            validate_completed(record, episode, experiment_sha, deployment_sha)
            if episode['trial'] in exclusions:
                raise ValueError('Official exclusion conflicts with a retained valid outcome; do not discard it')
            if episode['trial'] in supplemental_trials and record.get('supplement_sha256') != args.supplement_sha:
                raise ValueError('Supplemental result provenance changed')
            completed.append(record)
        else:
            pending.append(episode)
    if len(completed) > args.episodes:
        raise ValueError('Completed records exceed the episode target')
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
    quarantined = []
    scope = dict(experiment_sha256=experiment_sha, deployment_sha256=deployment_sha,
                 simulator_sources={name: digest(base.ROOT / name) for name in
                                    ('async_server/robodojo.py', 'RoboDojo/env/scene_manager/layout_manager.py')})
    legacy_evidence = getattr(args, 'legacy_evidence', {})
    if task in getattr(args, 'legacy_scopes', {}) and args.legacy_scopes[task] != scope:
        raise ValueError('Historical reset evidence does not match current simulator/config scope')
    try:
        for episode in pending:
            if len(completed) >= args.episodes:
                break
            trial = trial_directory(episode)
            trial.mkdir(parents=True, exist_ok=True)
            seed = episode['eval_seed']
            layout = (base.ROOT / 'RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5'
                      / str(seed) / f'{task}_{episode["layout_id"]}.json')
            if digest(layout) != episode['layout_sha256']:
                raise ValueError('Layout content does not match the immutable plan')
            if episode['trial'] in exclusions:
                exclusion = exclusions[episode['trial']]
                atomic_json(trial / 'unstable-layout.json', dict(episode=episode, scope=scope,
                    attempts=len(unstable_evidence(trial, episode, scope, legacy_evidence)),
                    status='official_reset_unstable', counted_as_episode=False, exclusion=exclusion))
                quarantined.append(episode)
                emit('episode_excluded_official', trial=episode['trial'], counted_as_episode=False,
                     diagnosis_sha256=exclusion['diagnosis_sha256'])
                continue
            if getattr(args, 'skip_unstable', False):
                marker = quarantine(trial, episode, scope, args.retries + 1, legacy_evidence)
                if marker:
                    quarantined.append(episode)
                    emit('episode_quarantined', trial=episode['trial'], attempts=marker['attempts'],
                         counted_as_episode=False)
                    continue
            scene = json.loads(layout.read_text())
            signature = persistent_asset_signature(scene)
            articulated = any(scene.get('Articulation', {}).values())
            prior_unstable = len(unstable_evidence(trial, episode, scope, legacy_evidence))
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
                    if episode['trial'] in supplemental_trials:
                        record['supplement_sha256'] = args.supplement_sha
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
                    exit_code = runner.poll() if runner is not None else None
                    text = str(error) + '\n' + tail(runner_log) + '\n' + tail(sim_log) + '\n' + tail(model_log)
                    is_unstable = stage == 'rollout' and unstable_failure(exit_code, tail(runner_log))
                    if is_unstable:
                        prior_unstable += 1
                    can_retry = attempt_index < args.retries and retryable(text, timed_out)
                    if getattr(args, 'skip_unstable', False) and is_unstable and prior_unstable >= args.retries + 1:
                        can_retry = False
                    failure = dict(episode=episode, stage=stage, error=str(error), attempt=str(attempt),
                                   attempt_index=attempt_index, retry=can_retry, counted_as_episode=False,
                                   runner_tail=tail(runner_log), sim_tail=tail(sim_log), model_tail=tail(model_log))
                    failure['recovery_scope'] = scope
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
                        if getattr(args, 'skip_unstable', False) and is_unstable:
                            marker = quarantine(trial, episode, scope, args.retries + 1, legacy_evidence)
                            if marker:
                                quarantined.append(episode)
                                emit('episode_quarantined', trial=episode['trial'], attempts=marker['attempts'],
                                     counted_as_episode=False)
                                break
                        raise
                    time.sleep(5 * (attempt_index + 1))
            if args.max_new_episodes and new_count >= args.max_new_episodes:
                emit('canary_limit_reached', new_episodes=new_count)
                return
        atomic_json(output / 'task-summary.json', dict(
            task=task, completed=len(completed), target=args.episodes,
            mean_success_rate=sum(r['result']['success_rate'] for r in completed) / len(completed) if completed else None,
            distinct_layouts=len({(r['episode']['eval_seed'], r['episode']['layout_id']) for r in completed}),
            stability_overlay_sha256=overlay_sha, quarantined=quarantined,
            supplement_sha256=getattr(args, 'supplement_sha', None)))
        if len(completed) < args.episodes:
            emit('task_needs_layout_resolution', quarantined=quarantined)
            raise LayoutResolutionRequired('Task exhausted runnable layouts before reaching valid episode target')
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
    parser.add_argument('--skip-unstable', action='store_true')
    parser.add_argument('--manifest', default='deployment/stability-v6-manifest.json')
    parser.add_argument('--supplement', type=Path)
    parser.add_argument('--supplement-sha256')
    parser.add_argument('--legacy-evidence', type=Path)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 100 or not 0 <= args.retries <= 2 or args.recycle_every <= 0:
        parser.error('Invalid bounded evaluation settings')
    args.run_name = args.run_name or args.model + '_official_serial_20261010'
    root = Path.cwd()
    manifest_path = root / args.manifest
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest['files'].items():
        if digest(root / relative) != expected:
            raise ValueError('Stability overlay file changed: ' + relative)
    overlay_sha = digest(manifest_path)
    specification = importlib.util.spec_from_file_location('official_driver', root / 'deployment/run_eval.py')
    base = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(base)
    plans = {task['name']: task for task in json.loads((root / 'deployment/eval-plan.json').read_text())['tasks']}
    args.supplemental_tasks = {}
    args.excluded_tasks = {}
    args.supplement_sha = None
    if args.supplement:
        supplement = json.loads(args.supplement.read_text())
        args.supplement_sha = digest(args.supplement)
        if args.supplement_sha256 != args.supplement_sha:
            raise ValueError('Supplement differs from its pinned deployment hash')
        args.supplemental_tasks = validate_supplement(supplement, plans, digest(root / 'deployment/eval-plan.json'))
        args.excluded_tasks = supplement.get('excluded', {})
    legacy_path = args.legacy_evidence
    args.legacy_evidence, args.legacy_scopes = {}, {}
    if legacy_path:
        legacy = json.loads(legacy_path.read_text())
        args.legacy_evidence, args.legacy_scopes = legacy['files'], legacy['task_scopes']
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
                blocked.append({'task': task, 'error': str(error),
                                'requires_layout_resolution': isinstance(error, LayoutResolutionRequired)})
                print(json.dumps(dict(event='task_blocked_continuing_lane', task=task, error=str(error))), flush=True)
        atomic_json(root / f'deployment/stability-v6-lane{args.lane}-summary.json',
                    dict(tasks=args.tasks, blocked=blocked, complete=not blocked and not args.max_new_episodes,
                         overlay_sha256=overlay_sha))
    if blocked:
        raise SystemExit(43 if all(b['requires_layout_resolution'] for b in blocked) else 2)


if __name__ == '__main__':
    main()
