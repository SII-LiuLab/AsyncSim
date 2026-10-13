"""Aggregate completed immutable-plan episodes without touching evaluation data."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

BASE = Path('/inspire/hdd3/project/agent-driven-world-model/ky26325/official_eval_20261010')


def read_records(paths):
    def read(path):
        try:
            return path, json.loads(path.read_text())
        except FileNotFoundError:
            return path, None
        except ValueError as error:
            return path, error
    with ThreadPoolExecutor(max_workers=32) as pool:
        return list(pool.map(read, paths))


def supplemental_plan(root, original):
    index = root / 'deployment/recovery-v7/supplement-index.json'
    if not index.exists():
        return None, {}, {}
    info = json.loads(index.read_text())
    path = root / info['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != info['sha256']:
        raise ValueError('Supplement provenance changed')
    supplement = json.loads(path.read_text())
    if supplement['original_plan_sha256'] != hashlib.sha256(original.read_bytes()).hexdigest():
        raise ValueError('Supplement does not match original plan')
    return info['sha256'], supplement['tasks'], supplement.get('excluded', {})


def aggregate(rows):
    count = sum(row['completed'] for row in rows)
    success_sum = sum(row['success_sum'] for row in rows)
    return dict(completed=count, target=sum(row['target'] for row in rows),
                full_tasks=sum(row['completed'] == row['target'] for row in rows),
                task_count=len(rows), succeeded=sum(row['succeeded'] for row in rows),
                mean_success_rate=success_sum / count if count else None,
                mean_score=sum(row['score_sum'] for row in rows) / count if count else None,
                success_sum=success_sum)


def collect():
    started = datetime.now(timezone.utc).isoformat()
    reports = {}
    for model in ('xr1', 'openwam'):
        root = BASE / model
        original = root / 'deployment/eval-plan.json'
        plan = json.loads(original.read_text())
        supplement_sha, supplements, official_exclusions = supplemental_plan(root, original)
        run = root / 'async_eval_result' / (model + '_official_serial_20261010')
        rows, errors = [], []
        for task_plan in plan['tasks']:
            task = task_plan['name']
            directory = run / task
            expected = {episode['trial']: episode for episode in task_plan['episodes'][:100]}
            extras = supplements.get(task, [])
            identities = {(e['eval_seed'], e['layout_id']) for e in expected.values()}
            extra_expected = {}
            for episode in extras:
                identity = episode['eval_seed'], episode['layout_id']
                if episode['trial'] in expected or episode['trial'] in extra_expected or identity in identities:
                    raise ValueError('Duplicate supplemental layout or trial')
                extra_expected[episode['trial']] = episode
                identities.add(identity)
            excluded = [record['episode'] for record in official_exclusions.get(task, [])]
            values, scores, durations, terms = [], [], [], Counter()
            trials = []
            paths = [trial / 'completed.json' for trial in sorted(directory.glob('trial*'))]
            if supplement_sha:
                paths += [trial / 'completed.json' for trial in
                          sorted((directory / 'supplemental' / supplement_sha).glob('trial*'))]
            loaded = read_records(paths)
            for path, record in loaded:
                if record is None:
                    continue
                try:
                    if isinstance(record, Exception):
                        raise record
                    episode, result = record['episode'], record['result']
                    trial = episode['trial']
                    supplemental = path.parent.parent.name == supplement_sha
                    planned = extra_expected if supplemental else expected
                    if planned.get(trial) != episode or trial in trials:
                        raise ValueError('Unexpected or duplicate immutable-plan episode')
                    if not supplemental and episode in excluded:
                        raise ValueError('Official exclusion conflicts with retained valid outcome; manual reconciliation required')
                    if supplemental and record.get('supplement_sha256') != supplement_sha:
                        raise ValueError('Supplemental result provenance changed')
                    reason = result['termination_reason']
                    if result.get('episode_count') != 1 or reason not in {'succeeded', 'failed', 'finished'}:
                        raise ValueError('Incomplete episode result')
                    rate = float(result['success_rate'])
                    score = float(result['score'])
                    if not math.isfinite(rate) or not 0 <= rate <= 1 or not math.isfinite(score):
                        raise ValueError('Invalid result values')
                    trials.append(trial)
                    values.append(rate)
                    scores.append(score)
                    terms[reason] += 1
                    if record.get('wall_elapsed_s') is not None:
                        durations.append(float(record['wall_elapsed_s']))
                except (ValueError, KeyError, TypeError) as error:
                    errors.append(dict(path=str(path), error=str(error)))
            if len(values) > len(expected):
                errors.append(dict(path=str(directory), error='Valid episode count exceeds target'))
            quarantined = [record for _, record in read_records(
                [path.parent / 'unstable-layout.json' for path, record in loaded if record is None])
                if isinstance(record, dict)]
            quarantined_trials = {record['episode']['trial'] for record in quarantined}
            row = dict(task=task, dimension=task_plan['dimension'], completed=len(values), target=len(expected),
                       succeeded=terms['succeeded'], termination_counts=dict(terms),
                       success_sum=sum(values), score_sum=sum(scores),
                       mean_success_rate=sum(values) / len(values) if values else None,
                       mean_score=sum(scores) / len(scores) if scores else None,
                       mean_wall_elapsed_s=sum(durations) / len(durations) if durations else None,
                       supplemental_completed=sum(t in extra_expected for t in trials),
                       supplemental_pending=sum(t not in trials and t not in quarantined_trials for t in extra_expected),
                       supplement_sha256=supplement_sha, unstable_layouts=[q['episode'] for q in quarantined])
            row['official_excluded_layouts'] = excluded
            progress = directory / 'stability-progress.json'
            if progress.exists():
                row['progress'] = json.loads(progress.read_text())
            rows.append(row)
        reports[model] = dict(all_completed=aggregate(rows),
            precision=aggregate([row for row in rows if row['dimension'] == 'precision']),
            fully_completed_tasks=aggregate([row for row in rows if row['completed'] == row['target']]),
            tasks=rows, invalid_records=errors)
    full = [{row['task'] for row in reports[model]['tasks'] if row['completed'] == row['target']}
            for model in ('xr1', 'openwam')]
    common = sorted(full[0].intersection(full[1]))
    return dict(started_at=started, checked_at=datetime.now(timezone.utc).isoformat(), models=reports,
                common_completed_tasks=common,
                common_completed={model: aggregate([row for row in reports[model]['tasks']
                                                     if row['task'] in common])
                                  for model in ('xr1', 'openwam')},
                note='Success rates use completed episodes only; unfinished full-suite rates are provisional. '
                     'Rows with supplement_sha256 use explicit shared official-layout replacement queues; '
                     'those affected tasks are not exactly the original frozen 100-layout sample set.')


if __name__ == '__main__':
    print(json.dumps(collect()))
