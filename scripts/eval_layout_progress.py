"""Track valid evaluations and explicitly skipped layouts without inventing scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def task_outcome(task: dict, completed, skipped, *, default_target=100) -> dict:
    candidates = {e['trial'] for e in task['episodes']}
    if len(candidates) != len(task['episodes']):
        raise ValueError('Duplicate candidate trial identity')
    completed, skipped = set(completed), set(skipped)
    if completed & skipped or not (completed | skipped) <= candidates:
        raise ValueError('Invalid completed/skipped candidate partition')
    requested = task.get('target_episodes', default_target)
    if type(requested) is not int or requested <= 0:
        raise ValueError('target_episodes must be positive')
    target = min(requested, len(candidates))
    unvisited = sorted(candidates - completed - skipped)
    met = len(completed) >= target
    exhausted = not unvisited
    return {'completed': len(completed), 'skipped': len(skipped), 'target': target,
        'requested_target': requested, 'candidate_layouts': len(candidates),
        'processed': len(completed | skipped), 'target_met': met,
        'layouts_exhausted': exhausted, 'passed': met or exhausted,
        'pending_trials': [] if met else unvisited, 'unvisited_trials': unvisited,
        'skipped_trials': sorted(skipped)}


def skipped_record(output: Path, episode: dict, binding: dict) -> dict | None:
    path = output / f"trial{episode['trial']:03d}/skipped.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if row['episode'] != episode or row['binding'] != binding or row['reason'] != 'unstable_layout':
        raise ValueError('Changed skipped-layout binding: ' + str(path))
    if digest(Path(row['evidence_file'])) != row['evidence_sha256']:
        raise ValueError('Changed unstable-layout evidence: ' + str(path))
    evidence = json.loads(Path(row['evidence_file']).read_text())
    if evidence != row['event']:
        raise ValueError('Changed unstable-layout event')
    for key in ('native_log', 'native_exit', 'runner_log'):
        if key in evidence and digest(Path(evidence[key])) != evidence[key + '_sha256']:
            raise ValueError('Changed native unstable-layout evidence')
    if digest(Path(row['layout_file'])) != episode['layout_sha256']:
        raise ValueError('Changed skipped layout: ' + str(path))
    if (path.parent / 'completed.json').exists():
        raise ValueError('A layout cannot be both completed and skipped')
    return row


def save_skips(events: Path, output: Path, task: str, episodes: list[dict], binding: dict,
               layout_root: Path) -> list[int]:
    by_layout = {(e['eval_seed'], e['layout_id']): e for e in episodes}
    saved = []
    for evidence in sorted(events.glob('*.json')):
        event = json.loads(evidence.read_text())
        if (event.get('event'), event.get('reason'), event.get('task')) != (
                'layout_skipped', 'unstable_layout', task):
            continue
        episode = by_layout.get((event.get('eval_seed'), event.get('layout_id')))
        if episode is None or episode['trial'] in saved:
            continue
        existing = skipped_record(output, episode, binding)
        if existing is not None:
            saved.append(episode['trial'])
            continue
        layout = layout_root / str(episode['eval_seed']) / f"{task}_{episode['layout_id']}.json"
        if digest(layout) != episode['layout_sha256']:
            raise ValueError('Unstable-layout event does not match frozen layout')
        marker = output / f"trial{episode['trial']:03d}/skipped.json"
        if (marker.parent / 'completed.json').exists():
            raise ValueError('Cannot skip an already completed layout')
        write_json(marker, {'episode': episode, 'binding': binding, 'task': task,
            'reason': 'unstable_layout', 'event': event, 'evidence_file': str(evidence),
            'evidence_sha256': digest(evidence), 'layout_file': str(layout),
            'excluded_from_scores': True, 'skipped_at': time.time()})
        saved.append(episode['trial'])
    return saved


def campaign_outcome(plan: dict, output: Path) -> dict:
    tasks = []
    migrated = 0
    for task in plan['tasks']:
        completed, skipped = [], []
        for episode in task['episodes']:
            directory = output / task['name'] / f"trial{episode['trial']:03d}"
            if (directory / 'completed.json').is_file():
                completed.append(episode['trial'])
                migrated += int(bool(json.loads((directory / 'completed.json').read_text()).get('migrated_from')))
            if (directory / 'skipped.json').is_file():
                record = json.loads((directory / 'skipped.json').read_text())
                if record['reason'] != 'unstable_layout' or record['episode'] != episode:
                    raise ValueError('Invalid skipped-layout marker')
                skipped.append(episode['trial'])
        tasks.append({'task': task['name'], **task_outcome(task, completed, skipped)})
    completed_count = sum(t['completed'] for t in tasks)
    return {'completed': completed_count, 'migrated_completed': migrated,
        'newly_completed': completed_count - migrated,
        'skipped': sum(t['skipped'] for t in tasks), 'target': sum(t['target'] for t in tasks),
        'candidate_layouts': sum(t['candidate_layouts'] for t in tasks),
        'processed': sum(t['processed'] for t in tasks),
        'layouts_exhausted': all(t['layouts_exhausted'] for t in tasks),
        'tasks': tasks, 'passed': all(t['passed'] for t in tasks)}
