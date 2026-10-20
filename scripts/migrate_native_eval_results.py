#!/usr/bin/env python3
"""Import stopped native eval writers without rerunning or copying their videos."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_layout_progress import campaign_outcome, skipped_record
from run_pi05_native_sync_eval import binding_for, collect, collect_unstable, completed_record, digest, write_json


def migrate(source: Path, destination: Path, plan_path: Path, checkpoint: Path, num_envs: int,
            predecessor_job_id: str, *, inherited_skips: Path | None = None) -> dict:
    binding = binding_for(plan_path, checkpoint, num_envs)
    plan = json.loads(plan_path.read_text())
    provenance = {'job_id': predecessor_job_id, 'output': str(source),
                  'plan_sha256': digest(plan_path), 'videos_referenced_in_place': True}
    for task in plan['tasks']:
        output = destination / 'results' / task['name']
        by_trial = {e['trial']: e for e in task['episodes']}
        for episode in task['episodes']:
            old_output = source / 'results' / task['name']
            for kind, validate in (('completed', completed_record), ('skipped', skipped_record)):
                old_marker = old_output / f"trial{episode['trial']:03d}/{kind}.json"
                if not old_marker.is_file():
                    continue
                old_row = json.loads(old_marker.read_text())
                row = validate(old_output, episode, old_row['binding'])
                if row['binding']['checkpoint'] != str(checkpoint.resolve()):
                    raise ValueError('Predecessor marker belongs to another checkpoint')
                marker = output / old_marker.parent.name / old_marker.name
                if not marker.exists():
                    write_json(marker, {**row, 'binding': binding, 'migrated_from': {
                        **provenance, 'marker': str(old_marker), 'marker_sha256': digest(old_marker)}})
        attempts = sorted((source / 'results' / task['name'] / 'attempts').glob('*/RoboDojo'))
        mappings = []
        for view in attempts:
            mapping = json.loads((view / 'layout-map.json').read_text())
            for row in mapping:
                if by_trial.get(row['episode']['trial']) != row['episode']:
                    raise ValueError('Predecessor layout identity differs from continuation candidate pool')
            mappings.append((view, mapping))
            collect(view, mapping, output, task['name'], binding, preserve_existing=True)
        # Publish all valid attempts first; a recovered valid result beats an earlier unstable attempt.
        for view, mapping in mappings:
            collect_unstable(view, mapping, output, task['name'], binding,
                events_directory=destination / 'migration-evidence' / task['name'] / view.parent.name)
        if inherited_skips is not None:
            for episode in task['episodes']:
                marker = inherited_skips / 'results' / task['name'] / f"trial{episode['trial']:03d}/skipped.json"
                if not marker.is_file() or (output / marker.parent.name / 'completed.json').exists():
                    continue
                previous = json.loads(marker.read_text())
                skipped_record(marker.parent.parent, previous['episode'], previous['binding'])
                if previous['episode'] != episode:
                    raise ValueError('Inherited pilot skip changed layout identity')
                write_json(output / marker.parent.name / 'skipped.json', {
                    **previous, 'binding': binding, 'migrated_from': {
                        **provenance, 'pilot_skip_only': True, 'marker': str(marker), 'marker_sha256': digest(marker)}})
        for episode in task['episodes']:
            for kind, validate in (('completed', completed_record), ('skipped', skipped_record)):
                row = validate(output, episode, binding)
                if row is not None:
                    marker = output / f"trial{episode['trial']:03d}/{kind}.json"
                    write_json(marker, {**row, 'migrated_from': row.get('migrated_from', provenance)})
    result = {'predecessor_job_id': predecessor_job_id, 'source': str(source),
              'destination': str(destination), **campaign_outcome(plan, destination / 'results')}
    write_json(destination / 'migration.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--num-envs', type=int, required=True)
    parser.add_argument('--predecessor-job-id', required=True)
    parser.add_argument('--inherited-skips', type=Path)
    args = parser.parse_args()
    print(json.dumps(migrate(args.source, args.destination, args.plan, args.checkpoint,
        args.num_envs, args.predecessor_job_id, inherited_skips=args.inherited_skips)), flush=True)


if __name__ == '__main__':
    main()
