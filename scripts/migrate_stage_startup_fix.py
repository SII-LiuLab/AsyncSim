"""Validate old scored artifacts before rebinding a startup-only source update."""

import argparse
import hashlib
import json
from pathlib import Path

import run_stage_rebuilt_campaign as campaign

ALLOWED = {
    'scripts/qz_startup.py', 'scripts/qz_service_startup.py',
    'scripts/run_pi05_parallel_eval.py', 'scripts/probe_qz_robodojo_node.py',
    'scripts/run_stage_rebuilt_campaign.py', 'scripts/migrate_stage_startup_fix.py',
    'tests/test_qz_extension_startup.py',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--predecessor-job-id', required=True)
    args = parser.parse_args()
    args.gpus = args.num_envs = 1
    args.policy_gpus = [0]
    native = campaign.strict.ablation.native
    root = Path(__file__).resolve().parents[1]
    old_file = args.source_root / 'deployment/source-manifest.json'
    new_file = root / 'deployment/source-manifest.json'
    old, new = (json.loads(p.read_text()) for p in (old_file, new_file))
    old_map = {f['path']: f['sha256'] for f in old['files']}
    new_map = {f['path']: f['sha256'] for f in new['files']}
    changed = {name for name in old_map.keys() | new_map.keys() if old_map.get(name) != new_map.get(name)}
    if changed - ALLOWED:
        raise ValueError(f'Update changes evaluation semantics: {sorted(changed - ALLOWED)}')
    for name, expected in old_map.items():
        if digest(args.source_root / name) != expected:
            raise ValueError(f'Predecessor source changed: {name}')
    for name, expected in new_map.items():
        if digest(root / name) != expected:
            raise ValueError(f'Replacement source changed: {name}')
    evaluation = campaign.evaluation_type(args.model, 'fresh_paused')(
        native.arguments(args, args.destination))
    new_binding = dict(evaluation.binding)
    old_binding = {**new_binding, 'source_manifest_sha256': digest(old_file)}
    for task in evaluation.plan['tasks']:
        source = args.source / 'results' / task['name']
        target = args.destination / 'results' / task['name']
        for episode in task['episodes']:
            for kind in ('completed', 'skipped'):
                marker = source / f"trial{episode['trial']:03d}" / (kind + '.json')
                if not marker.exists():
                    continue
                evaluation.binding = old_binding
                validator = evaluation.completed if kind == 'completed' else evaluation.skipped
                record = validator(source, episode)
                if record is None:
                    raise ValueError(f'Invalid predecessor result: {marker}')
                native.parallel.write_json(target / marker.parent.name / marker.name, {
                    **record, 'binding': new_binding,
                    'migrated_from': {'job_id': args.predecessor_job_id, 'marker': str(marker),
                                     'marker_sha256': digest(marker), 'videos_referenced_in_place': True,
                                     'source_manifest_sha256': digest(old_file),
                                     'reason': 'verified startup-only extension-path repair'},
                })
    evaluation.binding = new_binding
    result = campaign.strict.ablation.campaign_outcome(evaluation.plan, args.destination / 'results')
    native.parallel.write_json(args.destination / 'migration.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
