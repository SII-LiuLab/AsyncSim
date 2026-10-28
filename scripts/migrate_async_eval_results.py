#!/usr/bin/env python3
"""Resume validated async markers from a confirmed terminal writer."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

from eval_layout_progress import campaign_outcome, digest, write_json
from run_pi05_async_eval import Evaluation, ROOT


TRANSPORT_ONLY_CHANGES = frozenset({
    'async_client/client.py', 'async_server/transport.py',
    'manimux/manimux/embodiments/asyncsim/client.py',
    'scripts/run_robodojo_async_server.py', 'scripts/migrate_async_eval_results.py',
})
STARTUP_ONLY_CHANGES = frozenset({
    'scripts/run_pi05_eval_campaign.py', 'scripts/probe_qz_robodojo_node.py',
    'scripts/run_robodojo_async_server.py', 'scripts/qz_startup.py',
    'scripts/migrate_async_eval_results.py',
})


def compatible_predecessor(evaluation, root: Path, *, startup_only=False):
    """Validate both frozen snapshots before an explicitly scoped rebind."""
    def snapshot(directory):
        manifest = directory / 'deployment/source-manifest.json'
        files = {}
        for row in json.loads(manifest.read_text())['files']:
            name = row['path']
            if Path(name).is_absolute() or '..' in Path(name).parts or name in files:
                raise ValueError('Invalid source manifest path: ' + name)
            if digest(directory / name) != row['sha256']:
                raise ValueError('Frozen source changed: ' + str(directory / name))
            files[name] = row['sha256']
        return manifest, files

    old_manifest, old = snapshot(root)
    new_manifest, new = snapshot(ROOT)
    changed = {name for name in old.keys() | new.keys() if old.get(name) != new.get(name)}
    allowed = STARTUP_ONLY_CHANGES if startup_only else TRANSPORT_ONLY_CHANGES
    if not changed <= allowed or old.keys() - new.keys():
        raise ValueError('Compatibility migration permits only ' + ('startup' if startup_only else 'transport') + '-only changes')
    if digest(new_manifest) != evaluation.binding['source_manifest_sha256']:
        raise ValueError('Destination source binding mismatch')
    if digest(root / 'deployment/checkpoint-manifest.json') != digest(ROOT / 'deployment/checkpoint-manifest.json'):
        raise ValueError('Checkpoint manifest changed')
    relative_plan = evaluation.args.plan.resolve().relative_to(ROOT.resolve())
    if digest(root / relative_plan) != evaluation.binding['plan_sha256']:
        raise ValueError('Predecessor plan changed')
    if digest(root / evaluation.profile.relative_to(ROOT)) != evaluation.binding['profile_sha256']:
        raise ValueError('Predecessor profile changed')
    # Preserve the resolved checkpoint base; all remaining binding fields must match exactly.
    old_base = root / 'model-assets/Pi_05'
    new_base = evaluation.args.checkpoint_base
    if not old_base.is_dir() or old_base.resolve() != new_base.resolve():
        raise ValueError('Compatibility migration requires the same checkpoint base')
    previous = copy.copy(evaluation)
    previous.binding = {**evaluation.binding, 'source_manifest_sha256': digest(old_manifest)}
    certificate = {
        'kind': 'explicit_startup_only_rebind' if startup_only else 'explicit_transport_only_rebind',
        'predecessor_root': str(root),
        'old_source_manifest_sha256': digest(old_manifest),
        'new_source_manifest_sha256': digest(new_manifest), 'changed_files': sorted(changed),
        'checkpoint_manifest_sha256': digest(ROOT / 'deployment/checkpoint-manifest.json'),
        'old_binding': previous.binding, 'new_binding': evaluation.binding,
    }
    return previous, certificate


def migrate(args) -> dict:
    if args.num_envs != 1:
        raise ValueError('Async evaluation supports only one environment; preserve historical vector results in place')
    if args.model == 'openwam':
        from run_openwam_eval_campaign import OpenWAMEvaluation
        cls = OpenWAMEvaluation
    else:
        cls = Evaluation
    evaluation = cls(SimpleNamespace(
        algorithm='serial', num_envs=args.num_envs, gpu_count=args.gpus,
        policy_gpus=args.policy_gpus, output=args.destination / 'results',
        plan=args.plan, checkpoint_base=args.checkpoint_base, episodes=100,
        sim_port=20765, policy_port=20766))
    previous = evaluation
    certificate = None
    predecessor_root = getattr(args, 'compatible_predecessor_root', None)
    startup_root = getattr(args, 'startup_predecessor_root', None)
    if startup_root is not None:
        if predecessor_root is not None:
            raise ValueError('Choose exactly one compatibility scope')
        predecessor_root = startup_root
    certificate_name = 'startup-compatibility.json' if startup_root is not None else 'transport-compatibility.json'
    certificate_key = 'startup_compatibility' if startup_root is not None else 'transport_compatibility'
    if predecessor_root is not None:
        if args.model != 'pi05':
            raise ValueError('Compatibility rebind is restricted to this Pi05 recovery')
        previous, certificate = compatible_predecessor(evaluation, predecessor_root, startup_only=startup_root is not None)
        write_json(args.destination / certificate_name, certificate)
    imported = {'completed': 0, 'skipped': 0}
    for task in evaluation.plan['tasks']:
        old = args.source / 'results' / task['name']
        output = args.destination / 'results' / task['name']
        for episode in task['episodes']:
            for kind, validate in (('completed', evaluation.completed), ('skipped', evaluation.skipped)):
                marker = old / f"trial{episode['trial']:03d}/{kind}.json"
                if not marker.is_file():
                    continue
                validator = previous.completed if kind == 'completed' else previous.skipped
                row = validator(old, episode)
                if row is None:
                    raise ValueError('Predecessor marker failed artifact validation: ' + str(marker))
                target = output / marker.parent.name / marker.name
                if target.exists():
                    if validate(output, episode) is None:
                        raise ValueError('Existing destination marker is invalid: ' + str(target))
                    continue
                write_json(target, {**row, 'binding': evaluation.binding, 'migrated_from': {
                    'job_id': args.predecessor_job_id, 'marker': str(marker),
                    'marker_sha256': digest(marker), 'videos_referenced_in_place': True,
                    **({certificate_key: str(args.destination / certificate_name),
                        certificate_key + '_sha256': digest(args.destination / certificate_name)}
                       if certificate else {})}})
                if validate(output, episode) is None:
                    raise ValueError('Migrated marker failed validation')
                imported[kind] += 1
    report = {'predecessor_job_id': args.predecessor_job_id,
        'source': str(args.source), 'destination': str(args.destination),
        'imported': imported, **campaign_outcome(evaluation.plan, args.destination / 'results')}
    write_json(args.destination / 'migration.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('pi05', 'openwam'), required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--checkpoint-base', type=Path, required=True)
    parser.add_argument('--num-envs', type=int, choices=(1,), required=True)
    parser.add_argument('--gpus', type=int, required=True)
    parser.add_argument('--policy-gpus', type=int, nargs='+', required=True)
    parser.add_argument('--predecessor-job-id', required=True)
    parser.add_argument('--compatible-predecessor-root', type=Path,
        help='Explicit verified predecessor snapshot for a transport-only Pi05 recovery')
    parser.add_argument('--startup-predecessor-root', type=Path,
        help='Explicit verified predecessor snapshot for a startup-only Pi05 recovery')
    print(json.dumps(migrate(parser.parse_args())), flush=True)


if __name__ == '__main__':
    main()
