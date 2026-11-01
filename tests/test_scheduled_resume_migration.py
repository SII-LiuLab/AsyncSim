"""Artifact identity survives repeated relocation and explicit concurrency changes."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

import yaml

from async_benchmark.scheduled_eval import (
    create_scheduled_resume_import, prepare_scheduled_config, run_scheduled_eval,
    scheduled_config_digest, scheduled_resume_status,
)
from tests import test_scheduled_eval as fixtures


class ResumeMigrationTests(unittest.TestCase):
    def fixture(self):
        helper = fixtures.ScheduledEvalTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        helper.settings['num_envs'] = 4
        helper.settings['ik_devices'] = ['0'] * 4
        helper.settings['batch'].update(max_size=4, capacity=4)
        target, previous, marker, doc = helper.make_import()
        source_file = marker.parent.parent / 'config.yaml'
        source_file.write_text(yaml.safe_dump(json.loads(json.dumps(target, default=str))))
        root = Path(helper.temp.name) / 'third'
        reduced = deepcopy(target)
        reduced.update(num_envs=3, output_directory=root / 'results')
        reduced['batch'].update(max_size=3, capacity=3)
        reduced['ik_devices'] = ['0'] * 3
        return target, previous, marker, doc, source_file, root, reduced

    def migrate(self, source_file, root, target, **kwargs):
        return create_scheduled_resume_import(
            target, source_config=source_file, source_root=source_file.parent, target_root=root,
            layouts={s: f'layout{s}' for s in target['seeds']}, **kwargs,
        )

    def test_second_migration_reduces_groups_without_rewriting_old_results(self):
        _, previous, _, _, source_file, root, reduced = self.fixture()
        artifact = Path(previous['completed'][5]) / '_manifest.json'
        original = artifact.read_bytes()
        doc = self.migrate(source_file, root, reduced,
                           concurrency_change={'from': 4, 'to': 3, 'reason': 'explicit user request'})
        marker = reduced['output_directory'] / '_resume.json'
        marker.parent.mkdir(parents=True)
        marker.write_text(json.dumps(doc))
        status = scheduled_resume_status(reduced)
        self.assertEqual(status['completed'], previous['completed'])
        self.assertEqual(status['skipped'], previous['skipped'])
        groups = []

        class Executor:
            def __init__(self, *args, **kwargs):
                pass

            def run_group(self, seeds, *, active_envs, on_complete, **kwargs):
                groups.append((seeds, active_envs))
                for i in active_envs:
                    on_complete(i, fixtures.fake_run(seeds[i]))
                return {}

        result = run_scheduled_eval(reduced, executor_factory=Executor)
        self.assertEqual(groups, [([5, 6, 7], [2])])
        self.assertEqual(set(result['completed']), {5, 7})
        self.assertEqual(artifact.read_bytes(), original)
        self.assertFalse((root / 'results/seed-000005').exists())

    def test_unapproved_concurrency_and_scoring_changes_are_rejected(self):
        _, _, _, _, source_file, root, reduced = self.fixture()
        with self.assertRaisesRegex(ValueError, 'semantics beyond path relocation'):
            self.migrate(source_file, root, reduced)
        changed = deepcopy(reduced)
        changed['timeouts']['episode_s'] *= 2
        with self.assertRaisesRegex(ValueError, 'semantics beyond path relocation'):
            self.migrate(source_file, root, changed,
                         concurrency_change={'from': 4, 'to': 3, 'reason': 'only concurrency'})

    def test_legacy_marker_and_its_hash_checks_survive_another_migration(self):
        target, previous, marker, doc, source_file, root, _ = self.fixture()
        doc['schema_version'] = 1
        for key in ('relocations', 'concurrency_change', 'source_num_envs', 'target_num_envs'):
            doc.pop(key)
        marker.write_text(json.dumps(doc))
        self.assertEqual(scheduled_resume_status(target)['completed'], previous['completed'])
        relocated = {**target, 'output_directory': root / 'results'}
        new_doc = self.migrate(source_file, root, relocated)
        new_marker = relocated['output_directory'] / '_resume.json'
        new_marker.parent.mkdir(parents=True)
        new_marker.write_text(json.dumps(new_doc))
        artifact = Path(previous['completed'][5]) / '_result.json'
        artifact.write_text(artifact.read_text() + ' ')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            scheduled_resume_status(relocated)

    def test_cycle_is_rejected_before_reading_artifacts(self):
        target, _, marker, doc, source_file, _, _ = self.fixture()
        doc['source_config'] = str(source_file)
        doc['source_config_sha256'] = doc['target_config_sha256']
        doc['source_root'] = doc['target_root']
        doc['relocations'] = []
        marker.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, 'cyclic resume'):
            scheduled_resume_status(target)

    def test_server_warmup_changes_only_with_authorized_concurrency(self):
        from async_benchmark.scheduled_eval import _resume_translation

        target, _, _, _, _, root, reduced = self.fixture()
        config, profile = prepare_scheduled_config(target)
        config['policy_server'] = {'num_envs': 4, 'warmup_batch_sizes': [1, 2, 3, 4], 'precision': 'unchanged'}
        document = {'schema_version': 2, 'source_root': str(root), 'target_root': str(root),
                    'relocations': [], 'concurrency_change': {'from': 4, 'to': 3, 'reason': 'user'}}
        translated = _resume_translation(target, config, profile, reduced, document)
        self.assertEqual(translated['manimux']['policy_server'],
                         {'num_envs': 3, 'warmup_batch_sizes': [1, 2, 3], 'precision': 'unchanged'})
        config['policy_server']['warmup_batch_sizes'] = [1, 4]
        with self.assertRaisesRegex(ValueError, 'warmup batch'):
            _resume_translation(target, config, profile, reduced, document)


if __name__ == '__main__':
    unittest.main()
