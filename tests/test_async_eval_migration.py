import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import migrate_async_eval_results as migration
from run_pi05_async_eval import Evaluation
from eval_layout_progress import digest, write_json


class TransportMigrationTests(unittest.TestCase):
    def fixture(self, directory):
        base = Path(directory)
        old, new = base / 'old', base / 'new'
        files = ('async_client/client.py', 'RoboDojo/task.py', 'async_config/profiles/profile.yml')
        for root in (old, new):
            for name in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(str(root) if name == files[0] else 'unchanged')
            write_json(root / 'deployment/source-manifest.json', {'files': [
                {'path': name, 'sha256': digest(root / name)} for name in files]})
            write_json(root / 'deployment/checkpoint-manifest.json', {'root': '/same/weights'})
            write_json(root / 'deployment/plan.json', {'task_count': 1, 'tasks': [{
                'name': 'task', 'episodes': [{'trial': 0, 'layout_sha256': 'pending'}]}]})
        checkpoint = old / 'model-assets/Pi_05'
        checkpoint.mkdir(parents=True)
        args = SimpleNamespace(model='pi05', num_envs=1, gpus=1, policy_gpus=[0],
            plan=new / 'deployment/plan.json', checkpoint_base=checkpoint,
            source=old / 'output', destination=new / 'output', predecessor_job_id='old-job',
            compatible_predecessor_root=old)
        evaluation = object.__new__(Evaluation)
        evaluation.args = args
        evaluation.profile = new / files[-1]
        evaluation.binding = {'source_manifest_sha256': digest(new / 'deployment/source-manifest.json'),
            'plan_sha256': digest(args.plan), 'profile_sha256': digest(evaluation.profile),
            'checkpoint_base': str(checkpoint), 'algorithm': 'serial', 'max_envs': 1}
        layout = old / 'layout.json'
        write_json(layout, {'layout': 0})
        episode = {'trial': 0, 'layout_sha256': digest(layout)}
        evaluation.plan = {'task_count': 1, 'tasks': [{'name': 'task', 'episodes': [episode]}]}
        previous_binding = {**evaluation.binding,
            'source_manifest_sha256': digest(old / 'deployment/source-manifest.json')}
        artifacts = {}
        for name in ('_result.json', '_manifest.json', '_audit.json'):
            path = old / name
            write_json(path, {'score': 0})
            artifacts[name] = {'path': str(path), 'sha256': digest(path)}
        marker = args.source / 'results/task/trial000/completed.json'
        write_json(marker, {'episode': episode, 'binding': previous_binding, 'artifacts': artifacts,
            'layout_file': str(layout), 'result_file': str(old / '_result.json'), 'result': {'score': 0}})
        return args, evaluation, old, new, marker

    def test_transport_rebind_validates_originals_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            args, evaluation, old, new, marker = self.fixture(directory)
            original = marker.read_bytes()
            with patch.object(migration, 'ROOT', new), patch.object(migration, 'Evaluation', return_value=evaluation):
                report = migration.migrate(args)
                self.assertEqual(report['imported']['completed'], 1)
                self.assertEqual(migration.migrate(args)['imported']['completed'], 0)
            row = evaluation.completed(args.destination / 'results/task', evaluation.plan['tasks'][0]['episodes'][0])
            self.assertEqual(row['binding'], evaluation.binding)
            self.assertEqual(marker.read_bytes(), original)
            certificate = Path(row['migrated_from']['transport_compatibility'])
            self.assertEqual(digest(certificate), row['migrated_from']['transport_compatibility_sha256'])

    def test_changed_scientific_source_or_checkpoint_manifest_is_rejected(self):
        for name in ('RoboDojo/task.py', 'deployment/checkpoint-manifest.json'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                args, evaluation, old, new, marker = self.fixture(directory)
                (new / name).write_text('changed')
                if name.startswith('RoboDojo'):
                    manifest = new / 'deployment/source-manifest.json'
                    value = json.loads(manifest.read_text())
                    next(r for r in value['files'] if r['path'] == name)['sha256'] = digest(new / name)
                    write_json(manifest, value)
                    evaluation.binding['source_manifest_sha256'] = digest(manifest)
                with patch.object(migration, 'ROOT', new), self.assertRaises(ValueError):
                    migration.compatible_predecessor(evaluation, old)

    def test_corrupt_artifacts_and_changed_bindings_are_not_imported(self):
        for corrupt in ('artifact', 'binding', 'snapshot'):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as directory:
                args, evaluation, old, new, marker = self.fixture(directory)
                if corrupt == 'artifact':
                    (old / '_audit.json').write_text('{}')
                elif corrupt == 'binding':
                    row = json.loads(marker.read_text())
                    row['binding']['algorithm'] = 'rtc'
                    write_json(marker, row)
                else:
                    (old / 'async_client/client.py').write_text('untracked change')
                with (patch.object(migration, 'ROOT', new),
                      patch.object(migration, 'Evaluation', return_value=evaluation),
                      self.assertRaises(ValueError)):
                    migration.migrate(args)
                self.assertFalse((args.destination / 'results/task/trial000/completed.json').exists())

    def test_startup_scope_is_explicit_and_does_not_allow_transport_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            args, evaluation, old, new, marker = self.fixture(directory)
            with patch.object(migration, 'ROOT', new), self.assertRaises(ValueError):
                migration.compatible_predecessor(evaluation, old, startup_only=True)
            (new / 'async_client/client.py').write_bytes((old / 'async_client/client.py').read_bytes())
            manifest = new / 'deployment/source-manifest.json'
            value = json.loads(manifest.read_text())
            next(r for r in value['files'] if r['path'] == 'async_client/client.py')['sha256'] = digest(new / 'async_client/client.py')
            startup = new / 'scripts/qz_startup.py'
            startup.parent.mkdir()
            startup.write_text('startup-only')
            value['files'].append({'path': 'scripts/qz_startup.py', 'sha256': digest(startup)})
            write_json(manifest, value)
            evaluation.binding['source_manifest_sha256'] = digest(manifest)
            args.compatible_predecessor_root = None
            args.startup_predecessor_root = old
            with patch.object(migration, 'ROOT', new), patch.object(migration, 'Evaluation', return_value=evaluation):
                report = migration.migrate(args)
            self.assertEqual(report['imported']['completed'], 1)
            certificate = json.loads((args.destination / 'startup-compatibility.json').read_text())
            self.assertEqual(certificate['kind'], 'explicit_startup_only_rebind')
            self.assertEqual(certificate['changed_files'], ['scripts/qz_startup.py'])


if __name__ == '__main__':
    unittest.main()
