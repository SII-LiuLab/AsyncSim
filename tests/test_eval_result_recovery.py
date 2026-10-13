import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


PATH = (Path(__file__).resolve().parents[1] / 'async_eval_result/official_qz_resume_20261010'
        / 'recovery-v6/aggregate_eval_results.py')
spec = importlib.util.spec_from_file_location('eval_results', PATH)
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


class ResultRecoveryTests(unittest.TestCase):
    def fixture(self, directory, *, repeat_original=False):
        base = Path(directory)
        episodes = [dict(trial=i, eval_seed=0, layout_id=0 if repeat_original else i,
                         layout_sha256='a' * 64) for i in range(2)]
        roots = {}
        for model in ('xr1', 'openwam'):
            root = base / model
            (root / 'deployment').mkdir(parents=True)
            plan = root / 'deployment/eval-plan.json'
            plan.write_text(json.dumps({'tasks': [dict(name='task', dimension='precision', episodes=episodes)]}))
            run = root / 'async_eval_result' / (model + '_official_serial_20261010') / 'task'
            roots[model] = root, plan, run
        return base, episodes, roots

    def record(self, path, episode, **extra):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(episode=episode, result=dict(episode_count=1,
            termination_reason='failed', success_rate=0, score=0.4), **extra)))

    def test_existing_repeated_layout_trials_remain_valid_when_original_plan_requires_them(self):
        with tempfile.TemporaryDirectory() as directory:
            base, episodes, roots = self.fixture(directory, repeat_original=True)
            for _, _, run in roots.values():
                for episode in episodes:
                    self.record(run / f'trial{episode["trial"]:03d}/completed.json', episode)
            with patch.object(collector, 'BASE', base):
                report = collector.collect()
            for model in report['models'].values():
                self.assertEqual(model['all_completed']['completed'], 2)
                self.assertEqual(model['invalid_records'], [])

    def test_supplement_provenance_counts_exactly_target_and_retains_policy_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            base, episodes, roots = self.fixture(directory)
            extra = dict(trial=100, eval_seed=1, layout_id=10, layout_sha256='b' * 64)
            for root, plan, run in roots.values():
                supplement = dict(original_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
                                  tasks={'task': [extra]})
                path = root / 'deployment/supplement.json'
                path.write_text(json.dumps(supplement))
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                index = root / 'deployment/recovery-v7/supplement-index.json'
                index.parent.mkdir()
                index.write_text(json.dumps(dict(path=str(path.relative_to(root)), sha256=sha)))
                self.record(run / 'trial000/completed.json', episodes[0])
                self.record(run / f'supplemental/{sha}/trial100/completed.json', extra, supplement_sha256=sha)
            with patch.object(collector, 'BASE', base):
                report = collector.collect()
            for model in report['models'].values():
                self.assertEqual(model['all_completed']['completed'], 2)
                self.assertEqual(model['all_completed']['succeeded'], 0)
                self.assertEqual(model['tasks'][0]['supplemental_completed'], 1)
                self.assertEqual(model['invalid_records'], [])
            self.record(run / f'supplemental/{sha}/trial100/completed.json', extra, supplement_sha256='wrong')
            with patch.object(collector, 'BASE', base):
                report = collector.collect()
            self.assertEqual(len(report['models']['openwam']['invalid_records']), 1)

    def test_unknown_original_trial_is_not_counted_and_pending_records_are_normal(self):
        with tempfile.TemporaryDirectory() as directory:
            base, episodes, roots = self.fixture(directory)
            for _, _, run in roots.values():
                (run / 'trial000').mkdir(parents=True)
                self.record(run / 'trial002/completed.json', dict(episodes[0], trial=2))
            with patch.object(collector, 'BASE', base):
                report = collector.collect()
            for model in report['models'].values():
                self.assertEqual(model['all_completed']['completed'], 0)
                self.assertEqual(len(model['invalid_records']), 1)


if __name__ == '__main__':
    unittest.main()
