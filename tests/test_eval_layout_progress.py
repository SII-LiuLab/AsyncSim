import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import eval_layout_progress as progress
import run_pi05_native_sync_eval as native
import run_pi05_async_eval as async_eval
import migrate_native_eval_results as migration


class LayoutProgressTests(unittest.TestCase):
    def task(self, count, target=100):
        return {'name': 'insert_tubes', 'target_episodes': target,
                'episodes': [{'trial': i} for i in range(count)]}

    def test_skips_do_not_count_toward_one_hundred_valid_results(self):
        task = self.task(105)
        state = progress.task_outcome(task, range(99), [99])
        self.assertFalse(state['passed'])
        self.assertEqual(state['pending_trials'], [100, 101, 102, 103, 104])
        state = progress.task_outcome(task, [*range(99), 100], [99])
        self.assertTrue(state['passed'])
        self.assertEqual(state['completed'], 100)
        self.assertFalse(state['layouts_exhausted'])

    def test_exhausted_pool_is_successful_even_if_under_target(self):
        for completed in ([], list(range(99))):
            state = progress.task_outcome(self.task(100), completed, set(range(100)) - set(completed))
            self.assertTrue(state['passed'])
            self.assertTrue(state['layouts_exhausted'])
        state = progress.task_outcome(self.task(90), range(90), [])
        self.assertTrue(state['passed'])
        self.assertEqual(state['requested_target'], 100)

    def test_unexplained_missing_layout_is_not_a_skip(self):
        state = progress.task_outcome(self.task(100), range(99), [])
        self.assertFalse(state['passed'])
        self.assertEqual(state['pending_trials'], [99])
        with self.assertRaises(ValueError):
            progress.task_outcome(self.task(2), [0], [0])

    def fixture(self, root, *, completed=(0, 1), unstable=1, returncode=0):
        layout_root = root / 'RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5'
        episodes = []
        for i in range(3):
            layout = layout_root / '0' / f'insert_tubes_{i}.json'
            native.write_json(layout, {'layout': i})
            episodes.append({'trial': i, 'eval_seed': 0, 'layout_id': i,
                             'layout_sha256': native.digest(layout)})
        view = root / 'attempt/RoboDojo'
        mapping = [{'native_layout_id': i, 'episode': e,
                    'layout_file': str(layout_root / '0' / f'insert_tubes_{i}.json')}
                   for i, e in enumerate(episodes)]
        native.write_json(view / 'eval_result/run/_result.json', {'eval_time': len(completed), 'details': {
            str(i): {'layout_id': i, 'success': False, 'score': .25} for i in completed}})
        native.write_json(view.parent / 'exit.json', {'returncode': returncode})
        (view.parent / 'sim.log').write_text(f'Success nums: 0, Fail nums: {len(completed)}, Unstable nums: {unstable}\n'
            'No more seeds to run, exiting.\n')
        return view, mapping, root / 'results', {'checkpoint': '/own'}, layout_root

    def test_native_wrapper_skips_only_missing_ids_accounted_by_unstable_counter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            view, mapping, output, binding, _ = self.fixture(root)
            native.collect(view, mapping, output, 'insert_tubes', binding)
            with patch.object(native, 'ROOT', root):
                skipped = native.collect_unstable(view, mapping, output, 'insert_tubes', binding)
            self.assertEqual(skipped, [2])
            row = progress.skipped_record(output, mapping[2]['episode'], binding)
            self.assertNotIn('score', row)
            self.assertTrue(row['excluded_from_scores'])
            self.assertFalse((output / 'trial002/completed.json').exists())
            self.assertTrue((output / 'trial000/completed.json').exists())

    def test_native_crash_timeout_and_unexplained_gaps_are_never_skipped(self):
        for kwargs in ({'returncode': 1}, {'returncode': 137}, {'unstable': 0}, {'unstable': 2}):
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                view, mapping, output, binding, _ = self.fixture(root, **kwargs)
                with patch.object(native, 'ROOT', root):
                    self.assertEqual(native.collect_unstable(view, mapping, output, 'insert_tubes', binding), [])
                self.assertFalse((output / 'trial002/skipped.json').exists())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            view, mapping, output, binding, _ = self.fixture(root)
            native.write_json(view.parent / 'failure.json', {'error': 'TimeoutError'})
            with patch.object(native, 'ROOT', root):
                self.assertEqual(native.collect_unstable(view, mapping, output, 'insert_tubes', binding), [])

    def test_skip_evidence_is_checked_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            view, mapping, output, binding, _ = self.fixture(root)
            with patch.object(native, 'ROOT', root):
                native.collect_unstable(view, mapping, output, 'insert_tubes', binding)
            (view.parent / 'sim.log').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'Changed native'):
                progress.skipped_record(output, mapping[2]['episode'], binding)

    def test_async_wrapper_records_exact_layout_and_ignores_other_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, mapping, output, binding, layouts = self.fixture(root)
            events = root / 'events'
            native.write_json(events / 'existing-reset-error.json', {'event': 'layout_skipped',
                'reason': 'unstable_layout', 'task': 'insert_tubes', 'eval_seed': 0, 'layout_id': 2})
            self.assertEqual(progress.save_skips(events, output, 'insert_tubes',
                [r['episode'] for r in mapping], binding, layouts), [2])
            self.assertFalse((output / 'trial000/skipped.json').exists())

    def test_async_unstable_layout_is_not_retried_and_next_layout_still_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation = object.__new__(async_eval.Evaluation)
            evaluation.args = SimpleNamespace(runner_python=Path('/runtime/python'), sim_port=20765, policy_port=20766)
            evaluation.profile = Path('/profile')
            evaluation.runner = None
            episodes = [{'trial': i, 'eval_seed': 0, 'layout_id': i, 'layout_sha256': 'hash'} for i in range(2)]
            runner = Mock()
            runner.poll.return_value = 42
            runner.wait.return_value = 42
            runner.returncode = 42
            with (patch.object(async_eval, 'digest', return_value='hash'), patch.object(async_eval, 'stop'),
                  patch.object(evaluation, 'start_models'), patch.object(evaluation, 'start_sim') as start_sim,
                  patch.object(evaluation, 'start', return_value=runner) as start,
                  patch.object(evaluation, 'stop_sim') as stop_sim, patch.object(evaluation, 'close') as close,
                  patch.object(evaluation, 'save_results', side_effect=[[], [{'episode': episodes[1]}]]),
                  patch.object(evaluation, 'save_skips', side_effect=[[0], []]),
                  contextlib.redirect_stdout(io.StringIO())):
                for episode in episodes:
                    evaluation.run_batch('insert_tubes', [episode], Path('/experiment'), [Path('/station')], root)
            self.assertEqual([c.args[2] for c in start_sim.call_args_list], [1, 1])
            self.assertEqual(start.call_count, 2)
            final_command = start.call_args.args[0]
            seed_index = final_command.index('--seeds')
            self.assertEqual(final_command[seed_index + 1], '1')
            stop_sim.assert_called_once()
            close.assert_not_called()

    def test_stopped_native_results_migrate_idempotently_without_rerunning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            view, mapping, _, binding, _ = self.fixture(root)
            source = root / 'old'
            attempts = source / 'results/insert_tubes/attempts'
            attempts.mkdir(parents=True)
            view.parent.rename(attempts / 'attempt1')
            view = attempts / 'attempt1/RoboDojo'
            native.write_json(view / 'layout-map.json', mapping)
            plan = root / 'plan.json'
            native.write_json(plan, {'tasks': [{'name': 'insert_tubes',
                'episodes': [r['episode'] for r in mapping], 'target_episodes': 100}]})
            destination = root / 'new'
            with patch.object(migration, 'binding_for', return_value=binding), patch.object(native, 'ROOT', root):
                first = migration.migrate(source, destination, plan, Path('/own'), 8, 'job-old')
                second = migration.migrate(source, destination, plan, Path('/own'), 8, 'job-old')
            self.assertTrue(first['passed'])
            self.assertEqual((first['completed'], first['skipped']), (2, 1))
            self.assertEqual(second['migrated_completed'], 2)
            self.assertEqual(second['newly_completed'], 0)
            marker = json.loads((destination / 'results/insert_tubes/trial000/completed.json').read_text())
            self.assertEqual(marker['migrated_from']['job_id'], 'job-old')
            self.assertIn('/old/results/', marker['native_result'])


if __name__ == '__main__':
    unittest.main()
