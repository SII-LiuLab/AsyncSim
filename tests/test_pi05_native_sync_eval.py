import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('native_pi05_eval', ROOT / 'scripts/run_pi05_native_sync_eval.py')
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class NativePi05Tests(unittest.TestCase):
    def test_warning_output_is_not_evaluation_progress(self):
        guard = native.ProgressWatchdog(0)
        guard.observe({'control_step': 10, 'bytes': 100}, 1)
        with self.assertRaises(TimeoutError):
            guard.observe({'control_step': 10, 'bytes': 999999}, 602)

    def test_startup_warnings_cannot_extend_startup_deadline(self):
        guard = native.ProgressWatchdog(0)
        with self.assertRaises(TimeoutError):
            guard.observe({'control_step': None, 'bytes': 999999}, 1801)

    def test_episode_counter_reset_counts_as_progress(self):
        guard = native.ProgressWatchdog(0)
        guard.observe({'control_step': 1400}, 1)
        guard.observe({'control_step': 0}, 500)
        guard.observe({'control_step': 1}, 1000)
        self.assertEqual(guard.last_progress, 1000)

    def test_fatal_cuda_errors_request_allocation_restart(self):
        guard = native.ProgressWatchdog(0)
        with self.assertRaises(native.PhysicsProcessError):
            guard.observe({'control_step': 20, 'fatal_physics': 'CUDA error 700'}, 1)

    def test_invalid_transform_storm_cannot_keep_simulator_alive(self):
        guard = native.ProgressWatchdog(0)
        guard.observe({'control_step': None, 'invalid_transform': True}, 1)
        with self.assertRaises(native.PhysicsProcessError):
            guard.observe({'control_step': None, 'invalid_transform': True}, 121)

    def test_transient_invalid_transform_with_progress_is_not_fatal(self):
        guard = native.ProgressWatchdog(0)
        guard.observe({'control_step': 1, 'invalid_transform': True}, 1)
        guard.observe({'control_step': 2, 'invalid_transform': True}, 200)
        guard.observe({'control_step': 3}, 400)
        self.assertIsNone(guard.invalid_since)

    def test_progress_reports_physics_failures_without_loading_kit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sim.log'
            path.write_text('PhysX Internal CUDA error. Simulation cannot continue! Error code 700!\n')
            self.assertEqual(native.progress(path)['fatal_physics'], 'PhysX Internal CUDA error')

    def test_progress_reads_ansi_native_steps_without_loading_simulator(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sim.log'
            self.assertEqual(native.progress(path)['control_step'], None)
            path.write_text('app ready\nenv7 step: \x1b[92m62 / 500\x1b[0m\n')
            self.assertEqual(native.progress(path)['control_step'], 62)
            self.assertEqual(native.progress(path)['step_limit'], 500)

    def source(self, root):
        source = root / 'source'
        cfg = source / 'task/RoboDojo/config/_task.yml'
        cfg.parent.mkdir(parents=True)
        cfg.write_text('common: {eval_nums: 2}\ntasks: {}\n')
        folder = source / 'Assets/Eval_Layout/RoboDojo/arx_x5/0'
        folder.mkdir(parents=True)
        for index in range(4):
            (folder / f'insert_tubes_{index}.json').write_text(str(index))
        (source / 'Assets/Objects').mkdir()
        return source, [{'trial': i, 'eval_seed': 0, 'layout_id': i,
            'layout_sha256': native.digest(folder / f'insert_tubes_{i}.json')} for i in range(4)]

    def test_native_batches_respect_official_limit(self):
        with tempfile.TemporaryDirectory() as d:
            source, episodes = self.source(Path(d))
            self.assertEqual(native.native_batches({'name': 'insert_tubes', 'episodes': episodes}, source),
                             [episodes[:2], episodes[2:]])

    def test_isolated_batches_preserve_layout_order_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            source, episodes = self.source(Path(d))
            self.assertEqual(native.native_batches(
                {'name': 'insert_tubes', 'episodes': episodes}, source, isolate=True),
                [[episode] for episode in episodes])

    def test_filtered_selection_preserves_original_layout_indices_and_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source, episodes = self.source(root)
            view = root / 'view'
            mapping = native.layout_view(source, view, 'insert_tubes', [episodes[3], episodes[1]])
            self.assertEqual([r['native_layout_id'] for r in mapping], [1, 3])
            self.assertEqual([r['episode']['trial'] for r in mapping], [1, 3])
            for e in episodes:
                p = view / f"Assets/Eval_Layout/RoboDojo/arx_x5/0/insert_tubes_{e['layout_id']}.json"
                self.assertEqual(native.digest(p), e['layout_sha256'])
            self.assertTrue((view / 'task').is_symlink())

    def test_native_commands_use_own_checkpoint_and_unmodified_entry(self):
        args = SimpleNamespace(model_python=Path('/model/python'), sim_python=Path('/sim/python'),
                               checkpoint=Path('/own/59999'), port=21666, num_envs=4)
        server = native.server_command(args, Path('/view'), 'insert_tubes')
        self.assertIn('model_path=/own/59999', server)
        command = native.client_command(args, Path('/view'), 'insert_tubes', 0)
        self.assertEqual(command[2], '/view/src/eval_client/main.py')
        self.assertEqual(command[command.index('--num_envs') + 1], '4')
        self.assertNotIn('run_async_benchmark.py', str(command))

    def test_only_selected_task_uses_one_native_environment(self):
        args = SimpleNamespace(sim_python=Path('/sim/python'), port=21666, num_envs=8,
                               isolate_tasks=['make_toast_random'])
        for task, expected in [('make_toast_random', '1'), ('insert_tubes', '8')]:
            command = native.client_command(args, Path('/view'), task, 1)
            self.assertEqual(command[2], '/view/src/eval_client/main.py')
            self.assertEqual(command[command.index('--num_envs') + 1], expected)
            self.assertEqual(command[command.index('--seed') + 1], '1')

    def test_native_result_mapping_has_no_fabricated_missing_episode(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source, episodes = self.source(root)
            view = root / 'view'
            mapping = native.layout_view(source, view, 'insert_tubes', episodes)
            result = view / 'eval_result/test/_result.json'
            native.write_json(result, {'eval_time': 1, 'details': {
                '0': {'layout_id': 3, 'success': False, 'score': 0.25}}})
            output = root / 'output'
            saved = native.collect(view, mapping, output, 'insert_tubes', {'checkpoint': '/own/59999'})
            self.assertEqual(saved, [3])
            record = native.json.loads((output / 'trial003/completed.json').read_text())
            self.assertEqual(record['score'], 25)
            self.assertFalse((output / 'trial000/completed.json').exists())


if __name__ == '__main__':
    unittest.main()
