import importlib.util
from pathlib import Path
import tempfile
import unittest


PATH = (Path(__file__).resolve().parents[1] / 'async_eval_result/official_qz_resume_20261010'
        / 'recovery-v6/run_eval_stable.py')
spec = importlib.util.spec_from_file_location('stability_supervisor', PATH)
supervisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervisor)


class StabilitySupervisorTests(unittest.TestCase):
    def test_same_articulation_asset_still_requires_new_scene_after_episode(self):
        reason = supervisor.sim_restart_reason(True, False, False, True, 1, 25)
        self.assertEqual(reason, 'articulation_scene_reset')
        self.assertIsNone(supervisor.sim_restart_reason(True, False, False, False, 1, 25))
        self.assertEqual(supervisor.sim_restart_reason(True, False, False, False, 25, 25),
                         'bounded_process_lifetime')

    def test_articulation_signature_ignores_pose_not_asset_variant(self):
        first = {'Articulation': {'toaster': [dict(category='toaster', category_idx=0,
                                                 label='toaster', default_pos=[0, 0, 0])]}}
        moved = {'Articulation': {'toaster': [dict(category='toaster', category_idx=0,
                                                 label='toaster', default_pos=[1, 2, 3])]}}
        changed = {'Articulation': {'toaster': [dict(category='toaster', category_idx=1,
                                                   label='toaster', default_pos=[1, 2, 3])]}}
        self.assertEqual(supervisor.persistent_asset_signature(first), supervisor.persistent_asset_signature(moved))
        self.assertNotEqual(supervisor.persistent_asset_signature(first), supervisor.persistent_asset_signature(changed))

    def test_deterministic_errors_are_not_retried_even_with_transport_error(self):
        self.assertFalse(supervisor.retryable('ConnectionClosedError\nAttributeError: eval_seed'))
        self.assertFalse(supervisor.retryable('FileNotFoundError:', timed_out=True))
        self.assertTrue(supervisor.retryable('ConnectionClosedError'))
        self.assertTrue(supervisor.retryable('CaptureRestartRequired: camera changed'))
        self.assertTrue(supervisor.retryable('Bounded watchdog', timed_out=True))

    def test_resume_requires_original_hashes_and_complete_episode(self):
        record = dict(episode={'trial': 1}, experiment_sha256='experiment', deployment_sha256='deployment',
                      result=dict(episode_count=1, termination_reason='failed'))
        supervisor.validate_completed(record, {'trial': 1}, 'experiment', 'deployment')
        with self.assertRaises(ValueError):
            supervisor.validate_completed(record, {'trial': 2}, 'experiment', 'deployment')
        with self.assertRaises(ValueError):
            supervisor.validate_completed(record, {'trial': 1}, 'changed', 'deployment')
        record['result']['termination_reason'] = 'timeout'
        with self.assertRaises(ValueError):
            supervisor.validate_completed(record, {'trial': 1}, 'experiment', 'deployment')

    def test_lock_excludes_duplicate_lane_and_releases_after_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'lane.lock'
            with supervisor.lane_lock(path):
                with self.assertRaises(BlockingIOError):
                    with supervisor.lane_lock(path):
                        pass
            with supervisor.lane_lock(path):
                pass
