import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


PATH = (Path(__file__).resolve().parents[1] / 'async_eval_result/official_qz_resume_20261010'
        / 'recovery-v6/run_eval_stable.py')
spec = importlib.util.spec_from_file_location('stability_supervisor', PATH)
supervisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervisor)


class StabilitySupervisorTests(unittest.TestCase):
    def test_legacy_evidence_requires_explicit_hash_and_matching_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Path(directory)
            episode, scope = {'trial': 84}, {'configuration': 'verified'}
            files = {}
            for index in range(3):
                path = trial / f'attempt-{index}' / 'failure.json'
                path.parent.mkdir()
                supervisor.atomic_json(path, dict(episode=episode, error='Benchmark exited with code 42',
                                                 runner_tail='ERROR: AsyncSim unstable_layout: saved scene is unstable'))
                files[str(path)] = supervisor.digest(path)
            self.assertIsNone(supervisor.quarantine(trial, episode, scope, 3))
            marker = supervisor.quarantine(trial, episode, scope, 3, files)
            self.assertFalse(marker['counted_as_episode'])
            self.assertEqual(marker['attempts'], 3)
            self.assertIsNone(supervisor.quarantine(trial, episode, {'configuration': 'changed'}, 3))

    def test_exit_code_and_protocol_must_both_identify_instability(self):
        self.assertTrue(supervisor.unstable_failure(42, 'ERROR unstable_layout:'))
        self.assertFalse(supervisor.unstable_failure(1, 'ERROR unstable_layout:'))
        self.assertFalse(supervisor.unstable_failure(42, 'ConnectionClosed'))

    def test_supplements_reject_original_layouts_and_unknown_tasks(self):
        original = dict(trial=0, eval_seed=0, layout_id=0, layout_sha256='a' * 64)
        plans = {'task': {'episodes': [original]}}
        extra = dict(trial=100, eval_seed=0, layout_id=1, layout_sha256='b' * 64)
        supplement = dict(original_plan_sha256='plan', tasks={'task': [extra]})
        self.assertEqual(supervisor.validate_supplement(supplement, plans, 'plan'), supplement['tasks'])
        for changed in (dict(extra, layout_id=0), dict(extra, trial=0), dict(extra, eval_seed=5)):
            supplement['tasks']['task'] = [changed]
            with self.assertRaises(ValueError):
                supervisor.validate_supplement(supplement, plans, 'plan')
        supplement['tasks'] = {'unknown': [extra]}
        with self.assertRaises(ValueError):
            supervisor.validate_supplement(supplement, plans, 'plan')

    def fixture(self, directory, codes, *, supplemental=False):
        root = Path(directory)
        for name in ('deployment/source-manifest.json', 'deployment/eval-plan.json',
                     'deployment/checkpoint-manifest.json', 'profile', 'async_server/robodojo.py',
                     'RoboDojo/env/scene_manager/layout_manager.py'):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{}')
        episodes = []
        for index in range(3):
            layout = root / f'RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0/task_{index}.json'
            layout.parent.mkdir(parents=True, exist_ok=True)
            layout.write_text('{}')
            episodes.append(dict(trial=index, eval_seed=0, layout_id=index,
                                 layout_sha256=supervisor.digest(layout)))
        calls = []

        def config(task, lane, output):
            experiment, station = root / 'experiment.yaml', root / 'station.yaml'
            experiment.write_text('robot:\n  options:\n    endpoint: ws://127.0.0.1:62991\n')
            station.write_text('services:\n  policy:\n    endpoint: ws://127.0.0.1:62992\n')
            return experiment, station

        class Process:
            pid = 1
            def __init__(self, code=None):
                self.returncode = code
            def poll(self):
                return self.returncode

        def start(command, log):
            if 'scripts/run_async_benchmark.py' not in command:
                log.write_text('ready')
                return Process()
            trial = int(command[command.index('--seeds') + 1])
            calls.append(trial)
            code = codes.pop(0)
            log.write_text('ERROR: AsyncSim unstable_layout: saved scene is unstable' if code == 42 else '')
            if code == 0:
                path = Path(command[command.index('--output') + 1]) / 'task/_result.json'
                path.parent.mkdir()
                supervisor.atomic_json(path, dict(episode_count=1, termination_reason='failed',
                                                 success_rate=0.0, score=0.0))
            return Process(code)

        base = SimpleNamespace(ROOT=root, PROFILE=root / 'profile', CHECKPOINT='official', config=config,
                               start=start, stop=lambda process: None, wait_ready=lambda *args: None)
        args = SimpleNamespace(lane=0, run_name='run', model='openwam', episodes=2, retries=2,
                               skip_unstable=True, recycle_every=25, sim_gpu=0, max_new_episodes=0,
                               supplement_sha='supplement' if supplemental else None,
                               supplemental_tasks={'task': [dict(episodes[2], trial=100)]} if supplemental else {})
        return base, args, {'name': 'task', 'episodes': episodes[:2]}, calls

    def test_unstable_trial_does_not_block_later_policy_failure_or_reset_budget(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(supervisor.time, 'sleep'):
            base, args, plan, calls = self.fixture(directory, [42, 42, 42, 0])
            with self.assertRaises(supervisor.LayoutResolutionRequired):
                supervisor.evaluate(base, plan, args, 'overlay')
            self.assertEqual(calls, [0, 0, 0, 1])
            task = base.ROOT / 'async_eval_result/run/task'
            self.assertFalse((task / 'trial000/completed.json').exists())
            self.assertEqual(json.loads((task / 'trial001/completed.json').read_text())['result']['success_rate'], 0)
            calls.clear()
            with self.assertRaises(supervisor.LayoutResolutionRequired):
                supervisor.evaluate(base, plan, args, 'overlay')
            self.assertEqual(calls, [])

    def test_partial_historical_retry_budget_allows_only_remaining_reset_attempts(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(supervisor.time, 'sleep'):
            base, args, plan, calls = self.fixture(directory, [42, 42, 0])
            task = base.ROOT / 'async_eval_result/run/task'
            task.mkdir(parents=True)
            experiment, station = base.config('task', 0, task)
            deployment = supervisor.hashlib.sha256(b''.join((base.ROOT / 'deployment' / name).read_bytes()
                for name in ('source-manifest.json', 'eval-plan.json', 'checkpoint-manifest.json'))
                + station.read_bytes() + base.PROFILE.read_bytes()).hexdigest()
            scope = dict(experiment_sha256=supervisor.digest(experiment), deployment_sha256=deployment,
                         simulator_sources={name: supervisor.digest(base.ROOT / name) for name in
                            ('async_server/robodojo.py', 'RoboDojo/env/scene_manager/layout_manager.py')})
            previous = task / 'trial000/attempt-previous/failure.json'
            previous.parent.mkdir(parents=True)
            supervisor.atomic_json(previous, dict(episode=plan['episodes'][0], recovery_scope=scope,
                error='Benchmark exited with code 42', runner_tail='ERROR unstable_layout:'))
            with self.assertRaises(supervisor.LayoutResolutionRequired):
                supervisor.evaluate(base, plan, args, 'overlay')
            self.assertEqual(calls, [0, 0, 1])

    def test_supplement_reaches_target_without_rerunning_policy_failures(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(supervisor.time, 'sleep'):
            base, args, plan, calls = self.fixture(directory, [42, 42, 42, 0, 0], supplemental=True)
            supervisor.evaluate(base, plan, args, 'overlay')
            self.assertEqual(calls, [0, 0, 0, 1, 2])
            task = base.ROOT / 'async_eval_result/run/task'
            record = json.loads((task / 'supplemental/supplement/trial100/completed.json').read_text())
            self.assertEqual(record['supplement_sha256'], 'supplement')
            self.assertEqual(json.loads((task / 'task-summary.json').read_text())['completed'], 2)
            calls.clear()
            supervisor.evaluate(base, plan, args, 'overlay')
            self.assertEqual(calls, [])

    def test_shared_official_exclusion_skips_reset_but_cannot_discard_a_valid_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            base, args, plan, calls = self.fixture(directory, [0, 0], supplemental=True)
            args.excluded_tasks = {'task': [dict(episode=plan['episodes'][0],
                                               diagnosis_sha256='a' * 64, reason='official_reset_unstable')]}
            supervisor.evaluate(base, plan, args, 'overlay')
            self.assertEqual(calls, [1, 2])
        with tempfile.TemporaryDirectory() as directory:
            base, args, plan, calls = self.fixture(directory, [0, 0])
            supervisor.evaluate(base, plan, args, 'overlay')
            args.excluded_tasks = {'task': [dict(episode=plan['episodes'][0], diagnosis_sha256='a' * 64)]}
            with self.assertRaisesRegex(ValueError, 'retained valid outcome'):
                supervisor.evaluate(base, plan, args, 'overlay')
            self.assertTrue((base.ROOT / 'async_eval_result/run/task/trial000/completed.json').exists())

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
