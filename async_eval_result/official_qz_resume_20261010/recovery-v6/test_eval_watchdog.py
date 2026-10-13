import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('eval_watchdog', Path(__file__).with_name('eval_watchdog.py'))
watchdog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watchdog)
import prepare_recovery_v6 as resume


def entry(model, lane, job=None):
    return {'model': model, 'lane': lane, 'job_id': job or f'{model}-job-{lane}',
            'tasks': [f'task_{lane}']}


def states(entries, status='job_stopped'):
    return {e['job_id']: {'status': status, 'project_id': watchdog.PROJECT,
                          'priority_name': '10', 'framework_config': [{'image': 'saved-image'}]}
            for e in entries}


class WatchdogTests(unittest.TestCase):
    def test_deferred_layouts_are_not_restarted_but_platform_stops_are(self):
        entries = [entry('openwam', 0), entry('openwam', 3)]
        groups = watchdog.restart_groups(entries, states(entries), {}, deferred={'openwam:0'})
        self.assertEqual([[e['lane'] for e in group] for group in groups], [[3]])

    def test_v7_deployment_selects_versioned_recovery_for_single_and_pair(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(watchdog, 'ROOT', Path(directory)):
            path = Path(directory) / 'recovery-v7/deployment-report.json'
            path.parent.mkdir()
            path.write_text('{}')
            group = [entry('xr1', 1), entry('xr1', 3)]
            single = watchdog.restart_command(group[:1], failed_worker=True)
            self.assertTrue(single[1].endswith('prepare_recovery_v7.py'))
            self.assertEqual(single[-3:], ['--lane', '1', '--failed-worker'])
            self.assertEqual(watchdog.restart_command(group)[-3:], ['--lanes', '1', '3'])

    def test_xr1_pair_with_single_remainder(self):
        entries = [entry('xr1', lane) for lane in (0, 2, 5)]
        groups = watchdog.restart_groups(entries, states(entries), {})
        self.assertEqual([[e['lane'] for e in group] for group in groups], [[0, 2], [5]])

    def test_openwam_remains_single(self):
        entries = [entry('openwam', lane) for lane in (1, 3)]
        self.assertEqual([len(g) for g in watchdog.restart_groups(entries, states(entries), {})], [1, 1])

    def test_preserve_previous_pairing(self):
        entries = [entry('xr1', 0), entry('xr1', 1, 'pair'), entry('xr1', 3, 'pair')]
        groups = watchdog.restart_groups(entries, states(entries), {})
        self.assertEqual([[e['lane'] for e in group] for group in groups], [[1, 3], [0]])

    def test_active_queued_succeeded_and_completed_are_not_restarted(self):
        entries = [entry('xr1', lane) for lane in range(5)]
        snapshot = states(entries)
        for lane, status in enumerate(('job_running', 'job_queuing', 'job_succeeded')):
            snapshot[entries[lane]['job_id']]['status'] = status
        groups = watchdog.restart_groups(entries, snapshot, {'xr1:3': {}})
        self.assertEqual([[e['lane'] for e in group] for group in groups], [[4]])

    def test_commands_keep_model_and_original_lane_ids(self):
        group = [entry('xr1', 5), entry('xr1', 7)]
        with tempfile.TemporaryDirectory() as directory, patch.object(watchdog, 'ROOT', Path(directory)):
            self.assertEqual(watchdog.restart_command(group)[-6:], ['--model', 'xr1', '--lanes', '5', '7', '--submit'])
            self.assertEqual(watchdog.restart_command(group[:1])[-5:], ['restart', '--model', 'xr1', '--lane', '5'])

    def test_only_exited_worker_detached_without_interrupting_healthy_peer(self):
        entries = [entry('xr1', 1, 'pair'), entry('xr1', 3, 'pair')]
        groups = watchdog.restart_groups(entries, states(entries, 'job_running'), {}, {'xr1:1'})
        self.assertEqual([[e['lane'] for e in group] for group in groups], [[1]])
        command = watchdog.restart_command(groups[0], failed_worker=True)
        self.assertEqual(command[-1], '--failed-worker')

    def test_failed_worker_guard_rejects_live_and_successful_workers(self):
        selected = dict(entry('xr1', 5, 'pair'), parallel_pilot={'workers': []})
        for code in (None, 0, 2):
            sample = {'event': 'parallel_resource_sample', 'workers': [{'lane': 5, 'returncode': code}]}
            with patch.object(resume.recovery_tools, 'call', return_value={'logs': [
                    {'time': '2026-10-12T15:00:00Z', 'message': json.dumps(sample)}]}):
                self.assertEqual(resume.failed_parallel_worker(selected), code == 2)

    def test_failed_worker_guard_uses_latest_sample_and_original_lane(self):
        selected = dict(entry('xr1', 5, 'pair'), parallel_pilot={'workers': []})
        logs = [{'time': f'2026-10-12T15:00:{second:02d}Z', 'message': json.dumps({
            'event': 'parallel_resource_sample', 'workers': [{'lane': lane, 'returncode': code}]})}
            for second, lane, code in ((0, 5, 2), (1, 7, 2))]
        with patch.object(resume.recovery_tools, 'call', return_value={'logs': logs}):
            self.assertFalse(resume.failed_parallel_worker(selected))

    def test_unknown_submission_blocks_regrouping_of_same_lane(self):
        old = [entry('xr1', 1), entry('xr1', 3)]
        attempts = {'old': {'lanes': ['xr1:1', 'xr1:3'],
                            'previous_jobs': [e['job_id'] for e in old], 'status': 'uncertain'}}
        self.assertTrue(watchdog.uncertain_submission([old[0], entry('xr1', 5)], attempts))
        self.assertFalse(watchdog.uncertain_submission([entry('xr1', 1, 'new-job')], attempts))

    def test_stopped_pair_skips_worker_completed_before_kill(self):
        entries = [entry('xr1', 5, 'pair'), entry('xr1', 7, 'pair')]
        sample = {'event': 'parallel_resource_sample', 'workers': [
            {'lane': 5, 'returncode': 0}, {'lane': 7, 'returncode': None}]}
        completed = {}
        with patch.object(watchdog.recovery, 'call', return_value={'logs': [
                {'time': '2026-10-12T15:00:00Z', 'message': json.dumps(sample)}]}):
            watchdog.inspect_logs('pair', {'status': 'job_stopped'}, entries, completed)
        groups = watchdog.restart_groups(entries, states(entries), completed)
        self.assertEqual([[e['lane'] for e in group] for group in groups], [[7]])

    def run_fixture(self, entries, snapshot, *, restart=True, error=False, logs=()):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        output = root / 'recovery-v6'
        output.mkdir()
        receipt = {'project_id': watchdog.PROJECT, 'image': {'address': 'saved-image'}, 'jobs': entries}
        path = root / 'submission-record.json'
        path.write_text(json.dumps(receipt))

        def api(action, body):
            if error:
                raise RuntimeError('Auth/network unavailable')
            if action == 'GetJob':
                return snapshot[body['job_id']]
            return {'logs': list(logs)}

        def submit(command, **kwargs):
            selected = (command[command.index('--lanes') + 1:-1] if '--lanes' in command
                        else [command[command.index('--lane') + 1]])
            model = command[command.index('--model') + 1]
            current = json.loads(path.read_text())
            for e in current['jobs']:
                if e['model'] == model and str(e['lane']) in selected:
                    e['job_id'] = 'new-' + model + '-' + '-'.join(selected)
            path.write_text(json.dumps(current))
            return subprocess.CompletedProcess(command, 0, stdout='SUBMITTED', stderr='')

        verified = {watchdog.lane_key(e): dict(complete=False, deferred_layouts=False) for e in entries}
        for item in logs:
            sample = json.loads(item['message'])
            for worker in sample.get('workers', []):
                for e in entries:
                    if e['lane'] == worker['lane'] and worker.get('returncode') == 0:
                        verified[watchdog.lane_key(e)]['complete'] = True

        with patch.object(watchdog, 'ROOT', root), patch.object(watchdog, 'OUTPUT', output), \
                patch.object(watchdog.recovery, 'ROOT', root), \
                patch.object(watchdog.recovery, 'call', side_effect=api) as calls, \
                patch.object(watchdog, 'verify_results', return_value={'lanes': verified, 'invalid_records': {}}), \
                patch.object(watchdog.subprocess, 'run', side_effect=submit) as submissions, \
                redirect_stdout(io.StringIO()):
            code = watchdog.run_once(restart)
        report = json.loads((output / 'watchdog/latest.json').read_text())
        return code, report, calls.call_args_list, submissions.call_args_list

    def test_real_cycle_queries_shared_job_once_and_does_not_duplicate_running_pair(self):
        entries = [entry('xr1', 1, 'pair'), entry('xr1', 3, 'pair')]
        code, report, calls, submissions = self.run_fixture(entries, states(entries, 'job_running'))
        self.assertEqual(code, 0)
        self.assertEqual(sum(call.args[0] == 'GetJob' for call in calls), 1)
        self.assertEqual(submissions, [])

    def test_real_cycle_pairs_stopped_xr1_and_singly_resumes_openwam(self):
        entries = [entry('xr1', 5), entry('xr1', 7), entry('openwam', 4)]
        code, report, calls, submissions = self.run_fixture(entries, states(entries))
        self.assertEqual(code, 0)
        self.assertEqual(len(submissions), 2)
        self.assertEqual(report['actions'][0]['lanes'], ['xr1:5', 'xr1:7'])
        self.assertTrue(all(a['status'] == 'submitted' for a in report['actions']))

    def test_real_cycle_recovers_only_failed_child_of_running_pair(self):
        entries = [dict(entry('xr1', lane, 'pair'), parallel_pilot={'workers': []}) for lane in (1, 3)]
        sample = {'event': 'parallel_resource_sample', 'workers': [
            {'lane': 1, 'returncode': 2}, {'lane': 3, 'returncode': None}]}
        logs = [{'time': '2026-10-12T15:00:00Z', 'message': json.dumps(sample)}]
        code, report, calls, submissions = self.run_fixture(entries, states(entries, 'job_running'), logs=logs)
        self.assertEqual(code, 0)
        self.assertEqual(len(submissions), 1)
        self.assertEqual(submissions[0].args[0][-1], '--failed-worker')
        self.assertEqual(report['actions'][0]['lanes'], ['xr1:1'])
        self.assertFalse(any(call.args[0] == 'StopJob' for call in calls))

    def test_network_failure_never_submits(self):
        entries = [entry('xr1', 5)]
        code, report, calls, submissions = self.run_fixture(entries, states(entries), error=True)
        self.assertEqual(code, 1)
        self.assertEqual(submissions, [])
        self.assertTrue(report['errors'])

    def test_clean_exit_without_valid_targets_is_not_marked_complete(self):
        entries = [entry('openwam', 0)]
        code, report, calls, submissions = self.run_fixture(entries, states(entries, 'job_succeeded'))
        self.assertEqual(code, 0)
        self.assertEqual(report['lane_counts'], {'openwam:job_succeeded': 1})
        self.assertEqual(submissions, [])
        self.assertIn('valid episode targets', report['alerts'][0]['reason'])

    def test_wrong_project_never_submits(self):
        entries = [entry('xr1', 5)]
        snapshot = states(entries)
        snapshot[entries[0]['job_id']]['project_id'] = 'other-project'
        code, report, calls, submissions = self.run_fixture(entries, snapshot)
        self.assertEqual(code, 1)
        self.assertEqual(submissions, [])

    def test_dry_run_does_not_submit(self):
        entries = [entry('xr1', 5)]
        code, report, calls, submissions = self.run_fixture(entries, states(entries), restart=False)
        self.assertEqual(code, 0)
        self.assertEqual(submissions, [])
        self.assertEqual(report['actions'][0]['status'], 'dry_run')


if __name__ == '__main__':
    unittest.main()
