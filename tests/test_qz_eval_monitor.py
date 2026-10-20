import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import monitor_qz_eval as monitor


class MonitorTests(unittest.TestCase):
    def row(self):
        return {'model': 'pi05', 'key': 'async-formal', 'mode': 'async_serial',
            'job_id': 'old', 'gpus': 8, 'num_envs': 8, 'policy_gpus': [1, 1, 2, 3, 4, 5, 6, 7],
            'shared_base': '/shared', 'recovery_root': '/shared/frozen',
            'runtime_python': '/runtime/python', 'recovery_plan': '/shared/frozen/deployment/plan.json',
            'current_command': 'old command', 'request_template': {
                'project_id': 'project', 'workspace_id': 'workspace', 'dataset_info': [{'version': 'v1'}]}}

    def job(self, status):
        return {'job_id': 'old', 'status': status, 'command': 'old command',
            'gpu_count': 8, 'priority_name': '10', **self.row()['request_template']}

    def stop_event(self, **changes):
        return {'object_id': 'old', 'object_type': 'job', 'reason': 'StopJob',
            'from': 'inspire-studio-backend', 'last_timestamp': '1000',
            'message': 'The train job is stopping because its CPU/GPU/MEM usage has not met '
                'the auto-recycle rules set by the manager.', **changes}

    def test_active_jobs_are_never_restarted(self):
        for status in monitor.ACTIVE:
            with self.subTest(status=status):
                self.assertEqual(monitor.decision(self.job(status)), 'leave_active_untouched')

    def test_new_manual_stops_are_not_cancellation_reversed(self):
        self.assertEqual(monitor.decision(self.job('job_stopped')), 'stopped_requires_authorization')
        self.assertEqual(monitor.decision(self.job('job_stopped'), allow_stopped=True), 'inspect_terminal_artifacts')

    def test_platform_recycle_requires_attributable_explicit_event(self):
        for changes, expected in (({}, 'platform_auto_recycle'),
                ({'from': 'user'}, 'unconfirmed_stop'),
                ({'message': 'Stopped by user'}, 'unconfirmed_stop'),
                ({'object_id': 'other'}, 'unconfirmed_stop'),
                ({'object_type': 'notebook'}, 'unconfirmed_stop'),
                ({'last_timestamp': 'invalid'}, 'unconfirmed_stop')):
            with self.subTest(changes=changes):
                qz = Mock()
                qz.call.return_value = {'events': [self.stop_event(**changes)], 'total': 1}
                evidence = monitor.stopped_job_evidence(qz, self.job('job_stopped'))
                self.assertEqual(evidence['classification'], expected)

    def test_latest_manual_stop_overrides_earlier_recycle(self):
        qz = Mock()
        qz.call.return_value = {'events': [self.stop_event(last_timestamp='900'),
            self.stop_event(last_timestamp='1000', message='Stopped by user')], 'total': 2}
        evidence = monitor.stopped_job_evidence(qz, self.job('job_stopped'))
        self.assertEqual(evidence['classification'], 'unconfirmed_stop')
        self.assertEqual(len(evidence['stop_events']), 1)

    def test_conflicting_stop_events_are_not_automatically_recovered(self):
        qz = Mock()
        qz.call.return_value = {'events': [self.stop_event(),
            self.stop_event(message='Stopped by user')], 'total': 2}
        self.assertEqual(monitor.stopped_job_evidence(qz, self.job('job_stopped'))['classification'],
            'unconfirmed_stop')

    def test_stop_event_lookup_is_paginated(self):
        qz = Mock()
        qz.call.side_effect = [
            {'events': [self.stop_event()] * 100, 'total': 101},
            {'events': [self.stop_event(last_timestamp='2000', message='Stopped by user')], 'total': 101}]
        evidence = monitor.stopped_job_evidence(qz, self.job('job_stopped'))
        self.assertEqual(evidence['classification'], 'unconfirmed_stop')
        self.assertEqual(evidence['pages_read'], 2)
        self.assertEqual(qz.call.call_args.args[1]['page_number'], 2)

    def test_missing_or_incomplete_events_do_not_prove_recycle(self):
        qz = Mock()
        qz.call.return_value = {'events': [], 'total': 0}
        self.assertEqual(monitor.stopped_job_evidence(qz, self.job('job_stopped'))['classification'],
            'unconfirmed_stop')
        qz.call.return_value = {'events': [self.stop_event()], 'total': 2}
        with self.assertRaises(ValueError):
            monitor.stopped_job_evidence(qz, self.job('job_stopped'))

    def test_request_preserves_topology_and_explicit_serial_mode(self):
        request, output = monitor.request_for(self.row(), 2)
        self.assertEqual(request['task_priority'], 10)
        self.assertEqual(request['dataset_info'], [{'version': 'v1'}])
        self.assertIn('--mode async_serial', request['command'])
        self.assertIn('--policy-gpus 1 1 2 3 4 5 6 7', request['command'])
        self.assertIn('g002', output)
        self.assertNotIn('--algorithm rtc', request['command'])

    def test_ownership_or_command_mismatch_refuses_recovery(self):
        for key, value in (('project_id', 'other'), ('gpu_count', 4), ('priority_name', '4'), ('command', 'changed')):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    monitor.check_owned({**self.job('job_failed'), key: value}, self.row(), 'project')

    def test_tick_only_recovers_confirmed_terminal_writer(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            rows = [self.row() for _ in range(3)]
            states = ('job_running', 'job_failed', 'job_stopped')
            qz = Mock()
            qz.call.side_effect = [self.job(states[0]), self.job(states[1]),
                self.job(states[1]), self.job(states[2])]
            config = {'project_id': 'project', 'authorized_stopped_job_ids': [], 'interval_seconds': 3600}
            with patch.object(monitor, 'recover') as recover:
                monitor.tick(directory, qz, config, {'jobs': rows})
                self.assertEqual(recover.call_count, 1)
            self.assertEqual(rows[0]['state'], 'leave_active_untouched')
            self.assertEqual(rows[2]['state'], 'stopped_requires_authorization')
            self.assertTrue((directory / 'state.json').exists())

    def test_completed_migration_does_not_submit(self):
        with tempfile.TemporaryDirectory() as folder:
            row = self.row()
            with patch.object(monitor, 'migrate', return_value={'passed': True, 'completed': 100}), \
                    patch.object(monitor, 'collect_failure') as failure:
                qz = Mock()
                monitor.recover(qz, {}, row, Path(folder))
                qz.create.assert_not_called()
                failure.assert_not_called()
                self.assertEqual(row['state'], 'completed')

    def test_tick_recovers_platform_recycle_but_not_manual_stop(self):
        for message, expected in ((self.stop_event()['message'], True), ('Stopped by user', False)):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as folder:
                row = self.row()
                qz = Mock()
                qz.call.side_effect = [self.job('job_stopped'),
                    {'events': [self.stop_event(message=message)], 'total': 1}, self.job('job_stopped')]
                config = {'project_id': 'project', 'authorized_stopped_job_ids': [],
                    'interval_seconds': 3600, 'recover_platform_auto_recycle': True}
                with patch.object(monitor, 'recover') as recover:
                    monitor.tick(Path(folder), qz, config, {'jobs': [row]})
                    self.assertEqual(recover.called, expected)
                self.assertNotIn('monitor_error', row)
                self.assertEqual(row['state'],
                    'inspect_terminal_artifacts' if expected else 'stopped_requires_authorization')

    def test_event_api_failure_cannot_trigger_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            row = self.row()
            qz = Mock()
            qz.call.side_effect = [self.job('job_stopped'), RuntimeError('Events unavailable')]
            config = {'project_id': 'project', 'authorized_stopped_job_ids': [],
                'interval_seconds': 3600, 'recover_platform_auto_recycle': True}
            with patch.object(monitor, 'recover') as recover:
                monitor.tick(Path(folder), qz, config, {'jobs': [row]})
                recover.assert_not_called()
            self.assertIn('Events unavailable', row['monitor_error'])

    def test_recycled_writer_is_reconfirmed_terminal_before_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            row = self.row()
            qz = Mock()
            qz.call.side_effect = [self.job('job_stopped'),
                {'events': [self.stop_event()], 'total': 1}, self.job('job_running')]
            config = {'project_id': 'project', 'authorized_stopped_job_ids': [],
                'interval_seconds': 3600, 'recover_platform_auto_recycle': True}
            with patch.object(monitor, 'recover') as recover:
                monitor.tick(Path(folder), qz, config, {'jobs': [row]})
                recover.assert_not_called()
            self.assertEqual(row['state'], 'terminal_state_changed_wait')

    def test_replacement_job_does_not_need_old_id_allowlist(self):
        with tempfile.TemporaryDirectory() as folder:
            row = self.row()
            row['job_id'] = 'replacement'
            job = {**self.job('job_stopped'), 'job_id': 'replacement'}
            qz = Mock()
            qz.call.side_effect = [job, {'events': [self.stop_event(object_id='replacement')], 'total': 1}, job]
            config = {'project_id': 'project', 'authorized_stopped_job_ids': ['old'],
                'interval_seconds': 3600, 'recover_platform_auto_recycle': True}
            with patch.object(monitor, 'recover') as recover:
                monitor.tick(Path(folder), qz, config, {'jobs': [row]})
                recover.assert_called_once()
            self.assertEqual(row['stop_evidence']['job_id'], 'replacement')


if __name__ == '__main__':
    unittest.main()
