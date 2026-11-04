"""Contracts for the six requested native-control ablation groups."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_native_ablation_campaign as ablation


def audit_for(mode, space):
    group = [0.] * (7 if space == 'joint_position' else 8)
    result = {'execution_contract': {'action_space': space, 'manimux_ik': False,
        'manimux_interpolation': False, 'robodojo_interpolation': True,
        'physics_during_inference': mode not in ablation.PAUSED,
        'planner': 'src.eval_client.eval_env.EvalEnv.take_action',
        'gripper_state_source': 'robodojo_observation_normalized_prev_control',
        'interpolation_execution': 'atomic_action_latest_pending_v1',
        'discarded_pending_ticks': 0, 'native_physics_ticks': 10,
        'commands': [{'plan_id': 'p', 'native_interpolation_ticks': 10,
            'executed_interpolation_ticks': 10, 'start_physics_step': 100,
            'discarded_previous_ticks': 0, 'groups': {'left_arm': list(group)}}]},
        'manimux_events': [{'kind': 'plan_committed', 'plan_id': 'p', 'groups': {'left_arm': [group]}},
            {'kind': 'inference_submitted', 'ablation_mode': mode, 'input_snapshot_ts': 1.,
             'input_streams': {'camera.head': {'capture_ts': 1.}, 'proprio.state': {'capture_ts': 1.}}}],
        'ablation': {'events': [{'sim_elapsed_s': 0.}] if mode in ablation.PAUSED else []}}
    contract=result['execution_contract']
    contract['commands'][0]['command_seq']=1
    contract['chunk_execution']={'mode':'native_chunk_boundary_replace_v1','enabled':True,'history':[
        {'plan_id':'p','first_command_seq':1,'action_count':1,'started':1,'completed':1,
         'status':'completed','completed_sim_ts':1.,'discarded_unstarted':0}]}
    for event in result['manimux_events']:
        event['request_seq']=1
        if event['kind']=='inference_submitted':
            event['execution_before_inference']={'busy':False,'feedback':{'physics_step_id':100}}
    return result


class NativeAblationTests(unittest.TestCase):
    def test_pi05_rejects_old_measured_gripper_results(self):
        for mode in ablation.MODES:
            audit = audit_for(mode, 'joint_position')
            del audit['execution_contract']['gripper_state_source']
            with self.assertRaisesRegex(ValueError, 'native normalized command'):
                ablation.validate_ablation_audit(audit, 'joint_position', mode)

    def test_all_requested_groups_accept_exact_native_control(self):
        for mode in ablation.MODES:
            for space in ('eef_pose', 'joint_position'):
                ablation.validate_ablation_audit(audit_for(mode, space), space, mode)

    def test_fresh_capture_rejects_timestamp_skew(self):
        for mode in ablation.FRESH:
            audit = audit_for(mode, 'joint_position')
            audit['manimux_events'][1]['input_streams']['camera.head']['capture_ts'] -= .004
            with self.assertRaisesRegex(ValueError, 'not aligned'):
                ablation.validate_ablation_audit(audit, 'joint_position', mode)

    def test_stream_pause_does_not_require_alignment(self):
        audit = audit_for('stream_paused', 'eef_pose')
        audit['manimux_events'][1]['input_streams']['camera.head']['capture_ts'] -= .028
        ablation.validate_ablation_audit(audit, 'eef_pose', 'stream_paused')

    def test_pause_rejects_any_physics_advance(self):
        for mode in ablation.PAUSED:
            audit = audit_for(mode, 'joint_position')
            audit['ablation']['events'][0]['sim_elapsed_s'] = .004
            with self.assertRaisesRegex(ValueError, 'advanced'):
                ablation.validate_ablation_audit(audit, 'joint_position', mode)

    def test_wrong_mode_and_wrong_native_commands_are_rejected(self):
        audit = audit_for('fresh_async', 'eef_pose')
        audit['manimux_events'][1]['ablation_mode'] = 'stream_async'
        with self.assertRaisesRegex(ValueError, 'mode mismatch'):
            ablation.validate_ablation_audit(audit, 'eef_pose', 'fresh_async')
        audit = deepcopy(audit_for('fresh_async', 'eef_pose'))
        audit['execution_contract']['commands'][0]['groups']['left_arm'][0] = .1
        with self.assertRaisesRegex(ValueError, 'original policy action'):
            ablation.validate_ablation_audit(audit, 'eef_pose', 'fresh_async')

    def test_legacy_validator_still_requires_advancing_physics_by_default(self):
        with self.assertRaisesRegex(ValueError, 'Wrong native control'):
            ablation.native.validate_native_audit(audit_for('fresh_paused', 'eef_pose'), 'eef_pose')

    def test_cli_mode_reaches_benchmark_and_native_server(self):
        for model in ('pi05', 'openwam'):
            for mode in ablation.MODES:
                cls = ablation.evaluation_type(model, mode)
                evaluation = object.__new__(cls)
                evaluation.args = SimpleNamespace(policy_port=20766)
                with patch.object(ablation.native.parallel.Evaluation, 'start', side_effect=lambda c,*a,**k:c):
                    command = evaluation.start(['python', 'scripts/run_async_benchmark.py'], Path('/tmp/no-log'))
                    self.assertEqual(command[-2:], ['--ablation-mode', mode])
                    command = evaluation.start(['python', 'scripts/run_robodojo_async_server.py'], Path('/tmp/no-log'))
                    self.assertEqual(command[command.index('--control-chain') + 1],
                        'native_joint' if model == 'pi05' else 'native_eef')


if __name__ == '__main__':
    unittest.main()
