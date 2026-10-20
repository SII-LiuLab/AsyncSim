import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_openwam_eval_campaign as campaign
import run_pi05_native_sync_eval as native


class OpenWAMEvaluationTests(unittest.TestCase):
    def test_single_env_starts_exactly_one_policy_on_the_simulator_gpu(self):
        evaluation = object.__new__(campaign.OpenWAMEvaluation)
        evaluation.args = SimpleNamespace(model_python=Path('/model/python'), policy_port=22766, num_envs=1)
        evaluation.models = []
        evaluation.gpu_count = 1
        evaluation.policy_gpus = (0,)
        process = Mock()
        evaluation.start = Mock(return_value=process)
        evaluation.ready = Mock()
        evaluation.warmup = Mock(return_value={
            'env_index': 0, 'gpu': 0, 'backend': {'server_instance_id': 'independent-policy'}})
        with tempfile.TemporaryDirectory() as directory, patch.object(campaign, 'port_open', return_value=False):
            evaluation.output = Path(directory)
            evaluation.start_models('insert_tubes', Path(directory) / 'experiment.yaml', [Path('/station')])
            evaluation.start.assert_called_once()
            self.assertEqual(evaluation.start.call_args.kwargs['gpu'], 0)
            self.assertEqual(evaluation.models, [process])
            evaluation.warmup.assert_called_once_with(0, 'insert_tubes')

    def test_only_single_environment_async_can_colocate_policy_and_simulator(self):
        for mode, gpus, envs, policies in (
            ('async_serial', 1, 1, [0]), ('async_serial', 2, 1, [1]),
            ('async_serial', 8, 7, list(range(1, 8))), ('native_sync', 2, 2, [1]),
        ):
            with self.subTest(mode=mode, gpus=gpus, envs=envs):
                campaign.validate_gpu_placement(mode, gpus, envs, policies)
        for mode, gpus, envs, policies in (
            ('native_sync', 1, 1, [0]), ('async_serial', 1, 2, [0, 0]),
            ('async_serial', 2, 2, [0, 1]), ('async_serial', 2, 1, [0]),
            ('async_serial', 3, 2, [1, 1]), ('async_serial', 0, 1, [0]),
        ):
            with self.subTest(mode=mode, gpus=gpus, envs=envs), self.assertRaises(ValueError):
                campaign.validate_gpu_placement(mode, gpus, envs, policies)

    def manifest(self):
        return {'root': '/trained', 'files': [
            {'relative': name, 'sha256': name + '-hash'} for name in (
                'checkpoint_step_240000.safetensors', 'config.yaml', 'normalization_stats.npy')]}

    def test_own_artifacts_have_no_official_checkpoint_identity(self):
        cfg = campaign.policy_config('insert_tubes', Path('/trained'), self.manifest(), 22766)
        self.assertEqual(cfg['ckpt_dir'], '/trained')
        self.assertNotIn('repo_id', cfg['expected_artifacts'])
        self.assertNotIn('huggingface', json.dumps(cfg))
        self.assertEqual(cfg['expected_artifacts']['training_config_sha256'], 'config.yaml-hash')
        self.assertFalse(cfg['allow_dummy_policy'])
        self.assertTrue(cfg['eval_batch'])
        self.assertEqual(cfg['replan_steps'], 32)
        self.assertFalse(cfg['compile_enabled'])
        self.assertFalse(cfg['dit_cache_enabled'])

    def test_native_client_and_server_keep_openwam_contract(self):
        args = SimpleNamespace(policy='OpenWAM', model_python=Path('/model/python'),
            sim_python=Path('/sim/python'), checkpoint=Path('/trained'), port=21666, num_envs=2)
        server = native.server_command(args, Path('/view'), 'insert_tubes')
        self.assertIn('ckpt_dir=/trained', server)
        self.assertIn('action_type=ee', server)
        self.assertIn('replan_steps=32', server)
        self.assertNotIn('policy_name=Pi_05', server)
        client = native.client_command(args, Path('/view'), 'insert_tubes', 2)
        self.assertEqual(client[client.index('--policy_name') + 1], 'OpenWAM')
        self.assertEqual(client[client.index('--seed') + 1], '2')
        self.assertEqual(client[2], '/view/src/eval_client/main.py')

    def test_async_configuration_uses_serial_32_step_pose_policy(self):
        evaluation = object.__new__(campaign.OpenWAMEvaluation)
        evaluation.args = SimpleNamespace(checkpoint_base=Path('/trained'), policy_port=22766, num_envs=7)
        evaluation.manifest = self.manifest()
        with tempfile.TemporaryDirectory() as directory:
            experiment, stations = evaluation.configurations('insert_tubes', Path(directory))
            import yaml
            cfg = yaml.safe_load(experiment.read_text())
            self.assertEqual(cfg['inference']['algorithm'], 'serial')
            self.assertEqual(cfg['inference']['inference_schedule'], 'serial')
            self.assertEqual(cfg['inference']['chunk_policy_steps'], 32)
            self.assertEqual(cfg['policy']['options']['action_format'], 'pose')
            self.assertTrue(Path(cfg['robot']['config']).is_file())
            self.assertEqual(len(stations), 7)
            servers = [yaml.safe_load((experiment.parent / f'policy{i}.yaml').read_text()) for i in range(7)]
            self.assertEqual([s['port'] for s in servers], list(range(22766, 22773)))
            self.assertTrue(all(s['ckpt_dir'] == '/trained' for s in servers))

    def test_trained_checkpoint_hash_check_rejects_changed_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weight = root / 'checkpoint_step_240000.safetensors'
            weight.write_bytes(b'fixture')
            manifest = {'root': str(root), 'files': [{'relative': weight.name,
                'bytes': 7, 'sha256': campaign.stream_digest(weight)}]}
            weight.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Changed trained checkpoint'):
                campaign.verify_checkpoint(manifest)

    def test_openwam_does_not_inherit_pi05_checkpoint_or_profile(self):
        self.assertEqual(campaign.OpenWAMEvaluation.policy_name, 'OpenWAM')
        self.assertIn('240000', campaign.OpenWAMEvaluation.checkpoint_name)
        self.assertEqual(campaign.OpenWAMEvaluation.profile_name, 'manimux_openwam_zero_delay.yml')


if __name__ == '__main__':
    unittest.main()
