import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('pi05_campaign', ROOT / 'scripts/run_pi05_eval_campaign.py')
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


class CampaignTopologyTests(unittest.TestCase):
    def test_failed_jax_device_is_recorded_and_rejected_before_policy_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(campaign, 'run_logged_probe', return_value=dict(
                    returncode=-6, timed_out=False, stdout='CUDA_ERROR_ILLEGAL_ADDRESS')):
                with self.assertRaisesRegex(RuntimeError, 'GPU3'):
                    campaign.probe_jax_devices([3], Path(directory), {})
            self.assertEqual(campaign.json.loads((Path(directory) / 'gpu3.json').read_text())['returncode'], -6)

    def test_jax_gate_deduplicates_shared_model_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(campaign, 'run_logged_probe', return_value=dict(
                    returncode=0, timed_out=False, stdout='{"passed": true}\n')) as run:
                with contextlib.redirect_stdout(io.StringIO()):
                    campaign.probe_jax_devices([2, 1, 1], Path(directory), {})
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '2')

    def test_timeout_preserves_phase_log_and_rejects_even_a_pass_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(campaign, 'run_logged_probe', return_value=dict(
                    returncode=-15, timed_out=True, stdout='{"phase":"import_jax"}\n{"passed":true}\n')):
                with self.assertRaises(RuntimeError):
                    campaign.probe_jax_devices([0], Path(directory), {})
            self.assertTrue(campaign.json.loads((Path(directory) / 'gpu0.json').read_text())['timed_out'])

    def arguments(self, mode, gpus, envs, policies):
        return ['campaign', '--mode', mode, '--gpus', str(gpus), '--num-envs', str(envs),
                '--policy-gpus', *map(str, policies), '--plan', '/plan', '--output', '/output']

    def test_valid_async_topology_reaches_qz_guard_without_loading_any_model(self):
        args = self.arguments('async_serial', 1, 1, [0])
        with patch.object(campaign.sys, 'argv', args):
            with self.assertRaisesRegex(RuntimeError, 'restricted to QZ'):
                campaign.main()

    def test_valid_native_two_card_topology_reaches_qz_guard(self):
        args = self.arguments('native_sync', 2, 8, [1])
        with patch.object(campaign.sys, 'argv', args):
            with self.assertRaisesRegex(RuntimeError, 'restricted to QZ'):
                campaign.main()

    def test_valid_native_shared_single_gpu_topology_reaches_qz_guard(self):
        args = self.arguments('native_sync', 1, 8, [0])
        with patch.object(campaign.sys, 'argv', args):
            with self.assertRaisesRegex(RuntimeError, 'restricted to QZ'):
                campaign.main()

    def test_missing_service_or_unused_allocated_gpu_is_rejected(self):
        for mode, gpus, envs, policies in (
            ('async_serial', 4, 8, [1, 1, 1, 1, 2, 2, 3, 3]),
            ('async_serial', 4, 8, [1, 2, 3]),
            ('async_serial', 4, 8, [1] * 8),
            ('native_sync', 8, 8, [1]),
            ('native_sync', 2, 8, [1, 1]),
            ('native_sync', 1, 8, [1]),
        ):
            with self.subTest(mode=mode, gpus=gpus, policies=policies):
                with patch.object(campaign.sys, 'argv', self.arguments(mode, gpus, envs, policies)):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                        campaign.main()
                self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
