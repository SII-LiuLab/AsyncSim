import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qz_startup import isolate_kit
from qz_service_startup import startup_status


class KitExtensionStartupTests(unittest.TestCase):
    def test_private_kit_keeps_prepared_extensions_and_disables_registry(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'extensions';cache.mkdir()
            args = argparse.Namespace(kit_args='--/renderer/multiGpu/enabled=false')
            with patch.dict(os.environ, {'ASYNCSIM_STARTUP_ROOT': directory,
                                         'ASYNCSIM_KIT_EXT_FOLDERS': str(cache), 'ASYNCSIM_KIT_OFFLINE': '1'}):
                isolate_kit(args)
            self.assertIn('--portable-root', args.kit_args)
            self.assertIn('--ext-folder ' + str(cache), args.kit_args)
            self.assertIn('--/app/extensions/registryEnabled=false', args.kit_args)

    def test_missing_cache_is_rejected(self):
        with patch.dict(os.environ, {'ASYNCSIM_KIT_EXT_FOLDERS': '/nonexistent/kit-cache'}):
            with self.assertRaisesRegex(ValueError, 'Prepared Kit extension'):
                isolate_kit(argparse.Namespace(kit_args=''))

    def test_startup_deadline_does_not_kill_ready_paused_rollout(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results/service-startup.json';path.parent.mkdir()
            for phase, expected in (('starting', True), ('ready', False), ('failed', False)):
                path.write_text(json.dumps({'phase': phase, 'deadline_epoch': 100, 'heartbeat_epoch': 500}))
                self.assertEqual(startup_status(directory, now=500)['stalled'], expected)

    def test_queue_without_logs_is_not_a_startup_stall(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(startup_status(directory, now=10000)['stalled'])

    def test_legacy_download_stall_and_ready_are_distinguished(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results/task/logs/sim-seed0-envs1-1000000000.log'
            path.parent.mkdir(parents=True)
            path.write_text('Pulling extension from registry')
            self.assertTrue(startup_status(directory, now=2000)['stalled'])
            path.write_text('[AsyncSim] ready')
            self.assertFalse(startup_status(directory, now=2000)['stalled'])
