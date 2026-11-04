import argparse
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from qz_startup import isolate_startup, isolate_kit, run_logged_probe


class StartupTests(unittest.TestCase):
    def test_private_caches_leave_explicit_model_caches_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('qz_startup.tempfile.mkdtemp', return_value=directory):
                env = isolate_startup({'HOME': '/shared', 'HF_HOME': '/weights/hf'})
            self.assertEqual(env['HF_HOME'], '/weights/hf')
            for key in ('HOME', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'JAX_COMPILATION_CACHE_DIR'):
                self.assertTrue(Path(env[key]).is_relative_to(directory))
            args = argparse.Namespace(kit_args='--/renderer/multiGpu/enabled=false')
            with patch.dict(os.environ, env):
                isolate_kit(args)
            self.assertIn('--portable-root ' + directory, args.kit_args)
            self.assertIn('--/renderer/multiGpu/enabled=false', args.kit_args)

    def test_timeout_retains_live_output_and_reaps_process(self):
        with tempfile.TemporaryDirectory() as directory:
            row = run_logged_probe([sys.executable, '-u', '-c',
                "print('import_jax',flush=True);import time;time.sleep(10)"], env=os.environ,
                cwd=directory, log=Path(directory) / 'probe.log', timeout=0.5)
            self.assertTrue(row['timed_out'])
            self.assertNotEqual(row['returncode'], 0)
            self.assertIn('import_jax', row['stdout'])

    def test_nonzero_probe_cannot_be_converted_to_success(self):
        with tempfile.TemporaryDirectory() as directory:
            row = run_logged_probe([sys.executable, '-c', "raise SystemExit(7)"], env=os.environ,
                cwd=directory, log=Path(directory) / 'probe.log', timeout=5)
            self.assertEqual(row['returncode'], 7)
            self.assertFalse(row['timed_out'])
