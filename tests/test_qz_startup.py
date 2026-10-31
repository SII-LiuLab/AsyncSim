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
    def test_offline_kit_requires_prepared_extensions(self):
        with patch.dict(os.environ, {'ASYNCSIM_KIT_OFFLINE': '1'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'explicit prepared extension folder'):
                isolate_kit(argparse.Namespace(kit_args=''))

    def test_offline_kit_keeps_prepared_extension_folder_and_disables_registry(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(kit_args='')
            with patch.dict(os.environ, {'ASYNCSIM_KIT_OFFLINE': '1',
                                         'ASYNCSIM_KIT_EXT_FOLDERS': directory}, clear=True):
                isolate_kit(args)
            self.assertIn('--ext-folder ' + directory, args.kit_args)
            self.assertIn('--/app/extensions/registryEnabled=false', args.kit_args)

    def test_explicit_thread_cap_bounds_inherited_affinity_and_kit_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('qz_startup.tempfile.mkdtemp', return_value=directory), \
                    patch('qz_startup.os.sched_getaffinity', return_value={9, 2, 7}), \
                    patch('qz_startup.os.sched_setaffinity') as affinity:
                env = isolate_startup({'ASYNCSIM_CPU_THREADS': '2'})
            affinity.assert_called_once_with(0, [2, 7])
            self.assertEqual(env['ASYNCSIM_CPU_THREADS'], '2')
            args = argparse.Namespace(kit_args='')
            with patch.dict(os.environ, env):
                isolate_kit(args)
            self.assertIn('--/plugins/carb.tasking.plugin/threadCount=2', args.kit_args)
            self.assertIn('--/plugins/omni.tbb.globalcontrol/maxThreadCount=2', args.kit_args)

    def test_thread_cap_cannot_expand_available_affinity(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('qz_startup.tempfile.mkdtemp', return_value=directory), \
                    patch('qz_startup.os.sched_getaffinity', return_value={5}), \
                    patch('qz_startup.os.sched_setaffinity') as affinity:
                env = isolate_startup({'ASYNCSIM_CPU_THREADS': '8'})
            affinity.assert_called_once_with(0, [5])
            self.assertEqual(env['ASYNCSIM_CPU_THREADS'], '1')

    def test_invalid_thread_cap_fails_before_startup_side_effects(self):
        for value in ('0', '-2', 'many'):
            with self.subTest(value=value), patch('qz_startup.tempfile.mkdtemp') as create:
                with self.assertRaisesRegex(ValueError, 'positive integer'):
                    isolate_startup({'ASYNCSIM_CPU_THREADS': value})
                create.assert_not_called()

    def test_explicit_prepared_extension_cache_is_registered_with_private_kit(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'prepared-extensions'
            cache.mkdir()
            args = argparse.Namespace(kit_args='--/renderer/multiGpu/enabled=false')
            with patch.dict(os.environ, {'ASYNCSIM_STARTUP_ROOT': directory,
                                         'ASYNCSIM_KIT_EXT_FOLDERS': str(cache)}):
                isolate_kit(args)
            tokens = args.kit_args.split()
            self.assertEqual(tokens[tokens.index('--ext-folder') + 1], str(cache))
            self.assertIn('--portable-root', tokens)

    def test_extension_folder_whitespace_is_rejected_for_isaaclab_argument_parser(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'prepared extensions'
            cache.mkdir()
            args = argparse.Namespace(kit_args='')
            with patch.dict(os.environ, {'ASYNCSIM_KIT_EXT_FOLDERS': str(cache)}):
                with self.assertRaisesRegex(ValueError, 'cannot preserve whitespace'):
                    isolate_kit(args)

    def test_missing_prepared_extension_cache_fails_before_kit_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(kit_args='')
            with patch.dict(os.environ, {'ASYNCSIM_KIT_EXT_FOLDERS': str(Path(directory) / 'missing')}):
                with self.assertRaisesRegex(ValueError, 'Prepared Kit extension folder'):
                    isolate_kit(args)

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
