"""Explicit random-task environment counts survive native config resolution."""

import ast
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from async_server.robodojo import build_robodojo_config

ROOT = Path(__file__).resolve().parents[1]


def fake_module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


class RandomTaskEnvLimitTests(unittest.TestCase):
    def config(self, task, limit=None):
        source = ast.parse((ROOT / 'RoboDojo/utils/pipeline_utils.py').read_text())
        resolver = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'resolve_random_task_num_envs')
        scope = {}
        exec(compile(ast.Module(body=[resolver], type_ignores=[]), '<native resolver>', 'exec'), scope)

        def load(path):
            if path.endswith('/arx_x5.yml'):
                return {'config': {'sim': 'default', 'scene': 'default', 'camera': 'default', 'robot': 'default'},
                        'observation': {'collect_freq': 25}}
            return {'scene': {'clutter_env_limit': 5}} if '/sim/' in path else {}

        modules = {
            'env.global_configs': fake_module('env.global_configs', BENCHMARK='RoboDojo', ENV_CONFIG_PATH='/cfg', ROOT_DIR='/native'),
            'utils.load_file': fake_module('utils.load_file', load_yaml=load),
            'utils.pipeline_utils': fake_module('utils.pipeline_utils',
                resolve_random_task_num_envs=scope['resolve_random_task_num_envs'],
                process_randomization=lambda c: c, process_config=lambda c, task_name: (c, 100)),
            'task.RoboDojo.task_registry': fake_module('task.RoboDojo.task_registry', task_config_path=lambda p, t: p + '/' + t + '.yml'),
        }
        with patch.dict(sys.modules, modules):
            return build_robodojo_config(task, num_envs=8, topology='multi_physics_scene', clutter_env_limit=limit)

    def test_explicit_eight_preserves_requested_group_and_seed_vector(self):
        config = self.config('fold_clothes_random', 8)
        self.assertEqual(config.sim.scene.num_envs, 8)
        self.assertEqual(config.eval_cfg.num_envs, 8)
        self.assertEqual(len(config.sim.seed), 8)
        self.assertEqual(config.camera.default_frequency, 25)

    def test_omission_preserves_native_cap_and_nonrandom_behavior(self):
        self.assertEqual(self.config('fold_clothes_random').sim.scene.num_envs, 5)
        self.assertEqual(self.config('fold_clothes').sim.scene.num_envs, 8)

    def test_invalid_override_is_rejected_before_loading_assets(self):
        for limit in (0, -1, True):
            with self.subTest(limit=limit), self.assertRaises((ValueError, TypeError)):
                build_robodojo_config('fold_clothes_random', num_envs=8, topology='multi_physics_scene', clutter_env_limit=limit)


if __name__ == '__main__':
    unittest.main()
