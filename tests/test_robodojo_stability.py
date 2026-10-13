from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from async_server.robodojo import _reuse_tiled_capture_on_soft_reset, create_async_robodojo_env
from async_runtime.adapters.action_adapter import ActionAdapter
from tests.test_canonical_robodojo import make_env
from tests.test_robodojo_adapters import FakeMetaControl
from async_runtime.adapters.canonical_joint_mapper import CanonicalJointMapper


class EvalSeedTests(unittest.TestCase):
    def test_saved_trajectory_seed_comes_from_eval_directory(self):
        class Task:
            def __init__(self, config, app, **kwargs):
                self.num_envs, self.dt, self.env_seed_list = 1, .004, [0]
                self.scene_manager = SimpleNamespace(layout_manager=SimpleNamespace())
                self.capture_manager = SimpleNamespace()

        class Seeds:
            def __init__(self, config):
                self.config = config

            def init_eval(self):
                pass

        values = {
            'env.global_configs': {'BENCHMARK': 'RoboDojo'},
            'env.observation_manager.obs_manager': {'ObsManager': lambda **kwargs: SimpleNamespace()},
            'env.seed_manager.seed_manager': {'SeedManager': Seeds},
            'utils.cluttered_generator': {'UnStableError': RuntimeError},
            'utils.pipeline_utils': {'get_robot_action_dim_info': lambda **kwargs: {}},
        }
        modules = {}
        for name, attrs in values.items():
            module = ModuleType(name)
            module.__dict__.update(attrs)
            modules[name] = module
        registry = SimpleNamespace(load_task_class=lambda name: (name, Task))
        with patch.dict('sys.modules', modules), patch('async_server.robodojo.importlib.import_module', return_value=registry):
            config = SimpleNamespace(eval_cfg={'task_name': 'imitate_sorting_sequence', 'seed': 7})
            env = create_async_robodojo_env(config, None)
        self.assertEqual(env.eval_seed, 7)
        self.assertEqual(env.current_layout_seeds, [0])


class CaptureReuseTests(unittest.TestCase):
    def make_capture(self):
        cameras = [[SimpleNamespace(prim_path=f"/cam{i}", _resolution=(128, 128)) for i in range(3)]]
        capture = SimpleNamespace(sim=object(), camera_manager=SimpleNamespace(cameras=cameras),
                                  tiled_render_products=[], tiled_cameras=[])
        def reset():
            capture.tiled_render_products.extend(object() for _ in range(3))
            capture.tiled_cameras.extend(object() for _ in range(3))
        capture.reset = reset
        _reuse_tiled_capture_on_soft_reset(capture)
        return capture

    def test_hundred_soft_resets_keep_three_products(self):
        capture = self.make_capture()
        for _ in range(100):
            capture.reset()
        self.assertEqual(len(capture.tiled_render_products), 3)
        self.assertEqual(len(capture.tiled_cameras), 3)

    def test_new_camera_handles_require_clean_restart(self):
        capture = self.make_capture()
        capture.reset()
        capture.camera_manager.cameras[0][0] = SimpleNamespace(prim_path="/cam0", _resolution=(128, 128))
        with self.assertRaisesRegex(RuntimeError, "CaptureRestartRequired"):
            capture.reset()
        self.assertEqual(len(capture.tiled_render_products), 3)

    def test_backend_change_requires_restart(self):
        capture = self.make_capture()
        capture.reset()
        capture.sim = object()
        with self.assertRaisesRegex(RuntimeError, "CaptureRestartRequired"):
            capture.reset()


class SupportArmTests(unittest.TestCase):
    def test_support_controls_consumed_once_per_physics_tick(self):
        env = make_env()
        env.interact = True
        env.support_arm_action = [[{"support": {"position": [1]}}, {"support": {"position": [2]}}]]
        mapper = CanonicalJointMapper(env.robot_manager)
        adapter = ActionAdapter(env, meta_control_factory=FakeMetaControl, canonical_mapper=mapper)
        adapter._canonical_target = {"left_arm_joint_state": {"position": [0]}}
        for _ in range(3):
            adapter.advance(0, .004)
        self.assertEqual(env.support_arm_action, [[]])
        self.assertEqual(env.robot_manager.applied[0][0]["support"]["position"], [1])
        self.assertEqual(env.robot_manager.applied[1][0]["support"]["position"], [2])
        self.assertNotIn("support", env.robot_manager.applied[2][0])

    def test_support_cannot_replace_policy_controls(self):
        env = make_env()
        env.interact = True
        env.support_arm_action = [[{"arm": {"position": [2]}}]]
        adapter = ActionAdapter(env, meta_control_factory=FakeMetaControl,
                                canonical_mapper=CanonicalJointMapper(env.robot_manager))
        adapter._canonical_target = {"arm": {"position": [0]}}
        with self.assertRaises(ValueError):
            adapter.advance(0, .004)
        self.assertEqual(len(env.support_arm_action[0]), 1)
