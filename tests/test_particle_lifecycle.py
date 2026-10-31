"""粒子对象生命周期必须先绑定，再进入物理初始化。"""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from async_runtime.adapters.scheduled_env import ScheduledRoboDojoMixin


def hook(name, values):
    source = Path(__file__).resolve().parents[1] / "async_runtime/adapters/scheduled_env.py"
    node = next(n for n in ast.walk(ast.parse(source.read_text()))
                if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = dict(values)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
    return scope[name]


class ParticleLifecycleTests(unittest.TestCase):
    def fixture(self, kind="garment"):
        calls = []
        obj = SimpleNamespace(particle_system_path="/Particle_Attribute/env_1/system",
                              mesh_prim_path="/World/envs/env_1/cloth")
        if kind == "fluid":
            obj.particle_point_instancer_path = "/World/envs/env_1/fluid/particles"
        physics = SimpleNamespace(
            bind_particle_object=lambda *args: calls.append(("particle", args)),
            bind_owners=lambda: calls.append("owners"),
        )
        env = SimpleNamespace(scheduled_initializing=True, _gpu_dynamics=True, scene_physics=physics,
                              _particle_paths=ScheduledRoboDojoMixin._particle_paths, _topology_dirty=False)

        def create(*args):
            calls.append("construct")
            return obj

        instantiate = hook("instantiate", {"self": env, "original_instantiate": create})
        invoke = lambda: instantiate(kind, "/World/envs/env_1/object", None, None, 1, (), (), (), {})
        return env, obj, calls, invoke

    def test_native_objects_bound_before_return(self):
        for kind in ("garment", "fluid"):
            with self.subTest(kind=kind):
                env, obj, calls, invoke = self.fixture(kind)
                self.assertIs(invoke(), obj)
                self.assertEqual(calls, ["construct", ("particle", (1, obj.particle_system_path,
                    ScheduledRoboDojoMixin._particle_paths(obj))), "owners"])
                self.assertTrue(env._topology_dirty)

    def test_cpu_solver_rejected_before_constructor(self):
        env, _, calls, invoke = self.fixture()
        env._gpu_dynamics = False
        with self.assertRaisesRegex(ValueError, "scene-dynamics gpu"):
            invoke()
        self.assertEqual(calls, [])

    def test_active_group_cannot_create_particles(self):
        env, _, calls, invoke = self.fixture()
        env.scheduled_initializing = False
        with self.assertRaisesRegex(RuntimeError, "group initialization"):
            invoke()
        self.assertEqual(calls, [])

    def test_binding_failure_never_marks_object_ready(self):
        env, _, calls, invoke = self.fixture()
        env.scene_physics.bind_particle_object = Mock(side_effect=ValueError("crosses environments"))
        with self.assertRaisesRegex(ValueError, "crosses environments"):
            invoke()
        self.assertEqual(calls, ["construct"])
        self.assertFalse(env._topology_dirty)

    def test_delete_releases_only_after_native_deletion(self):
        env, obj, calls, _ = self.fixture()
        env._scheduled_closing = False
        env._refresh_tensor_views = Mock()
        env.scene_physics.release_particle_object = lambda paths: calls.append(("release", paths))
        delete = hook("delete_scene_object", {"self": env,
                    "original_delete": lambda obj: calls.append("delete")})
        delete(obj)
        self.assertEqual(calls, ["delete", ("release", [obj.mesh_prim_path])])
        env._refresh_tensor_views.assert_not_called()
        self.assertTrue(env._topology_dirty)

    def test_active_group_cannot_delete_particles(self):
        env, obj, calls, _ = self.fixture()
        env._scheduled_closing = False
        env.scheduled_initializing = False
        delete = hook("delete_scene_object", {"self": env,
                    "original_delete": lambda obj: calls.append("delete")})
        with self.assertRaisesRegex(RuntimeError, "group initialization"):
            delete(obj)
        self.assertEqual(calls, [])

    def test_stage_close_clears_old_particle_identity(self):
        calls = []

        class Native:
            def close(self):
                calls.append("native_close")

        class Env(ScheduledRoboDojoMixin, Native):
            def __init__(self):
                self._startup_subscription = None
                self.scene_physics = SimpleNamespace(clear_particle_bindings=lambda: calls.append("clear"))

        Env().close()
        self.assertEqual(calls, ["native_close", "clear"])


if __name__ == "__main__":
    unittest.main()
