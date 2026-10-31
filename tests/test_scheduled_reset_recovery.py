"""并行 reset 的旧句柄刷新与逐环境布局隔离回归。"""

import ast
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from async_benchmark.scheduled_robodojo_runtime import ScheduledRoboDojoRuntime
from async_runtime.adapters.scheduled_env import ScheduledRoboDojoMixin


class ScheduledResetRecoveryTests(unittest.TestCase):
    def test_refresh_rebinds_scene_articulation_and_does_not_advance_physics(self):
        calls = []
        manager = SimpleNamespace(_physics_sim_view=object())
        class View:
            def __init__(self, paths):
                self.prim_paths = paths

        fresh = SimpleNamespace(
            set_subspace_roots=lambda path: calls.append(("roots", path)),
            create_articulation_view=lambda paths: View(paths),
        )
        data = SimpleNamespace(_root_physx_view=None, cached=SimpleNamespace(timestamp=2.0))
        robot = SimpleNamespace(root_physx_view=SimpleNamespace(prim_paths=["/robot"]), _data=data)
        rigid = SimpleNamespace(_rigid_prim_view=SimpleNamespace(
            _on_physics_ready=lambda event: calls.append(("rigid", manager._physics_sim_view))))
        laptop = SimpleNamespace(prim_path='/laptop', _articulation_view=SimpleNamespace(
            _on_physics_ready=lambda event: calls.append(("laptop", manager._physics_sim_view)),
            _physics_view=SimpleNamespace(count=1, max_dofs=1), count=1, num_dof=1))
        states = SimpleNamespace(reset=Mock())
        env = SimpleNamespace(
            scheduled_initializing=True, _topology_dirty=True,
            scene_physics=SimpleNamespace(bind_owners=lambda: calls.append("owners"),
                                          simulation=SimpleNamespace(flush_changes=lambda: calls.append("flush"))),
            _scheduled_backend=SimpleNamespace(scene=SimpleNamespace(articulations={"robot": robot})),
            scene_manager=SimpleNamespace(_rigid_and_dynamic_objects=[{"rigid": rigid}],
                                          _articulation_objects=[{"laptop": laptop}]),
            scene_states=states,
        )
        modules = {name: ModuleType(name) for name in (
            "isaacsim", "isaacsim.core", "isaacsim.core.simulation_manager",
            "omni", "omni.physics", "omni.physics.tensors",
        )}
        modules["isaacsim.core.simulation_manager"].SimulationManager = manager
        modules["omni.physics.tensors"].create_simulation_view = lambda backend: fresh
        modules["omni"].physics = modules["omni.physics"]
        modules["omni.physics"].tensors = modules["omni.physics.tensors"]
        with patch.dict(sys.modules, modules):
            ScheduledRoboDojoMixin._refresh_tensor_views(env)
        self.assertEqual(calls, ["owners", "flush", ("roots", "/"), ("rigid", fresh), ("laptop", fresh)])
        self.assertIs(laptop._scheduled_tensor_view, fresh)
        self.assertIs(robot._physics_sim_view, fresh)
        self.assertEqual(data.cached.timestamp, -1.0)
        states.reset.assert_called_once_with(tensor_view=fresh)
        self.assertFalse(env._topology_dirty)

    def test_owner_binding_is_idempotent_and_does_not_rebuild_existing_actors(self):
        from async_runtime.adapters.physics_scene_adapter import PhysicsSceneAdapter

        writes = []
        targets = ['/wrong']

        class Relation:
            def GetTargets(self):
                return list(targets)

            def SetTargets(self, value):
                writes.append(list(value))
                targets[:] = value

        class Rigid:
            def __init__(self, prim):
                pass

            def GetSimulationOwnerRel(self):
                return Relation()

            def CreateSimulationOwnerRel(self):
                writes.append('create')
                return Relation()

        class Collision:
            pass

        prim = SimpleNamespace(GetTypeName=lambda: 'Xform', GetAppliedSchemas=lambda: [],
                               HasAPI=lambda api: api is Rigid, GetPath=lambda: '/env/body')
        owner = PhysicsSceneAdapter([1], SimpleNamespace(), SimpleNamespace(),
                                    stage=SimpleNamespace(Traverse=lambda: [prim]), scene_paths=['/scene0'])
        owner._env_index = lambda path: 0
        owner.validate_owners = Mock()
        pxr = ModuleType('pxr')
        pxr.Sdf = SimpleNamespace(Path=lambda path: path)
        pxr.UsdPhysics = SimpleNamespace(RigidBodyAPI=Rigid, CollisionAPI=Collision)
        with patch.dict(sys.modules, {'pxr': pxr}):
            owner.bind_owners()
            owner.bind_owners()
            owner.bind_owners()
        self.assertEqual(writes, ['create', ['/scene0']])
        self.assertEqual(owner.validate_owners.call_count, 3)

    def hook(self, name, values):
        source = Path(__file__).resolve().parents[1] / "async_runtime/adapters/scheduled_env.py"
        node = next(n for n in ast.walk(ast.parse(source.read_text()))
                    if isinstance(n, ast.FunctionDef) and n.name == name)
        scope = dict(values)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
        return scope[name]

    def test_refresh_precedes_relocation_even_without_dirty_flag(self):
        calls = []
        env = SimpleNamespace(_topology_dirty=False, _scheduled_closing=False,
                              _refresh_tensor_views=lambda: calls.append("refresh"))
        hook = self.hook("relocate_stale_objects", {
            "self": env, "original_relocate": lambda *args, **kwargs: calls.append((args, kwargs)),
        })
        hook(2, ["articulation"])
        self.assertEqual(calls, ["refresh", ((2, ["articulation"]), {})])

    def test_deletion_marks_views_dirty_for_the_next_read(self):
        env = SimpleNamespace(_topology_dirty=False, _scheduled_closing=False, _refresh_tensor_views=Mock())
        original = Mock(return_value="deleted")
        hook = self.hook("delete_scene_object", {"self": env, "original_delete": original})
        self.assertEqual(hook("rigid"), "deleted")
        self.assertTrue(env._topology_dirty)
        hook("next")
        env._refresh_tensor_views.assert_called_once()

    def test_native_group_close_does_not_refresh_partially_destroyed_scene(self):
        calls = []
        original_delete = lambda obj: calls.append(obj)

        class NativeEnv:
            def close(self):
                for obj in ("rigid0", "rigid1", "laptop0", "laptop1"):
                    self.scene_manager.delete_scene_object(obj)
                calls.append("close_stage")

        class Env(ScheduledRoboDojoMixin, NativeEnv):
            def __init__(self):
                self._scheduled_closing = False
                self._topology_dirty = False
                self.scheduled_initializing = False
                self._startup_subscription = Mock()
                self._refresh_tensor_views = Mock(side_effect=RuntimeError("running group"))

        env = Env()
        subscription = env._startup_subscription
        env.scene_manager = SimpleNamespace(delete_scene_object=self.hook(
            "delete_scene_object", {"self": env, "original_delete": original_delete}))
        env.close()
        self.assertEqual(calls, ["rigid0", "rigid1", "laptop0", "laptop1", "close_stage"])
        env._refresh_tensor_views.assert_not_called()
        self.assertFalse(env._topology_dirty)
        subscription.unsubscribe.assert_called_once()
        self.assertIsNone(env._startup_subscription)

    def test_close_does_not_weaken_active_topology_guard(self):
        env = SimpleNamespace(_scheduled_closing=False, _topology_dirty=True,
                              _refresh_tensor_views=Mock(side_effect=RuntimeError("running group")))
        original = Mock()
        hook = self.hook("delete_scene_object", {"self": env, "original_delete": original})
        with self.assertRaisesRegex(RuntimeError, "running group"):
            hook("rigid")
        original.assert_not_called()

    def test_layout_rejection_is_indexed_and_unknown_failure_is_not_hidden(self):
        env = SimpleNamespace(num_envs=3, scheduled_layout_rejections={}, success=[True]*3, end_flag=[False]*3)
        handle = lambda **kw: ScheduledRoboDojoMixin._handle_saved_layout_failure(env, **kw)
        self.assertFalse(handle(success=False, unstable_envs=[], invalid_layout_envs=[]))
        self.assertFalse(handle(success=False, unstable_envs=[-1], invalid_layout_envs=[]))
        self.assertTrue(handle(success=False, unstable_envs=[1], invalid_layout_envs=[2]))
        self.assertEqual(env.scheduled_layout_rejections,
                         {1: {"reason": "unstable_layout"}, 2: {"reason": "invalid_saved_layout"}})
        self.assertEqual(env.success, [True, False, False])

    def test_rejected_member_never_records_or_steps_and_peer_keeps_original_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for i in range(2):
                path = Path(directory) / f"layout{i}.json"
                path.write_text(str(i))
                paths.append(path)
            for rejected in ({1: {"reason": "unstable_layout"}},
                             {0: {"reason": "unstable_layout"}, 1: {"reason": "unstable_layout"}}):
                env = SimpleNamespace(
                    seed_manager=SimpleNamespace(seed_info={4: {"scene_layout": paths[0]},
                                                           9: {"scene_layout": paths[1]}}),
                    scheduled_layout_rejections={99: {"reason": "stale"}},
                    initialize_scene_state=Mock(),
                )
                group = ScheduledRoboDojoRuntime.__new__(ScheduledRoboDojoRuntime)
                group.env, group.num_envs, group._closed = env, 2, False
                group.started = False
                group.contexts, group.recorders = [], []
                for i in range(2):
                    context = SimpleNamespace(
                        env_index=i, runtime=SimpleNamespace(_prepared_tick=None, safe_hold=Mock()),
                        action_adapter=SimpleNamespace(reset=Mock()), gate=SimpleNamespace(stop=Mock()),
                        reset=Mock(return_value=SimpleNamespace(to_dict=lambda: {})), generation=1,
                    )
                    group.contexts.append(context)
                    group.recorders.append(SimpleNamespace(abort=Mock(), start=Mock()))

                def reset(**kwargs):
                    self.assertEqual(kwargs["seed"], [4, 9])
                    self.assertEqual(env.scheduled_layout_rejections, {})
                    env.scheduled_layout_rejections.update(rejected)

                group.task = SimpleNamespace(reset=reset)
                result = group.prepare([4, 9], recording_directories=["a", "b"], generation=1)
                self.assertEqual(group.active_envs, tuple(i for i in range(2) if i not in rejected))
                for i, member in enumerate(result["environments"]):
                    self.assertEqual(member["active"], i not in rejected)
                    self.assertEqual("skipped_layout" in member, i in rejected)
                    if i in rejected:
                        group.recorders[i].start.assert_not_called()
                        group.contexts[i].gate.stop.assert_called_once_with("inactive_trial_slot")
                    else:
                        group.recorders[i].start.assert_called_once_with("a")


if __name__ == "__main__":
    unittest.main()
