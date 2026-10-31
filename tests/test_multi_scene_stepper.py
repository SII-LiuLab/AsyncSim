"""Independent physical boundaries, streams, handoffs and native actions."""

import ast
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from async_runtime.adapters.native_eef import NativeJointActionAdapter
from async_runtime.adapters.physics_scene_adapter import PhysicsSceneAdapter
from async_runtime.env_context import EnvContext
from async_runtime.env_execution_gate import GateState, RequestIdentity
from async_runtime.env_request_scheduler import EnvRequest, EnvRequestScheduler
from async_runtime.episode import AsyncEpisodeRuntime
from tests.native_control_fixture import native_fixture


def contexts(n=2):
    result = []
    for i in range(n):
        runtime = AsyncEpisodeRuntime()
        runtime.register_stream("state", 250, lambda stream, ts, i=i: [i, ts], capacity=100)
        context = EnvContext(i, f"/World/scene{i}", i + 10, runtime)
        context.reset(episode_id=f"ep{i}")
        result.append(context)
    return result


class SceneStepperTests(unittest.TestCase):
    def test_native_render_fence_freezes_timeline_and_restores_it_on_error(self):
        from async_runtime.adapters.scheduled_env import ScheduledRoboDojoMixin

        for fail in (False, True):
            calls, auto = [], [True]
            timeline = SimpleNamespace(
                is_auto_updating=lambda: auto[0],
                set_auto_update=lambda value: auto.__setitem__(0, value),
            )
            timeline_module = ModuleType("omni.timeline")
            timeline_module.get_timeline_interface = lambda: timeline
            omni = ModuleType("omni")
            omni.timeline = timeline_module
            sync = ModuleType("env.camera_manager.capture.render_sync")
            sync.zero_delay_active = lambda: True

            def render():
                self.assertFalse(auto[0])
                calls.append("render")
                if fail:
                    raise RuntimeError("renderer failed")

            env = SimpleNamespace(
                scene_physics=SimpleNamespace(assert_disabled=lambda: calls.append("disabled")),
                _scheduled_backend=SimpleNamespace(sim=SimpleNamespace(render=render)),
            )
            modules = {name: ModuleType(name) for name in ("env", "env.camera_manager", "env.camera_manager.capture")}
            modules.update({"omni": omni, "omni.timeline": timeline_module, sync.__name__: sync})
            with self.subTest(fail=fail), patch.dict(sys.modules, modules):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "renderer failed"):
                        ScheduledRoboDojoMixin._render_without_physics(env)
                else:
                    ScheduledRoboDojoMixin._render_without_physics(env)
            self.assertEqual(calls, ["disabled", "render"])
            self.assertTrue(auto[0])

    def stepper(self, ctx=None, **kwargs):
        from async_runtime.multi_scene_stepper import MultiSceneStepper

        ctx = contexts() if ctx is None else ctx
        calls = []
        simulation = SimpleNamespace(
            simulate_scene=lambda *args: calls.append(("simulate", args)),
            fetch_results_scene=lambda *args: calls.append(("fetch", args)),
        )
        physx = SimpleNamespace(update_transformations_scene=lambda *args: calls.append(("usd", args)))
        physics = PhysicsSceneAdapter([c.scene_id for c in ctx], simulation, physx)
        kwargs.setdefault("wall_clock", lambda: 0.0)
        return ctx, MultiSceneStepper(ctx, physics, **kwargs), calls

    def test_freeze_preserves_clock_streams_and_order(self):
        ctx, owner, calls = self.stepper()
        owner.tick()
        identity = RequestIdentity(1, "ep1", 1, "request1")
        ctx[1].gate.begin(identity, 0)
        for _ in range(5):
            owner.tick()
        self.assertEqual([c.physics_step_id for c in ctx], [6, 1])
        self.assertEqual(ctx[1].sim_ts, 0.004)
        self.assertEqual(ctx[1].runtime.get_latest("state").seq, 1)
        self.assertEqual([entry[0] for entry in calls[:3]], ["simulate", "fetch", "usd"])
        self.assertTrue(ctx[1].gate.forwarded(identity, 0.1))
        owner.tick()
        self.assertEqual(ctx[1].physics_step_id, 2)
        self.assertEqual(ctx[1].runtime.get_latest("state").seq, 2)

    def test_pacing_no_catchup_on_resume(self):
        wall = [100.0]
        ctx, owner, calls = self.stepper(realtime=True, wall_clock=lambda: wall[0])
        owner.tick()
        owner.tick()
        self.assertEqual([c.physics_step_id for c in ctx], [1, 1])
        identity = RequestIdentity(1, "ep1", 1, "a")
        ctx[1].gate.begin(identity, wall[0])
        wall[0] += 1
        ctx[1].gate.forwarded(identity, wall[0])
        owner.tick()
        self.assertEqual([c.physics_step_id for c in ctx], [2, 2])
        owner.tick()
        self.assertEqual([c.physics_step_id for c in ctx], [2, 2])

    def test_scene_error_does_not_stop_peer(self):
        ctx, owner, _ = self.stepper()

        def simulate(scene, dt, ts):
            if scene == 10:
                raise RuntimeError("scene failure")

        owner.physics.simulation.simulate_scene = simulate
        owner.tick()
        owner.tick()
        self.assertEqual(ctx[0].gate.state, GateState.FAILED)
        self.assertEqual([c.physics_step_id for c in ctx], [0, 2])
        self.assertEqual(ctx[0].sim_ts, 0.0)

    def test_realtime_period_includes_physics_work(self):
        wall = [100.0]
        ctx, owner, _ = self.stepper(realtime=True, wall_clock=lambda: wall[0])

        def simulate(*args):
            wall[0] += 0.001

        owner.physics.step = simulate
        owner.tick()
        self.assertAlmostEqual(ctx[0].next_wall_tick, 100.004)
        self.assertAlmostEqual(ctx[1].next_wall_tick, 100.005)

    def test_phases_match_legacy_tick(self):
        logs = [[], []]
        runtimes = [AsyncEpisodeRuntime(), AsyncEpisodeRuntime()]
        for runtime, log in zip(runtimes, logs):
            runtime.register_stream("state", 250, lambda s, t, log=log: log.append((s, t)))
            runtime.reset(episode_id="same")
        for _ in range(5):
            runtimes[0].tick()
            runtimes[1].prepare_tick()
            runtimes[1].complete_tick()
        self.assertEqual(logs[0], logs[1])
        self.assertEqual(runtimes[0].clock.now(), runtimes[1].clock.now())
        with self.assertRaises(RuntimeError):
            runtimes[1].complete_tick()


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.ctx = contexts()
        self.scheduler = EnvRequestScheduler(self.ctx, max_batch_size=2, max_wait_s=0.01)

    def request(self, index=0, name="same", wall=0):
        context = self.ctx[index]
        return EnvRequest(
            RequestIdentity(index, context.runtime.episode_id, context.generation, name), {"state": [index]}, wall
        )

    def test_partial_batch_and_send_result_are_distinct(self):
        request = self.request()
        self.scheduler.enqueue(request)
        self.assertIsNone(self.scheduler.take_batch(0.005))
        batch = self.scheduler.take_batch(0.02)
        self.assertFalse(self.ctx[0].gate.runnable)
        with self.assertRaises(RuntimeError):
            self.scheduler.resolve(batch.batch_id, ["action"])
        self.scheduler.mark_forwarded(batch.batch_id, 0.03)
        self.assertTrue(self.ctx[0].gate.runnable)
        self.assertEqual(self.scheduler.resolve(batch.batch_id, ["action"]), {request.identity: "action"})

    def test_same_ids_are_env_bound_and_preserve_order(self):
        requests = [self.request(1), self.request(0)]
        for request in requests:
            self.scheduler.enqueue(request)
        batch = self.scheduler.take_batch(0)
        self.assertEqual(batch.members, tuple(requests))
        self.scheduler.mark_forwarded(batch.batch_id, 1)
        result = self.scheduler.resolve(batch.batch_id, ["one", "zero"])
        self.assertEqual(result[requests[0].identity], "one")
        self.assertEqual(result[requests[1].identity], "zero")

    def test_backpressure_and_dedupe(self):
        request = self.request()
        self.assertEqual(self.scheduler.enqueue(request), "queued")
        self.assertEqual(self.scheduler.enqueue(request), "duplicate")
        with self.assertRaises(RuntimeError):
            self.scheduler.enqueue(self.request(name="other"))
        self.ctx[1].runtime.prepare_tick(defer_clock=True)
        with self.assertRaisesRegex(RuntimeError, "scene boundary"):
            self.scheduler.enqueue(self.request(1))
        self.assertTrue(self.ctx[1].gate.runnable)
        self.ctx[1].runtime.complete_tick()

    def test_timeout_and_old_ack_cannot_unlock(self):
        self.scheduler.enqueue(self.request())
        batch = self.scheduler.take_batch(1)
        self.scheduler.mark_forwarded(batch.batch_id, 11)
        self.assertEqual(self.ctx[0].gate.state, GateState.FAILED)
        self.assertEqual(self.scheduler.resolve(batch.batch_id, ["late"]), {})

    def test_old_generation_ignored(self):
        self.scheduler.enqueue(self.request())
        batch = self.scheduler.take_batch(1)
        self.ctx[0].reset(episode_id="ep0")
        self.assertEqual(self.scheduler.mark_forwarded(batch.batch_id, 2), ())
        self.assertEqual(self.scheduler.resolve(batch.batch_id, ["late"]), {})
        self.assertTrue(self.ctx[0].gate.runnable)


class NativeSceneTests(unittest.TestCase):
    def test_existing_nonblocking_converter_matches_actual_evalenv_planning(self):
        import numpy as np

        from async_server.robodojo import _env_index, _interpolate_position

        source = Path(__file__).resolve().parents[1] / "async_server/robodojo.py"
        tree = ast.parse(source.read_text())
        original_class = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "AsyncRoboDojoEnv")
        names = {
            "convert_policy_action",
            "_validate_policy_action",
            "_policy_action_type",
            "_gripper_position",
            "_interpolate_control",
        }
        nodes = [n for n in original_class.body if isinstance(n, ast.FunctionDef) and n.name in names]
        compiled_class = ast.ClassDef(name="Converter", bases=[], keywords=[], body=nodes, decorator_list=[])
        namespace = {
            "Any": object,
            "Mapping": dict,
            "deepcopy": deepcopy,
            "_env_index": _env_index,
            "_interpolate_position": _interpolate_position,
        }
        module = ast.fix_missing_locations(ast.Module(body=[compiled_class], type_ignores=[]))
        exec(compile(module, str(source), "exec"), namespace)
        Env, _ = native_fixture()
        Converter = type("ConverterEnv", (namespace["Converter"], Env), {})
        for action_space in ("joint", "eef"):
            actual, expected = Converter(), Env()
            action = {}
            for side in ("left", "right"):
                action[f"{side}_ee_joint_state"] = [0.5]
                key = f"{side}_arm_joint_state" if action_space == "joint" else f"{side}_ee_pose"
                action[key] = [0.1] * (6 if action_space == "joint" else 7)
            saved = []

            class Captured(Exception):
                pass

            def capture(indices, plans):
                saved.extend(deepcopy(plans[0]))
                raise Captured

            expected.robot_manager.control_manager.push = capture
            with redirect_stdout(io.StringIO()), self.assertRaises(Captured):
                expected.take_action(deepcopy(action))
            plans = actual.convert_policy_action(deepcopy(action), 0)
            self.assertEqual(len(plans), len(saved))
            for found, reference in zip(plans, saved):
                self.assertEqual(set(found), set(reference))
                for key in reference:
                    np.testing.assert_array_equal(found[key]["position"], reference[key]["position"])

    def test_peer_queue_and_atomic_completion_survive_handoff(self):
        from async_runtime.canonical_command import CanonicalCommand

        Env, MetaControl = native_fixture()
        env = Env()
        env.num_envs = 2
        env.take_action_cnt = [0, 0]
        env.end_flag = [False, False]
        manager = env.robot_manager
        manager.num_envs = 2
        manager.control_manager = type(manager.control_manager)(2, manager)
        manager.get_joint = lambda robot, env_idx_list: {i: [i * 0.1] * 6 for i in env_idx_list}
        manager.get_end_effector_real_val = lambda robot, env_idx_list: {i: [0.0, 0.0] for i in env_idx_list}
        applied = [[], []]

        def control_robot(*, meta_control_list):
            for i, control in enumerate(meta_control_list):
                if control:
                    applied[i].append(deepcopy(control.get_action(manager, i)))

        manager.control_robot = control_robot
        mapper = SimpleNamespace(group_dims={"left_arm": 7, "right_arm": 7})
        ctx = contexts()
        for i in range(2):
            adapter = NativeJointActionAdapter(
                env, env_idx_list=[i], canonical_mapper=mapper, meta_control_factory=MetaControl
            )
            # Binding happens outside an episode, as in the real group builder.
            runtime = AsyncEpisodeRuntime()
            adapter.bind(runtime)
            ctx[i] = EnvContext(i, f"/scene{i}", i + 10, runtime, action_adapter=adapter)
            ctx[i].reset(episode_id=f"ep{i}")
            command = CanonicalCommand.from_dict(
                {
                    "episode_id": f"ep{i}",
                    "command_seq": 1,
                    "plan_id": "same",
                    "issued_sim_ts": 0.0,
                    "apply_after_sim_ts": 0.0,
                    "expires_at_sim_ts": 10.0,
                    "action_space": "joint_position",
                    "groups": {"left_arm": [i * 0.2] * 7, "right_arm": [i * 0.2] * 7},
                }
            )
            runtime.submit_command(command)
        _, owner, _ = SceneStepperTests().stepper(ctx)
        with redirect_stdout(io.StringIO()):
            owner.tick()
        identity = RequestIdentity(1, "ep1", 1, "pause")
        ctx[1].gate.begin(identity, 0)
        peer_queue = manager.control_manager.control_queue[1].control_seq.qsize()
        for _ in range(9):
            owner.tick()
        self.assertEqual(manager.control_manager.control_queue[1].control_seq.qsize(), peer_queue)
        self.assertTrue(ctx[0].action_adapter.ready_for_command())
        self.assertFalse(ctx[1].action_adapter.ready_for_command())
        self.assertEqual([c.action_adapter.native_ticks for c in ctx], [10, 1])
        ctx[1].gate.forwarded(identity, 1)
        for _ in range(9):
            owner.tick()
        self.assertEqual(ctx[1].action_adapter.native_ticks, 10)
        self.assertTrue(ctx[1].action_adapter.ready_for_command())
        self.assertNotEqual(applied[0][0], applied[1][0])


if __name__ == "__main__":
    unittest.main()
