"""Native interpolation parity and normal asynchronous runtime motor contracts."""

import ast
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from async_benchmark import load_profile
from async_benchmark.robodojo_runtime import build_robodojo_runtime
from async_runtime.adapters.action_adapter import ActionAdapter
from async_runtime.adapters.motor_joint_mapper import (
    MotorJointMapper, motor_control_config, physical_motor_control_factory,
)
from async_runtime.canonical_command import CanonicalCommand
from async_runtime.episode import AsyncEpisodeRuntime
from manimux.cli import load_config
from manimux.policies import PolicyCapabilities
from manimux.policy_adapter import build_policy_adapter
from manimux.policy_adapter.robodojo_compat import RoboDojoCompatibleDecoder
from manimux.runtime.asyncsim import AsyncSimRuntime
from manimux.runtime.motor_control import RoboDojoMotorController
from manimux.runtime.motor_ik import MotorIKClient, decode_job, limit_grippers, validate_motor_config
from manimux.types import ActionContext, ActionHorizon, InferenceResponse, RobotState
from tests import test_canonical_robodojo as canonical_tests
from tests.test_canonical_robodojo import make_env
from tests.test_manimux_control_timing import WallClock
from tests.test_robodojo_adapters import FakeMetaControl

EXPERIMENT = ROOT / "manimux/manimux/configs/experiments/asyncsim/robodojo_openwam_insert_key_motor.yaml"
LOCAL = ROOT / "manimux/manimux/configs/local/asyncsim_openwam.example.yaml"
PROFILE = ROOT / "async_config/profiles/manimux_motor_zero_delay.yml"


FAKE_IK_WORKER = """
import os
import sys
from multiprocessing.connection import Client

with Client(sys.argv[1], family="AF_UNIX",
            authkey=bytes.fromhex(os.environ["MANIMUX_MOTOR_IK_KEY"])) as connection:
    config = connection.recv()
    if config.get("fail_initialization"):
        connection.send({"ready": False, "error": "initialization failed"})
    else:
        connection.send({"ready": True, "pid": os.getpid()})
        try:
            while True:
                job = connection.recv()
                connection.send({**job, "worker_pid": os.getpid()})
        except EOFError:
            pass
"""


@contextmanager
def fake_ik_processes():
    processes = []
    real_popen = subprocess.Popen

    def start(args, **kwargs):
        process = real_popen([sys.executable, "-u", "-c", FAKE_IK_WORKER, args[-1]], **kwargs)
        processes.append(process)
        return process

    with patch("manimux.runtime.motor_ik.subprocess.Popen", side_effect=start):
        try:
            yield processes
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)


def robots():
    return [{"robot_name": side + "_x5", "prefix": side,
             "arm": side + "_arm_joint_state", "grip": side + "_ee_joint_state",
             "joint_names": [f"joint{i}" for i in range(1, 7)],
             "yml_path": "robot.yml", "base_pose": [0., 0., .765, 1., 0., 0., 0.],
             "scale": [-.01, .044], "sign": 1, "mimic": ["joint8", -1., .003]}
            for side in ("left", "right")]


def settings():
    return {"worker_python": sys.executable, "robots": robots()}


class Solver:
    def __init__(self):
        self.seeds = []
        self.fail = False

    def solve(self, measured, target, base):
        self.seeds.append(deepcopy(measured))
        return {"status": "Fail"} if self.fail else {
            "status": "Success", "joint_value": np.arange(6) * .1 + .2,
        }


def decoder():
    specs = robots()
    solvers = {spec["robot_name"]: Solver() for spec in specs}
    return RoboDojoCompatibleDecoder(specs, 10, solvers=solvers), solvers


def measured():
    return {side + "_arm": [0.] * 6 + [.01, -.007] for side in ("left", "right")}


def source(plan="plan", request=1, start=0, steps=32):
    return ActionHorizon(start, 40_000_000, plan,
                         {name: np.tile([.1, .2, .3, 1., 0., 0., 0., .8], (steps, 1))
                          for name in measured()})


class Planner:
    def __init__(self):
        self.decoder, self.solvers = decoder()
        self.pending = None
        self.jobs = []
        self.ready = True
        self.closed = False

    def start(self):
        pass

    def submit(self, job):
        if self.pending is not None:
            raise AssertionError("overlapping IK requests")
        self.jobs.append(deepcopy(job))
        self.pending = deepcopy(job)

    def poll(self):
        if not self.ready or self.pending is None:
            return None
        job, self.pending = self.pending, None
        return decode_job(self.decoder, robots(), job)

    def close(self):
        self.closed = True


class NativeParityTests(unittest.TestCase):
    def test_every_interpolation_target_matches_real_robodojo_method(self):
        tree = ast.parse((ROOT / "RoboDojo/src/eval_client/eval_env.py").read_text())
        method = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.FunctionDef) and node.name == "process_control_info")
        namespace = {"np": np, "deepcopy": deepcopy}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "native-interpolation", "exec"), namespace)
        own, solvers = decoder()
        state = measured()
        for sign in (1, -1):
            for spec in own.robots:
                spec["sign"] = sign
            action = {spec["prefix"] + "_ee_pose": [.1, .2, .3, 1., 0., 0., 0.] for spec in own.robots}
            action.update({spec["grip"]: [.8] for spec in own.robots})
            states = {spec["arm"]: state[spec["prefix"] + "_arm"][:6] for spec in own.robots}
            states.update({spec["grip"]: state[spec["prefix"] + "_arm"][6:] for spec in own.robots})
            sequence, _ = own.decode(action, states)
            native_robots = [SimpleNamespace(type="target", arm_name=spec["arm"], gripper_name=spec["grip"],
                                            ee_type="gripper", gripper_scale=spec["scale"],
                                            gripper_move={"mimic": spec["mimic"]}) for spec in own.robots]
            manager = SimpleNamespace(robot_list=native_robots, process_name=lambda name: name,
                get_joint=lambda robot, env_idx_list: {0: states[robot.arm_name]},
                get_end_effector_real_val=lambda robot, env_idx_list: {0: states[robot.gripper_name]})
            env = SimpleNamespace(robot_manager=manager, obs_manager=SimpleNamespace(collect_interval=10))
            # The last point is the same un-interpolated target passed to native interpolation.
            expected = namespace["process_control_info"](env, sequence[-1], 0)
            for actual, native in zip(sequence, expected, strict=True):
                for key in actual:
                    np.testing.assert_array_equal(actual[key]["position"], native[key]["position"])
            for solver in solvers.values():
                np.testing.assert_array_equal(solver.seeds[-1], [0.] * 6)

    def test_failed_ik_holds_previous_arm_but_updates_gripper(self):
        own, solvers = decoder()
        solvers["left_x5"].fail = True
        job = {"plan_id": "p", "source_index": 0, "measured": measured(),
               "held": {name: [.7] * 6 + [.01, -.007] for name in measured()},
               "groups": {name: rows[0].tolist() for name, rows in source().groups.items()}}
        result = decode_job(own, robots(), job)
        for point in result["sequence"]:
            self.assertEqual(point["left_arm"][:6], [.7] * 6)
        self.assertNotEqual(result["sequence"][0]["left_arm"][6], .01)

    def test_invalid_metadata_and_mimic_are_rejected(self):
        for field, value in (("mimic", ["joint8"]), ("scale", [.04, -.01]),
                             ("joint_names", ["joint1"]), ("sign", 0)):
            config = settings()
            config["robots"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_motor_config(config)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "motor.json"
        self.path.write_text(json.dumps(settings()))
        self.config = load_config(EXPERIMENT, local=LOCAL)
        self.config["robot"]["options"]["motor_control_config"] = str(self.path)
        self.planner = Planner()
        self.control = RoboDojoMotorController(self.config, planner=self.planner)
        self.state = RobotState(measured(), 0, 1)
        self.held = self.state.groups

    def test_nonblocking_ik_and_simulation_time_selection(self):
        first = self.control.sample(0, self.state, source(), self.held)
        np.testing.assert_array_equal(first.groups["left_arm"], self.state.groups["left_arm"])
        second = self.control.sample(4_000_000, self.state, source(), first.groups)
        self.assertEqual(self.control.samples[-1]["interpolation_tick"], 1)
        expected = limit_grippers(self.control.current["sequence"][1], measured(), robots())
        np.testing.assert_array_equal(second.groups["left_arm"], expected["left_arm"])
        fresh = RobotState({name: [.3] * 6 + [.02, -.017] for name in measured()}, 40_000_000, 2)
        self.control.sample(40_000_000, fresh, source(), second.groups)
        self.assertEqual(self.planner.jobs[-1]["measured"]["left_arm"][:6], [.3] * 6)
        self.control.sample(56_000_000, fresh, source(), second.groups)
        self.assertEqual(self.control.samples[-1]["interpolation_tick"], 4)

    def test_same_plan_rows_use_env_bound_identity_and_measured_seed(self):
        peer_planner = Planner()
        peer = RoboDojoMotorController(self.config, planner=peer_planner)
        self.control.bind_identity(0, "ep0", 1, cuda_visible_devices="2")
        peer.bind_identity(1, "ep1", 1, cuda_visible_devices="3")
        peer_state = RobotState({name: [.3] * 6 + [.02, -.017] for name in measured()}, 0, 1)
        self.control.sample(0, self.state, source("same"), self.held)
        peer.sample(0, peer_state, source("same"), peer_state.groups)
        self.assertEqual(self.planner.jobs[0]["identity"]["env_index"], 0)
        self.assertEqual(peer_planner.jobs[0]["identity"]["env_index"], 1)
        self.assertNotEqual(self.planner.jobs[0]["measured"], peer_planner.jobs[0]["measured"])
        self.assertEqual(self.control.config["cuda_visible_devices"], "2")
        self.assertEqual(peer.config["cuda_visible_devices"], "3")

    def test_reset_discards_old_ik_even_with_same_plan_and_row(self):
        self.control.bind_identity(0, "ep", 1)
        self.control.sample(0, self.state, source("same"), self.held)
        old = decode_job(self.planner.decoder, robots(), deepcopy(self.planner.jobs[0]))
        self.control.reset()
        self.planner.pending = None
        self.control.sample(0, self.state, source("same"), self.held)
        fresh = decode_job(self.planner.decoder, robots(), deepcopy(self.planner.jobs[-1]))
        self.assertNotEqual(old["identity"], fresh["identity"])
        with patch.object(self.planner, "poll", side_effect=[old, fresh]):
            self.control.sample(4_000_000, self.state, source("same"), self.held)
            self.assertIsNone(self.control.current)
            self.assertEqual(self.control.events[-1]["kind"], "stale_ik_discarded")
            self.control.sample(8_000_000, self.state, source("same"), self.held)
        self.assertEqual(self.control.current["identity"], fresh["identity"])

    def test_late_results_and_previous_plan_are_never_executed(self):
        self.planner.ready = False
        self.control.sample(0, self.state, source(), self.held)
        self.planner.ready = True
        result = self.control.sample(44_000_000, self.state, source("new", start=40_000_000), self.held)
        self.assertIsNone(self.control.current)
        self.assertEqual(self.control.events[-1]["kind"], "late_ik_discarded")
        self.assertEqual(self.planner.jobs[-1]["plan_id"], "new")
        np.testing.assert_array_equal(result.groups["left_arm"], self.held["left_arm"])

    def test_gripper_limiting_and_mimic_are_applied_once(self):
        target = {name: [0.] * 6 + [.044, 999.] for name in measured()}
        limited = limit_grippers(target, measured(), robots())
        for point in limited.values():
            self.assertAlmostEqual(point[6], .01 + .2 * .054)
            self.assertAlmostEqual(point[7], -point[6] + .003)

    def test_adapter_preserves_eef_chunk_and_uses_no_chunk_ik(self):
        adapter = build_policy_adapter(self.config["robot"], self.config["policy"])
        raw = {"format": "pose", "actions": source().groups}
        chunk = adapter.decode_action(raw, ActionContext(1, 0, 100))
        self.assertEqual(chunk.action_space, "eef_pose")
        self.assertEqual(chunk.dt_ns, 40_000_000)
        self.assertIsNone(adapter.kinematics)
        np.testing.assert_array_equal(chunk.groups["left_arm"], raw["actions"]["left_arm"])

    def test_incompatible_frequencies_and_blending_fail_before_start(self):
        for section, key, value in (("robot", "control_hz", 25),
                                    ("inference", "blend_policy_steps", 1),
                                    ("inference", "inference_schedule", "multi_inflight")):
            config = deepcopy(self.config)
            config[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                RoboDojoMotorController(config, planner=self.planner)

    def test_startup_worker_crash_is_reported_and_resources_are_closed(self):
        config = settings()
        config["worker_python"] = "/bin/false"
        config["startup_timeout_s"] = .1
        client = MotorIKClient(config, Path(self.temp.name) / "ik.log")
        processes = []
        real_popen = subprocess.Popen

        def start(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            processes.append(process)
            return process

        try:
            with patch("manimux.runtime.motor_ik.subprocess.Popen", side_effect=start), \
                    self.assertRaisesRegex(RuntimeError, "during startup"):
                client.start()
            self.assertIsNone(client.process)
            self.assertIsNone(client.connection)
        finally:
            client.close()
        self.assertEqual(len(processes), 1)
        self.assertIsNotNone(processes[0].poll())


class MotorIKLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        config = settings()
        config["startup_timeout_s"] = 5
        self.client = MotorIKClient(config, Path(self.temp.name) / "ik.log")
        self.addCleanup(self.client.close)

    def assert_closed(self):
        for name in ("process", "connection", "folder", "listener", "log", "pid"):
            self.assertIsNone(getattr(self.client, name), name)

    def test_close_before_start_and_repeated_close_are_safe(self):
        self.client.close()
        self.client.close()
        self.assert_closed()

    def test_restart_uses_fresh_worker_connection_and_no_old_responses(self):
        with fake_ik_processes() as processes:
            for cycle in range(3):
                self.client.start()
                connection, log = self.client.connection, self.client.log
                folder = Path(self.client.folder.name)
                response = self.client.decode({"cycle": cycle}, timeout=5)
                self.assertEqual(response, {"cycle": cycle, "worker_pid": processes[-1].pid})
                self.client.submit({"unread_response": cycle})
                self.client.close()
                self.assert_closed()
                self.assertTrue(connection.closed)
                self.assertTrue(log.closed)
                self.assertFalse(folder.exists())
                self.assertIsNotNone(processes[-1].poll())
                with patch("manimux.runtime.motor_ik.os.killpg") as kill:
                    self.client.close()
                    kill.assert_not_called()
            self.assertEqual(len(processes), 3)

    def test_duplicate_start_preserves_the_running_worker(self):
        with fake_ik_processes() as processes:
            self.client.start()
            connection, process = self.client.connection, self.client.process
            with self.assertRaisesRegex(RuntimeError, "already started"):
                self.client.start()
            self.assertEqual(len(processes), 1)
            self.assertIs(self.client.connection, connection)
            self.assertIs(self.client.process, process)
            self.assertEqual(self.client.decode({"cycle": 1}, timeout=5)["cycle"], 1)
            self.client.close()

    def test_process_creation_failure_cleans_up_and_allows_retry(self):
        with patch("manimux.runtime.motor_ik.subprocess.Popen", side_effect=FileNotFoundError("missing Python")):
            with self.assertRaisesRegex(FileNotFoundError, "missing Python"):
                self.client.start()
        self.assert_closed()
        with fake_ik_processes():
            self.client.start()
            self.assertEqual(self.client.decode({"retry": True}, timeout=5)["retry"], True)
            self.client.close()

    def test_initialization_failure_reaps_worker_and_allows_retry(self):
        self.client.config["fail_initialization"] = True
        with fake_ik_processes() as processes:
            with self.assertRaisesRegex(RuntimeError, "initialization failed"):
                self.client.start()
            self.assert_closed()
            self.assertIsNotNone(processes[0].poll())
            self.client.config.pop("fail_initialization")
            self.client.start()
            self.assertEqual(self.client.decode({"retry": True}, timeout=5)["retry"], True)
            self.client.close()


class MotorSimulatorTests(unittest.TestCase):
    def test_bundle_registers_physical_state_and_preserves_40ms_scoring(self):
        env, _ = canonical_tests.CanonicalRoboDojoTests().make_bundle(step_limit=2, success_after=None)
        manager = env.robot_manager
        manager.process_name = lambda name: name + "_joint_state"
        original = env.obs_manager.get_obs
        def observation(env_idx_list=None):
            values = original(env_idx_list)
            for value in values.values():
                value["instruction"] = "insert key"
            return values
        env.obs_manager.get_obs = observation
        bundle = build_robodojo_runtime(env, load_profile(PROFILE), control_chain="motor",
                                       meta_control_factory=FakeMetaControl)
        bundle.runtime.reset()
        for _ in range(20):
            bundle.runtime.tick()
        self.assertEqual(bundle.runtime.command_group_dims, dict.fromkeys(measured(), 8))
        packet = bundle.runtime.read_snapshot(("proprio.motor_joint_state",))["packets"][
            "proprio.motor_joint_state"]["packet"]
        self.assertEqual(packet["payload"][0]["left_arm"], [0.] * 6 + [-.01, -.01])
        self.assertEqual(env.take_action_cnt, [2])
        self.assertAlmostEqual(bundle.runtime.clock.now(), .08)

    def test_robot_metadata_is_exported_without_importing_client_solver(self):
        env = make_env()
        env.robot_manager.process_name = lambda name: name + "_joint_state"
        for robot in env.robot_manager.robot_list:
            robot.robot_name = robot.arm_name + "_x5"
            robot.arm_joints_name = [f"joint{i}" for i in range(1, 7)]
            robot.curobo_yml_path = "/assets/x5/curobo.yml"
            robot.entity_origin_pose = [0., 0., .765, 1., 0., 0., 0.]
            robot.gripper_move["mimic"] = ["joint8", 1., 0.]
        value = motor_control_config(env.robot_manager, sys.executable)
        self.assertEqual(len(value["robots"]), 2)
        self.assertEqual(validate_motor_config(value), value)

    def test_physical_targets_do_not_reenter_native_gripper_processing(self):
        env = make_env()
        manager = env.robot_manager
        manager.process_name = lambda name: name + "_joint_state"
        manager.get_robot_obs_name = lambda: [side + part + "_joint_state"
            for side in ("left", "right") for part in ("_arm", "_ee")]
        class Base:
            def __init__(self, info):
                self.control_info_dict = info
        physical = physical_motor_control_factory(Base)
        prev = []
        manager.control_manager.update_prev_control = lambda index, control: prev.append(control.get_action(manager, index))
        manager.control_robot = lambda meta_control_list: None
        adapter = ActionAdapter(env, canonical_mapper=MotorJointMapper(manager),
                                meta_control_factory=physical, direct_motor_targets=True)
        cmd = CanonicalCommand("e", 1, 0, 0, 35, "p", "joint_position", measured())
        with patch.object(manager.control_manager, "update_current_missing_ctrl_info",
                          side_effect=AssertionError("native processing invoked")):
            adapter.apply_command(cmd)
            adapter.advance(.004, .004)
        self.assertEqual(env.physics_steps, 1)
        self.assertEqual(prev[0]["left_ee_joint_state"]["position"], [.01, -.007])

    def test_physical_meta_control_keeps_missing_robot_channels(self):
        class Base:
            def __init__(self, info):
                self.control_info_dict = info
        manager = SimpleNamespace(get_robot_obs_name=lambda: ["left_arm_joint_state", "support_joint_state"])
        control = physical_motor_control_factory(Base)({"left_arm_joint_state": {"position": [.1] * 6}})
        self.assertIsNone(control.get_action(manager, 0)["support_joint_state"])


class CampaignClient:
    def __init__(self, clock):
        self.clock = clock
        self.episode_id = None
        self.commands = []
        self.episode = AsyncEpisodeRuntime(physics_dt=.004)
        self.episode.set_command_handlers(dict.fromkeys(measured(), 8), lambda cmd: None)
        self.episode.set_physics_handler(lambda ts, dt: None)
        self.episode.set_result_provider(lambda: {"success_rate": 0., "score": 0.})
        self.episode.register_stream("proprio.motor_joint_state", 250, lambda stream, ts: {0: measured()})
        self.episode.register_stream("proprio.joint_state", 250, lambda stream, ts: {0: {
            **{side + "_arm_joint_state": [0.] * 6 for side in ("left", "right")},
            **{side + "_ee_joint_state": [.4] for side in ("left", "right")}}})
        self.episode.register_stream("proprio.ee_pose", 250, lambda stream, ts: {0: {
            side + "_ee_pose": [.1, .2, .3, 1., 0., 0., 0.] for side in ("left", "right")}})
        for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            self.episode.register_stream("camera." + camera + ".rgb", 25,
                lambda stream, ts: {0: np.zeros((2, 3, 3), dtype=np.uint8)})
        self.episode.register_stream("language.instruction", 25, lambda stream, ts: {0: "insert key"})

    def advance(self):
        if self.episode_id is not None:
            self.episode.tick()
            self.clock.time_ns += 4_000_000

    def connect(self): pass
    def subscribe(self, streams): pass

    def close(self):
        # Client disconnect holds an episode; only the simulator owns teardown.
        if self.episode_id is not None:
            self.episode.safe_hold()
        self.episode_id = None

    def metrics(self): return self.episode.metrics()
    def result(self): return self.episode.result()

    def reset(self, **kwargs):
        info = self.episode.reset(**kwargs)
        self.episode_id = info.episode_id
        return info.to_dict()

    def health(self):
        self.advance()
        return {"canonical_group_dims": self.episode.command_group_dims,
                "episode": None if self.episode_id is None else self.episode.info().to_dict()}

    def read_snapshot(self, streams):
        self.advance()
        return self.episode.read_snapshot(tuple(streams))

    def submit_command(self, command):
        self.commands.append(deepcopy(command))
        return self.episode.submit_command(CanonicalCommand.from_dict(command))


class PolicyWorker:
    def __init__(self, client, clock, identity):
        self.client, self.clock = client, clock
        self.capabilities = PolicyCapabilities(backend_metadata=identity)
        self.pending = None
        self.submitted = []
        self.finished = []
        self.is_alive = False

    def start(self): self.is_alive = True
    def close(self): self.is_alive = False

    def submit_latest(self, request):
        if self.pending is not None:
            raise AssertionError("overlapping serial model requests")
        self.pending, self.delay = request, 3
        self.submitted.append(self.client.episode.clock.now())
        for group in request.observation.state.groups.values():
            assert len(group) == 7 and group[-1] == .4

    def poll(self):
        if self.pending is None:
            return None
        self.delay -= 1
        if self.delay > 0:
            return None
        request, self.pending = self.pending, None
        self.finished.append(self.client.episode.clock.now())
        return InferenceResponse(request.session_id, request.request_seq, self.clock.now_ns(), 10.,
            {"format": "pose", "actions": source().groups}, observation_time_ns=request.observation_time_ns)


class RuntimeIntegrationTests(unittest.TestCase):
    setUp = ControllerTests.setUp

    def test_same_runtime_can_restart_with_a_real_ik_worker(self):
        clock = WallClock()
        client = CampaignClient(clock)
        runtime = AsyncSimRuntime(self.config, client=client, clock=clock)
        self.addCleanup(runtime.close)
        with fake_ik_processes() as processes:
            for _ in range(2):
                runtime.start(recording_directory=self.temp.name)
                self.assertEqual(runtime.command_controller.samples, [])
                runtime.step()
                self.assertTrue(runtime.command_controller.samples)
                self.assertEqual(runtime.command_controller.planner.pid, processes[-1].pid)
                runtime.close()
                runtime.close()
                self.assertIsNone(client.episode_id)
                self.assertFalse(client.episode._closed)
                self.assertIsNotNone(processes[-1].poll())
            self.assertEqual(len(processes), 2)

    def test_existing_main_loop_runs_with_unaligned_streams_and_no_pause_api(self):
        clock = WallClock()
        client = CampaignClient(clock)
        worker = PolicyWorker(client, clock, self.config["policy"]["expected_backend"])
        with patch("manimux.runtime.motor_control.MotorIKClient", return_value=self.planner):
            runtime = AsyncSimRuntime(self.config, client=client, clock=clock, worker=worker)
            run = runtime.run_policy(max_steps=200, timeout_s=20)
        self.assertGreaterEqual(run["accepted_plans"], 2)
        self.assertTrue(self.planner.closed)
        self.assertGreater(len(self.planner.jobs), 32)
        self.assertTrue(all(end > start for start, end in zip(worker.submitted, worker.finished)))
        self.assertTrue(any(
            len({selection["capture_ts"] for selection in snapshot["selections"]}) > 1
            for snapshot in run["audit"]["snapshots"]))
        self.assertTrue(run["audit"]["execution_contract"]["physics_during_ik"])
        for command in client.commands:
            self.assertEqual(command["action_space"], "joint_position")
            self.assertTrue(all(len(group) == 8 for group in command["groups"].values()))


if __name__ == "__main__":
    unittest.main()
