"""VPP2 history delivery through the real runtime, worker and upstream WS server."""

import asyncio
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIMUX = ROOT / "manimux"
sys.path.insert(0, str(MANIMUX))

from manimux.cli import load_config  # noqa: E402
from manimux.kinematics.poses import matrix_pose, pose_matrix  # noqa: E402
from manimux.policies.xpolicylab.ws_client import XPolicyLabWsClient, XPolicyLabProtocolError  # noqa: E402
from manimux.policies.xpolicylab.vpp2 import VPP2WsPolicyModel  # noqa: E402
from manimux.policy_adapter import build_policy_adapter  # noqa: E402
from manimux.policy_adapter.base import PolicyAdapter  # noqa: E402
from manimux.runtime.asyncsim import AsyncSimRuntime  # noqa: E402
from manimux.runtime.inference import RequestState, build_inference_strategy  # noqa: E402
from manimux.runtime.safety import RuntimeState  # noqa: E402
from manimux.runtime.scheduling import RequestScheduler  # noqa: E402
from manimux.runtime.timeline import ActionTimeline  # noqa: E402
from manimux.types import (  # noqa: E402
    ActionContext, InferenceResponse,
    ObservationSnapshot, RobotState, SensorFrame,
)

EXPERIMENT = MANIMUX / "manimux/configs/experiments/asyncsim/robodojo_vpp2_insert_tubes.yaml"
LOCAL = MANIMUX / "manimux/configs/local/asyncsim_vpp2.example.yaml"
SERVER_PYTHON = MANIMUX / "XPolicyLab/policy/Pi_05/openpi/.venv/bin/python"


def configuration():
    return load_config(EXPERIMENT, local=LOCAL)


class Fixture:
    def __init__(self, config=None):
        self.config = configuration() if config is None else config
        self.adapter = build_policy_adapter(self.config["robot"], self.config["policy"])
        self.strategy = build_inference_strategy(self.config)
        self.scheduler = RequestScheduler(self.config["inference"])
        self.timeline = ActionTimeline(self.config["robot"]["group_dims"], max_source_steps=24,
                                       action_start_mode="first_step_when_ready", hold_last_step=True)
        self.joints = dict.fromkeys(("left_arm", "right_arm"))
        self.poses = {}
        for name in self.joints:
            self.joints[name] = np.array([.2, .8, -.7, .4, .6, -.2, .5])
            base = pose_matrix(self.config["policy"]["adapter"]["base_poses"][name])
            self.poses[f"{name.removesuffix('_arm')}_ee_pose"] = matrix_pose(
                base @ self.adapter.kinematics.models[name].fk(self.joints[name])
            )

    def snapshot(self, timestamp_s=0., sequence=17):
        frames = {name: SensorFrame(name, np.full((2, 3, 3), index, dtype=np.uint8), 100, 17)
                  for index, name in enumerate(("head", "left_wrist", "right_wrist"))}
        return ObservationSnapshot(RobotState({name: q.copy() for name, q in self.joints.items()},
                                             round(timestamp_s * 1e9), sequence), frames)

    def submission(self, seq=1, snapshot=None, *, now_ns=None, blocked=False, session_id="test"):
        snapshot = self.snapshot(0. if now_ns is None else now_ns / 1e9) if snapshot is None else snapshot
        return self.scheduler.build_submission(
            self.strategy,
            session_id=session_id, request_seq=seq,
            now_ns=snapshot.state.monotonic_ns if now_ns is None else now_ns,
            snapshot=snapshot, adapter=self.adapter, timeline=self.timeline,
            request_state=RequestState(blocked, seq - 1, 10**20), runtime_state=RuntimeState.RUNNING,
        )

    def request(self, seq=1, snapshot=None, **kwargs):
        submission = self.submission(seq, snapshot, **kwargs)
        if submission is None:
            raise RuntimeError("VPP2 history is not ready")
        return self.adapter.prepare_request(submission.request)

    def accept(self, chunk, seq=1, *, now_ns=0):
        result = self.timeline.commit(chunk, now_ns=now_ns, max_plan_age_ns=10**20,
                                      current_command=self.joints, blend_steps=0)
        assert result.accepted
        self.strategy.on_plan_accepted(chunk=chunk, result=result,
                                       response=InferenceResponse("test", seq, now_ns, 0., chunk.groups), now_ns=now_ns)

    def plan(self):
        request = self.request()
        actions = {name: np.tile(np.r_[self.poses[f"{name.removesuffix('_arm')}_ee_pose"], .4], (24, 1))
                   for name in self.joints}
        chunk = self.adapter.decode_action({"format": "pose", "actions": actions},
                                           ActionContext(1, 100, 200, ik_seed=self.snapshot().state))
        self.accept(chunk)
        return request, chunk

    def complete(self, chunk):
        for row in range(24):
            snapshot = self.snapshot(row * .04 + .004, row + 1)
            assert self.submission(2, snapshot, blocked=True) is None
            assert len(self.strategy._completed) == row
            final = self.snapshot((row + 1) * .04, row + 1)
            assert self.submission(2, final, blocked=True) is None
            assert self.submission(2, final, blocked=True) is None
            assert len(self.strategy._completed) == row + 1
        return final


class VPP2ContractTests(unittest.TestCase):
    def test_native_history_is_bounded_deduplicated_and_reconciles_final_read(self):
        fixture = Fixture()
        anchor, chunk = fixture.plan()
        self.assertEqual(len(anchor.observation_history), 1)
        self.assertIsNone(fixture.submission(2))
        final = fixture.complete(chunk)
        refreshed = replace(final, state=replace(final.state, sequence=100, monotonic_ns=964_000_000))
        request = fixture.request(2, refreshed)
        self.assertEqual(len(request.observation_history), 24)
        self.assertEqual(request.observation_history[-1].state.sequence, 100)
        self.assertEqual({sample.frames["head"].sequence for sample in request.observation_history}, {17})
        self.assertEqual({sample.frames["head"].capture_monotonic_ns for sample in request.observation_history}, {100})
        self.assertEqual(len(fixture.strategy._completed), 24, "preparation must not drain unconfirmed delivery")
        self.assertEqual(final.state.groups["left_arm"][-1], .5, "canonical feedback must stay measured")
        self.assertEqual(request.observation.state.groups["left_arm"][-1], .5)
        self.assertEqual(request.observation.model_state["left_ee_joint_state"][0], .4)
        fixture.strategy.reset()
        self.assertFalse(fixture.strategy._completed)
        with self.assertRaisesRegex(RuntimeError, "session"):
            fixture.request(3, final)

    def test_control_periods_ignore_repeated_reads_and_inference_holds(self):
        fixture = Fixture()
        fixture.request()
        for tick in range(20):
            self.assertIsNone(fixture.submission(2, fixture.snapshot(tick * .04)))
        self.assertFalse(fixture.strategy._completed)
        fixture = Fixture()
        fixture.plan()
        for tick in range(9):
            self.assertIsNone(fixture.submission(2, now_ns=tick * 4_000_000))
        self.assertFalse(fixture.strategy._completed)
        fixture.submission(2, now_ns=40_000_000)
        fixture.submission(2, now_ns=40_000_000)
        self.assertEqual(len(fixture.strategy._completed), 1)
        with self.assertRaisesRegex(RuntimeError, "missed.*boundary"):
            fixture.submission(2, now_ns=120_000_000)

    def test_rejected_stateful_request_requires_reset(self):
        fixture = Fixture()
        request = fixture.request()
        with self.assertRaisesRegex(RuntimeError, "cannot be retried"):
            fixture.strategy.on_response_rejected(InferenceResponse("test", 1, 200, 0., None, error="deadline_exceeded"))
        self.assertEqual(fixture.strategy._pending_request, request.request_seq)

    def test_stale_feedback_cannot_fill_a_later_control_period(self):
        fixture = Fixture()
        fixture.plan()
        self.assertIsNone(fixture.submission(2, fixture.snapshot(0.004), now_ns=40_000_000))
        self.assertFalse(fixture.strategy._completed)
        self.assertIsNone(fixture.submission(2, fixture.snapshot(0.04), now_ns=44_000_000))
        self.assertEqual(len(fixture.strategy._completed), 1)

    def test_previous_history_is_retained_until_new_plan_commit(self):
        fixture = Fixture()
        _, chunk = fixture.plan()
        final = fixture.complete(chunk)
        fixture.request(2, final)
        actions = {name: np.tile(np.r_[fixture.poses[f"{name.removesuffix('_arm')}_ee_pose"], .7], (24, 1))
                   for name in fixture.joints}
        next_chunk = fixture.adapter.decode_action({"format": "pose", "actions": actions},
                                                  ActionContext(2, 960_000_000, 1_000_000_000,
                                                                ik_seed=final.state))
        self.assertEqual(len(fixture.strategy._completed), 24)
        fixture.accept(next_chunk, 2, now_ns=1_000_000_000)
        fixture.submission(3, now_ns=1_040_000_000)
        self.assertEqual(len(fixture.strategy._completed), 1)
        self.assertEqual(fixture.strategy._completed[0].model_state["left_ee_joint_state"][0], .7)

    def test_missed_sampling_boundary_cannot_be_backfilled(self):
        for timestamp_ns in (80_000_000, 800_000_000):
            fixture = Fixture()
            fixture.plan()
            with self.assertRaisesRegex(RuntimeError, "missed.*boundary"):
                fixture.submission(2, now_ns=timestamp_ns)

    def test_only_visible_joints_cameras_and_nominal_gripper_targets_reach_policy(self):
        fixture = Fixture()

        class HiddenPackets(dict):
            def __getitem__(self, name):
                raise AssertionError("privileged simulator packet accessed")

        snapshot = fixture.snapshot()
        snapshot.stream_packets = HiddenPackets({"proprio.ee_pose": object(), "proprio.joint_state": object()})
        view = fixture.adapter.build_observation(snapshot)
        np.testing.assert_allclose(view.model_state["left_ee_pose"], fixture.poses["left_ee_pose"])
        self.assertEqual(view.model_state["left_ee_joint_state"][0], .5, "initial state bootstraps from measured opening")
        view = fixture.adapter.build_observation(snapshot, gripper_targets={"left_arm": .2, "right_arm": .3})
        model = VPP2WsPolicyModel(fixture.config["policy"])
        model._session_id = "test"
        wire = model._encode(view, "insert the tubes")
        self.assertEqual(set(wire["additional_info"]), {"frequency", "sensor_sources"})
        self.assertEqual(set(wire["additional_info"]["sensor_sources"]), {"robot_state", "cameras"})
        self.assertFalse(view.stream_packets)
        self.assertEqual(wire["state"]["left_ee_joint_state"][0], .2)
        self.assertEqual(wire["state"]["right_ee_joint_state"][0], .3)
        self.assertEqual(snapshot.state.groups["left_arm"][-1], .5)
        snapshot.state.groups["left_arm"][0] += .1
        moved = fixture.adapter.build_observation(snapshot)
        self.assertFalse(np.allclose(moved.model_state["left_ee_pose"], fixture.poses["left_ee_pose"]))

    def test_existing_strategy_contract_works_without_simulator_configuration(self):
        config = configuration()
        config["robot"]["type"] = "physical-x5-test"
        config["robot"]["options"] = {}
        config["run"] = {"task": "insert the tubes"}
        fixture = Fixture(config)
        anchor, chunk = fixture.plan()
        self.assertEqual(len(anchor.observation_history), 1)
        final = fixture.complete(chunk)
        request = fixture.request(2, final)
        self.assertEqual(len(request.observation_history), 24)
        fixture.strategy.reset()
        fixture.scheduler.reset()
        fixture.timeline = ActionTimeline(config["robot"]["group_dims"], action_start_mode="first_step_when_ready",
                                          hold_last_step=True)
        with self.assertRaisesRegex(RuntimeError, "new backend session"):
            fixture.submission(3)
        fixture.timeline = ActionTimeline(config["robot"]["group_dims"], action_start_mode="first_step_when_ready",
                                          hold_last_step=True)
        self.assertIsNotNone(fixture.submission(1, session_id="new-session"))
        for name in ("validate_runtime", "reset", "close", "on_observation", "on_command_submitted",
                     "is_request_ready", "on_response"):
            self.assertFalse(hasattr(PolicyAdapter, name))

    def test_partial_backend_call_failure_is_not_retried(self):
        fixture = Fixture()
        model = VPP2WsPolicyModel(fixture.config["policy"])
        calls = []

        def call(method, **kwargs):
            calls.append(method)
            if method == "get_action":
                raise TimeoutError("inference timed out after updating history")

        model._client = SimpleNamespace(call=call)
        model._session_id = "test"
        model._failed = False
        model._inference_count = 0
        request = fixture.request()
        with self.assertRaises(TimeoutError):
            model.infer(request)
        with self.assertRaisesRegex(RuntimeError, "requires reset"):
            model.infer(request)
        self.assertEqual(calls, ["update_obs", "get_action"])

    def test_call_validates_reply_type_and_allows_none_results(self):
        from manimux.policies.xpolicylab.ws_client import pack_frame, unpack_frame

        class Connection:
            reply_type = "call_result"

            def send(self, frame):
                self.request = unpack_frame(frame)

            def recv(self, **kwargs):
                return pack_frame({"message_type": self.reply_type, "message_id": self.request["message_id"],
                                   "payload": {"ok": True}})

        client = XPolicyLabWsClient(url="ws://localhost:1", evaluation_id="test", trial_id="test")
        client._conn = Connection()
        self.assertIsNone(client.call("update_obs", obs={"test": True}))
        client._conn.reply_type = "infer_result"
        with self.assertRaises(XPolicyLabProtocolError):
            client.call("get_action")

    def test_real_config_rejects_unsupported_schedule(self):
        config = configuration()
        config["inference"]["inference_schedule"] = "single_inflight"
        with self.assertRaisesRegex(ValueError, "serial"):
            AsyncSimRuntime(config)


class NativeBackend:
    action_horizon = 32
    replan_steps = 24
    history_condition_frames = 8

    def __init__(self):
        self.reset()

    def reset(self):
        self._history_step_by_env = {}
        self.infer_steps = []

    def reset_env(self, index):
        self._history_step_by_env.pop(index, None)

    def observe(self, observation):
        index = observation["env_idx"]
        self._history_step_by_env[index] = self._history_step_by_env.get(index, -1) + 1

    def _infer_action_chunk(self, observation, instruction):
        self.infer_steps.append(self._history_step_by_env[observation["env_idx"]])
        return np.tile(observation["joint_action"]["vector"], (32, 1))


async def serve_probe():
    sys.path.insert(0, str(MANIMUX / "XPolicyLab"))
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from XPolicyLab.policy.VPP2.model import Model

    class ProbeModel(Model):
        def update_obs(self, observation):
            self.batches.append([sample["additional_info"]["sensor_sources"]
                                 for sample in observation["_vpp2_observation_history"]])
            return super().update_obs(observation)

        def diagnostics(self):
            return {"infer_steps": self.model.infer_steps, "batches": self.batches,
                    "mismatches": self.history_guard_mismatches, "pid": os.getpid()}

    with tempfile.TemporaryDirectory() as directory:
        backend = NativeBackend()
        with patch.dict(sys.modules, {"vpp2.policy": SimpleNamespace(get_model=lambda cfg: backend)}):
            model = ProbeModel(dict(env_cfg_type="arx_x5", action_type="ee", checkpoint_path=directory))
        model.batches = []
        server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0, model_metadata={
            "policy_name": "VPP2", "task_name": "insert_tubes", "action_type": "ee", "action_horizon": 32,
        }))
        await server.start()
        print(json.dumps({"url": server.url}), flush=True)
        await server.serve_forever()


@contextmanager
def probe_server():
    process = subprocess.Popen([str(SERVER_PYTHON), "-u", str(Path(__file__).resolve()), "--serve-probe"],
                               cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        if not select.select([process.stdout], [], [], 20)[0]:
            raise TimeoutError("probe policy server did not start")
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(process.stderr.read())
        yield json.loads(line)["url"]
    finally:
        process.send_signal(signal.SIGINT)
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()


class SimFixture:
    """Only sensor streams are available; metrics cannot guide policy sampling."""

    def __init__(self, fixture):
        self.fixture = fixture
        self.episode_id = None
        self.sim_ts = 0.
        self.commands = []
        self.streams = []
        self.metrics_calls = 0

    def connect(self):
        pass

    def reset(self, **kwargs):
        self.episode_id = "episode-test"
        return {"episode_id": self.episode_id}

    def subscribe(self, streams):
        self.streams = streams

    def health(self):
        return {"episode": {"sim_ts": self.sim_ts, "state": "running"},
                "canonical_group_dims": {"left_arm": 7, "right_arm": 7}}

    def read_snapshot(self, streams):
        self.sim_ts = round(self.sim_ts + .004, 6)
        snapshot = self.fixture.snapshot(self.sim_ts)
        packets = {name: {"packet": packet} for name, packet in snapshot.stream_packets.items()}
        for name, frame in snapshot.frames.items():
            stream = self.fixture.config["sensors"][0]["options"]["streams"][name]
            packets[stream] = {"packet": {"episode_id": self.episode_id, "seq": 17, "capture_ts": 0.,
                                         "available_ts": 0., "payload": {0: frame.data}}}
        packets["proprio.canonical_joint_state"] = {"packet": {
            "episode_id": self.episode_id, "seq": 17, "capture_ts": self.sim_ts, "available_ts": self.sim_ts,
            "payload": {0: self.fixture.joints},
        }}
        packets["language.instruction"] = {"packet": {"episode_id": self.episode_id, "seq": 1, "capture_ts": 0.,
                                                     "payload": {0: "insert the tubes"}}}
        return {"episode_id": self.episode_id, "sim_ts": self.sim_ts,
                "clock_anchor": {"sim_ts": self.sim_ts, "monotonic_ns": 1_000_000_000},
                "packets": {name: packets[name] for name in streams}}

    def submit_command(self, command):
        self.commands.append(command)
        return {"accepted": True, "reason": "accepted", "command_seq": command["command_seq"],
                "plan_id": command["plan_id"]}

    def metrics(self):
        self.metrics_calls += 1
        if self.metrics_calls > 1:
            raise AssertionError("metrics may only be read once for the final evaluation report")
        return {"episode_id": self.episode_id}

    def result(self):
        return {"episode_id": self.episode_id, "state": "running"}

    def close(self):
        pass


@unittest.skipUnless(SERVER_PYTHON.is_file(), "XPolicyLab protocol test environment required")
class VPP2WorkerIntegrationTests(unittest.TestCase):
    def test_full_runtime_worker_and_upstream_server_keep_24_action_alignment(self):
        fixture = Fixture()
        simulation = SimFixture(fixture)
        with probe_server() as url:
            fixture.config["policy"]["options"]["server"] = url
            runtime = AsyncSimRuntime(fixture.config, client=simulation)
            result = runtime.run_policy(max_steps=49, timeout_s=30)
            client = XPolicyLabWsClient(url=url, evaluation_id="audit", trial_id="audit")
            client.connect()
            try:
                diagnostics = client.call("diagnostics")
            finally:
                client.close()
        self.assertEqual(result["accepted_plans"], 3)
        self.assertEqual(diagnostics["infer_steps"], [0, 24, 48])
        self.assertEqual(diagnostics["mismatches"], 0)
        self.assertNotEqual(diagnostics["pid"], os.getpid())
        self.assertEqual([len(batch) for batch in diagnostics["batches"]], [1, 24, 24])
        for batch in diagnostics["batches"]:
            self.assertEqual({sample["cameras"]["head"]["sequence"] for sample in batch}, {17})
            self.assertEqual(set(batch[0]), {"robot_state", "cameras"})
        self.assertEqual(simulation.metrics_calls, 1)
        self.assertNotIn("proprio.ee_pose", simulation.streams)
        self.assertNotIn("proprio.joint_state", simulation.streams)
        planned = [ack["control_slot"] for ack in result["command_acks"]]
        self.assertEqual(planned, list(range(24)) * 2 + [0])


if __name__ == "__main__":
    if "--serve-probe" in sys.argv:
        try:
            asyncio.run(serve_probe())
        except KeyboardInterrupt:
            pass
    else:
        unittest.main()
