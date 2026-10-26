"""Ordered native chunks and serial inference gated by real simulator progress."""
from copy import deepcopy
import asyncio
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from async_runtime.action_chunk import CanonicalActionChunk, CHUNK_EXECUTION
from async_runtime.canonical_command import CanonicalCommand
from async_runtime.adapters.native_eef import NativeEEFActionAdapter, NativeJointActionAdapter
from async_runtime.packet import PacketValidationError
from async_server.runtime import SimulatorLoop
from async_server.protocol import Request
from async_server.server import AsyncSimServer
from async_server.transport import WebSocketTransport
from async_client import AsyncSimClient as AsyncClient
from tests.test_native_atomic_action import AtomicNativeActionTests
from tests.native_control_fixture import native_fixture
from manimux.cli import load_config
from manimux.embodiments.asyncsim.client import AsyncSimClient
from manimux.policies import PolicyCapabilities
from manimux.runtime.asyncsim import AsyncSimRuntime
from manimux.runtime.native_chunk import NativeChunkExecution
from manimux.runtime.inference import RequestState
from manimux.runtime.safety import RuntimeState
from manimux.types import InferenceResponse


def chunk(cls, count=3, first=1, plan="a", expires=10.):
    fixture = AtomicNativeActionTests()
    rows=[]
    for index in range(count):
        command=fixture.command(cls, first+index, expires)
        groups={name:[v[0]+index*.01, *v[1:]] for name,v in command.groups.items()}
        rows.append(replace(command,plan_id=plan,groups=groups))
    return CanonicalActionChunk(tuple(rows),.04)


class NativeChunkTests(unittest.TestCase):
    def fixture(self, cls):
        return AtomicNativeActionTests().fixture(cls)

    def test_uninterrupted_32_and_50_action_chunks_match_every_native_tick(self):
        for cls in (NativeEEFActionAdapter,NativeJointActionAdapter):
            for count in (32,50):
                with self.subTest(space=cls.action_space,count=count):
                    env,adapter,runtime=self.fixture(cls)
                    packet=chunk(cls,count,expires=.012)
                    self.assertTrue(runtime.submit_action_chunk(packet)["accepted"])
                    for _ in range(count*10):
                        runtime.tick()
                    Env,_=native_fixture();reference=Env()
                    for row in packet.commands:
                        reference.take_action(deepcopy(adapter.native_action(row)))
                    self.assertEqual(len(env.targets),count*10)
                    for actual,expected in zip(env.targets,reference.targets,strict=True):
                        for key in expected:
                            np.testing.assert_array_equal(actual[key]["position"],expected[key]["position"])
                    self.assertEqual([r["command_seq"] for r in adapter.records],list(range(1,count+1)))
                    status=runtime.action_chunk_status()
                    self.assertFalse(status["busy"])
                    self.assertEqual(status["last_completed_plan_id"],"a")
                    self.assertEqual(status["feedback"]["physics_step_id"],count*10)
                    self.assertEqual(status["feedback"]["interpolation_tick"],10)

    def test_new_chunks_replace_only_at_every_completed_action_boundary(self):
        for cls in (NativeEEFActionAdapter,NativeJointActionAdapter):
            for offset in range(1,10):
                with self.subTest(space=cls.action_space,offset=offset):
                    _,adapter,runtime=self.fixture(cls)
                    runtime.submit_action_chunk(chunk(cls))
                    for _ in range(offset):runtime.tick()
                    runtime.submit_action_chunk(chunk(cls,2,4,"b"))
                    runtime.submit_action_chunk(chunk(cls,2,6,"c"))
                    for _ in range(30-offset):runtime.tick()
                    self.assertEqual([r["command_seq"] for r in adapter.records],[1,6,7])
                    self.assertEqual([r["executed_interpolation_ticks"] for r in adapter.records],[10]*3)
                    self.assertEqual([r["start_physics_step"] for r in adapter.records],[0,10,20])
                    history=runtime.action_chunks.history
                    self.assertEqual(history[0]["discarded_unstarted"],2)
                    self.assertEqual(history[1]["status"],"superseded_pending")
                    self.assertEqual(history[2]["status"],"completed")

    def test_last_interpolation_tick_is_required_for_completion(self):
        _,_,runtime=self.fixture(NativeJointActionAdapter)
        runtime.submit_action_chunk(chunk(NativeJointActionAdapter,2))
        for _ in range(19):runtime.tick()
        self.assertTrue(runtime.action_chunk_status()["busy"])
        self.assertEqual(runtime.action_chunk_status()["last_completed_command_seq"],1)
        runtime.tick()
        self.assertFalse(runtime.action_chunk_status()["busy"])
        self.assertEqual(runtime.action_chunk_status()["last_completed_command_seq"],2)

    def test_validation_duplicates_expiry_and_safety(self):
        _,adapter,runtime=self.fixture(NativeJointActionAdapter)
        packet=chunk(NativeJointActionAdapter)
        self.assertEqual(CanonicalActionChunk.from_dict(packet.to_dict()),packet)
        self.assertEqual(runtime.submit_action_chunk(packet)["reason"],"accepted")
        self.assertEqual(runtime.submit_action_chunk(packet)["reason"],"duplicate")
        altered=replace(packet,commands=tuple(replace(c,plan_id="different") for c in packet.commands))
        self.assertEqual(runtime.submit_action_chunk(altered)["reason"],"sequence_conflict")
        for _ in range(5):runtime.tick()
        expired=chunk(NativeJointActionAdapter,2,4,"expired",expires=.012)
        self.assertEqual(runtime.submit_action_chunk(expired)["reason"],"expired")
        for _ in range(25):runtime.tick()
        self.assertEqual(len(adapter.records),3)
        runtime.safe_hold()
        self.assertFalse(runtime.action_chunk_status()["busy"])
        runtime.reset(episode_id="next")
        self.assertEqual(runtime.action_chunks.history,[])
        self.assertIsNone(runtime.action_chunk_status()["last_completed_plan_id"])
        with self.assertRaises(PacketValidationError):
            replace(packet,commands=(packet.commands[1],packet.commands[0]))


class Clock:
    def __init__(self):self.time_ns=1_000_000_000
    def now_ns(self):return self.time_ns
    def sleep_until_ns(self,ts):self.time_ns=max(self.time_ns,ts)


class CPUClient(AsyncSimClient):
    def __init__(self,clock):
        super().__init__("ws://cpu-test")
        self.clock=clock
        self.env,self.adapter,self.runtime=AtomicNativeActionTests().fixture(NativeJointActionAdapter)
        self.runtime.register_stream("proprio.joint_state",250,
            lambda _s,_t:{0:{"left_joints":[0.]*7,"right_joints":[0.]*7}})
        self.runtime.register_stream("camera.head.rgb",25,
            lambda _s,_t:{0:np.zeros((2,3,3),dtype=np.uint8)})
        self.runtime.set_result_provider(lambda:{"success_rate":0.,"execution_contract":self.adapter.audit()})
        self.loop=SimulatorLoop(self.runtime)
        self.episode_id=None
        self.request_progress=[]

    def connect(self):pass
    def close(self):pass

    def advance(self,ticks):
        if self.episode_id is None:return
        for _ in range(ticks):
            self.clock.time_ns+=4_000_000
            if self.loop._should_tick():self.runtime.tick()
            finished=sum(r["status"]=="completed" for r in self.runtime.action_chunks.history)
            if finished>=2 and self.runtime.state.value=="running":self.runtime.mark_done(False)

    def request(self,op,payload=None):
        payload=dict(payload or {})
        if op in {"health","read_snapshot"}:self.advance(37 if op=="health" else 7)
        if op=="subscribe":return {"streams":payload["streams"]}
        if op=="submit_action_chunk":payload["chunk"]=CanonicalActionChunk.from_dict(payload["chunk"])
        if op=="policy_snapshot":payload["session_id"]="owner"
        if op=="finish_inference":
            payload["session_id"]="owner"
            if payload.get("chunk") is not None:payload["chunk"]=CanonicalActionChunk.from_dict(payload["chunk"])
        return self.loop._dispatch(op,payload)


class Worker:
    capabilities=PolicyCapabilities()
    is_alive=False
    def __init__(self,client,clock,count):
        self.client,self.clock,self.count=client,clock,count
        self.pending=None
        self.requests=[]
        self.delay=0
    def start(self):self.is_alive=True
    def close(self):self.is_alive=False
    def submit_latest(self,request):
        assert self.pending is None,"serial inference overlaps"
        assert not self.client.runtime.action_chunk_status()["busy"],"inference before physical completion"
        self.requests.append(self.client.runtime.action_chunk_status())
        self.pending=request;self.delay=2
    def poll(self):
        if self.pending is None:return None
        if self.delay:self.delay-=1;return None
        request,self.pending=self.pending,None
        groups={name:np.full((self.count,7),.1*request.request_seq) for name in request.observation.state.groups}
        return InferenceResponse(request.session_id,request.request_seq,self.clock.now_ns(),1.,
            {"format":"joint","actions":groups,"action_semantics":"absolute_joint_position"},
            observation_time_ns=request.observation_time_ns)


def configuration(count,mode):
    root=Path(__file__).resolve().parents[1]
    cfg=load_config(root/'manimux/manimux/configs/experiments/asyncsim/fake_joint.yaml')
    cfg['run'].update(native_chunk_execution=True,simulation_time_timeline=True,
        skip_unplanned_commands=True,control_period_alignment="plan",ablation_mode=mode)
    cfg['robot'].update(control_hz=25,group_dims={"left_arm":7,"right_arm":7})
    cfg['policy'].update(action_dt_s=.04,horizon_policy_steps=count)
    cfg['policy']['adapter']['type']='manimux.policy_adapter.joint:JointAdapter'
    cfg['policy']['adapter']['group_layouts']={name:{'arm_dofs':6,'gripper_dofs':1}
        for name in ('left_arm','right_arm')}
    cfg['inference'].update(algorithm='serial',inference_schedule='serial',
        request_trigger='algorithm',
        chunk_policy_steps=count,max_chunk_policy_steps=count,blend_policy_steps=0,
        handoff_skip_steps=0,action_start_mode='first_step_when_ready')
    return cfg


class NativeSerialFeedbackTests(unittest.TestCase):
    def test_submission_limit_still_finishes_the_last_chunk(self):
        clock = Clock()
        client = CPUClient(clock)
        worker = Worker(client, clock, 32)
        runtime = AsyncSimRuntime(configuration(32, 'stream_async'), client=client, clock=clock, worker=worker)
        run = runtime.run_policy(max_steps=1, timeout_s=10)
        self.assertEqual(len(worker.requests), 1)
        self.assertEqual(run['accepted_plans'], 1)
        self.assertFalse(client.runtime.action_chunk_status()['busy'])
        self.assertEqual(client.runtime.action_chunk_status()['last_completed_command_seq'], 32)

    def test_true_execution_feedback_overrides_timeline_estimates(self):
        runtime=AsyncSimRuntime(configuration(32,'stream_async'),client=object())
        class Timeline:
            remaining_ns=lambda self,now:0
        kwargs=dict(now_ns=0,timeline=Timeline(),request_state=RequestState(False,-1,0),
                    runtime_state=RuntimeState.RUNNING)
        self.assertFalse(runtime.scheduler.ready(**kwargs,execution_complete=False))
        Timeline.remaining_ns=lambda self,now:10**12
        self.assertTrue(runtime.scheduler.ready(**kwargs,execution_complete=True))
        with self.assertRaisesRegex(RuntimeError,'bottom-level physics'):
            runtime.native_execution_complete({'action_chunk':{'enabled':True,'mode':CHUNK_EXECUTION,'busy':False}})

    def test_serial_waits_for_32_or_50_complete_native_actions_despite_slow_rpcs(self):
        for count in (32,50):
            for mode in ('stream_async',):
                with self.subTest(count=count,mode=mode):
                    clock=Clock();client=CPUClient(clock);worker=Worker(client,clock,count)
                    runtime=AsyncSimRuntime(configuration(count,mode),client=client,clock=clock,worker=worker)
                    run=runtime.run_policy(max_steps=10,timeout_s=10)
                    self.assertEqual(len(worker.requests),2)
                    self.assertEqual(len(client.adapter.records),2*count)
                    self.assertTrue(all(r['executed_interpolation_ticks']==10 for r in client.adapter.records))
                    self.assertEqual(worker.requests[1]['last_completed_command_seq'],count)
                    self.assertEqual(worker.requests[1]['feedback']['interpolation_tick'],10)
                    self.assertEqual(run['accepted_plans'],2)
                    spec=importlib.util.spec_from_file_location('chunk_audit',
                        Path(__file__).resolve().parents[1]/'scripts/validate_native_atomic.py')
                    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                    audit={'execution_contract':run['asyncsim_result']['result']['execution_contract'],
                           'manimux_events':run['audit']['manimux_events']}
                    module.validate_atomic_audit(audit)
                    module.validate_chunk_audit(audit)
                    damaged=deepcopy(audit)
                    requests=[e for e in damaged['manimux_events'] if e['kind']=='inference_submitted']
                    requests[1]['execution_before_inference']['busy']=True
                    with self.assertRaisesRegex(ValueError,'idle physical execution'):
                        module.validate_chunk_audit(damaged)
                    for start in (0,count):
                        np.testing.assert_array_equal(np.diff([r['start_physics_step'] for r in
                            client.adapter.records[start:start+count]]),10)


class NativeChunkHelperTests(unittest.TestCase):
    def setUp(self):
        class ExistingClient:
            episode_id = 'e'
            inference_pause_token = None

            def __init__(self):
                self.requests = []

            def request(self, op, payload):
                self.requests.append((op, payload))
                rows = payload['chunk']['commands']
                first = rows[0]
                return {'accepted': True, 'reason': 'accepted', 'episode_id': first['episode_id'],
                        'plan_id': first['plan_id'], 'command_seq': first['command_seq'],
                        'action_count': len(rows)}

        self.client = ExistingClient()
        self.execution = NativeChunkExecution(self.client, {'arm': 7}, action_space='joint_position', ttl_s=.2)
        self.execution.reset('e')
        self.chunk = SimpleNamespace(action_space='joint_position', groups={'arm': np.zeros((3, 7))},
                                     horizon_steps=3, source_offset_steps=0, runtime_trajectory=None,
                                     plan_id='plan', dt_ns=40_000_000)

    def complete_health(self):
        return {'episode': {'episode_id': 'e'}, 'action_chunk': {
            'enabled': True, 'mode': self.execution.mode, 'busy': False,
            'last_completed_plan_id': 'plan', 'last_completed_command_seq': 3,
            'feedback': {'physics_step_id': 30, 'command_seq': 3, 'interpolation_tick': 10,
                         'interpolation_ticks': 10, 'action_completed': True},
        }}

    def test_uses_only_public_generic_rpc_and_reserves_consecutive_sequences(self):
        self.execution.submit(self.chunk, sim_ts=0.)
        self.execution.submit(self.chunk, sim_ts=.04)
        self.assertFalse(hasattr(self.client, 'submit_action_chunk'))
        self.assertEqual([op for op, _ in self.client.requests], ['submit_action_chunk'] * 2)
        self.assertEqual([[row['command_seq'] for row in payload['chunk']['commands']]
                          for _, payload in self.client.requests], [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(self.client.requests[0][1]['chunk']['commands'][0]['groups']['arm'],
                                      self.chunk.groups['arm'][0])

    def test_pause_resume_and_chunk_admission_are_one_rpc(self):
        self.client.inference_pause_token = 'lease'
        self.execution.submit(self.chunk, sim_ts=0.)
        self.assertEqual(len(self.client.requests), 1)
        op, payload = self.client.requests[0]
        self.assertEqual((op, payload['token']), ('finish_inference', 'lease'))
        self.assertEqual(len(payload['chunk']['commands']), 3)
        self.assertIsNone(self.client.inference_pause_token)

    def test_completion_matches_episode_final_sequence_and_last_physical_tick(self):
        self.execution.submit(self.chunk, sim_ts=0.)
        health = self.complete_health()
        self.assertTrue(self.execution.complete(health))
        for key, value in [('last_completed_command_seq', 2), ('last_completed_plan_id', 'other'), ('busy', True)]:
            damaged = deepcopy(health)
            damaged['action_chunk'][key] = value
            self.assertFalse(self.execution.complete(damaged))
        for key, value in [('command_seq', 2), ('interpolation_tick', 9), ('action_completed', False)]:
            damaged = deepcopy(health)
            damaged['action_chunk']['feedback'][key] = value
            self.assertFalse(self.execution.complete(damaged))
        health['episode']['episode_id'] = 'old'
        with self.assertRaisesRegex(RuntimeError, 'another episode'):
            self.execution.complete(health)

    def test_reset_fences_sequences_and_missing_progress_never_falls_back(self):
        self.execution.submit(self.chunk, sim_ts=0.)
        self.execution.reset('next')
        self.client.episode_id = 'next'
        self.execution.submit(self.chunk, sim_ts=0.)
        self.assertEqual(self.execution.command_seq, 3)
        health = self.complete_health()
        health['action_chunk']['feedback']['physics_step_id'] = True
        with self.assertRaisesRegex(RuntimeError, 'bottom-level physics'):
            self.execution.complete(health)

    def test_native_eef_reuses_source_decoder_without_starting_runtime_motor_ik(self):
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(
            root / 'manimux/manimux/configs/experiments/asyncsim/robodojo_openwam_insert_key_motor.yaml',
            local=root / 'manimux/manimux/configs/local/asyncsim_openwam.example.yaml',
        )
        cfg['run']['native_chunk_execution'] = True
        cfg['robot']['options']['command_action_space'] = 'eef_pose'
        with patch('manimux.policy_adapter.openwam.motor_eef.OpenWAMMotorEEFAdapter.create_command_controller',
                   side_effect=AssertionError('native EEF must not start ManiMux IK')):
            runtime = AsyncSimRuntime(cfg, client=object())
        self.assertIsNone(runtime.command_controller)
        self.assertEqual(runtime._native_execution.action_space, 'eef_pose')


class NativeChunkWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_chunk_crosses_real_websocket_and_reports_physical_completion(self):
        _,adapter,runtime=AtomicNativeActionTests().fixture(NativeJointActionAdapter)
        loop=SimulatorLoop(runtime,tick_interval_s=.001)
        loop.start()
        transport=WebSocketTransport(AsyncSimServer(loop),port=0)
        await transport.start()
        try:
            async with AsyncClient(transport.uri) as client:
                episode=await client.reset()
                packet=chunk(NativeJointActionAdapter)
                packet=replace(packet,commands=tuple(replace(c,episode_id=episode['episode_id']) for c in packet.commands))
                ack=await client.submit_action_chunk(packet)
                self.assertTrue(ack['accepted'])
                duplicate=await client.submit_action_chunk(packet)
                self.assertEqual(duplicate['reason'],'duplicate')
                for _ in range(300):
                    progress=(await client.health())['action_chunk']
                    if progress['last_completed_plan_id']=='a':break
                    await asyncio.sleep(.005)
                else:self.fail('native chunk did not complete')
                self.assertFalse(progress['busy'])
                self.assertGreaterEqual(progress['feedback']['physics_step_id'],30)
                self.assertEqual(progress['feedback']['interpolation_tick'],10)
                self.assertEqual(len(adapter.records),3)
        finally:
            await transport.close()
            loop.close()


class NativeChunkEnvironmentTests(unittest.TestCase):
    def test_shared_physics_completion_and_session_environment_routing(self):
        from tests.test_parallel_simulation import coordinator

        remaining = [0, 0]
        sequences = [None, None]
        physical_steps = 0

        def physics(_ts, _dt, active):
            nonlocal physical_steps
            physical_steps += 1
            for index in active:
                remaining[index] = max(0, remaining[index] - 1)

        batch = coordinator(physics=physics)
        for index, runtime in enumerate(batch.environments):
            def apply(command, i=index):
                remaining[i] = 3
                sequences[i] = command.command_seq

            def progress(i=index):
                return {'physics_step_id': physical_steps, 'command_seq': sequences[i],
                        'interpolation_tick': 3 - remaining[i] if sequences[i] is not None else 0,
                        'interpolation_ticks': 3, 'action_completed': remaining[i] == 0}

            runtime.set_command_handlers({'arm': 1}, apply, ready=lambda i=index: remaining[i] == 0,
                                         chunk_action_dt_s=.03, progress=progress)
        loop = SimulatorLoop(batch)
        loop.call = lambda operation, **payload: loop._dispatch(operation, payload)
        server = AsyncSimServer(loop)
        sessions = [server.open_session() for _ in range(2)]
        request_id = 0

        def request(index, op, payload=None):
            nonlocal request_id
            request_id += 1
            return server.handle(sessions[index].session_id, Request(str(request_id), op, payload or {}))

        for index in range(2):
            self.assertTrue(request(index, 'reset', {'env_index': index}).ok)
        episode_id = batch.environments[1].episode_id
        packet = CanonicalActionChunk((CanonicalCommand(
            episode_id, 1, 0., 0., 10., 'slot-1', 'joint_position', {'arm': (.5,)},
        ),), .03).to_dict()
        self.assertEqual(request(0, 'submit_action_chunk', {'chunk': packet}).error['code'], 'episode_mismatch')
        self.assertTrue(request(1, 'submit_action_chunk', {'chunk': packet}).payload['accepted'])
        batch.tick()
        batch.tick()
        self.assertTrue(request(1, 'health').payload['action_chunk']['busy'])
        self.assertFalse(request(0, 'health').payload['action_chunk']['busy'])
        batch.tick()
        progress = request(1, 'health').payload['action_chunk']
        self.assertFalse(progress['busy'])
        self.assertEqual(progress['last_completed_plan_id'], 'slot-1')
        self.assertEqual(progress['feedback']['physics_step_id'], 3)
        self.assertEqual(progress['feedback']['interpolation_tick'], 3)
        self.assertFalse(request(1, 'health', {'env_index': 0}).ok)
