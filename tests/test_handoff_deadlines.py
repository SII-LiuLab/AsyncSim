"""Queue/send deadlines and receipt-time ACKs under a blocked simulator owner."""

from dataclasses import asdict
import unittest

from async_runtime.env_execution_gate import EnvExecutionGate, GateState, RequestIdentity
from async_server.runtime import _Command
from async_server.scheduled_runtime import ScheduledSimulatorLoop
from tests.test_multi_scene_stepper import SceneStepperTests
from tests.test_scheduled_server import FakeGroup


class HandoffDeadlineTests(unittest.TestCase):
    def gate(self):
        gate = EnvExecutionGate(0, handoff_timeout_s=30)
        gate.reset("ep0", 1)
        return gate, RequestIdentity(0, "ep0", 1, "r1")

    def test_queued_work_has_a_separate_finite_budget_and_no_physics(self):
        gate, identity = self.gate()
        gate.begin(identity, 0, queue_timeout_s=300)
        self.assertFalse(gate.check_timeout(100))
        self.assertFalse(gate.runnable)
        self.assertTrue(gate.dispatch(identity, 100))
        self.assertEqual(gate.deadline, 130)
        self.assertFalse(gate.forwarded(identity, 130))
        self.assertEqual(gate.reason, "handoff_timeout")

    def test_missing_dispatch_and_missing_ack_are_both_bounded(self):
        for dispatch, expected in ((False, "handoff_queue_timeout"), (True, "handoff_timeout")):
            gate, identity = self.gate()
            gate.begin(identity, 0, queue_timeout_s=300)
            if dispatch:
                gate.dispatch(identity, 5)
            self.assertTrue(gate.check_timeout(300))
            self.assertEqual(gate.reason, expected)
            self.assertFalse(gate.forwarded(identity, 301))

    def test_dispatch_cannot_extend_an_active_send_deadline(self):
        gate, identity = self.gate()
        gate.begin(identity, 0, queue_timeout_s=300)
        self.assertTrue(gate.dispatch(identity, 1))
        self.assertFalse(gate.dispatch(identity, 20))
        self.assertEqual(gate.deadline, 31)

    def test_slow_peer_tick_does_not_expire_queued_ack_mid_tick(self):
        wall = [0.0]
        contexts, stepper, _ = SceneStepperTests().stepper(wall_clock=lambda: wall[0])
        identity = RequestIdentity(1, "ep1", 1, "r1")
        contexts[1].gate.begin(identity, 0)
        stepper.physics.step = lambda *args: wall.__setitem__(0, 20)
        stepper.tick()
        self.assertEqual(contexts[1].gate.state, GateState.HANDOFF)
        self.assertEqual(contexts[1].physics_step_id, 0)
        self.assertTrue(contexts[1].gate.forwarded(identity, 5))
        stepper.tick()
        self.assertEqual(contexts[1].physics_step_id, 1)

    def server(self):
        group = FakeGroup()
        group.prepare([1, 2])
        group.stepper.wall_clock = lambda: 100.0
        loop = ScheduledSimulatorLoop(group)
        loop._group_owner = "owner"
        loop._bindings = {0: "env0", 1: "env1"}
        identity = RequestIdentity(0, "ep0", 1, "r1")
        gate = group.contexts[0].gate
        gate.begin(identity, 0, queue_timeout_s=300)
        gate.dispatch(identity, 0)
        return loop, gate, identity

    def ack(self, loop, identity, received, owner="owner"):
        command = _Command("group_handoff_forwarded", {
            "owner_session": owner, "members": [asdict(identity)],
        }, received_wall=received)
        loop._execute(command)
        return command.result.get_nowait()

    def test_receipt_before_deadline_survives_owner_delay_but_late_ack_fails(self):
        for received, accepted in ((5, True), (10, False), (20, False)):
            loop, gate, identity = self.server()
            ok, reply = self.ack(loop, identity, received)
            self.assertTrue(ok)
            self.assertEqual(reply["accepted"], [accepted])
            self.assertEqual(gate.runnable, accepted)

    def test_wrong_owner_and_generation_cannot_resume_an_environment(self):
        loop, gate, identity = self.server()
        self.assertFalse(self.ack(loop, identity, 5, owner="stranger")[0])
        stale = RequestIdentity(0, "ep0", 0, "r1")
        self.assertFalse(self.ack(loop, stale, 5)[0])
        self.assertEqual(gate.pending, identity)
        self.assertFalse(gate.runnable)


if __name__ == "__main__":
    unittest.main()
