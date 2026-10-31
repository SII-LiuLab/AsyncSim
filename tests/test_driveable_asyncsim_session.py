# ruff: noqa: E402
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))
sys.path.insert(0, str(ROOT / "manimux/tests/unit"))

from manimux.runtime.asyncsim import AsyncSimRuntime
from test_asyncsim_runtime import FakeAsyncSim, FakeWorker, FixedClock, config

sys.path.remove(str(ROOT / "manimux/tests/unit"))


class AsyncSimSessionTests(unittest.TestCase):
    def test_two_driveable_sessions_have_independent_control_state(self):
        sessions = []
        for _ in range(2):
            clock = FixedClock()
            runtime = AsyncSimRuntime(config(), client=FakeAsyncSim(), clock=clock, worker=FakeWorker(clock))
            sessions.append(runtime.create_session(max_steps=4))
        for _ in range(50):
            if all(s.finished for s in sessions):
                break
            for session in sessions:
                session.advance()
                session.runtime.clock.time_ns += session.runtime.dt_ns
        self.assertTrue(all(s.finished for s in sessions))
        self.assertTrue(all(s.result["steps"] == 4 for s in sessions))
        self.assertIsNot(sessions[0].runtime.timeline, sessions[1].runtime.timeline)
        self.assertIsNot(sessions[0].runtime.strategy, sessions[1].runtime.strategy)
        self.assertNotEqual(sessions[0].runtime.session_id, sessions[1].runtime.session_id)
        self.assertTrue(all(s.runtime.client.closed for s in sessions))

    def test_cooperative_driver_does_not_sleep_or_own_a_group(self):
        clock = FixedClock()

        def no_sleep(*args):
            self.fail("driveable session must not pace the group")

        clock.sleep_until_ns = no_sleep
        runtime = AsyncSimRuntime(config(), client=FakeAsyncSim(), clock=clock, worker=FakeWorker(clock))
        session = runtime.create_session(max_steps=2)
        while session.advance():
            clock.time_ns += runtime.dt_ns
        self.assertEqual(session.result["steps"], 2)
        self.assertFalse(session.advance())

    def test_closing_one_session_keeps_the_other_alive(self):
        clocks = [FixedClock(), FixedClock()]
        runtimes = [AsyncSimRuntime(config(), client=FakeAsyncSim(), clock=c, worker=FakeWorker(c)) for c in clocks]
        sessions = [runtime.create_session(max_steps=2) for runtime in runtimes]
        for session in sessions:
            session.advance()
        sessions[0].close()
        self.assertTrue(runtimes[0].client.closed)
        self.assertFalse(runtimes[1].client.closed)
        sessions[1].close()

    def test_one_runtime_cannot_share_state_between_two_sessions(self):
        clock = FixedClock()
        runtime = AsyncSimRuntime(config(), client=FakeAsyncSim(), clock=clock, worker=FakeWorker(clock))
        session = runtime.create_session(max_steps=2)
        with self.assertRaises(RuntimeError):
            runtime.create_session(max_steps=2)
        with self.assertRaises(RuntimeError):
            runtime.run_policy(max_steps=2)
        session.close()


if __name__ == "__main__":
    unittest.main()
