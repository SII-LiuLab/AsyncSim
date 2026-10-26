"""Native progress is queryable before the lazy simulator is initialized."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from async_runtime.adapters.native_eef import NativeEEFActionAdapter, NativeJointActionAdapter
from async_runtime.episode import AsyncEpisodeRuntime
from async_server.protocol import Request
from async_server.runtime import SimulatorLoop
from async_server.server import AsyncSimServer
from manimux.runtime.asyncsim import AsyncSimRuntime
from tests.test_native_action_chunk import configuration
from tests.test_native_atomic_action import AtomicNativeActionTests


class NativeColdStartTests(unittest.TestCase):
    def test_real_server_health_before_first_reset_then_real_physics_feedback(self):
        for adapter_type in (NativeEEFActionAdapter, NativeJointActionAdapter):
            with self.subTest(action_space=adapter_type.action_space):
                env, adapter, _ = AtomicNativeActionTests().fixture(adapter_type)
                initialized_sim = env.sim
                env.sim = None
                runtime = AsyncEpisodeRuntime()
                adapter.bind(runtime)
                runtime.add_reset_handler(lambda: setattr(env, "sim", initialized_sim))
                loop = SimulatorLoop(runtime)
                loop.start()
                try:
                    server = AsyncSimServer(loop)
                    session = server.open_session()
                    response = server.handle(session.session_id, Request("cold", "health"))
                    self.assertTrue(response.ok, response.error)
                    self.assertIsNone(response.payload["episode"])
                    cold = response.payload["action_chunk"]["feedback"]
                    self.assertFalse(cold["physics_ready"])
                    self.assertIsNone(cold["physics_step_id"])
                    self.assertFalse(cold["action_completed"])
                    reset = server.handle(session.session_id, Request("reset", "reset"))
                    self.assertTrue(reset.ok, reset.error)
                    warm = server.handle(session.session_id, Request("warm", "health"))
                    self.assertTrue(warm.ok, warm.error)
                    feedback = warm.payload["action_chunk"]["feedback"]
                    self.assertTrue(feedback["physics_ready"])
                    self.assertIs(type(feedback["physics_step_id"]), int)
                    self.assertGreaterEqual(feedback["physics_step_id"], 0)
                finally:
                    loop.close()

    def test_cold_progress_does_not_touch_an_uninitialized_control_queue(self):
        for adapter_type in (NativeEEFActionAdapter, NativeJointActionAdapter):
            with self.subTest(action_space=adapter_type.action_space):
                env, adapter, _ = AtomicNativeActionTests().fixture(adapter_type)
                env.sim = None
                adapter.control_manager.control_queue = None
                progress = adapter.execution_progress()
                self.assertIsNone(progress["physics_step_id"])
                self.assertFalse(progress["action_completed"])

    def test_lost_simulator_cannot_be_reported_as_completed_execution(self):
        env, adapter, runtime = AtomicNativeActionTests().fixture(NativeJointActionAdapter)
        runtime.submit_command(AtomicNativeActionTests().command(NativeJointActionAdapter))
        runtime.tick()
        env.sim = None
        health = {"episode": runtime.info().to_dict(), "action_chunk": runtime.action_chunk_status()}
        self.assertEqual(health["action_chunk"]["feedback"]["interpolation_tick"], 1)
        self.assertIsNone(health["action_chunk"]["feedback"]["physics_step_id"])
        client_runtime = AsyncSimRuntime(configuration(32, "stream_async"), client=object())
        with self.assertRaisesRegex(RuntimeError, "bottom-level physics"):
            client_runtime.native_execution_complete(health)


if __name__ == "__main__":
    unittest.main()
