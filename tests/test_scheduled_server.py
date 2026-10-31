"""Capability-gated group routing without Isaac or a policy backend."""

from types import SimpleNamespace
import unittest

from async_benchmark.scheduled_robodojo_runtime import ScheduledRoboDojoRuntime
from async_runtime.env_context import EnvContext
from async_runtime.episode import AsyncEpisodeRuntime
from async_runtime.multi_scene_stepper import MultiSceneStepper
from async_server.protocol import Request
from async_server.scheduled_runtime import ScheduledSimulatorLoop
from async_server.server import AsyncSimServer


class FakeGroup(ScheduledRoboDojoRuntime):
    def __init__(self):
        self.num_envs = 2
        self._closed = False
        self.contexts = []
        self.started = False
        self.prepared = False
        self.active_envs = (0, 1)
        for i in range(2):
            runtime = AsyncEpisodeRuntime()
            runtime.register_stream("state", 250, lambda s, t, i=i: i)
            runtime.set_result_provider(lambda: {"done": False})
            self.contexts.append(EnvContext(i, f"/scene{i}", i, runtime))
        self.stepper = MultiSceneStepper(self.contexts, SimpleNamespace(step=lambda *args: None))

    def prepare(self, seeds, **kwargs):
        if self.started and any(c.gate.runnable for c in self.contexts):
            raise RuntimeError("group still running")
        self.started = False
        self.prepared = True
        self.active_envs = kwargs.get("active_envs") or (0, 1)
        result = []
        for c in self.contexts:
            info = c.reset(seed=seeds[c.env_index], episode_id=f"ep{c.env_index}")
            result.append({**info.to_dict(), "env_index": c.env_index, "generation": c.generation})
        return {"environments": result}

    def close(self):
        pass


class ScheduledServerTests(unittest.TestCase):
    def setUp(self):
        self.loop = ScheduledSimulatorLoop(FakeGroup, tick_interval_s=0.001)
        self.loop.start()
        self.server = AsyncSimServer(self.loop)
        self.coordinator = self.server.open_session()
        self.clients = [self.server.open_session(), self.server.open_session()]
        self.request_seq = 0
        self.send(self.coordinator, "group_prepare", {"seeds": [1, 2]})
        for i, session in enumerate(self.clients):
            self.send(session, "env_bind", {"env_index": i, "generation": 1, "episode_id": f"ep{i}"})
            self.send(session, "subscribe", {"streams": ["state"]})

    def tearDown(self):
        self.loop.close()

    def raw(self, session, op, payload=None):
        self.request_seq += 1
        values = dict(payload or {})
        if session.env_index is not None:
            values.setdefault("env_index", session.env_index)
            values.setdefault("generation", session.generation)
            values.setdefault("episode_id", session.episode_id)
        return self.server.handle(session.session_id, Request(str(self.request_seq), op, values))

    def send(self, session, op, payload=None):
        response = self.raw(session, op, payload)
        self.assertTrue(response.ok, response.error)
        return response.payload

    def test_start_requires_bindings_and_one_env_owner(self):
        stranger = self.server.open_session()
        response = self.raw(stranger, "env_bind", {"env_index": 1, "generation": 1, "episode_id": "ep1"})
        self.assertFalse(response.ok)
        self.assertTrue(self.send(self.coordinator, "group_start")["started"])

    def test_peer_read_and_reset_are_rejected(self):
        response = self.raw(self.clients[0], "get_metrics", {"env_index": 1})
        self.assertFalse(response.ok)
        response = self.raw(self.clients[1], "reset", {"seed": 0})
        self.assertFalse(response.ok)

    def test_handoff_resume_and_late_generation_rejected(self):
        c = self.clients[1]
        self.send(self.coordinator, "group_start")
        import time

        deadline = time.monotonic() + 1.0
        while self.send(c, "get_latest", {"stream": "state"})["packet"] is None:
            if time.monotonic() > deadline:
                self.fail("scene did not produce a packet")
        self.send(c, "handoff_begin", {"inference_request_id": "r1", "streams": ["state"]})
        frozen = self.send(c, "health")["physics_step_id"]
        for _ in range(5):
            self.assertEqual(self.send(c, "health")["physics_step_id"], frozen)
        self.assertTrue(self.send(c, "handoff_forwarded", {"inference_request_id": "r1"})["resumed"])
        response = self.raw(c, "handoff_forwarded", {"inference_request_id": "r1", "generation": 0})
        self.assertFalse(response.ok)
        self.assertEqual(response.error["code"], "episode_mismatch")

    def test_disconnect_only_stops_bound_env(self):
        self.send(self.coordinator, "group_start")
        self.server.disconnect(self.clients[0].session_id)
        health = self.send(self.clients[1], "health")
        self.assertEqual(health["gate"], "runnable")
        self.assertEqual(self.loop.runtime.contexts[0].gate.reason, "session_disconnected")


if __name__ == "__main__":
    unittest.main()
