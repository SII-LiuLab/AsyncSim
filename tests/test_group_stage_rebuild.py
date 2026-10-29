"""A shared stage is replaced only at a completed fixed-group boundary."""

from threading import current_thread
from types import SimpleNamespace
import unittest
import weakref

from async_benchmark.scheduled_robodojo_runtime import ScheduledRoboDojoRuntime
from async_runtime.env_execution_gate import RequestIdentity
from async_server.scheduled_runtime import ScheduledSimulatorLoop
from tests.test_scheduled_server import FakeGroup


class RebuildGroup(FakeGroup):
    def __init__(self, events, *, fail_close=False, fail_prepare=False):
        super().__init__()
        self.events = events
        self.fail_prepare = fail_prepare
        self.recorders = []
        self.env = Resource(events, fail_close)
        self.sensors = [self.env]
        self.task = self.env

    close = ScheduledRoboDojoRuntime.close

    def prepare(self, seeds, *, generation=None, **metadata):
        seeds, ids, directories, active = self.validate_prepare(seeds, **metadata)
        self.started = self.prepared = False
        if self.fail_prepare:
            raise RuntimeError("unstable layout")
        self.active_envs = active
        result = []
        for c in self.contexts:
            info = c.reset(seed=seeds[c.env_index], episode_id=ids[c.env_index], generation=generation)
            result.append({**info.to_dict(), "env_index": c.env_index, "generation": c.generation})
        self.prepared = True
        return {"environments": result}


class Resource:
    def __init__(self, events, fail_close):
        self.events, self.fail_close = events, fail_close
        self.cycle = self

    def close(self):
        self.events.append(("close", current_thread().name))
        if self.fail_close:
            raise RuntimeError("stage close failed")


class GroupStageRebuildTests(unittest.TestCase):
    def make_loop(self, **options):
        events, groups, resources = [], [], []

        def factory():
            if resources:
                self.assertIsNone(resources[-1](), "old stage graph survived until new allocation")
            events.append(("create", current_thread().name))
            group = RebuildGroup(events, **(options if not groups else {}))
            resources.append(weakref.ref(group.env))
            groups.append(group)
            return group

        loop = ScheduledSimulatorLoop(factory, rebuild_on_group=True)
        loop.start()
        self.addCleanup(loop.close)
        return loop, groups, events

    def prepare(self, loop, **kwargs):
        return loop.call("group_prepare", owner_session="coordinator", seeds=[3, 7], **kwargs)

    def stop_group(self, loop, prepared):
        for member in prepared["environments"]:
            i = member["env_index"]
            identity = {"owner_session": f"client{i}", "env_index": i,
                        "expected_episode": member["episode_id"], "expected_generation": member["generation"]}
            loop.call("env_bind", **identity)
            loop.call("safe_hold", **identity)

    def test_rebuild_after_all_finish_collects_resources_and_advances_identity(self):
        loop, groups, events = self.make_loop()
        first = self.prepare(loop)
        old_contexts = list(groups[0].contexts)
        self.stop_group(loop, first)
        second = self.prepare(loop)
        self.assertEqual([m["generation"] for m in second["environments"]], [2, 2])
        self.assertNotEqual(first["environments"][0]["episode_id"], second["environments"][0]["episode_id"])
        self.assertIsNone(groups[0].env)
        self.assertEqual(groups[0].contexts, [])
        self.assertTrue(all(c.runtime._closed for c in old_contexts))
        self.assertEqual(events, [("create", "asyncsim-simulator"), ("close", "asyncsim-simulator"),
                                  ("create", "asyncsim-simulator")])
        stale = first["environments"][0]
        with self.assertRaises(ValueError):
            loop.call("submit_action_chunk", owner_session="client0", env_index=0,
                      expected_episode=stale["episode_id"], expected_generation=1, chunk=None)
        with self.assertRaisesRegex(Exception, "does not match|generation"):
            loop.call("env_bind", owner_session="client0", env_index=0,
                      expected_episode=second["environments"][0]["episode_id"], expected_generation=1)
        self.assertEqual(loop.call("health")["episode_lifecycle"]["execution"], "rebuild_stage_per_group_v1")

    def test_live_peer_or_handoff_prevents_teardown_without_losing_bindings(self):
        loop, groups, events = self.make_loop()
        first = self.prepare(loop)
        group = groups[0]
        loop._bindings = {0: "client0", 1: "client1"}
        group.started = True
        group.contexts[0].gate.stop("episode_complete")
        for handoff in (False, True):
            if handoff:
                c = group.contexts[1]
                c.gate.begin(RequestIdentity(1, c.runtime.episode_id, 1, "pending"), 0)
            with self.assertRaisesRegex(RuntimeError, "must stop"):
                self.prepare(loop)
            self.assertEqual(loop._bindings, {0: "client0", 1: "client1"})
            self.assertEqual(len(groups), 1)
            self.assertEqual(len(events), 1)
        group.started = False

    def test_invalid_metadata_and_unfetched_physics_do_not_destroy_stage(self):
        loop, groups, events = self.make_loop()
        self.prepare(loop)
        with self.assertRaises(ValueError):
            self.prepare(loop, episode_ids=["only-one"])
        groups[0].contexts[0].runtime._prepared_tick = (0.004, 0.004)
        with self.assertRaisesRegex(RuntimeError, "physics fetches"):
            self.prepare(loop)
        self.assertEqual(len(events), 1)

    def test_failed_layout_rebuilds_on_retry(self):
        loop, groups, _ = self.make_loop(fail_prepare=True)
        with self.assertRaisesRegex(RuntimeError, "unstable"):
            self.prepare(loop)
        second = self.prepare(loop)
        self.assertEqual(len(groups), 2)
        self.assertEqual(second["environments"][0]["generation"], 2)

    def test_failed_close_is_sticky_and_disables_stepping(self):
        loop, groups, _ = self.make_loop(fail_close=True)
        first = self.prepare(loop)
        self.stop_group(loop, first)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "restart the simulator"):
                self.prepare(loop)
        self.assertFalse(loop.call("health")["ready"])
        self.assertFalse(loop._should_tick())
        self.assertEqual(len(groups), 1)
        self.assertIsNone(groups[0].env)

    def test_factory_is_required_and_per_env_rebuild_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "factory"):
            ScheduledSimulatorLoop(FakeGroup(), rebuild_on_group=True)
        with self.assertRaisesRegex(ValueError, "group boundaries"):
            ScheduledSimulatorLoop(FakeGroup, rebuild_on_reset=True)
