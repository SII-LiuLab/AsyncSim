"""Episode replacement closes the old stage and cannot reuse its bindings."""

from dataclasses import replace
from threading import current_thread
import unittest
import weakref

from async_runtime.episode import AsyncEpisodeRuntime
from async_server.runtime import EpisodeMismatchError, SimulatorLoop, SimulatorLoopError
from tests.test_async_server import make_runtime
from tests.test_canonical_robodojo import CanonicalRoboDojoTests
from tests.test_native_atomic_action import AtomicNativeActionTests
from async_runtime.adapters.native_eef import NativeEEFActionAdapter, NativeJointActionAdapter
from async_runtime.action_chunk import CanonicalActionChunk


class EpisodeStageRebuildTests(unittest.TestCase):
    def test_closed_runtime_cannot_resume_using_released_adapters(self):
        runtime = make_runtime()
        runtime.reset()
        runtime.close()
        self.assertEqual(runtime.tick(), [])
        with self.assertRaisesRegex(RuntimeError, "closed runtime"):
            runtime.reset()

    def test_old_adapter_graph_is_released_before_allocating_new_stage(self):
        references = []

        class Adapter:
            def __init__(self):
                self.cycle = self

            def close(self):
                pass

            def capture(self, _stream, _ts):
                return 0

        def factory():
            if references:
                self.assertIsNone(references[-1](), "old IK/adapter graph is still alive")
            adapter = Adapter()
            references.append(weakref.ref(adapter))
            runtime = make_runtime()
            runtime.add_close_handler(adapter.close)
            runtime.register_stream("old-resource", 1, adapter.capture)
            return runtime

        loop = SimulatorLoop(factory, rebuild_on_reset=True)
        loop.start()
        try:
            loop.call("reset")
            loop.call("reset")
            self.assertIsNone(references[0]())
        finally:
            loop.close()

    def test_requires_a_factory(self):
        with self.assertRaisesRegex(ValueError, "factory"):
            SimulatorLoop(make_runtime(), rebuild_on_reset=True)

    def test_close_precedes_new_factory_and_runs_on_owner_thread(self):
        events, runtimes = [], []

        def factory():
            index = len(runtimes)
            events.append(("create", index, current_thread().name))
            runtime = make_runtime()
            runtime.add_close_handler(lambda: events.append(("close", index, current_thread().name)))
            runtimes.append(runtime)
            return runtime

        loop = SimulatorLoop(factory, rebuild_on_reset=True)
        loop.start()
        try:
            first = loop.call("reset", seed=3)
            second = loop.call("reset", seed=4, recording_directory="/tmp/episode-two")
            self.assertNotEqual(first["episode_id"], second["episode_id"])
            self.assertEqual(len(runtimes), 2)
            self.assertEqual(runtimes[1].seed, 4)
            self.assertEqual(runtimes[1].recording_directory, "/tmp/episode-two")
            with self.assertRaises(EpisodeMismatchError):
                loop.call("get_metrics", expected_episode=first["episode_id"])
            health = loop.call("health")
            self.assertEqual(health["episode_lifecycle"]["runtime_generation"], 2)
            self.assertEqual(events, [("create", 0, "asyncsim-simulator"),
                                      ("close", 0, "asyncsim-simulator"),
                                      ("create", 1, "asyncsim-simulator")])
        finally:
            loop.close()
        self.assertEqual(events[-1], ("close", 1, "asyncsim-simulator"))
        self.assertEqual(sum(event[0] == "close" for event in events), 2)

    def test_bundle_adapters_and_sensor_cache_are_recreated(self):
        bundles, environments = [], []

        def factory():
            env, bundle = CanonicalRoboDojoTests().make_bundle()
            environments.append(env)
            bundles.append(bundle)
            return bundle.runtime

        loop = SimulatorLoop(factory, rebuild_on_reset=True)
        # Drive dispatch on this thread to inspect the exact reset boundary.
        loop._runtime = factory()
        loop._runtime_generation = 1
        loop._dispatch("reset", {})
        loop.runtime.tick()
        self.assertIsNotNone(bundles[0].sensors._cache)
        first_steps = environments[0].physics_steps
        loop._dispatch("reset", {})
        for name in ("runtime", "task", "sensors", "actions", "render"):
            self.assertIsNot(getattr(bundles[0], name), getattr(bundles[1], name))
        self.assertIsNone(bundles[1].sensors._cache)
        self.assertEqual(bundles[1].task.status().action_count, (0,))
        loop.runtime.tick()
        self.assertEqual(environments[0].physics_steps, first_steps)
        self.assertEqual(environments[1].physics_steps, 1)
        loop.runtime.close()

    def test_failed_reset_is_followed_by_a_clean_runtime(self):
        built, closed = [], []

        def factory():
            runtime = make_runtime()
            if not built:
                def unstable():
                    raise RuntimeError("unstable layout")
                runtime.add_reset_handler(unstable)
            runtime.add_close_handler(lambda: closed.append(runtime))
            built.append(runtime)
            return runtime

        loop = SimulatorLoop(factory, rebuild_on_reset=True)
        loop.start()
        try:
            with self.assertRaisesRegex(RuntimeError, "unstable layout"):
                loop.call("reset")
            self.assertFalse(loop.call("health")["ready"])
            second = loop.call("reset")
            self.assertEqual(second["episode_id"], "episode-000002")
            self.assertEqual(closed, [built[0]])
            self.assertTrue(loop.call("health")["ready"])
        finally:
            loop.close()

    def test_close_or_factory_failure_requires_process_restart(self):
        for failure in ("close", "factory", "same_runtime"):
            with self.subTest(failure=failure):
                built, closed = [], []

                def factory():
                    if built:
                        if failure == "factory":
                            raise RuntimeError("cannot construct stage")
                        if failure == "same_runtime":
                            return built[0]
                    runtime = make_runtime()

                    def close():
                        closed.append(runtime)
                        if failure == "close":
                            raise RuntimeError("cannot destroy stage")

                    runtime.add_close_handler(close)
                    built.append(runtime)
                    return runtime

                loop = SimulatorLoop(factory, rebuild_on_reset=True)
                loop.start()
                try:
                    loop.call("reset")
                    for _ in range(2):
                        with self.assertRaisesRegex(SimulatorLoopError, "restart the simulator"):
                            loop.call("reset")
                    self.assertFalse(loop.call("health")["ready"])
                    self.assertFalse(loop._should_tick())
                    self.assertEqual(len(built), 1)
                    self.assertEqual(closed, built)
                finally:
                    loop.close()

    def test_native_chunks_and_strict_pause_survive_each_rebuild(self):
        for adapter_class in (NativeJointActionAdapter, NativeEEFActionAdapter):
            with self.subTest(action_space=adapter_class.action_space):
                environments, adapters = [], []

                def factory():
                    env, adapter, runtime = AtomicNativeActionTests().fixture(adapter_class)
                    environments.append(env)
                    adapters.append(adapter)
                    runtime.register_stream("camera.head.rgb", 25, lambda _s, _ts: len(environments))
                    return runtime

                loop = SimulatorLoop(factory, rebuild_on_reset=True, pause_when_idle=True)
                loop._runtime = factory()
                loop._runtime_generation = 1
                for index in range(3):
                    info = loop._dispatch("reset", {})
                    self.assertEqual(info["episode_id"], f"episode-{index + 1:06d}")
                    self.assertFalse(loop._should_tick())
                    self.assertEqual(loop.runtime.clock.now(), 0)
                    self.assertEqual(environments[-1].sim._sim_step_counter, 0)
                    self.assertEqual(adapters[-1].records, [])
                    observation = loop.runtime.get_latest("camera.head.rgb")
                    self.assertEqual(observation.payload, index + 1)
                    command = replace(AtomicNativeActionTests().command(adapter_class),
                                      episode_id=info["episode_id"])
                    packet = CanonicalActionChunk((command,), .04)
                    loop._dispatch("submit_action_chunk", {"chunk": packet})
                    for _ in range(10):
                        self.assertTrue(loop._should_tick())
                        loop._tick_once()
                    self.assertFalse(loop._should_tick())
                    self.assertEqual(adapters[-1].native_ticks, 10)
                    self.assertEqual(environments[-1].sim._sim_step_counter, 10)
                self.assertEqual([env.sim._sim_step_counter for env in environments], [10, 10, 10])
                loop.runtime.close()

    def test_replacement_revalidates_strict_pause_contract(self):
        _, _, first = AtomicNativeActionTests().fixture(NativeJointActionAdapter)
        invalid = AsyncEpisodeRuntime()
        closed = []
        invalid.add_close_handler(lambda: closed.append(True))
        runtimes = iter((first, invalid))
        loop = SimulatorLoop(lambda: next(runtimes), rebuild_on_reset=True, pause_when_idle=True)
        loop.start()
        try:
            loop.call("reset")
            with self.assertRaisesRegex(SimulatorLoopError, "restart the simulator"):
                loop.call("reset")
            self.assertEqual(closed, [True])
            self.assertFalse(loop.call("health")["ready"])
        finally:
            loop.close()


if __name__ == "__main__":
    unittest.main()
