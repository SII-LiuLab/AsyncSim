"""The native stage close must prove its postconditions, not just return."""

from contextlib import redirect_stdout
import io
import json
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from async_server.robodojo import _close_and_verify_stage, create_async_robodojo_env


class StageCloseTests(unittest.TestCase):
    def stage(self, name):
        return SimpleNamespace(GetRootLayer=lambda: SimpleNamespace(identifier=name))

    def run_close(self, close, state):
        omni, usd, timeline = (ModuleType(name) for name in ('omni', 'omni.usd', 'omni.timeline'))
        usd.get_context = lambda: SimpleNamespace(get_stage=lambda: state['stage'])
        timeline.get_timeline_interface = lambda: SimpleNamespace(is_playing=lambda: state['playing'])
        omni.usd, omni.timeline = usd, timeline
        sim = ModuleType('isaaclab.sim')
        sim.SimulationContext = SimpleNamespace(instance=lambda: state['simulation'])
        modules = {m.__name__: m for m in (omni, usd, timeline, sim)}
        output = io.StringIO()
        with patch.dict(sys.modules, modules), redirect_stdout(output):
            _close_and_verify_stage(close)
        return json.loads(output.getvalue())

    def test_native_close_must_replace_stage_release_context_and_stop_timeline(self):
        state = {'stage': self.stage('old'), 'simulation': object(), 'playing': True}

        def close():
            state.update(stage=self.stage('new'), simulation=None, playing=False)

        result = self.run_close(close, state)
        self.assertEqual(result, {'event': 'robodojo_stage_teardown_verified',
                                  'previous_stage': 'old', 'replacement_stage': 'new'})

    def test_swallowed_stage_close_failure_is_detected(self):
        for stage in (None, self.stage('old')):
            state = {'stage': self.stage('old'), 'simulation': None, 'playing': False}

            def close():
                state['stage'] = stage

            with self.subTest(stage=stage), self.assertRaisesRegex(RuntimeError, 'stage was not replaced'):
                self.run_close(close, state)

    def test_live_context_or_playing_timeline_fails_closed(self):
        for simulation, playing, message in ((object(), False, 'SimulationContext'), (None, True, 'timeline')):
            state = {'stage': self.stage('old'), 'simulation': simulation, 'playing': playing}

            def close():
                state['stage'] = self.stage('new')

            with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                self.run_close(close, state)

    def test_native_close_exception_is_not_hidden(self):
        state = {'stage': self.stage('old'), 'simulation': None, 'playing': False}

        def close():
            raise RuntimeError('native shutdown failed')

        with self.assertRaisesRegex(RuntimeError, 'native shutdown failed'):
            self.run_close(close, state)

    def test_factory_environment_close_resets_observations_and_verifies_native_teardown(self):
        for replace_stage in (False, True):
            events = []
            state = {'stage': self.stage('old'), 'simulation': None, 'playing': False}

            class Task:
                def __init__(self, config, app):
                    self.num_envs, self.dt, self.env_seed_list = 1, .004, [0]
                    self.scene_manager = SimpleNamespace(layout_manager=SimpleNamespace())
                    self.capture_manager = SimpleNamespace()

                def close(self):
                    events.append('native_close')
                    if replace_stage:
                        state['stage'] = self_stage('new')

            self_stage = self.stage
            modules = {}
            values = {
                'env.global_configs': {'BENCHMARK': 'RoboDojo'},
                'env.observation_manager.obs_manager': {'ObsManager': lambda **kw: SimpleNamespace(
                    reset=lambda: events.append('observation_reset'))},
                'env.seed_manager.seed_manager': {'SeedManager': lambda cfg: SimpleNamespace(init_eval=lambda: None)},
                'utils.cluttered_generator': {'UnStableError': RuntimeError},
                'utils.pipeline_utils': {'get_robot_action_dim_info': lambda **kw: {}},
            }
            for name, attributes in values.items():
                modules[name] = ModuleType(name)
                vars(modules[name]).update(attributes)
            registry = SimpleNamespace(load_task_class=lambda name: (name, Task))
            with patch.dict(sys.modules, modules), \
                    patch('async_server.robodojo.importlib.import_module', return_value=registry):
                env = create_async_robodojo_env(SimpleNamespace(eval_cfg={'task_name': 'insert_key'}), None)
            with self.subTest(replace_stage=replace_stage), patch(
                'async_server.robodojo._close_and_verify_stage',
                side_effect=lambda close: self.run_close(close, state),
            ) as verified_close:
                if replace_stage:
                    env.close()
                else:
                    with self.assertRaisesRegex(RuntimeError, 'stage was not replaced'):
                        env.close()
                verified_close.assert_called_once()
                self.assertIs(verified_close.call_args.args[0].__self__, env)
            self.assertEqual(events, ['observation_reset', 'native_close'])

    def test_silent_native_failure_blocks_factory_and_requires_process_restart(self):
        from async_server.runtime import SimulatorLoop, SimulatorLoopError
        from tests.test_async_server import make_runtime

        state = {'stage': self.stage('old'), 'simulation': None, 'playing': False}
        created = []

        def factory():
            runtime = make_runtime()
            runtime.add_close_handler(lambda: self.run_close(lambda: None, state))
            created.append(runtime)
            return runtime

        loop = SimulatorLoop(factory, rebuild_on_reset=True)
        loop.start()
        try:
            loop.call('reset')
            for _ in range(2):
                with self.assertRaisesRegex(SimulatorLoopError, 'restart the simulator'):
                    loop.call('reset')
            self.assertEqual(len(created), 1)
            self.assertFalse(loop.call('health')['ready'])
            self.assertFalse(loop._should_tick())
        finally:
            loop.close()
