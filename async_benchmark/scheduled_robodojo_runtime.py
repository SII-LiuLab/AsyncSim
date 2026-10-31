"""Fixed trial groups sharing one RoboDojo task/context, with scene-local runtimes."""

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

from async_benchmark.robodojo_runtime import _control_period
from async_runtime.adapters.action_adapter import ActionAdapter
from async_runtime.adapters.canonical_joint_mapper import CanonicalJointMapper
from async_runtime.adapters.render_adapter import RenderAdapter
from async_runtime.adapters.scoped_reward_adapter import ScopedRewardAdapter
from async_runtime.adapters.sensor_adapter import SensorAdapter
from async_runtime.adapters.task_adapter import TaskAdapter
from async_runtime.clock import DeterministicClock
from async_runtime.env_context import EnvContext
from async_runtime.episode import EpisodeState
from async_runtime.multi_scene_stepper import MultiSceneStepper
from async_server.recording import RoboDojoVideoRecorder


class ScheduledRoboDojoRuntime:
    """prepare/reset once -> bind sessions -> start -> finish all -> next group."""

    def __init__(self, env, profile, *, control_chain="joint", handoff_timeout_s=10.0):
        if control_chain not in {"joint", "motor", "native_joint", "native_eef"}:
            raise ValueError("unsupported scheduled control chain")
        self.env, self.profile, self.control_chain = env, profile, control_chain
        self.num_envs = env.num_envs
        required = {"proprio.canonical_joint_state"}
        if control_chain == "motor":
            required.add("proprio.motor_joint_state")
        if required - set(profile.streams):
            raise ValueError(f"scheduled profile lacks required streams: {sorted(required - set(profile.streams))}")
        self.contexts = []
        self.recorders, self.sensors = [], []
        self.started = False
        self.stepper = None
        self.task = TaskAdapter(env, scoped_rewards=ScopedRewardAdapter(env.reward_manager))
        self.handoff_timeout_s = handoff_timeout_s
        if not math.isfinite(handoff_timeout_s) or handoff_timeout_s <= 0:
            raise ValueError("handoff timeout must be finite and positive")
        self.layout_hashes = []
        self._closed = False
        self.prepared = False
        self.active_envs = tuple(range(self.num_envs))

    def validate_prepare(self, seeds, *, episode_ids=None, recording_directories=None, active_envs=None):
        if self._closed:
            raise RuntimeError("scheduled runtime is closed")
        if any(c.runtime._prepared_tick is not None for c in self.contexts):
            raise RuntimeError("all physics fetches must finish before a group reset")
        if self.started and any(c.gate.runnable or c.gate.pending is not None for c in self.contexts):
            raise RuntimeError("all environments must stop before a group reset")
        seeds = list(seeds)
        if len(seeds) != self.num_envs or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
            raise ValueError("prepare requires one layout seed per environment")
        active = tuple(range(self.num_envs)) if active_envs is None else tuple(active_envs)
        if (
            not active
            or len(set(active)) != len(active)
            or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < self.num_envs for i in active)
        ):
            raise ValueError("active_envs must select distinct valid group members")
        episode_ids = list(episode_ids) if episode_ids is not None else [None] * self.num_envs
        directories = list(recording_directories) if recording_directories is not None else [None] * self.num_envs
        if len(episode_ids) != self.num_envs or len(directories) != self.num_envs:
            raise ValueError("group member metadata length mismatch")
        if any(value is not None and (not isinstance(value, str) or not value.strip()) for value in episode_ids):
            raise ValueError("episode IDs must be nonempty strings or None")
        return seeds, episode_ids, directories, active

    def prepare(self, seeds, *, episode_ids=None, recording_directories=None, active_envs=None, generation=None):
        seeds, episode_ids, directories, active = self.validate_prepare(
            seeds, episode_ids=episode_ids, recording_directories=recording_directories, active_envs=active_envs,
        )
        for recorder in self.recorders:
            recorder.abort()
        for context in self.contexts:
            context.runtime.safe_hold()
            context.action_adapter.reset()
        self.started = False
        self.prepared = False
        self.env.scheduled_initializing = True
        self.env.scheduled_layout_rejections = {}
        paths = [Path(self.env.seed_manager.seed_info[seed]["scene_layout"]) for seed in seeds]
        self.layout_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        self.task.reset(seed=seeds)
        if self.layout_hashes != [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]:
            raise RuntimeError("a fixed trial layout changed during group initialization")
        self.env.initialize_scene_state(seeds)
        if not self.contexts:
            self._build_contexts()
        rejected = self.env.scheduled_layout_rejections
        self.active_envs = tuple(i for i in active if i not in rejected)
        result = []
        for c, recorder in zip(self.contexts, self.recorders):
            result.append(
                {
                    **c.reset(
                        generation=generation,
                        seed=seeds[c.env_index],
                        episode_id=episode_ids[c.env_index],
                        recording_directory=directories[c.env_index],
                    ).to_dict(),
                    "env_index": c.env_index,
                    "generation": c.generation,
                }
            )
            result[-1]["layout_sha256"] = self.layout_hashes[c.env_index]
            result[-1]["active"] = c.env_index in self.active_envs
            if c.env_index in active and c.env_index in rejected:
                result[-1]["skipped_layout"] = dict(rejected[c.env_index])
            if c.env_index in self.active_envs:
                recorder.start(directories[c.env_index])
            else:
                c.gate.stop("inactive_trial_slot")
        self.prepared = True
        return {"environments": result}

    def _build_contexts(self):
        env, profile = self.env, self.profile
        if abs(float(env.dt) - profile.clock.physics_dt_s) > 1e-12:
            raise ValueError("profile physics dt must match actual PhysX substep")
        mapper = CanonicalJointMapper(env.robot_manager)
        factory = None
        if self.control_chain == "motor":
            from async_runtime.adapters.motor_joint_mapper import MotorJointMapper, physical_motor_control_factory

            mapper = MotorJointMapper(env.robot_manager)
            factory = physical_motor_control_factory(ActionAdapter._load_meta_control_factory())
        for i, (path, code) in enumerate(zip(env.scene_physics.scene_paths, env.scene_physics.scene_ids)):
            recorder = RoboDojoVideoRecorder(env.obs_manager.collect_freq, env_index=i)
            # Each RenderAdapter fences its own sampling event. The shared epoch
            # only invalidates a fence after peer rendering; it never publishes streams.
            render = RenderAdapter(
                SimpleNamespace(render_for_capture=env.render),
                version_provider=lambda i=i: (env.scene_states.versions[i], env.scene_renderer.epoch),
            )
            extractors = {"proprio.canonical_joint_state": mapper.state_payload}
            if self.control_chain == "motor":
                extractors["proprio.motor_joint_state"] = mapper.state_payload
            sensors = SensorAdapter(
                env.obs_manager,
                env_idx_list=[i],
                render_adapter=render,
                stream_extractors=extractors,
                on_vision_snapshot=recorder.record,
                version_provider=lambda i=i: env.scene_states.versions[i],
                observation_reader=env.read_scheduled_observation,
                copy_payload=True,
            )
            runtime = profile.create_runtime({s: sensors.capture for s in profile.streams}, clock=DeterministicClock())

            def control_complete(indices, runtime=runtime, i=i):
                status = self.task.control_step_complete(indices)
                if status.done[i] and runtime.state in {EpisodeState.RUNNING, EpisodeState.SAFE_HOLD}:
                    runtime.mark_done(status.success[i])

            actions = ActionAdapter(
                env,
                env_idx_list=[i],
                canonical_mapper=mapper,
                meta_control_factory=factory,
                direct_motor_targets=self.control_chain == "motor",
                on_control_step=control_complete,
                control_dt_s=_control_period(env, runtime.physics_dt),
            )
            if self.control_chain in {"native_joint", "native_eef"}:
                from async_runtime.adapters.native_eef import NativeEEFActionAdapter, NativeJointActionAdapter

                adapter_type = (
                    NativeJointActionAdapter if self.control_chain == "native_joint" else NativeEEFActionAdapter
                )
                actions = adapter_type(
                    env,
                    env_idx_list=[i],
                    canonical_mapper=mapper,
                    on_control_step=control_complete,
                    control_dt_s=_control_period(env, runtime.physics_dt),
                )
                if self.control_chain == "native_joint":
                    sensors.stream_extractors["proprio.canonical_joint_state"] = actions.state_payload
                else:
                    if "proprio.canonical_eef_state" not in profile.streams:
                        raise ValueError("native EEF requires proprio.canonical_eef_state")
                    sensors.stream_extractors["proprio.canonical_eef_state"] = actions.state_payload
            actions.bind(runtime)
            runtime.set_physics_handler(None)
            runtime.add_reset_handler(sensors.reset)
            runtime.add_close_handler(recorder.abort)
            runtime.set_result_provider(lambda i=i: self._result(i))
            self.contexts.append(EnvContext(i, path, code, runtime, actions, env.scene_states))
            self.contexts[-1].gate.handoff_timeout_s = self.handoff_timeout_s
            self.recorders.append(recorder)
            self.sensors.append(sensors)
        self.stepper = MultiSceneStepper(
            self.contexts,
            env.scene_physics,
            realtime=profile.clock.mode == "realtime",
            speed_factor=profile.clock.speed_factor,
        )

    def start(self):
        if self._closed:
            raise RuntimeError("scheduled runtime is closed")
        if not self.prepared:
            raise RuntimeError("prepare must precede start")
        self.started = True
        return {"started": True}

    def tick(self):
        if self.started:
            self.stepper.tick()

    def _result(self, i):
        status = self.task.status()
        result = {
            "success_rate": float(status.success[i]),
            "score": status.scores[i],
            "episode_count": int(status.done[i]),
            "action_count": status.action_count[i],
            "env_index": i,
            "done": status.done[i],
            "success": status.success[i],
        }
        result["layout_sha256"] = self.layout_hashes[i]
        result.update(
            evaluation_dt_s=_control_period(self.env, self.profile.clock.physics_dt_s),
            evaluation_steps=status.action_count[i],
        )
        if hasattr(self.contexts[i].action_adapter, "audit"):
            result["native_control_audit"] = self.contexts[i].action_adapter.audit()
            result["execution_contract"] = result["native_control_audit"]
        if status.done[i]:
            result["videos"] = self.recorders[i].finish(status.success[i])
        return result

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.started = self.prepared = False
        first_error = None
        try:
            for c in self.contexts:
                c.gate.stop("group_closed")
                try:
                    c.runtime.close()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
            try:
                self.env.close()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        finally:
            # A retained old group must not retain stage-bound adapters or IK.
            self.contexts.clear()
            self.sensors.clear()
            self.recorders.clear()
            self.stepper = self.task = self.env = None
        if first_error is not None:
            raise first_error
