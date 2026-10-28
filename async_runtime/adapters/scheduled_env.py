"""RoboDojo lifecycle hooks for one stage and N explicitly stepped scenes."""

from async_runtime.adapters.physics_scene_adapter import PhysicsSceneAdapter
from async_runtime.adapters.render_adapter import SceneRenderCoordinator
from async_runtime.adapters.scene_state_adapter import SceneStateAdapter


class ScheduledRoboDojoMixin:
    native_eef_control = True
    native_control_source = "async_server.robodojo.AsyncRoboDojoEnv.convert_policy_action"

    def __init__(self, *args, gpu_dynamics=False, **kwargs):
        self.scheduled_initializing = True
        self.scene_physics = None
        self.scene_states = None
        self._startup_subscription = None
        self._gpu_dynamics = gpu_dynamics
        self._topology_dirty = False
        self.scene_renderer = SceneRenderCoordinator()
        super().__init__(*args, **kwargs)
        if str(self.device) != "cpu" or self.use_fabric:
            raise ValueError("multi-scene requires CPU tensors and use_fabric=False")
        if int(self.config.decimation) != 1:
            raise ValueError(
                "scheduled raw-substep control currently requires decimation=1; other values are not remapped"
            )

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        from isaacsim.core.simulation_manager import SimulationManager
        import omni.timeline

        self._scheduled_backend = sim
        context = sim.sim
        self.scene_physics = PhysicsSceneAdapter.install(
            context.stage,
            sim.scene.env_prim_paths,
            context.cfg.physics_prim_path,
            gpu_dynamics=self._gpu_dynamics,
        )
        self._startup_times = [0.0] * self.num_envs

        # Disabled scenes must be warmed before asset PLAY callbacks (order 10).
        def warmup(event):
            SimulationManager.initialize_physics()
            for i, code in enumerate(self.scene_physics.scene_ids):
                self.scene_physics.step(code, self.dt, 0.0)
                self._startup_times[i] = self.dt
            self._startup_subscription.unsubscribe()
            self._startup_subscription = None

        self._startup_subscription = (
            omni.timeline.get_timeline_interface()
            .get_timeline_event_stream()
            .create_subscription_to_pop_by_type(
                int(omni.timeline.TimelineEventType.PLAY),
                warmup,
                order=5,
            )
        )
        # SceneManager and camera reset helpers hold the backend, not TaskEnv.
        sim.sim_step = self.sim_step
        original_reload = self.scene_manager.reload_env_scene

        def reload_env_scene(*args, **kwargs):
            result = original_reload(*args, **kwargs)
            self.scene_physics.bind_owners()
            return result

        self.scene_manager.reload_env_scene = reload_env_scene
        original_delete = self.scene_manager.delete_scene_object

        def delete_scene_object(obj):
            if self._topology_dirty:
                self._refresh_tensor_views()
            return original_delete(obj)

        self.scene_manager.delete_scene_object = delete_scene_object
        original_instantiate = self.scene_manager.instantiate_object_wrapper

        def instantiate(
            obj_type, prim_path, usd_path, primitive_type, env_id, default_pos, default_ori, scale, inst_cfg
        ):
            if obj_type in {"garment", "fluid"}:
                raise ValueError(f"unsupported multi-scene object type: {obj_type}")
            if obj_type == "rigid":
                from isaacsim.core.utils.stage import add_reference_to_stage
                from pxr import UsdPhysics

                # SingleRigidPrim constructs a live tensor view in __init__.
                # Materialize and assign its actor before that read, not after
                # reload_env_scene returns. No task/placement logic is changed.
                prim = (
                    add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
                    if usd_path
                    else context.stage.GetPrimAtPath(prim_path)
                )
                UsdPhysics.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
                self.scene_physics.bind_owners()
                self.scene_physics.simulation.flush_changes()
                self.scene_physics.step(self.scene_physics.scene_ids[env_id], self.dt, self._startup_times[env_id])
                self._startup_times[env_id] += self.dt
                from isaacsim.core.simulation_manager import SimulationManager
                import omni.physics.tensors as tensors

                # Existing SimulationViews cannot read newly added actors on
                # this PhysX release. Give this constructor a fresh view only;
                # do not invalidate robot views or recreate the stage/context.
                fresh = tensors.create_simulation_view("torch")
                fresh.set_subspace_roots("/")
                original_view = SimulationManager._physics_sim_view
                try:
                    SimulationManager._physics_sim_view = fresh
                    obj = original_instantiate(
                        obj_type, prim_path, usd_path, primitive_type, env_id, default_pos, default_ori, scale, inst_cfg
                    )
                finally:
                    SimulationManager._physics_sim_view = original_view
                obj._scheduled_tensor_view = fresh
            else:
                obj = original_instantiate(
                    obj_type, prim_path, usd_path, primitive_type, env_id, default_pos, default_ori, scale, inst_cfg
                )
            self.scene_physics.bind_owners()
            self._topology_dirty = True
            return obj

        self.scene_manager.instantiate_object_wrapper = instantiate
        self._original_global_step = context.step

        def reject_global_step(*args, **kwargs):
            raise RuntimeError("global SimulationContext.step is forbidden in multi_physics_scene mode")

        context.step = reject_global_step

    def sim_step(self, render=True):
        if not self.scheduled_initializing:
            raise RuntimeError("runtime physics must be stepped by MultiSceneStepper, not env.sim_step")
        if self.scene_physics is None:
            raise RuntimeError("PhysicsScenes have not been installed")
        backend = self._scheduled_backend
        if self._topology_dirty:
            self._refresh_tensor_views()
        backend.scene.write_data_to_sim()
        for i, code in enumerate(self.scene_physics.scene_ids):
            self.scene_physics.step(code, self.dt, self._startup_times[i])
            self._startup_times[i] += self.dt
            if self.scene_states is not None:
                self.scene_states.after_fetch(i, self.dt)
        # During group initialization only, the native reset helpers still need
        # the mutable batched cache. It is never advanced during scheduled run.
        backend.scene.update(dt=self.dt)
        if render:
            self.render()
        return getattr(backend, "extras", {})

    def _refresh_tensor_views(self):
        """Refresh handles after group-only actor creation/deletion, without reset."""
        import weakref

        from isaacsim.core.simulation_manager import SimulationManager
        import omni.physics.tensors as tensors

        if not self.scheduled_initializing:
            raise RuntimeError("physics topology changes are forbidden while a group is running")
        self.scene_physics.simulation.flush_changes()
        fresh = tensors.create_simulation_view("torch")
        fresh.set_subspace_roots("/")
        SimulationManager._physics_sim_view = fresh
        for asset in self._scheduled_backend.scene.articulations.values():
            paths = asset.root_physx_view.prim_paths
            view = fresh.create_articulation_view(paths)
            if view.prim_paths != paths:
                raise RuntimeError("articulation layout changed during group reset")
            asset._root_physx_view = view
            asset._physics_sim_view = fresh
            asset._data._root_physx_view = weakref.proxy(view)
            asset._data._physics_sim_view = fresh
            for value in vars(asset._data).values():
                if hasattr(value, "timestamp"):
                    value.timestamp = -1.0
        for row in self.scene_manager._rigid_and_dynamic_objects:
            for obj in row.values():
                if hasattr(obj, "_rigid_prim_view"):
                    obj._rigid_prim_view._on_physics_ready(None)
                    obj._scheduled_tensor_view = fresh
        if self.scene_states is not None:
            self.scene_states.reset(tensor_view=fresh)
        self._topology_dirty = False

    def render(self):
        self.scene_renderer.render()

    def initialize_scene_state(self, seeds):
        if self.scene_states is None:
            self.scene_states = SceneStateAdapter(
                self._scheduled_backend.scene,
                env=self._scheduled_backend,
                seeds=seeds,
            )
            self.scene_states.bind_robot_reads(self.robot_manager)
        else:
            self.scene_states.reset()
            if self.scene_states.events is not None:
                from async_runtime.adapters.scene_state_adapter import SceneIntervalEvents

                self.scene_states.events = SceneIntervalEvents(self._scheduled_backend.event_manager, seeds=seeds)
        self._scheduled_backend.episode_length_buf[:] = 0
        self.scheduled_initializing = False

    def read_scheduled_observation(self, indices, needs_vision):
        obs = self.obs_manager
        if needs_vision:
            return obs.get_obs(env_idx_list=indices)
        # State streams must not implicitly capture cameras at state frequency.
        camera, capture = obs.camera_manager, obs.capture_manager
        try:
            obs.camera_manager = obs.capture_manager = None
            return obs.get_obs(env_idx_list=indices)
        finally:
            obs.camera_manager, obs.capture_manager = camera, capture

    def take_action_batch(self, actions, env_idx_list=None):
        """Nonblocking queue admission using the existing native converter."""
        indices = list(range(self.num_envs)) if env_idx_list is None else list(env_idx_list)
        if len(actions) != len(indices) or len(indices) != 1:
            raise ValueError("scheduled native planning requires exactly one env/action")
        sequences = [self.convert_policy_action(action, i) for action, i in zip(actions, indices)]
        self.robot_manager.control_manager.push(indices, sequences)

    def take_action(self, action):
        if self.num_envs != 1:
            raise ValueError("multi-env native planning must specify env_idx_list")
        self.take_action_batch([action], [0])
