"""RoboDojo lifecycle hooks for one stage and N explicitly stepped scenes."""

from async_runtime.adapters.physics_scene_adapter import PhysicsSceneAdapter
from async_runtime.adapters.render_adapter import SceneRenderCoordinator
from async_runtime.adapters.scene_state_adapter import SceneStateAdapter


class ScheduledRoboDojoMixin:
    native_eef_control = True
    native_control_source = "async_server.robodojo.AsyncRoboDojoEnv.convert_policy_action"

    def __init__(self, *args, gpu_dynamics=True, **kwargs):
        self.scheduled_initializing = True
        self.scene_physics = None
        self.scene_states = None
        self._startup_subscription = None
        self._gpu_dynamics = gpu_dynamics
        self._topology_dirty = False
        self._scheduled_closing = False
        self.scheduled_layout_rejections = {}
        self.scene_renderer = SceneRenderCoordinator(render_pass=self._render_without_physics)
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
        original_relocate = self.scene_manager.relocate_stale_objects

        def relocate_stale_objects(*args, **kwargs):
            # 房间重载也会直接删除 prim，必须在旧对象第一次读写前刷新句柄。
            if not self._scheduled_closing:
                self._refresh_tensor_views()
            return original_relocate(*args, **kwargs)

        self.scene_manager.relocate_stale_objects = relocate_stale_objects
        original_delete = self.scene_manager.delete_scene_object

        def delete_scene_object(obj):
            if self._scheduled_closing:
                return original_delete(obj)
            if hasattr(obj, "particle_system_path") and not self.scheduled_initializing:
                raise RuntimeError("particle topology changes require group initialization")
            if self._topology_dirty:
                self._refresh_tensor_views()
            result = original_delete(obj)
            if hasattr(obj, "particle_system_path"):
                paths = self._particle_paths(obj)
                self.scene_physics.release_particle_object(paths)
            self._topology_dirty = True
            return result

        self.scene_manager.delete_scene_object = delete_scene_object
        original_instantiate = self.scene_manager.instantiate_object_wrapper

        def instantiate(
            obj_type, prim_path, usd_path, primitive_type, env_id, default_pos, default_ori, scale, inst_cfg
        ):
            if obj_type in {"garment", "fluid"}:
                if not self.scheduled_initializing:
                    raise RuntimeError("particle topology changes require group initialization")
                if not self._gpu_dynamics:
                    raise ValueError("garment/fluid require --scene-dynamics gpu with CPU readback")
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
            if obj_type in {"garment", "fluid"}:
                self.scene_physics.bind_particle_object(env_id, obj.particle_system_path, self._particle_paths(obj))
            self.scene_physics.bind_owners()
            self._topology_dirty = True
            return obj

        self.scene_manager.instantiate_object_wrapper = instantiate
        self._original_global_step = context.step

        def reject_global_step(*args, **kwargs):
            raise RuntimeError("global SimulationContext.step is forbidden in multi_physics_scene mode")

        context.step = reject_global_step

    def close(self):
        # 原生 close 会销毁所有 actor 并替换 stage，销毁途中不能重建 tensor 绑定。
        self._scheduled_closing = True
        try:
            return super().close()
        finally:
            physics = getattr(self, "scene_physics", None)
            if physics is not None:
                physics.clear_particle_bindings()
            if self._startup_subscription is not None:
                self._startup_subscription.unsubscribe()
                self._startup_subscription = None

    @staticmethod
    def _particle_paths(obj):
        """读取原生对象公开的粒子集路径，不根据目录名称猜测归属。"""
        if hasattr(obj, "particle_point_instancer_path"):
            return [obj.particle_point_instancer_path]
        return [obj.mesh_prim_path]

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
        self.scene_physics.bind_owners()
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
        for row in self.scene_manager._articulation_objects:
            for obj in row.values():
                view = obj._articulation_view
                view._on_physics_ready(None)
                physical = view._physics_view
                if physical.count != view.count or physical.max_dofs != view.num_dof:
                    raise RuntimeError(
                        f"scene articulation refresh mismatch: {obj.prim_path}: "
                        f"count={physical.count}/{view.count}, dofs={physical.max_dofs}/{view.num_dof}"
                    )
                obj._scheduled_tensor_view = fresh
        if self.scene_states is not None:
            self.scene_states.reset(tensor_view=fresh)
        self._topology_dirty = False

    def _handle_saved_layout_failure(self, *, success, unstable_envs, invalid_layout_envs):
        """只隔离能明确归属到 env 的布局错误，不吞掉未知初始化错误。"""
        rejected = set(unstable_envs) | set(invalid_layout_envs)
        if not rejected or any(type(i) is not int or not 0 <= i < self.num_envs for i in rejected):
            return False
        for i in rejected:
            self.scheduled_layout_rejections[i] = {
                "reason": "invalid_saved_layout" if i in invalid_layout_envs else "unstable_layout",
            }
            self.success[i] = False
            self.end_flag[i] = True
        return True

    def render(self):
        self.scene_renderer.render()

    def _render_without_physics(self):
        import omni.timeline
        from env.camera_manager.capture.render_sync import zero_delay_active

        self.scene_physics.assert_disabled()
        if not zero_delay_active():
            raise RuntimeError("scheduled cameras require synchronous zero-delay Kit render settings")
        timeline = omni.timeline.get_timeline_interface()
        auto_update = timeline.is_auto_updating()
        timeline.set_auto_update(False)
        try:
            # Native render disables playSimulations and waits for this frame.
            # Replicator orchestration depends on a global capture/timeline
            # clock, which cannot represent independently stepped scenes.
            self._scheduled_backend.sim.render()
        finally:
            timeline.set_auto_update(auto_update)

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
