"""Scene-local articulation histories without replacing mutable asset data."""

from contextlib import contextmanager
from functools import wraps
import random


class SceneStateAdapter:
    def __init__(self, scene, *, tensor_view=None, data_factory=None, env=None, seeds=None):
        if tensor_view is None:
            from isaacsim.core.simulation_manager import SimulationManager

            tensor_view = SimulationManager.get_physics_sim_view()
        if str(tensor_view.device) != "cpu":
            raise ValueError("multi-PhysicsScene requires CPU tensors/readback; GPU tensor views alias scene state")
        if data_factory is None:
            from isaaclab.assets import ArticulationData

            def data_factory(view):
                return ArticulationData(view, "cpu")

        self.scene, self.env = scene, env
        self.assets = tuple(scene.articulations.values())
        if getattr(scene, "rigid_objects", {}):
            raise ValueError("additional InteractiveScene rigid assets need a scoped write adapter")
        for asset in self.assets:
            if any(
                not getattr(actuator, "is_implicit_model", False)
                for actuator in getattr(asset, "actuators", {}).values()
            ):
                raise ValueError("scheduled robot writes currently require stateless implicit actuators")
        self.num_envs = scene.num_envs
        self.data = [[] for _ in range(self.num_envs)]
        self.views = [[] for _ in range(self.num_envs)]
        self._data_factory = data_factory
        for asset in self.assets:
            if len(asset.root_physx_view.prim_paths) != self.num_envs:
                raise ValueError("articulation view does not cover exactly all environments")
            for i, path in enumerate(asset.root_physx_view.prim_paths):
                view = tensor_view.create_articulation_view(path)
                if view.count != 1:
                    raise ValueError(f"expected one articulation in view {path}")
                data = data_factory(view)
                data.update(0.0)
                self.data[i].append(data)
                self.views[i].append(view)
        self.versions = [0] * self.num_envs
        self._original_getters = {}
        self.events = None
        if env is not None and getattr(env, "cfg", None) and env.cfg.events:
            self.events = SceneIntervalEvents(env.event_manager, seeds=seeds)

    def write(self, env_index):
        import torch

        saved = []
        inactive = [i for i in range(self.num_envs) if i != env_index]
        for asset in self.assets:
            for name in ("_instantaneous_wrench_composer", "_permanent_wrench_composer"):
                if getattr(getattr(asset, name, None), "active", False):
                    raise ValueError("external articulation wrenches need a scoped multi-scene adapter")
            # Implicit actuator.compute is stateless, but its diagnostic arrays
            # are batched. Restore inactive rows after native target processing.
            for container, names in [
                (asset._data, ("computed_torque", "applied_torque", "soft_joint_vel_limits", "gear_ratio"))
            ] + [
                (actuator, ("computed_effort", "applied_effort"))
                for actuator in getattr(asset, "actuators", {}).values()
            ]:
                for name in names:
                    value = getattr(container, name, None)
                    if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == self.num_envs:
                        saved.append((container, name, value[inactive].clone()))
        try:
            with self._read_data_scope():
                self.scene.write_data_to_sim()
        finally:
            for container, name, values in saved:
                getattr(container, name)[inactive] = values

    def after_fetch(self, env_index, dt):
        for data in self.data[env_index]:
            data.update(dt)
        self.versions[env_index] += 1
        if self.env is not None:
            self.env.episode_length_buf[env_index] += 1
        if self.events is not None:
            self.events.advance(env_index, dt)

    def reset(self, *, tensor_view=None):
        if tensor_view is not None:
            if str(tensor_view.device) != "cpu":
                raise ValueError("CPU tensor/readback is mandatory")
            self.views = [[] for _ in range(self.num_envs)]
            for asset in self.assets:
                for i, path in enumerate(asset.root_physx_view.prim_paths):
                    self.views[i].append(tensor_view.create_articulation_view(path))
        self.data = [[self._data_factory(view) for view in row] for row in self.views]
        for row in self.data:
            for data in row:
                data.update(0.0)
        self.versions = [0] * self.num_envs

    @contextmanager
    def _read_data_scope(self):
        import torch

        adapter = self

        class ReadData:
            def __init__(self, original, asset_index):
                self.original, self.asset_index = original, asset_index

            def __getattr__(self, name):
                if name in {"joint_pos", "joint_vel", "joint_acc", "body_link_pose_w", "body_link_vel_w"}:
                    return torch.cat([getattr(row[self.asset_index], name) for row in adapter.data])
                return getattr(self.original, name)

        originals = [asset._data for asset in self.assets]
        try:
            for j, asset in enumerate(self.assets):
                asset._data = ReadData(originals[j], j)
            yield
        finally:
            for asset, original in zip(self.assets, originals):
                asset._data = original

    def bind_robot_reads(self, manager):
        """Reuse upstream getters; the mutable asset data always survives reset."""
        for name in ("get_joint", "get_end_effector_real_val", "get_link_pose"):
            original = getattr(manager, name)
            self._original_getters[name] = original

            def wrap(function):
                @wraps(function)
                def read(*args, **kwargs):
                    with self._read_data_scope():
                        return function(*args, **kwargs)

                return read

            setattr(manager, name, wrap(original))


class SceneIntervalEvents:
    """Use native terms, but independent timers and ambient callback RNG."""

    def __init__(self, manager, *, seeds=None):
        import numpy as np
        import torch

        self.manager = manager
        self.terms = manager._mode_term_cfgs.get("interval", [])
        if any(term.is_global_time for term in self.terms):
            raise ValueError("global interval events require an explicit per-scene definition")
        n = manager.num_envs
        seeds = list(range(n)) if seeds is None else list(seeds)
        if len(seeds) != n or str(manager.device) != "cpu":
            raise ValueError("interval events require one seed per env and CPU tensor device")
        self.generators = [torch.Generator().manual_seed(s) for s in seeds]
        self.torch_states = [torch.Generator().manual_seed(s).get_state() for s in seeds]
        self.python_states = [random.Random(s).getstate() for s in seeds]
        self.numpy_states = [np.random.RandomState(s % (2**32)).get_state() for s in seeds]
        for j, term in enumerate(self.terms):
            for i in range(n):
                manager._interval_term_time_left[j][i] = self._sample(term, i)

    def _sample(self, term, i):
        import torch

        low, high = term.interval_range_s
        return torch.rand((), generator=self.generators[i]) * (high - low) + low

    def advance(self, env_index, dt):
        import numpy as np
        import torch

        for j, term in enumerate(self.terms):
            timer = self.manager._interval_term_time_left[j]
            timer[env_index] -= dt
            if timer[env_index] > 1e-6:
                continue
            timer[env_index] = self._sample(term, env_index)
            python_state, numpy_state = random.getstate(), np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(self.torch_states[env_index])
                    random.setstate(self.python_states[env_index])
                    np.random.set_state(self.numpy_states[env_index])
                    term.func(self.manager._env, torch.tensor([env_index]), **term.params)
                    self.torch_states[env_index] = torch.get_rng_state().clone()
                    self.python_states[env_index] = random.getstate()
                    self.numpy_states[env_index] = np.random.get_state()
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
