"""Explicit PhysX scene ownership and stepping (Isaac imports are lazy)."""

from collections.abc import Sequence
import math
import threading


class PhysicsSceneAdapter:
    _PARTICLE_SCHEMAS = frozenset({
        "PhysxParticleSystem", "PhysxParticleAPI", "PhysxParticleSetAPI",
        "PhysxParticleClothAPI", "PhysxAutoParticleClothAPI",
        "PhysxParticleSmoothingAPI", "PhysxParticleAnisotropyAPI", "PhysxParticleIsosurfaceAPI",
    })

    def __init__(self, scene_ids, simulation, physx, *, stage=None, scene_paths=()):
        self.scene_ids = tuple(scene_ids)
        if not self.scene_ids or len(set(self.scene_ids)) != len(self.scene_ids):
            raise ValueError("scene ids must be nonempty and unique")
        self.simulation, self.physx = simulation, physx
        self.stage, self.scene_paths = stage, tuple(scene_paths)
        self._owner = threading.get_ident()
        self.step_counts = dict.fromkeys(self.scene_ids, 0)
        self.active_scene = None
        self._particle_systems = {}
        self._particle_users = {}

    def assert_owner(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("PhysX scene operations require the simulator owner thread")

    def step(self, scene_id: int, dt: float, current_time: float):
        self.assert_owner()
        if scene_id not in self.step_counts:
            raise ValueError("unknown PhysicsScene")
        if not math.isfinite(dt) or dt <= 0 or not math.isfinite(current_time) or current_time < -1e-12:
            raise ValueError("invalid scene time or dt")
        if self.active_scene is not None:
            raise RuntimeError("nested PhysicsScene step")
        self.assert_disabled()
        self.active_scene = scene_id
        try:
            self.simulation.simulate_scene(scene_id, dt, max(0.0, current_time))
            self.simulation.fetch_results_scene(scene_id)
            self.physx.update_transformations_scene(scene_id, True, True)
            self.step_counts[scene_id] += 1
        finally:
            self.active_scene = None

    def assert_disabled(self):
        if self.stage is None:
            return
        from pxr import PhysxSchema

        for path in self.scene_paths:
            api = PhysxSchema.PhysxSceneAPI(self.stage.GetPrimAtPath(path))
            if api.GetUpdateTypeAttr().Get() != PhysxSchema.Tokens.Disabled:
                raise RuntimeError(f"automatic scene stepping was enabled: {path}")

    @classmethod
    def install(cls, stage, env_paths: Sequence[str], default_scene_path: str, *, gpu_dynamics=True):
        """Install before the first PhysX parse. CPU tensor/readback is mandatory."""
        import carb
        import omni.physx
        from pxr import PhysicsSchemaTools, PhysxSchema, Sdf, UsdPhysics

        if not env_paths or len(set(env_paths)) != len(env_paths):
            raise ValueError("env paths must be nonempty and unique")
        template = stage.GetPrimAtPath(default_scene_path)
        if not template or not template.IsA(UsdPhysics.Scene):
            raise ValueError("default PhysicsScene is missing")
        paths = [default_scene_path] + [default_scene_path + f"_env{i}" for i in range(1, len(env_paths))]
        for path in paths:
            if path != default_scene_path and stage.GetPrimAtPath(path):
                raise ValueError(f"scene already exists: {path}")
            scene = UsdPhysics.Scene.Define(stage, path)
            prim = scene.GetPrim()
            # SimulationContext and the cloner author solver/filter settings.
            for schema in template.GetAppliedSchemas():
                prim.AddAppliedSchema(schema)
            for attribute in template.GetAttributes():
                value = attribute.Get()
                if value is not None:
                    prim.CreateAttribute(attribute.GetName(), attribute.GetTypeName(), custom=attribute.IsCustom()).Set(
                        value
                    )
            api = PhysxSchema.PhysxSceneAPI.Apply(prim)
            api.CreateUpdateTypeAttr(PhysxSchema.Tokens.Disabled)
            api.CreateEnableGPUDynamicsAttr(bool(gpu_dynamics))
            api.CreateBroadphaseTypeAttr("GPU" if gpu_dynamics else "MBP")
        settings = carb.settings.get_settings()
        settings.set_bool("/physics/suppressReadback", False)
        settings.set_bool("/physics/updateToUsd", True)
        settings.set_bool("/physics/updateParticlesToUsd", True)
        settings.set_bool("/physics/updateVelocitiesToUsd", True)
        settings.set_bool("/physics/updateToFabric", False)
        settings.set_bool("/physics/disableContactProcessing", False)
        physx = omni.physx.get_physx_interface()
        physx.overwrite_gpu_setting(-1)
        adapter = cls(
            [PhysicsSchemaTools.sdfPathToInt(Sdf.Path(p)) for p in paths],
            omni.physx.get_physx_simulation_interface(),
            physx,
            stage=stage,
            scene_paths=paths,
        )
        adapter.env_paths = tuple(env_paths)
        adapter.bind_owners()
        return adapter

    def _env_index(self, path):
        from pxr import Sdf

        matches = [i for i, root in enumerate(self.env_paths) if path.HasPrefix(Sdf.Path(root))]
        if len(matches) != 1:
            raise ValueError(f"physics actor is not in exactly one environment: {path}")
        return matches[0]

    def bind_owners(self):
        self.assert_owner()
        from pxr import Sdf, UsdPhysics

        for prim in self.stage.Traverse():
            schemas = [prim.GetTypeName(), *prim.GetAppliedSchemas()]
            if any(("Particle" in s or "Deformable" in s) and s not in self._PARTICLE_SCHEMAS for s in schemas):
                raise ValueError(f"unsupported multi-scene physics schema: {prim.GetPath()}: {schemas}")
            apis = [api for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI) if prim.HasAPI(api)]
            if apis:
                index = self._env_index(prim.GetPath())
                for api in apis:
                    owner = api(prim)
                    targets = [Sdf.Path(self.scene_paths[index])]
                    # 相同关系也会发出 USD notice，避免重复触发 PhysX articulation 重建。
                    if owner.GetSimulationOwnerRel().GetTargets() != targets:
                        owner.CreateSimulationOwnerRel().SetTargets(targets)
        self.validate_owners()

    def bind_particle_object(self, env_id, system_path, particle_paths):
        """按明确的环境身份绑定粒子系统，保留原生粒子集到系统的关系。"""
        self.assert_owner()
        if self.active_scene is not None:
            raise RuntimeError("cannot bind particles during a physics step")
        if type(env_id) is not int or not 0 <= env_id < len(self.scene_paths):
            raise ValueError("invalid particle environment index")
        from pxr import PhysxSchema, Sdf

        system_path = Sdf.Path(str(system_path))
        paths = tuple(Sdf.Path(str(path)) for path in particle_paths)
        if not paths or len(set(paths)) != len(paths):
            raise ValueError("particle paths must be nonempty and unique")
        self._prune_particle_bindings()
        registered = self._particle_systems.get(system_path)
        if registered is not None and registered != env_id:
            raise ValueError(f"particle system crosses environments: {system_path}")
        system = PhysxSchema.PhysxParticleSystem.Get(self.stage, system_path)
        if not system:
            raise ValueError(f"particle system is missing: {system_path}")
        scene = PhysxSchema.PhysxSceneAPI(self.stage.GetPrimAtPath(self.scene_paths[env_id]))
        if not scene.GetEnableGPUDynamicsAttr().Get():
            raise ValueError("particle objects require GPU dynamics with CPU readback")
        for path in paths:
            if self._env_index(path) != env_id:
                raise ValueError(f"particle object crosses environments: {path}")
            self._validate_particle_user(path, system_path)
            if path in self._particle_users and self._particle_users[path] != system_path:
                raise ValueError(f"particle object changed its system: {path}")
        # 完成所有检查后再写关系，重复调用不发出多余的 USD notice。
        targets = [Sdf.Path(self.scene_paths[env_id])]
        if system.GetSimulationOwnerRel().GetTargets() != targets:
            system.CreateSimulationOwnerRel().SetTargets(targets)
        self._particle_systems[system_path] = env_id
        self._particle_users.update(dict.fromkeys(paths, system_path))

    def _validate_particle_user(self, path, system_path):
        from pxr import PhysxSchema

        prim = self.stage.GetPrimAtPath(path)
        if not prim or not (
            prim.HasAPI(PhysxSchema.PhysxParticleClothAPI) or prim.HasAPI(PhysxSchema.PhysxParticleSetAPI)
        ):
            raise ValueError(f"unsupported or missing particle object: {path}")
        targets = PhysxSchema.PhysxParticleAPI(prim).GetParticleSystemRel().GetTargets()
        if targets != [system_path]:
            raise ValueError(f"missing or incorrect particleSystem: {path}: {targets}")

    def _prune_particle_bindings(self):
        """清理已经删除的对象；尚存的共享系统保留原环境身份。"""
        self._particle_users = {
            path: system for path, system in self._particle_users.items() if self.stage.GetPrimAtPath(path)
        }
        self._particle_systems = {
            path: env_id for path, env_id in self._particle_systems.items() if self.stage.GetPrimAtPath(path)
        }

    def release_particle_object(self, particle_paths):
        """只解除已被原生生命周期删除的粒子集，不删除共享系统。"""
        self.assert_owner()
        if self.active_scene is not None:
            raise RuntimeError("cannot release particles during a physics step")
        from pxr import Sdf

        paths = tuple(Sdf.Path(str(value)) for value in particle_paths)
        for path in paths:
            if self.stage.GetPrimAtPath(path):
                raise ValueError(f"cannot release a live particle object: {path}")
        for path in paths:
            self._particle_users.pop(path, None)
        self._prune_particle_bindings()

    def clear_particle_bindings(self):
        """stage 关闭后丢弃所有旧身份，不读写旧 USD 对象。"""
        self.assert_owner()
        self._particle_users.clear()
        self._particle_systems.clear()

    def _validate_particles(self):
        from pxr import PhysxSchema, Sdf

        self._prune_particle_bindings()
        for prim in self.stage.Traverse():
            path = prim.GetPath()
            if prim.IsA(PhysxSchema.PhysxParticleSystem):
                if path not in self._particle_systems:
                    raise ValueError(f"unregistered particle system: {path}")
                env_id = self._particle_systems[path]
                system = PhysxSchema.PhysxParticleSystem(prim)
                if system.GetSimulationOwnerRel().GetTargets() != [Sdf.Path(self.scene_paths[env_id])]:
                    raise ValueError(f"missing or incorrect particle simulationOwner: {path}")
                scene = PhysxSchema.PhysxSceneAPI(self.stage.GetPrimAtPath(self.scene_paths[env_id]))
                if not scene.GetEnableGPUDynamicsAttr().Get():
                    raise ValueError("particle objects require GPU dynamics with CPU readback")
            if prim.HasAPI(PhysxSchema.PhysxParticleClothAPI) or prim.HasAPI(PhysxSchema.PhysxParticleSetAPI):
                system = self._particle_users.get(path)
                if system is None:
                    raise ValueError(f"unregistered particle object: {path}")
                self._validate_particle_user(path, system)
                if self._particle_systems.get(system) != self._env_index(path):
                    raise ValueError(f"particle system crosses environments or is missing: {path}")
            elif prim.HasAPI(PhysxSchema.PhysxParticleAPI):
                raise ValueError(f"unsupported particle object schema: {path}")

    def validate_owners(self):
        from pxr import Sdf, UsdPhysics

        counts = [0] * len(self.scene_paths)
        for prim in self.stage.Traverse():
            for schema in (UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI):
                if prim.HasAPI(schema):
                    index = self._env_index(prim.GetPath())
                    if schema(prim).GetSimulationOwnerRel().GetTargets() != [Sdf.Path(self.scene_paths[index])]:
                        raise ValueError(f"missing or incorrect simulationOwner: {prim.GetPath()}")
                    counts[index] += 1
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                indices = {
                    self._env_index(path)
                    for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())
                    for path in rel.GetTargets()
                }
                if len(indices) > 1:
                    raise ValueError(f"joint crosses PhysicsScenes: {prim.GetPath()}")
        self._validate_particles()
        return counts
