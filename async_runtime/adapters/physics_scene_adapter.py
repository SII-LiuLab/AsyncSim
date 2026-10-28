"""Explicit PhysX scene ownership and stepping (Isaac imports are lazy)."""

from collections.abc import Sequence
import math
import threading


class PhysicsSceneAdapter:
    def __init__(self, scene_ids, simulation, physx, *, stage=None, scene_paths=()):
        self.scene_ids = tuple(scene_ids)
        if not self.scene_ids or len(set(self.scene_ids)) != len(self.scene_ids):
            raise ValueError("scene ids must be nonempty and unique")
        self.simulation, self.physx = simulation, physx
        self.stage, self.scene_paths = stage, tuple(scene_paths)
        self._owner = threading.get_ident()
        self.step_counts = dict.fromkeys(self.scene_ids, 0)
        self.active_scene = None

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
    def install(cls, stage, env_paths: Sequence[str], default_scene_path: str, *, gpu_dynamics=False):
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
            if any("Particle" in s or "Deformable" in s for s in schemas):
                raise ValueError(f"unsupported multi-scene physics schema: {prim.GetPath()}: {schemas}")
            apis = [api for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI) if prim.HasAPI(api)]
            if apis:
                index = self._env_index(prim.GetPath())
                for api in apis:
                    api(prim).CreateSimulationOwnerRel().SetTargets([Sdf.Path(self.scene_paths[index])])
        self.validate_owners()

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
        return counts
