"""在已启动 Isaac 的进程中使用真实 USD/PhysxSchema 验证粒子绑定。"""

import sys
import unittest

from async_runtime.adapters.physics_scene_adapter import PhysicsSceneAdapter


@unittest.skipUnless("pxr.PhysxSchema" in sys.modules, "requires an initialized Isaac process")
class ParticleOwnershipUSDTests(unittest.TestCase):
    def setUp(self):
        from pxr import PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics
        self.schema, self.Sdf = PhysxSchema, Sdf
        self.stage = Usd.Stage.CreateInMemory()
        self.geom = UsdGeom
        UsdPhysics.Scene.Define(self.stage, "/physics")
        self.owner = PhysicsSceneAdapter.install(self.stage, ["/env0", "/env1"], "/physics", gpu_dynamics=True)

    def cloth(self, env_id=0, suffix="a", system_path="/particles/shared"):
        self.schema.PhysxParticleSystem.Define(self.stage, system_path)
        path = f"/env{env_id}/{suffix}"
        mesh = self.geom.Mesh.Define(self.stage, path)
        self.schema.PhysxParticleClothAPI.Apply(mesh.GetPrim())
        self.schema.PhysxParticleAPI(mesh.GetPrim()).CreateParticleSystemRel().SetTargets([self.Sdf.Path(system_path)])
        return path, system_path

    def bind(self, env_id=0, suffix="a", system_path="/particles/shared"):
        path, system = self.cloth(env_id, suffix, system_path)
        self.owner.bind_particle_object(env_id, system, [path])
        return path, system

    def test_binding_idempotent_without_physics_or_usd_writes(self):
        from pxr import Tf, Usd
        path, system = self.bind()
        notices = []
        listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, lambda n,s: notices.append(True), self.stage)
        self.owner.bind_particle_object(0, system, [path])
        self.owner.bind_owners()
        listener.Revoke()
        self.assertEqual(notices, [])
        self.assertEqual(list(self.owner.step_counts.values()), [0, 0])

    def test_cpu_solver_rejected_without_registering_system(self):
        path, system = self.cloth()
        self.schema.PhysxSceneAPI(self.stage.GetPrimAtPath('/physics')).GetEnableGPUDynamicsAttr().Set(False)
        with self.assertRaisesRegex(ValueError, "GPU dynamics"):
            self.owner.bind_particle_object(0, system, [path])
        self.assertEqual(self.owner._particle_systems, {})

    def test_cross_environment_system_rejected(self):
        self.bind()
        path, system = self.cloth(1)
        with self.assertRaisesRegex(ValueError, "crosses environments"):
            self.owner.bind_particle_object(1, system, [path])
        self.assertEqual(self.owner._particle_systems[self.Sdf.Path(system)], 0)

    def test_wrong_environment_for_particle_user_rejected(self):
        path, system = self.cloth(1)
        with self.assertRaisesRegex(ValueError, "crosses environments"):
            self.owner.bind_particle_object(0, system, [path])

    def test_multiple_or_missing_system_targets_rejected(self):
        path, system = self.cloth()
        relation = self.schema.PhysxParticleAPI(self.stage.GetPrimAtPath(path)).GetParticleSystemRel()
        for targets in ([], [self.Sdf.Path(system), self.Sdf.Path('/other')]):
            relation.SetTargets(targets)
            with self.assertRaisesRegex(ValueError, "particleSystem"):
                self.owner.bind_particle_object(0, system, [path])

    def test_unregistered_particle_object_cannot_reach_step_setup(self):
        self.cloth()
        with self.assertRaisesRegex(ValueError, "unregistered particle"):
            self.owner.bind_owners()

    def test_tampered_owner_rejected_without_silent_reassignment(self):
        _, system = self.bind()
        prim = self.schema.PhysxParticleSystem.Get(self.stage, system)
        prim.GetSimulationOwnerRel().SetTargets([self.Sdf.Path('/physics_env1')])
        with self.assertRaisesRegex(ValueError, "simulationOwner"):
            self.owner.bind_owners()

    def test_same_environment_share_survives_one_object_deletion(self):
        path, system = self.bind()
        other, _ = self.bind(suffix='b')
        self.stage.RemovePrim(path)
        self.owner.release_particle_object([path])
        self.owner.validate_owners()
        self.assertIn(self.Sdf.Path(other), self.owner._particle_users)
        self.assertIn(self.Sdf.Path(system), self.owner._particle_systems)

    def test_live_object_cannot_be_released(self):
        path, _ = self.bind()
        with self.assertRaisesRegex(ValueError, "live particle"):
            self.owner.release_particle_object([path])

    def test_deleted_system_with_live_users_rejected(self):
        _, system = self.bind()
        self.stage.RemovePrim(system)
        with self.assertRaisesRegex(ValueError, "missing"):
            self.owner.validate_owners()

    def test_unknown_deformable_remains_rejected(self):
        prim = self.geom.Mesh.Define(self.stage, '/env0/unsupported').GetPrim()
        prim.AddAppliedSchema('PhysxDeformableBodyAPI')
        with self.assertRaisesRegex(ValueError, "unsupported multi-scene"):
            self.owner.bind_owners()

    def test_particle_api_without_supported_set_rejected(self):
        prim = self.geom.Mesh.Define(self.stage, '/env0/unsupported').GetPrim()
        self.schema.PhysxParticleAPI.Apply(prim)
        with self.assertRaisesRegex(ValueError, "unsupported particle object"):
            self.owner.validate_owners()

    def test_registration_or_release_during_fetch_rejected(self):
        path, system = self.bind()
        self.owner.active_scene = self.owner.scene_ids[0]
        with self.assertRaisesRegex(RuntimeError, "during a physics step"):
            self.owner.bind_particle_object(0, system, [path])
        with self.assertRaisesRegex(RuntimeError, "during a physics step"):
            self.owner.release_particle_object([path])

    def test_clear_discards_previous_stage_identity(self):
        self.bind()
        self.owner.clear_particle_bindings()
        self.assertEqual(self.owner._particle_users, {})
        self.assertEqual(self.owner._particle_systems, {})
        with self.assertRaisesRegex(ValueError, "unregistered"):
            self.owner.validate_owners()


if __name__ == '__main__':
    unittest.main()
