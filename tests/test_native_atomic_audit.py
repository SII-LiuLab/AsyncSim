from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("atomic_audit", Path(__file__).resolve().parents[1]
                                           / "scripts/validate_native_atomic.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class AtomicAuditTests(unittest.TestCase):
    def audit(self):
        return {"execution_contract": {"interpolation_execution": module.EXECUTION,
            "discarded_pending_ticks": 0, "native_physics_ticks": 15, "commands": [
                {"native_interpolation_ticks": 10, "executed_interpolation_ticks": 10,
                 "start_physics_step": 100, "discarded_previous_ticks": 0},
                {"native_interpolation_ticks": 10, "executed_interpolation_ticks": 5,
                 "start_physics_step": 110, "discarded_previous_ticks": 0}]}}

    def test_final_action_may_end_with_episode(self):
        module.validate_atomic_audit(self.audit())

    def test_rejects_old_or_preempted_or_inconsistent_audits(self):
        original = self.audit()
        for key, value in (("interpolation_execution", None), ("discarded_pending_ticks", 1),
                           ("native_physics_ticks", 99)):
            audit = deepcopy(original)
            audit["execution_contract"][key] = value
            with self.assertRaises(ValueError):
                module.validate_atomic_audit(audit)
        for index, key, value in ((0, "executed_interpolation_ticks", 9),
                                  (1, "start_physics_step", 109),
                                  (1, "discarded_previous_ticks", 1)):
            audit = deepcopy(original)
            audit["execution_contract"]["commands"][index][key] = value
            with self.assertRaises(ValueError):
                module.validate_atomic_audit(audit)
