"""CPU checks for progress-based recovery, including paused-policy allowances."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("eval_watchdog", ROOT / "scripts/eval_process_watchdog.py")
watchdog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watchdog)


class ProgressWatchdogTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.log = Path(self.directory.name) / "sim.log"
        self.log.write_text("env0 step: 1050 / 1050\n")
        self.guard = watchdog.ControlProgressWatchdog(self.log, started=0.)

    def append(self, text):
        with self.log.open("a") as stream:
            stream.write(text)

    def test_previous_episode_is_not_progress_for_new_attempt(self):
        self.assertIsNone(self.guard.check(1000)["step"])
        with self.assertRaisesRegex(watchdog.EvaluationStalled, "first control step"):
            self.guard.check(1201)

    def test_duplicate_steps_and_zenity_output_do_not_hide_stall(self):
        self.append("env0 step: \x1b[92m831 / 1050\x1b[0m\r")
        self.assertEqual(self.guard.check(1)["step"], (831, 1050))
        for now in (100, 300, 500):
            self.append("env0 step: 831 / 1050\r/bin/dash: 1: zenity: not found\n")
            self.guard.check(now)
        with self.assertRaisesRegex(watchdog.EvaluationStalled, "control stepping"):
            self.guard.check(602)

    def test_new_step_resets_deadline_and_partial_lines_are_retained(self):
        self.append("env0 step: \x1b[9")
        self.assertIsNone(self.guard.check(1)["step"])
        self.append("2m1 / 500\x1b[0m\r")
        self.assertEqual(self.guard.check(2)["step"], (1, 500))
        self.append("env0 step: 2 / 500\r")
        self.guard.check(500)
        self.guard.check(1099)
        with self.assertRaises(watchdog.EvaluationStalled):
            self.guard.check(1101)

    def test_ordinary_inference_pause_is_within_deadline(self):
        self.append("env0 step: 100 / 1050\r")
        self.guard.check(1)
        self.guard.check(361)
        self.append("env0 step: 101 / 1050\r")
        self.guard.check(400)

    def test_completed_control_budget_has_bounded_finalization(self):
        self.append("env0 step: 500 / 500\r")
        self.guard.check(10)
        self.guard.check(189)
        with self.assertRaisesRegex(watchdog.EvaluationStalled, "result finalization"):
            self.guard.check(191)

    def test_truncated_log_is_read_again(self):
        self.append("env0 step: 12 / 500\r")
        self.guard.check(1)
        self.log.write_text("env0 step: 1 / 500\r")
        self.assertEqual(self.guard.check(2)["step"], (1, 500))

    def test_invalid_deadlines_fail_closed(self):
        for value in (0., -1., float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                watchdog.ControlProgressWatchdog(self.log, stall_timeout_s=value)


if __name__ == "__main__":
    unittest.main()
