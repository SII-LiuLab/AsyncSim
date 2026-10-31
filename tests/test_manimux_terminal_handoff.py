"""推理交接遇到终态时正常收尾，基础设施错误仍须向外传播。"""

import unittest
from unittest.mock import Mock

from tests.test_manimux_control_timing import (
    AsyncSimRuntime, DelayedRampWorker, RpcClient, WallClock, configuration,
)
from manimux.embodiments.asyncsim.client import AsyncSimRemoteError


class TerminalHandoffTests(unittest.TestCase):
    def exercise_handoff(self, *, state="succeeded", code="runtime_error",
                         message="environment gate is stopped", gate="stopped",
                         last_error=None, same_episode=True, recovered=True,
                         skip_unplanned_commands=True):
        clock = WallClock()
        client = RpcClient(clock)
        worker = DelayedRampWorker(client, clock, 30)
        config = configuration()
        config["inference"]["algorithm"] = "serial"
        config["run"]["skip_unplanned_commands"] = skip_unplanned_commands
        read_health = client.health
        error = AsyncSimRemoteError(code, message)

        def submit(_request):
            if state == "finished":
                client.episode.mark_done(True)
                client.episode.finish()
            elif state != "running":
                client.episode.mark_done(state == "succeeded")

            def terminal_health():
                result = read_health()
                result.update(gate=gate, last_error=last_error)
                if not same_episode:
                    result["episode"] = {**result["episode"], "episode_id": "another-episode"}
                return result

            client.health = terminal_health
            raise error

        worker.submit_latest = Mock(side_effect=submit)
        runtime = AsyncSimRuntime(config, client=client, clock=clock, worker=worker)
        runtime.scheduler.on_submitted = Mock(wraps=runtime.scheduler.on_submitted)
        if recovered:
            result = runtime.run_policy(max_steps=35, timeout_s=3)
            self.assertEqual(result["asyncsim_result"]["state"], state)
            events = result["audit"]["manimux_events"]
            self.assertEqual(
                [e["kind"] for e in events].count("episode_finished_before_inference"), 1,
            )
            self.assertFalse(any(e["kind"] == "inference_submitted" for e in events))
            self.assertEqual(result["accepted_plans"], 0)
            self.assertEqual(result["command_acks"], [])
        else:
            with self.assertRaises(AsyncSimRemoteError) as caught:
                runtime.run_policy(max_steps=35, timeout_s=3)
            self.assertIs(caught.exception, error)
        worker.submit_latest.assert_called_once()
        runtime.scheduler.on_submitted.assert_not_called()
        self.assertEqual(worker.submitted_sim_times, [])
        self.assertEqual(client.commands, [])
        self.assertFalse(worker.is_alive)
        self.assertFalse(runtime._started)

    def test_normal_terminal_handoff_collects_result_without_another_submission(self):
        for state in ("succeeded", "failed", "finished"):
            for skip in (True, False):
                with self.subTest(state=state, skip_unplanned_commands=skip):
                    self.exercise_handoff(state=state, skip_unplanned_commands=skip)

    def test_live_foreign_episode_and_infrastructure_errors_are_not_hidden(self):
        for override in (
            {"state": "running"},
            {"last_error": "scene_error"},
            {"same_episode": False},
            {"gate": "failed"},
            {"message": "environment gate is failed"},
            {"code": "invalid_request"},
        ):
            with self.subTest(**override):
                self.exercise_handoff(**override, recovered=False)


if __name__ == "__main__":
    unittest.main()
