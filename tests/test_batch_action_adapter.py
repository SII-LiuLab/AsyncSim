# ruff: noqa: E402
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from manimux.runtime.batch_action_adapter import BatchActionAdapter


class Client:
    backend_metadata = {"server": "test"}

    def __init__(self):
        self.calls = []

    def call(self, method, *, obs):
        self.calls.append((method, obs))

    def send_call(self, method, argument):
        self.calls.append((method, argument))
        return "wire1"

    def receive_call(self, request_id):
        self.calls.append(("receive", request_id))
        return ["one", "zero"]


class BatchActionTests(unittest.TestCase):
    def test_full_send_ack_precedes_result_and_members_keep_order(self):
        client = Client()
        adapter = BatchActionAdapter(
            client,
            encode_request=lambda i, r: ({"state": r}, {"mode": "default"}),
            decode_action=lambda i, r, a: (i.env_index, a),
        )
        identities = [SimpleNamespace(env_index=1), SimpleNamespace(env_index=0)]

        def forwarded():
            self.assertEqual([c[0] for c in client.calls], ["update_obs_batch", "get_action_batch"])

        results = adapter.infer(list(zip(identities, [11, 22], strict=True)), forwarded)
        self.assertEqual(results, [(1, "one"), (0, "zero")])
        self.assertEqual(
            client.calls[0][1], [{"state": 11, "env_idx": 1}, {"state": 22, "env_idx": 0}]
        )
        self.assertEqual(client.calls[1], ("get_action_batch", [1, 0]))

    def test_rtc_conditions_are_not_silently_dropped(self):
        client = Client()
        adapter = BatchActionAdapter(
            client,
            encode_request=lambda i, r: ({}, {"mode": "rtc", "beta": 5}),
            decode_action=lambda *args: None,
        )
        with self.assertRaisesRegex(ValueError, "per-member sampling"):
            adapter.infer([(SimpleNamespace(env_index=0), None)], lambda: self.fail("not sent"))
        self.assertEqual(client.calls, [])
        self.assertNotIn("rtc", adapter.capabilities.sampling_modes)

    def test_send_failure_does_not_acknowledge_forwarding(self):
        client = Client()

        def send(*args):
            raise OSError("send failed")

        client.send_call = send
        adapter = BatchActionAdapter(
            client,
            encode_request=lambda i, r: ({}, {"mode": "default"}),
            decode_action=lambda *args: None,
        )
        with self.assertRaises(OSError):
            adapter.infer(
                [(SimpleNamespace(env_index=0), None)], lambda: self.fail("not forwarded")
            )


if __name__ == "__main__":
    unittest.main()
