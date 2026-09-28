from __future__ import annotations

import unittest

from scripts.verify_async_overlap import overlap_evidence


class AsyncOverlapTests(unittest.TestCase):
    def test_old_command_during_inference_and_new_command_after_response(self):
        events = [
            {"kind": "plan_committed", "plan_id": "p1", "request_seq": 1},
            {"kind": "inference_submitted", "request_seq": 2},
            {"kind": "command_ack", "accepted": True, "plan_id": "p1", "command_seq": 5},
            {"kind": "inference_response", "request_seq": 2},
            {"kind": "command_ack", "accepted": True, "plan_id": "p2", "command_seq": 6},
            {"kind": "plan_committed", "plan_id": "p2", "request_seq": 2},
        ]
        self.assertEqual(overlap_evidence(events), [{
            "old_plan_id": "p1", "new_plan_id": "p2", "request_seq": 2,
            "old_command_seq_during_inference": 5,
            "new_command_seq_after_response": 6,
        }])

    def test_serial_or_only_hold_does_not_prove_overlap(self):
        events = [
            {"kind": "plan_committed", "plan_id": "p1", "request_seq": 1},
            {"kind": "inference_submitted", "request_seq": 2},
            {"kind": "command_ack", "accepted": True, "plan_id": "hold", "command_seq": 5},
            {"kind": "inference_response", "request_seq": 2},
            {"kind": "plan_committed", "plan_id": "p2", "request_seq": 2},
            {"kind": "command_ack", "accepted": True, "plan_id": "p2", "command_seq": 6},
        ]
        self.assertEqual(overlap_evidence(events), [])


if __name__ == "__main__":
    unittest.main()
