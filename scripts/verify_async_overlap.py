#!/usr/bin/env python3
"""Verify that a ManiMux rollout executed old actions during inference and replaced them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def overlap_evidence(events: list[dict]) -> list[dict]:
    commits = [
        (index, event) for index, event in enumerate(events)
        if event.get("kind") == "plan_committed"
    ]
    evidence = []
    for (old_index, old), (new_index, new) in zip(commits, commits[1:]):
        if old.get("plan_id") == new.get("plan_id"):
            continue
        request_seq = new.get("request_seq")
        submissions = [
            index for index in range(old_index + 1, new_index)
            if events[index].get("kind") == "inference_submitted"
            and events[index].get("request_seq") == request_seq
        ]
        responses = [
            index for index in range(old_index + 1, new_index)
            if events[index].get("kind") == "inference_response"
            and events[index].get("request_seq") == request_seq
        ]
        if not submissions or not responses:
            continue
        submitted, responded = submissions[-1], responses[-1]
        if responded <= submitted:
            continue
        old_commands = [
            events[index] for index in range(submitted + 1, responded)
            if events[index].get("kind") == "command_ack"
            and events[index].get("accepted")
            and events[index].get("plan_id") == old["plan_id"]
        ]
        new_commands = [
            events[index] for index in range(responded + 1, len(events))
            if events[index].get("kind") == "command_ack"
            and events[index].get("accepted")
            and events[index].get("plan_id") == new["plan_id"]
        ]
        if old_commands and new_commands:
            evidence.append({
                "old_plan_id": old["plan_id"],
                "new_plan_id": new["plan_id"],
                "request_seq": request_seq,
                "old_command_seq_during_inference": old_commands[0]["command_seq"],
                "new_command_seq_after_response": new_commands[0]["command_seq"],
            })
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="benchmark run's _audit.json")
    args = parser.parse_args(argv)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    evidence = overlap_evidence(audit["manimux_events"])
    print(json.dumps({"verified": bool(evidence), "overlaps": evidence}, indent=2))
    return 0 if evidence else 1


if __name__ == "__main__":
    raise SystemExit(main())
