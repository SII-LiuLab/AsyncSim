"""Reject scored trials with any physics outside native action interpolation."""

from async_server.ablation import IDLE_PAUSE_EXECUTION


def validate_strict_idle_audit(audit):
    pause = audit.get("idle_pause", {})
    contract = audit["execution_contract"]
    if pause.get("enabled") is not True or pause.get("execution") != IDLE_PAUSE_EXECUTION:
        raise ValueError("missing strict idle pause contract")
    ticks = pause.get("physics_ticks")
    if type(ticks) is not int or ticks <= 0 or ticks != contract["native_physics_ticks"]:
        raise ValueError("physics advanced without an executing native action")
    commands = contract["commands"]
    if not commands or commands[0]["start_physics_step"] < 0:
        raise ValueError("missing strict idle action trace")
    for previous, current in zip(commands, commands[1:]):
        if (current["start_physics_step"] != previous["start_physics_step"]
                + previous["executed_interpolation_ticks"]):
            raise ValueError("physical step gap between native actions")
    records = {r["plan_id"]: r for r in contract["chunk_execution"]["history"]}
    committed = {e["request_seq"]: e["plan_id"] for e in audit["manimux_events"]
                 if e["kind"] == "plan_committed"}
    for event in audit["manimux_events"]:
        if event["kind"] != "inference_submitted":
            continue
        previous = [seq for seq in committed if seq < event["request_seq"]]
        expected_ts = records[committed[max(previous)]]["completed_sim_ts"] if previous else 0.0
        if abs(event["input_snapshot_ts"] - expected_ts) > 1e-9:
            raise ValueError("physics advanced between chunk completion and observation")
