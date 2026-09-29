#!/usr/bin/env python3
"""Plot X5 predicted link6 positions across an AsyncSim RTC chunk handoff.

Use the RoboDojo Python environment (numpy, matplotlib, pinocchio). The audit
contains predicted actions and command acknowledgements, not measured poses or
the commanded joint vectors. No simulator or policy server is required.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "RoboDojo/Assets/Robots/x5/X5A.urdf"
ARMS = ("left_arm", "right_arm")
Y_GRID_M = 0.02
Y_GRID_INTERVALS = 8


@dataclass(frozen=True)
class Plan:
    request_seq: int
    plan_id: str
    observation_ns: int
    start_ns: int
    trimmed_steps: int
    groups: dict[str, np.ndarray]
    first_command_sim_s: float
    conditioned: bool


def load_handoff(episode: Path, incoming_request_seq: int) -> tuple[Plan, Plan, float, str, float]:
    audit = json.loads((episode / "_audit.json").read_text(encoding="utf-8"))
    config = json.loads((episode / "_manimux_config.json").read_text(encoding="utf-8"))
    inference = config["inference"]
    executor = config["executor"]
    if not (
        inference["algorithm"] == "rtc"
        and inference["action_start_mode"] == "skip_elapsed_steps"
        and inference["blend_policy_steps"] == 0
        and inference["commit_lead_s"] == 0
        and executor["type"] == "direct"
        and executor["motion_limits"] is None
        and config["run"]["simulation_time_timeline"]
    ):
        raise ValueError("plot requires RTC, simulation-time Timeline, unblended direct joint commands")
    dt_s = float(config["policy"]["action_dt_s"])
    if dt_s <= 0 or not np.isclose(dt_s, 1 / config["robot"]["control_hz"]):
        raise ValueError("policy and control step intervals must agree")
    if config["robot"]["group_dims"] != {arm: 7 for arm in ARMS}:
        raise ValueError("expected two X5 arms with six joints and one gripper each")

    events = audit["manimux_events"]
    submissions = {e["request_seq"]: e for e in events if e["kind"] == "inference_submitted"}
    committed = [e for e in events if e["kind"] == "plan_committed"]
    index = next((i for i, e in enumerate(committed) if e["request_seq"] == incoming_request_seq), None)
    if index is None or index == 0:
        raise ValueError(f"request {incoming_request_seq} is not a committed handoff")

    def plan(event: dict) -> Plan:
        seq = event["request_seq"]
        observation_ns = int(submissions[seq]["observation_time_ns"])
        strategy = event["strategy"]
        # RTC records the complete observation-to-executable delay. This is
        # rounded to 0.1 ms in the audit, so the seam is an approximation.
        delay_ns = round(float(strategy["rtc_delay_ms"]) * 1e6)
        first = next(
            (a for a in audit["actions"] if a["accepted"] and a["plan_id"] == event["plan_id"]),
            None,
        )
        if first is None:
            raise ValueError(f"no acknowledged command for {event['plan_id']}")
        groups = {arm: np.asarray(event["groups"][arm], dtype=np.float64) for arm in ARMS}
        if any(v.ndim != 2 or v.shape != (config["policy"]["horizon_policy_steps"], 7)
               or not np.isfinite(v).all() for v in groups.values()):
            raise ValueError("expected complete, finite X5 joint predictions for both arms")
        trim = int(event["trimmed_steps"])
        if not 0 <= trim < len(groups[ARMS[0]]):
            raise ValueError("invalid committed prefix length")
        return Plan(seq, event["plan_id"], observation_ns, observation_ns + delay_ns,
                    trim, groups, float(first["issued_sim_ts"]), bool(submissions[seq]["conditioned"]))

    old, new = plan(committed[index - 1]), plan(committed[index])

    # The first submission occurs on the first observed state snapshot in this
    # recording. It provides a mapping from Timeline ns to simulator seconds.
    first_submission = next(e for e in events if e["kind"] == "inference_submitted")
    first_state = next(s for s in audit["snapshots"][0]["selections"]
                       if s["stream"] == config["robot"]["options"]["state_stream"])
    origin_ns = first_submission["observation_time_ns"] - round(first_state["capture_ts"] * 1e9)
    if abs((old.start_ns - origin_ns) / 1e9 - old.first_command_sim_s) > dt_s * 1.5:
        raise ValueError("old plan clock and first acknowledged command disagree")
    if abs((new.start_ns - origin_ns) / 1e9 - new.first_command_sim_s) > dt_s * 1.5:
        raise ValueError("new plan clock and first acknowledged command disagree")
    new_observation_sim_s = (new.observation_ns - origin_ns) / 1e9
    return old, new, dt_s, audit["episode_id"], new_observation_sim_s


def sample_committed(plan: Plan, arm: str, time_ns: int, dt_s: float) -> np.ndarray:
    position = (time_ns - plan.start_ns) / (dt_s * 1e9) + plan.trimmed_steps
    if position < plan.trimmed_steps or position > len(plan.groups[arm]) - 1:
        raise ValueError("outgoing plan does not cover the incoming switch")
    lower = int(np.floor(position))
    upper = min(lower + 1, len(plan.groups[arm]) - 1)
    alpha = position - lower
    return (1 - alpha) * plan.groups[arm][lower] + alpha * plan.groups[arm][upper]


def x5_link6_xyz(model: object, rows: np.ndarray) -> np.ndarray:
    import pinocchio as pin

    frame_id = model.getFrameId("link6")
    if frame_id == len(model.frames) or model.nq != 8:
        raise ValueError("expected the X5A URDF with link6 and eight joints")
    data = model.createData()
    xyz = np.empty((len(rows), 3), dtype=np.float64)
    for i, row in enumerate(rows):
        q = np.zeros(model.nq)
        q[:6] = row[:6]  # seventh policy value controls the gripper, not link6
        pin.framesForwardKinematics(model, data, q)
        xyz[i] = data.oMf[frame_id].translation
    return xyz


def seam_centered_ylim(values: list[float]) -> tuple[float, float]:
    """Use 20 mm major cells, widening only if the seam endpoints require it."""
    low, high = min(values), max(values)
    intervals = max(Y_GRID_INTERVALS, int(np.ceil((high - low) / Y_GRID_M)) + 2)
    bottom = np.floor(((low + high) / 2 - intervals * Y_GRID_M / 2) / Y_GRID_M) * Y_GRID_M
    if bottom > low:
        bottom -= Y_GRID_M
    if bottom + intervals * Y_GRID_M < high:
        bottom += Y_GRID_M
    return float(bottom), float(bottom + intervals * Y_GRID_M)


def render(episode: Path, incoming_request_seq: int, out: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    import pinocchio as pin

    old, new, dt_s, episode_id, new_observation_sim_s = load_handoff(episode, incoming_request_seq)
    model = pin.buildModelFromUrdf(str(URDF))
    t_old = (old.observation_ns - new.observation_ns) / 1e9 + np.arange(len(old.groups[ARMS[0]])) * dt_s
    t_new = np.arange(len(new.groups[ARMS[0]])) * dt_s
    switch_s = (new.start_ns - new.observation_ns) / 1e9
    overlap_end = min(t_old[-1], t_new[-1])
    old_end_ns = old.start_ns + round((len(old.groups[ARMS[0]]) - 1 - old.trimmed_steps) * dt_s * 1e9)
    has_outgoing = new.start_ns <= old_end_ns
    gap_s = max(0.0, (new.start_ns - old_end_ns) / 1e9)

    positions = {}
    seams = {}
    jumps = {}
    for arm in ARMS:
        positions["old", arm] = x5_link6_xyz(model, old.groups[arm])
        positions["new", arm] = x5_link6_xyz(model, new.groups[arm])
        seams["old", arm] = x5_link6_xyz(
            model,
            (sample_committed(old, arm, new.start_ns, dt_s) if has_outgoing
             else old.groups[arm][-1])[None, :],
        )[0]
        seams["new", arm] = x5_link6_xyz(model, new.groups[arm][new.trimmed_steps][None, :])[0]
        jumps[arm] = (
            float(np.linalg.norm(seams["new", arm] - seams["old", arm]) * 1000)
            if has_outgoing else None
        )

    fig, axes = plt.subplots(3, 2, figsize=(16, 15), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.12, top=0.85, hspace=0.31, wspace=0.2)
    fig.suptitle(f"{episode.name}  |  RTC prediction handoff {old.request_seq} to {new.request_seq}",
                 fontsize=16, weight="bold", y=0.98)
    fig.text(0.5, 0.947,
             "X5 link6 in each arm's base_link | predicted targets, not measured motion | "
             f"incoming RTC {'conditioned' if new.conditioned else 'unconditioned'} | Y: 20 mm/grid",
             ha="center", fontsize=11)
    for row, axis in enumerate("XYZ"):
        for col, arm in enumerate(ARMS):
            ax = axes[row, col]
            overlap_start = max(t_old[0], t_new[0])
            if has_outgoing and min(switch_s, overlap_end) > overlap_start:
                ax.axvspan(overlap_start, min(switch_s, overlap_end), color="#f8e8c5", alpha=0.8,
                           label="overlap before commit" if row == col == 0 else None)
            if has_outgoing and overlap_end > max(switch_s, overlap_start):
                ax.axvspan(max(switch_s, overlap_start), overlap_end, color="#e5f1fa", alpha=0.8,
                           label="overlap after commit" if row == col == 0 else None)
            if not has_outgoing:
                ax.axvspan((old_end_ns - new.observation_ns) / 1e9, switch_s,
                           color="#eee4e2", alpha=0.85,
                           label="no active old plan" if row == col == 0 else None)
            ax.plot(t_old, positions["old", arm][:, row], color="#2469a0", lw=1.8,
                    label=f"old plan {old.request_seq}" if row == col == 0 else None)
            ax.plot(t_new, positions["new", arm][:, row], color="#d34c59", lw=1.8,
                    ls="--", label=f"new plan {new.request_seq}" if row == col == 0 else None)
            ax.axvline(switch_s, color="#272d32", lw=1.3,
                       label="Timeline commit" if row == col == 0 else None)
            ax.scatter([switch_s if has_outgoing else (old_end_ns - new.observation_ns) / 1e9],
                       [seams["old", arm][row]], s=55, facecolor="white",
                       edgecolor="#20262b", zorder=5)
            ax.scatter([switch_s], [seams["new", arm][row]], s=40, color="#20262b", zorder=6)
            ax.set_title(f"{arm.replace('_', ' ').title()}  {axis}")
            ax.set_ylabel("link6 position (m)")
            ax.set_ylim(*seam_centered_ylim([seams["old", arm][row], seams["new", arm][row]]))
            ax.yaxis.set_major_locator(MultipleLocator(Y_GRID_M))
            ax.grid(alpha=0.25)
            ax.set_xlim(min(t_old[0], t_new[0]), max(t_old[-1], t_new[-1]))
            if row == 2:
                ax.set_xlabel("Time relative to incoming observation (s)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.925), ncol=5, frameon=False)
    seam_text = (f"predicted seam: L {jumps['left_arm']:.1f} mm, R {jumps['right_arm']:.1f} mm"
                 if has_outgoing else f"old plan expired {gap_s:.3f}s before commit; no seam")
    fig.text(0.5, 0.045,
             f"Commit ~{switch_s:.3f}s; first new command ~"
             f"{new.first_command_sim_s - new_observation_sim_s:.3f}s after observation"
             f"  |  trim={new.trimmed_steps} row  |  {seam_text}",
             ha="center", fontsize=10)
    fig.text(0.5, 0.028,
             "Open = outgoing reference (or last old row for gap); filled = incoming first retained row; "
             "source tails outside the seam-centred Y window are clipped",
             ha="center", fontsize=10)

    out.mkdir(parents=True, exist_ok=True)
    image = out / f"rtc-request-{old.request_seq}-to-{new.request_seq}-x5-link6.png"
    fig.savefig(image, dpi=150, facecolor="white")
    plt.close(fig)
    summary = {
        "episode_id": episode_id,
        "source_audit": str(episode / "_audit.json"),
        "image": str(image),
        "old_request_seq": old.request_seq,
        "new_request_seq": new.request_seq,
        "old_plan_id": old.plan_id,
        "new_plan_id": new.plan_id,
        "new_request_conditioned": new.conditioned,
        "dt_s": dt_s,
        "old_trimmed_steps": old.trimmed_steps,
        "new_trimmed_steps": new.trimmed_steps,
        "commit_s_from_new_observation": switch_s,
        "first_new_command_s_from_observation": new.first_command_sim_s - new_observation_sim_s,
        "first_new_command_issued_sim_s": new.first_command_sim_s,
        "overlap_after_commit_s": max(0.0, overlap_end - switch_s) if has_outgoing else 0.0,
        "old_plan_gap_s": gap_s,
        "predicted_link6_seam_mm": jumps,
        "y_major_grid_m": Y_GRID_M,
        "coordinate_frame": "each arm's own X5A.urdf base_link",
        "limitations": (
            "Predicted joint targets only, not observed or applied joint trajectories. "
            "The commit clock is recovered from RTC's rounded observation-to-executable delay "
            "(0.1 ms precision); actual first command is separately recorded by simulator time."
        ),
    }
    return summary


def render_episode(episode: Path, out: Path, incoming_request_seq: int | None = None) -> list[dict]:
    from PIL import Image, ImageDraw

    audit = json.loads((episode / "_audit.json").read_text(encoding="utf-8"))
    committed = [e["request_seq"] for e in audit["manimux_events"] if e["kind"] == "plan_committed"]
    selected = committed[1:] if incoming_request_seq is None else [incoming_request_seq]
    if len(committed) < 2:
        raise ValueError("at least two committed plans are required")
    summaries = [render(episode, seq, out) for seq in selected]
    (out / "handoff-summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")

    for page, start in enumerate(range(0, len(summaries), 12), start=1):
        items = summaries[start:start + 12]
        thumb_w, thumb_h = 600, 563
        sheet = Image.new("RGB", (thumb_w * 3, (thumb_h + 42) * ((len(items) + 2) // 3) + 80), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((24, 24), f"{episode.name}: RTC handoffs (page {page})", fill="#20252b")
        for i, item in enumerate(items):
            x, y = i % 3 * thumb_w, 80 + i // 3 * (thumb_h + 42)
            with Image.open(item["image"]) as image:
                sheet.paste(image.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (x, y))
            label = f"{item['old_request_seq']} to {item['new_request_seq']}"
            label += "  GAP" if item["old_plan_gap_s"] else "  overlap"
            draw.text((x + 16, y + thumb_h + 12), label, fill="#20252b")
        sheet.save(out / f"all-handoffs-overview-{page:02d}.png", optimize=True)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="episode directory with _audit.json")
    parser.add_argument("--incoming-request", type=int, help="render only one handoff (default: all)")
    parser.add_argument("--out", type=Path, help="output directory (default: episode/analysis)")
    args = parser.parse_args()
    episode = args.episode.resolve()
    out = (args.out or episode / "analysis").resolve()
    summaries = render_episode(episode, out, args.incoming_request)
    print(f"wrote {len(summaries)} handoff plots and summary to {out}")


if __name__ == "__main__":
    main()
