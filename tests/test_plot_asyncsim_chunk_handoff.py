from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.plot_asyncsim_chunk_handoff import (
    URDF,
    load_handoff,
    render_episode,
    sample_committed,
    seam_centered_ylim,
    x5_link6_xyz,
)


def write_episode(tmp_path: Path, *, conditioned: bool = True, gap: bool = False) -> Path:
    config = {
        "inference": {
            "algorithm": "rtc", "action_start_mode": "skip_elapsed_steps",
            "blend_policy_steps": 0, "commit_lead_s": 0,
        },
        "executor": {"type": "direct", "motion_limits": None},
        "run": {"simulation_time_timeline": True},
        "policy": {"action_dt_s": 0.04, "horizon_policy_steps": 4},
        "robot": {"control_hz": 25, "group_dims": {"left_arm": 7, "right_arm": 7},
                  "options": {"state_stream": "proprio.canonical_joint_state"}},
    }
    row = [0.0] * 7
    groups = {arm: [row, [0.1] * 6 + [0], [0.2] * 6 + [0], [0.3] * 6 + [0]]
              for arm in ("left_arm", "right_arm")}
    audit = {
        "episode_id": "synthetic",
        "snapshots": [{"selections": [{"stream": "proprio.canonical_joint_state", "capture_ts": 0.024}]}],
        "manimux_events": [
            {"kind": "inference_submitted", "request_seq": 1,
             "observation_time_ns": 1_000_000_000, "conditioned": False},
            {"kind": "plan_committed", "request_seq": 1, "plan_id": "old", "groups": groups,
             "trimmed_steps": 1, "strategy": {"rtc_delay_ms": 40.0}},
            {"kind": "inference_submitted", "request_seq": 2,
             "observation_time_ns": 1_400_000_000 if gap else 1_080_000_000,
             "conditioned": conditioned},
            {"kind": "plan_committed", "request_seq": 2, "plan_id": "new", "groups": groups,
             "trimmed_steps": 1, "strategy": {"rtc_delay_ms": 40.0}},
        ],
        "actions": [
            {"plan_id": "old", "accepted": True, "issued_sim_ts": 0.08},
            {"plan_id": "new", "accepted": True, "issued_sim_ts": 0.48 if gap else 0.16},
        ],
    }
    (tmp_path / "_manimux_config.json").write_text(json.dumps(config))
    (tmp_path / "_audit.json").write_text(json.dumps(audit))
    return tmp_path


def test_load_handoff_aligns_clocks_and_samples_trimmed_old_plan(tmp_path: Path) -> None:
    old, new, dt_s, episode_id, new_observation_sim_s = load_handoff(write_episode(tmp_path), 2)
    assert (old.request_seq, new.request_seq, episode_id) == (1, 2, "synthetic")
    assert new.start_ns == 1_120_000_000
    assert new_observation_sim_s == pytest.approx(0.104)
    assert np.allclose(sample_committed(old, "left_arm", 1_100_000_000, dt_s)[:6], 0.25)
    assert np.allclose(sample_committed(old, "left_arm", new.start_ns, dt_s)[:6], 0.3)
    with pytest.raises(ValueError, match="does not cover"):
        sample_committed(old, "left_arm", 1_180_000_000, dt_s)


def test_unconditioned_handoff_and_expired_old_plan_are_supported(tmp_path: Path) -> None:
    episode = write_episode(tmp_path, conditioned=False, gap=True)
    old, new, dt_s, _, _ = load_handoff(episode, 2)
    assert not new.conditioned
    with pytest.raises(ValueError, match="does not cover"):
        sample_committed(old, "left_arm", new.start_ns, dt_s)
    summaries = render_episode(episode, tmp_path / "analysis")
    assert len(summaries) == 1
    assert summaries[0]["old_plan_gap_s"] == pytest.approx(0.32)
    assert summaries[0]["predicted_link6_seam_mm"] == {"left_arm": None, "right_arm": None}
    assert Path(summaries[0]["image"]).is_file()
    assert (tmp_path / "analysis/all-handoffs-overview-01.png").is_file()


def test_y_grid_has_exactly_twenty_millimetre_intervals() -> None:
    low, high = seam_centered_ylim([0.097, 0.099])
    assert (high - low) == pytest.approx(0.16)
    assert low <= 0.097 <= 0.099 <= high
    assert (high - low) / 0.02 == pytest.approx(8)
    wide_low, wide_high = seam_centered_ylim([-0.2, 0.2])
    assert wide_low <= -0.2 < 0.2 <= wide_high
    assert (wide_high - wide_low) / 0.02 == pytest.approx(round((wide_high - wide_low) / 0.02))


def test_x5_fk_ignores_gripper_and_moves_with_arm() -> None:
    pin = pytest.importorskip("pinocchio")
    model = pin.buildModelFromUrdf(str(URDF))
    rows = np.zeros((3, 7))
    rows[1, -1] = 1.0
    rows[2, 1] = 0.25
    xyz = x5_link6_xyz(model, rows)
    assert xyz.shape == (3, 3)
    assert np.allclose(xyz[0], xyz[1])
    assert np.linalg.norm(xyz[2] - xyz[0]) > 0.001
