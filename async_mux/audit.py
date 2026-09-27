"""记录 ManiMux 的选帧、fallback 和动作提交决策。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class FrameSelection:
    stream: str
    source: str
    read_ts: float
    seq: int | None = None
    capture_ts: float | None = None
    available_ts: float | None = None
    age_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SnapshotAudit:
    snapshot_id: int
    episode_id: str
    snapshot_ts: float
    selections: tuple[FrameSelection, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "episode_id": self.episode_id,
            "snapshot_ts": self.snapshot_ts,
            "selections": [selection.to_dict() for selection in self.selections],
        }


@dataclass(frozen=True, slots=True)
class ActionAudit:
    episode_id: str
    seq: int
    issued_ts: float
    apply_after: float
    expires_at: float | None
    accepted: bool
    request_id: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AuditRecorder:
    """保存单个 episode 内可回放的 ManiMux 决策索引。"""

    episode_id: str | None = None
    snapshots: list[SnapshotAudit] = field(default_factory=list)
    actions: list[ActionAudit] = field(default_factory=list)

    def reset(self, episode_id: str) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        self.episode_id = episode_id
        self.snapshots.clear()
        self.actions.clear()

    def record_snapshot(self, event: SnapshotAudit) -> None:
        self._require_episode(event.episode_id)
        self.snapshots.append(event)

    def record_action(self, event: ActionAudit) -> None:
        self._require_episode(event.episode_id)
        self.actions.append(event)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "snapshots": [event.to_dict() for event in self.snapshots],
            "actions": [event.to_dict() for event in self.actions],
        }

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    def _require_episode(self, episode_id: str) -> None:
        if self.episode_id is None:
            raise RuntimeError("audit recorder must be reset before recording events")
        if episode_id != self.episode_id:
            raise ValueError(f"event episode {episode_id!r} does not match {self.episode_id!r}")
