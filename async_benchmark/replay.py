"""从 packet 索引和 ManiMux 审计日志重建可检查的回放时间线。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from async_benchmark.result_schema import load_json
from async_runtime.packet import StreamPacket


class ReplayValidationError(ValueError):
    """回放索引与选帧审计不一致。"""


@dataclass(frozen=True, slots=True)
class ReplayEvent:
    sim_ts: float
    kind: str
    episode_id: str
    seq: int
    data: Mapping[str, Any]


class ReplayTrace:
    def __init__(self, packets: tuple[StreamPacket, ...], audit: Mapping[str, Any]):
        self.packets = packets
        self.audit = dict(audit)
        self.episode_id = self._episode_id()
        self._packet_by_key = {}
        for packet in packets:
            key = (packet.stream, packet.seq)
            existing = self._packet_by_key.get(key)
            if existing is not None and existing != packet:
                raise ReplayValidationError(f"packet {key!r} has conflicting entries")
            self._packet_by_key[key] = packet

    @classmethod
    def load(cls, directory: str | Path) -> ReplayTrace:
        root = Path(directory)
        packet_path = root / "packets" / "index.jsonl"
        packets = []
        if packet_path.is_file():
            for line_number, line in enumerate(packet_path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                    packets.append(StreamPacket.from_dict(value))
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    raise ReplayValidationError(f"invalid packet index line {line_number}: {exc}") from exc
        audit_path = root / "_audit.json"
        audit = load_json(audit_path) if audit_path.is_file() else {}
        return cls(tuple(packets), audit)

    def latest_before(self, stream: str, sim_ts: float) -> StreamPacket | None:
        candidates = [
            packet for packet in self.packets if packet.stream == stream and packet.available_ts <= float(sim_ts)
        ]
        return max(candidates, key=lambda packet: (packet.available_ts, packet.seq), default=None)

    def events(self) -> tuple[ReplayEvent, ...]:
        events = [
            ReplayEvent(packet.available_ts, "packet_available", packet.episode_id, packet.seq, packet.to_dict())
            for packet in self.packets
        ]
        for ack in self.audit.get("actions", []):
            if not isinstance(ack, Mapping) or "command_seq" not in ack:
                continue
            accepted = bool(ack.get("accepted"))
            timestamp = ack.get("apply_after_sim_ts" if accepted else "issued_sim_ts")
            # ManiMux command ack has no simulation timestamp by default.
            if timestamp is None:
                continue
            events.append(
                ReplayEvent(
                    float(timestamp),
                    "command_apply_after" if accepted else "command_rejected",
                    str(ack.get("episode_id", self.episode_id)),
                    int(ack["command_seq"]),
                    dict(ack),
                )
            )
        return tuple(sorted(events, key=lambda event: (event.sim_ts, event.kind, event.seq)))

    def validate(self) -> tuple[str, ...]:
        issues = []
        audit_episode = self.audit.get("episode_id")
        if audit_episode is not None and self.episode_id is not None and audit_episode != self.episode_id:
            issues.append(f"audit episode {audit_episode!r} does not match packet episode {self.episode_id!r}")
        for snapshot in self.audit.get("snapshots", []):
            if not isinstance(snapshot, Mapping):
                issues.append("snapshot audit entry is not a mapping")
                continue
            snapshot_ts = snapshot.get("snapshot_ts")
            for selection in snapshot.get("selections", []):
                if not isinstance(selection, Mapping):
                    issues.append("frame selection is not a mapping")
                    continue
                source = selection.get("source")
                if source in {"default", "missing"}:
                    continue
                stream = selection.get("stream")
                seq = selection.get("seq")
                packet = self._packet_by_key.get((stream, seq))
                if packet is None:
                    issues.append(f"snapshot references missing packet {(stream, seq)!r}")
                    continue
                if snapshot_ts is not None and packet.available_ts > float(snapshot_ts) + 1e-12:
                    issues.append(f"snapshot selected packet {(stream, seq)!r} before it was available")
                for field in ("capture_ts", "available_ts"):
                    recorded = selection.get(field)
                    if recorded is not None and abs(float(recorded) - getattr(packet, field)) > 1e-12:
                        issues.append(f"snapshot {field} differs for packet {(stream, seq)!r}")
        return tuple(issues)

    def require_consistent(self) -> None:
        issues = self.validate()
        if issues:
            raise ReplayValidationError("; ".join(issues))

    def _episode_id(self) -> str | None:
        packet_episodes = {packet.episode_id for packet in self.packets}
        if len(packet_episodes) > 1:
            raise ReplayValidationError(f"packet index contains multiple episodes: {sorted(packet_episodes)}")
        if packet_episodes:
            return next(iter(packet_episodes))
        audit_episode = self.audit.get("episode_id")
        return audit_episode if isinstance(audit_episode, str) else None
