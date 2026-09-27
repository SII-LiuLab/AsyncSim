"""从独立异步流组装带完整时间信息的观测 snapshot。"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
import itertools
import math
from typing import Any

from async_mux.audit import AuditRecorder, FrameSelection, SnapshotAudit
from async_mux.backend import AsyncSimBackend
from async_runtime.packet import StreamPacket


class ObservationUnavailableError(RuntimeError):
    """必需 stream 在 snapshot 时刻没有可用数据时抛出。"""


class FallbackMode(StrEnum):
    ERROR = "error"
    PREVIOUS = "previous"
    DEFAULT = "default"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class StreamRequirement:
    stream: str
    fallback: FallbackMode | str = FallbackMode.ERROR
    default_value: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.stream, str) or not self.stream.strip():
            raise ValueError("stream must be a non-empty string")
        object.__setattr__(self, "fallback", FallbackMode(self.fallback))


@dataclass(frozen=True, slots=True)
class ObservationFrame:
    stream: str
    payload: Any
    packet: Mapping[str, Any] | None
    selection: FrameSelection


@dataclass(frozen=True, slots=True)
class ObservationSnapshot:
    snapshot_id: int
    episode_id: str
    sim_ts: float
    frames: Mapping[str, ObservationFrame]
    audit: SnapshotAudit

    def to_dict(self, *, include_payload: bool = True) -> dict[str, Any]:
        frames = {}
        for stream, frame in self.frames.items():
            packet_header = (
                None
                if frame.packet is None
                else {key: value for key, value in frame.packet.items() if key != "payload"}
            )
            item = {
                "selection": frame.selection.to_dict(),
                "packet": packet_header,
            }
            if include_payload:
                item["payload"] = frame.payload
            frames[stream] = item
        return {
            "snapshot_id": self.snapshot_id,
            "episode_id": self.episode_id,
            "sim_ts": self.sim_ts,
            "frames": frames,
        }


class ObservationMux:
    """按同一读取时刻选择各 stream 的真实异步 packet。"""

    def __init__(self, backend: AsyncSimBackend, audit: AuditRecorder):
        self.backend = backend
        self.audit_recorder = audit
        self.episode_id: str | None = None
        self._requirements: tuple[StreamRequirement, ...] = ()
        self._previous: dict[str, dict[str, Any]] = {}
        self._last_selected_seq: dict[str, int] = {}
        self._snapshot_ids = itertools.count()

    @property
    def requirements(self) -> tuple[StreamRequirement, ...]:
        return self._requirements

    def configure(self, requirements: Sequence[StreamRequirement]) -> None:
        normalized = tuple(requirements)
        if not normalized:
            raise ValueError("at least one stream requirement is needed")
        names = [requirement.stream for requirement in normalized]
        if len(set(names)) != len(names):
            raise ValueError("stream requirements must not contain duplicates")
        self._requirements = normalized
        self._previous = {name: packet for name, packet in self._previous.items() if name in names}
        self._last_selected_seq = {name: seq for name, seq in self._last_selected_seq.items() if name in names}

    def reset(self, episode_id: str) -> None:
        self.episode_id = episode_id
        self._previous.clear()
        self._last_selected_seq.clear()
        self._snapshot_ids = itertools.count()

    async def assemble(self, sim_ts: float | None = None) -> ObservationSnapshot:
        episode_id = self._require_episode()
        if not self._requirements:
            raise RuntimeError("subscribe must configure streams before assembling a snapshot")
        if sim_ts is None:
            health = await self.backend.health()
            episode = health.get("episode")
            if not isinstance(episode, Mapping):
                raise RuntimeError("server health does not contain an active episode")
            if episode.get("episode_id") != episode_id:
                raise RuntimeError("server episode changed without resetting ManiMux")
            sim_ts = episode.get("sim_ts")
        sim_ts = self._timestamp(sim_ts)

        packets = await asyncio.gather(
            *(self.backend.get_latest(requirement.stream, sim_ts=sim_ts) for requirement in self._requirements)
        )
        frames: dict[str, ObservationFrame] = {}
        selections: list[FrameSelection] = []
        for requirement, packet in zip(self._requirements, packets, strict=True):
            frame = self._select(requirement, packet, sim_ts)
            frames[requirement.stream] = frame
            selections.append(frame.selection)

        snapshot_id = next(self._snapshot_ids)
        audit = SnapshotAudit(snapshot_id, episode_id, sim_ts, tuple(selections))
        self.audit_recorder.record_snapshot(audit)
        return ObservationSnapshot(snapshot_id, episode_id, sim_ts, frames, audit)

    def _select(
        self,
        requirement: StreamRequirement,
        packet: dict[str, Any] | None,
        read_ts: float,
    ) -> ObservationFrame:
        stream = requirement.stream
        if packet is not None:
            normalized = self._packet(packet, stream, read_ts)
            self._previous[stream] = normalized
            seq = normalized["seq"]
            source = "previous" if self._last_selected_seq.get(stream) == seq else "fresh"
            self._last_selected_seq[stream] = seq
            selection = self._selection(stream, source, read_ts, normalized)
            return ObservationFrame(stream, normalized["payload"], normalized, selection)

        if requirement.fallback == FallbackMode.PREVIOUS and stream in self._previous:
            previous = self._previous[stream]
            selection = self._selection(stream, "previous", read_ts, previous)
            return ObservationFrame(stream, previous["payload"], previous, selection)
        if requirement.fallback == FallbackMode.DEFAULT:
            selection = FrameSelection(stream=stream, source="default", read_ts=read_ts)
            return ObservationFrame(stream, requirement.default_value, None, selection)
        if requirement.fallback == FallbackMode.NONE:
            selection = FrameSelection(stream=stream, source="missing", read_ts=read_ts)
            return ObservationFrame(stream, None, None, selection)
        raise ObservationUnavailableError(f"stream {stream!r} has no packet available at sim_ts={read_ts}")

    def _packet(self, packet: Mapping[str, Any], stream: str, read_ts: float) -> dict[str, Any]:
        normalized = dict(packet)
        validated = StreamPacket.from_dict(normalized)
        if validated.stream != stream:
            raise ValueError(f"packet stream {validated.stream!r} does not match {stream!r}")
        if validated.episode_id != self.episode_id:
            raise ValueError(
                f"packet episode {validated.episode_id!r} does not match current episode {self.episode_id!r}"
            )
        if validated.available_ts > read_ts + 1e-12:
            raise ValueError(f"packet {stream!r} is not available at sim_ts={read_ts}")
        return normalized

    @staticmethod
    def _selection(stream: str, source: str, read_ts: float, packet: Mapping[str, Any]) -> FrameSelection:
        capture_ts = float(packet["capture_ts"])
        return FrameSelection(
            stream=stream,
            source=source,
            read_ts=read_ts,
            seq=int(packet["seq"]),
            capture_ts=capture_ts,
            available_ts=float(packet["available_ts"]),
            age_s=max(0.0, read_ts - capture_ts),
        )

    def _require_episode(self) -> str:
        if self.episode_id is None:
            raise RuntimeError("reset must bind ObservationMux to an episode")
        return self.episode_id

    @staticmethod
    def _timestamp(value: Any) -> float:
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("sim_ts must be a finite non-negative number")
        return value
