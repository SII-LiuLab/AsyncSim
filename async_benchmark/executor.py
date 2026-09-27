"""通过 ManiMux 和现有 XPolicyLab model client 执行单个异步 benchmark run。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
import inspect
import time
from typing import Any

from async_benchmark.runner import BenchmarkRequest, EpisodeOutcome
from async_mux import AsyncMuxInterface, LegacyPolicyAdapter, ObservationUnavailableError, StreamRequirement
from async_runtime.packet import StreamPacket

MuxFactory = Callable[[BenchmarkRequest], AsyncMuxInterface | Awaitable[AsyncMuxInterface]]
ModelClientFactory = Callable[[BenchmarkRequest], Any | Awaitable[Any]]
RequirementFactory = Callable[[BenchmarkRequest], Sequence[str | StreamRequirement]]


class ManiMuxBenchmarkExecutor:
    """串行驱动策略，直到 AsyncSim 报告任务成功或失败。"""

    uses_manimux = True
    TERMINAL_STATES = frozenset({"succeeded", "failed", "finished"})

    def __init__(
        self,
        mux_factory: MuxFactory,
        model_client_factory: ModelClientFactory,
        *,
        requirement_factory: RequirementFactory | None = None,
        batch: bool = False,
        env_indices: Sequence[int] = (0,),
        timeout_s: float = 3600.0,
        max_actions: int = 10_000,
        retry_interval_s: float = 0.002,
    ):
        if timeout_s <= 0.0:
            raise ValueError("timeout_s must be greater than zero")
        if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions <= 0:
            raise ValueError("max_actions must be a positive integer")
        if retry_interval_s < 0.0:
            raise ValueError("retry_interval_s must be non-negative")
        self.mux_factory = mux_factory
        self.model_client_factory = model_client_factory
        self.requirement_factory = requirement_factory or self._profile_requirements
        self.batch = batch
        self.env_indices = tuple(env_indices)
        self.timeout_s = float(timeout_s)
        self.max_actions = max_actions
        self.retry_interval_s = float(retry_interval_s)

    async def run(self, request: BenchmarkRequest) -> EpisodeOutcome:
        if request.condition.kind != "async" or request.condition.profile is None:
            raise ValueError("ManiMuxBenchmarkExecutor only accepts async conditions")
        profile = request.condition.profile
        mux = await _resolve(self.mux_factory(request))
        if not isinstance(mux, AsyncMuxInterface):
            raise TypeError("mux_factory must return AsyncMuxInterface")
        model_client = await _resolve(self.model_client_factory(request))
        policy = LegacyPolicyAdapter(
            mux,
            model_client,
            env_indices=self.env_indices,
            batch=self.batch,
        )
        wall_started = time.perf_counter()
        inference_time_s = 0.0
        selected_packets: dict[tuple[str, int], StreamPacket] = {}
        action_count = 0
        try:
            await mux.connect()
            await policy.reset(seed=request.seed, episode_id=request.run_id)
            await mux.subscribe(self.requirement_factory(request))
            while True:
                health = await mux.backend.health()
                episode = health.get("episode")
                if not isinstance(episode, Mapping):
                    raise RuntimeError("AsyncSim health does not contain an episode")
                state = str(episode.get("state"))
                if state in self.TERMINAL_STATES:
                    break
                if time.perf_counter() - wall_started > self.timeout_s:
                    raise TimeoutError(f"benchmark run {request.run_id!r} exceeded {self.timeout_s}s")
                if action_count >= self.max_actions:
                    raise RuntimeError(f"benchmark run {request.run_id!r} exceeded {self.max_actions} actions")
                issued_ts = float(episode["sim_ts"])
                apply_after, expires_at = profile.actions.timestamps(issued_ts)
                try:
                    inference = await policy.infer_and_submit(
                        sim_ts=issued_ts,
                        apply_after=apply_after,
                        expires_at=expires_at,
                        hold=profile.actions.hold,
                    )
                except ObservationUnavailableError:
                    await asyncio.sleep(self.retry_interval_s)
                    continue
                inference_time_s += inference.policy_inference_time_s
                action_count += 1
                for frame in inference.snapshot.frames.values():
                    if frame.packet is not None:
                        packet = StreamPacket.from_dict(frame.packet)
                        selected_packets[(packet.stream, packet.seq)] = packet
                await self._wait_for_action_completion(mux, wall_started, request.run_id)

            raw_result = await mux.get_result()
            runtime_metrics = await mux.backend.get_metrics()
            result = raw_result.get("result")
            if not isinstance(result, Mapping):
                raise RuntimeError("AsyncSim result response does not contain a result mapping")
            wall_elapsed_s = max(time.perf_counter() - wall_started, 1e-12)
            sim_ts = float(raw_result["sim_ts"])
            episode_count = int(result.get("episode_count", 1))
            return EpisodeOutcome(
                episode_id=str(raw_result["episode_id"]),
                success_rate=float(result["success_rate"]),
                score=float(result["score"]),
                episode_time_s=sim_ts,
                action_count=int(result.get("action_count", action_count)),
                policy_inference_time_s=inference_time_s,
                sim_real_time_factor=sim_ts / wall_elapsed_s,
                episode_count=episode_count,
                termination_reason=str(raw_result["state"]),
                extra={"details": result.get("details", {})},
                runtime_metrics=runtime_metrics,
                audit=mux.audit,
                packets=tuple(selected_packets.values()),
            )
        finally:
            try:
                await mux.close()
            finally:
                close = getattr(model_client, "close", None)
                if callable(close):
                    await asyncio.to_thread(close)

    @staticmethod
    def _profile_requirements(request: BenchmarkRequest) -> tuple[str, ...]:
        profile = request.condition.profile
        if profile is None:
            raise ValueError("async request does not contain a profile")
        return tuple(profile.streams)

    async def _wait_for_action_completion(
        self,
        mux: AsyncMuxInterface,
        wall_started: float,
        run_id: str,
    ) -> None:
        """兼容现有 chunk policy：消费完整动作块后再请求下一块。"""
        while True:
            health = await mux.backend.health()
            episode = health.get("episode")
            if isinstance(episode, Mapping) and str(episode.get("state")) in self.TERMINAL_STATES:
                return
            if time.perf_counter() - wall_started > self.timeout_s:
                raise TimeoutError(f"benchmark run {run_id!r} exceeded {self.timeout_s}s")
            action_status = health.get("action_status")
            if not isinstance(action_status, Mapping):
                raise RuntimeError("AsyncSim health does not contain action_status")
            adapter = action_status.get("adapter")
            if not isinstance(adapter, Mapping):
                raise RuntimeError("AsyncSim action_status does not contain adapter status")
            if int(action_status.get("pending_packets", 0)) == 0 and int(adapter.get("pending_steps", 0)) == 0:
                return
            await asyncio.sleep(self.retry_interval_s)


async def _resolve(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value
