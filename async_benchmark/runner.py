"""按 condition 和 seed 串行运行 benchmark 并立即保存产物。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import inspect
from pathlib import Path
import re
from typing import Any, Protocol

from async_benchmark.profile_loader import AsyncProfile
from async_benchmark.result_schema import (
    BenchmarkArtifacts,
    BenchmarkManifest,
    EpisodeResult,
    build_async_metrics,
    profile_sha256,
)
from async_runtime.packet import StreamPacket


@dataclass(frozen=True, slots=True)
class BenchmarkCondition:
    name: str
    kind: str
    profile: AsyncProfile | None = None

    def __post_init__(self) -> None:
        _non_empty(self.name, "condition name")
        if self.kind not in {"sync", "async"}:
            raise ValueError("condition kind must be sync or async")
        if self.kind == "async" and self.profile is None:
            raise ValueError("async condition requires a profile")
        if self.kind == "sync" and self.profile is not None:
            raise ValueError("sync condition must not provide an async profile")
        if self.profile is not None and self.profile.condition != self.name:
            raise ValueError(
                f"condition name {self.name!r} does not match profile condition {self.profile.condition!r}"
            )

    @classmethod
    def sync(cls, name: str = "sync") -> BenchmarkCondition:
        return cls(name=name, kind="sync")

    @classmethod
    def asynchronous(cls, profile: AsyncProfile) -> BenchmarkCondition:
        return cls(name=profile.condition, kind="async", profile=profile)


@dataclass(frozen=True, slots=True)
class BenchmarkPlan:
    task: str
    seeds: Sequence[int]
    policy: str
    checkpoint: str
    conditions: Sequence[BenchmarkCondition]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("task", "policy", "checkpoint"):
            _non_empty(getattr(self, name), name)
        seeds = tuple(self.seeds)
        if not seeds:
            raise ValueError("seeds must not be empty")
        if len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be unique")
        for seed in seeds:
            _seed(seed)
        conditions = tuple(self.conditions)
        if not conditions:
            raise ValueError("conditions must not be empty")
        names = [condition.name for condition in conditions]
        if len(set(names)) != len(names):
            raise ValueError("condition names must be unique")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "seeds", seeds)
        object.__setattr__(self, "conditions", conditions)


@dataclass(frozen=True, slots=True)
class BenchmarkRequest:
    run_id: str
    task: str
    seed: int
    condition: BenchmarkCondition
    policy: str
    checkpoint: str
    output_directory: Path


@dataclass(frozen=True, slots=True)
class EpisodeOutcome:
    episode_id: str
    success_rate: float
    score: float
    episode_time_s: float
    action_count: int
    policy_inference_time_s: float
    sim_real_time_factor: float
    episode_count: int = 1
    termination_reason: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)
    runtime_metrics: Mapping[str, Any] = field(default_factory=dict)
    audit: Mapping[str, Any] | None = None
    packets: Sequence[StreamPacket | Mapping[str, Any]] = ()

    def result(self) -> EpisodeResult:
        return EpisodeResult(
            episode_id=self.episode_id,
            success_rate=self.success_rate,
            score=self.score,
            episode_time_s=self.episode_time_s,
            action_count=self.action_count,
            policy_inference_time_s=self.policy_inference_time_s,
            sim_real_time_factor=self.sim_real_time_factor,
            episode_count=self.episode_count,
            termination_reason=self.termination_reason,
            extra=self.extra,
        )


class EpisodeExecutor(Protocol):
    """实际持有同步客户端或 ManiMux/Isaac 运行时的执行器。"""

    uses_manimux: bool

    def run(self, request: BenchmarkRequest) -> EpisodeOutcome | Awaitable[EpisodeOutcome]: ...


class BenchmarkRunner:
    """串行执行评测，避免多个 condition 并发访问 Isaac Sim。"""

    def __init__(
        self,
        executor: EpisodeExecutor | Callable[[BenchmarkRequest], EpisodeOutcome | Awaitable[EpisodeOutcome]],
        output_directory: str | Path,
        *,
        git_commit: str | None = None,
    ):
        self.executor = executor
        self.output_directory = Path(output_directory)
        self.git_commit = git_commit

    async def run(self, plan: BenchmarkPlan) -> tuple[Path, ...]:
        if any(condition.kind == "async" for condition in plan.conditions) and not bool(
            getattr(self.executor, "uses_manimux", False)
        ):
            raise ValueError("async benchmark executor must declare uses_manimux=True")
        written = []
        for condition in plan.conditions:
            for seed in plan.seeds:
                written.append(await self._run_one(plan, condition, seed))
        return tuple(written)

    async def run_parallel(self, plan: BenchmarkPlan, executors: Sequence[EpisodeExecutor]) -> tuple[Path, ...]:
        """Run fixed batches, with one independent executor per environment slot."""
        executors = tuple(executors)
        if len(executors) < 2 or len({id(item) for item in executors}) != len(executors):
            raise ValueError("parallel evaluation requires at least two distinct executors")
        if len(plan.seeds) % len(executors):
            raise ValueError("seed count must be a multiple of the environment count (fixed batches)")
        if any(condition.kind != "async" for condition in plan.conditions):
            raise ValueError("parallel evaluation only supports async conditions")
        if any(not getattr(item, "uses_manimux", False) for item in executors):
            raise ValueError("parallel benchmark executors must declare uses_manimux=True")
        written = []
        for condition in plan.conditions:
            for offset in range(0, len(plan.seeds), len(executors)):
                batch = await asyncio.gather(*(
                    self._run_one(plan, condition, seed, executor=executor)
                    for seed, executor in zip(
                        plan.seeds[offset:offset + len(executors)], executors, strict=True,
                    )
                ), return_exceptions=True)
                # Let successful slots write their results before reporting a peer failure.
                failure = next((item for item in batch if isinstance(item, BaseException)), None)
                if failure is not None:
                    raise failure
                written.extend(batch)
        return tuple(written)

    async def _run_one(
        self, plan: BenchmarkPlan, condition: BenchmarkCondition, seed: int, *, executor: EpisodeExecutor | None = None,
    ) -> Path:
        profile_data: AsyncProfile | Mapping[str, Any]
        if condition.profile is None:
            profile_data = {
                "schema_version": 1,
                "name": "sync_baseline",
                "condition": condition.name,
                "sync_baseline": True,
            }
        else:
            profile_data = condition.profile
        profile_digest = profile_sha256(profile_data)
        run_id = _run_id(plan, condition, seed, profile_digest)
        run_directory = self.output_directory / run_id
        if run_directory.exists() and any(run_directory.iterdir()):
            raise FileExistsError(f"benchmark run directory already contains artifacts: {run_directory}")
        run_directory.mkdir(parents=True, exist_ok=True)
        request = BenchmarkRequest(
            run_id=run_id,
            task=plan.task,
            seed=seed,
            condition=condition,
            policy=plan.policy,
            checkpoint=plan.checkpoint,
            output_directory=run_directory,
        )
        selected_executor = self.executor if executor is None else executor
        callable_executor = selected_executor.run if hasattr(selected_executor, "run") else selected_executor
        outcome = callable_executor(request)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        if not isinstance(outcome, EpisodeOutcome):
            raise TypeError("benchmark executor must return EpisodeOutcome")
        manifest = BenchmarkManifest(
            run_id=run_id,
            task=plan.task,
            seed=seed,
            condition=condition.name,
            policy=plan.policy,
            checkpoint=plan.checkpoint,
            profile_name=profile_data.name if isinstance(profile_data, AsyncProfile) else str(profile_data["name"]),
            profile_sha256=profile_digest,
            git_commit=self.git_commit,
            metadata={**plan.metadata, **({
                "env_index": selected_executor.config["robot"]["options"].get("env_index", 0),
                "policy_url": selected_executor.config["policy"]["options"].get("server"),
            } if executor is not None and hasattr(selected_executor, "config") else {})},
        )
        async_metrics = build_async_metrics(outcome.runtime_metrics, outcome.audit)
        artifacts = BenchmarkArtifacts(
            manifest=manifest,
            result=outcome.result(),
            async_metrics=async_metrics,
            profile=profile_data,
            audit=outcome.audit,
            packets=outcome.packets,
        )
        return artifacts.write(run_directory)


def _run_id(plan: BenchmarkPlan, condition: BenchmarkCondition, seed: int, profile_digest: str) -> str:
    identity = f"{plan.task}\0{plan.policy}\0{plan.checkpoint}\0{condition.name}\0{seed}\0{profile_digest}"
    digest = hashlib.sha256(identity.encode()).hexdigest()[:10]
    return "--".join(
        (
            _slug(plan.task),
            _slug(plan.policy),
            _slug(condition.name),
            f"seed-{seed}",
            digest,
        )
    )


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-._")
    return normalized[:80] or "unnamed"


def _non_empty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _seed(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("seed must be a non-negative integer")
    return value
