"""将 RoboDojo 原始同步结果接入统一 benchmark runner。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from async_benchmark.result_schema import EpisodeResult, load_json
from async_benchmark.runner import BenchmarkRequest, EpisodeOutcome


@dataclass(frozen=True, slots=True)
class RoboDojoResultExecutor:
    """读取一次已经完成的 RoboDojo 同步评测，不重新启动仿真器。"""

    result_path: Path
    episode_time_s: float = 0.0
    action_count: int = 0
    policy_inference_time_s: float = 0.0
    sim_real_time_factor: float = 0.0
    uses_manimux: bool = False

    def run(self, request: BenchmarkRequest) -> EpisodeOutcome:
        if request.condition.kind != "sync":
            raise ValueError("RoboDojoResultExecutor only accepts sync conditions")
        result = EpisodeResult.from_robodojo(
            request.run_id,
            load_json(self.result_path),
            episode_time_s=self.episode_time_s,
            action_count=self.action_count,
            policy_inference_time_s=self.policy_inference_time_s,
            sim_real_time_factor=self.sim_real_time_factor,
        )
        return EpisodeOutcome(
            episode_id=result.episode_id,
            success_rate=result.success_rate,
            score=result.score,
            episode_time_s=result.episode_time_s,
            action_count=result.action_count,
            policy_inference_time_s=result.policy_inference_time_s,
            sim_real_time_factor=result.sim_real_time_factor,
            episode_count=result.episode_count,
            termination_reason=result.termination_reason,
            extra=result.extra,
        )
