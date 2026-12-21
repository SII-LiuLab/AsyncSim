"""汇总 benchmark 结果并计算同步到异步的 score penalty。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any

from async_benchmark.result_schema import SCHEMA_VERSION, load_json


def discover_runs(root: str | Path) -> tuple[Path, ...]:
    root_path = Path(root)
    runs = []
    for manifest in root_path.rglob("_manifest.json"):
        directory = manifest.parent
        if (directory / "_result.json").is_file():
            runs.append(directory)
    return tuple(sorted(runs))


def summarize_runs(
    runs: str | Path | Iterable[str | Path],
    *,
    baseline_condition: str = "sync",
    epsilon: float = 1e-8,
) -> dict[str, Any]:
    """按 task、policy、checkpoint 和 condition 聚合单 episode 结果。"""
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be a finite positive number")
    if isinstance(runs, (str, Path)):
        directories = discover_runs(runs)
    else:
        directories = tuple(Path(item) for item in runs)
    records = []
    seen_run_ids = set()
    for directory in directories:
        manifest = load_json(directory / "_manifest.json")
        result = load_json(directory / "_result.json")
        run_id = manifest.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError(f"invalid run_id in {directory / '_manifest.json'}")
        if run_id in seen_run_ids:
            raise ValueError(f"duplicate run_id {run_id!r}")
        seen_run_ids.add(run_id)
        records.append((manifest, result))

    grouped: dict[
        tuple[str, str, str, str, str, str],
        list[tuple[Mapping[str, Any], Mapping[str, Any]]],
    ] = defaultdict(list)
    for manifest, result in records:
        base_key = tuple(str(manifest.get(name, "")) for name in ("task", "policy", "checkpoint", "condition"))
        if not all(base_key):
            raise ValueError(f"manifest for run {manifest.get('run_id')!r} lacks grouping fields")
        profile_name = str(manifest.get("profile_name", ""))
        profile_digest = str(manifest.get("profile_sha256", ""))
        key = (*base_key, profile_name, profile_digest)
        grouped[key].append((manifest, result))

    baseline_scores: dict[tuple[str, str, str], dict[int, float]] = {}
    for (task, policy, checkpoint, condition, profile_name, profile_digest), values in grouped.items():
        seeds = [_integer(manifest.get("seed"), "seed") for manifest, _ in values]
        if len(set(seeds)) != len(seeds):
            raise ValueError(
                f"duplicate seed in group {(task, policy, checkpoint, condition, profile_name, profile_digest)!r}"
            )
        if condition == baseline_condition:
            baseline_key = (task, policy, checkpoint)
            target = baseline_scores.setdefault(baseline_key, {})
            for seed, (_, result) in zip(seeds, values, strict=True):
                if seed in target:
                    raise ValueError(
                        f"duplicate baseline seed {seed} in group {(task, policy, checkpoint, condition)!r}"
                    )
                target[seed] = _number(result.get("score"), "score")

    groups = []
    for key in sorted(grouped):
        task, policy, checkpoint, condition, profile_name, profile_digest = key
        values = grouped[key]
        scores = _numbers(values, "score")
        success_rates = _numbers(values, "success_rate")
        episode_counts = [_integer(result.get("episode_count", 1), "episode_count") for _, result in values]
        if any(count <= 0 for count in episode_counts):
            raise ValueError("episode_count must be positive")
        baseline = baseline_scores.get((task, policy, checkpoint), {})
        score_by_seed = {
            _integer(manifest.get("seed"), "seed"): _number(result.get("score"), "score") for manifest, result in values
        }
        paired_seeds = sorted(set(baseline) & set(score_by_seed))
        if paired_seeds:
            baseline_mean = _mean([baseline[seed] for seed in paired_seeds])
            paired_score_mean = _mean([score_by_seed[seed] for seed in paired_seeds])
            penalty = (baseline_mean - paired_score_mean) / max(baseline_mean, epsilon)
        else:
            penalty = None
        groups.append(
            {
                "task": task,
                "policy": policy,
                "checkpoint": checkpoint,
                "condition": condition,
                "profile_name": profile_name,
                "profile_sha256": profile_digest,
                "run_count": len(values),
                "episode_count": sum(episode_counts),
                "seeds": sorted(_integer(manifest.get("seed"), "seed") for manifest, _ in values),
                "success_rate": sum(rate * count for rate, count in zip(success_rates, episode_counts, strict=True))
                / sum(episode_counts),
                "score": _summary(scores),
                "episode_time_s": _summary(_numbers(values, "episode_time_s")),
                "action_count": _summary(_numbers(values, "action_count")),
                "policy_inference_time_s": _summary(_numbers(values, "policy_inference_time_s")),
                "sim_real_time_factor": _summary(_numbers(values, "sim_real_time_factor")),
                "baseline_condition": baseline_condition,
                "paired_seed_count": len(paired_seeds),
                "async_penalty": penalty,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "baseline_condition": baseline_condition,
        "run_count": len(records),
        "groups": groups,
    }


def write_summary(summary: Mapping[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def _numbers(
    values: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    field: str,
) -> list[float]:
    return [_number(result.get(field), field) for _, result in values]


def _summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": _mean(values),
        "min": min(values),
        "max": max(values),
    }


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return sum(values) / len(values)


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value
