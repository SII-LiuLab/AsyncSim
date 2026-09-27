#!/usr/bin/env python3
"""把 RoboDojo 原始同步 _result.json 转成 AsyncSim 统一结果目录。"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from async_benchmark import (  # noqa: E402
    BenchmarkCondition,
    BenchmarkPlan,
    BenchmarkRunner,
    RoboDojoResultExecutor,
    summarize_runs,
    write_summary,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import a RoboDojo sync result into the benchmark schema")
    parser.add_argument("--input", type=Path, required=True, help="RoboDojo _result.json")
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True, help="layout id paired with async runs")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "async_eval_result")
    parser.add_argument("--episode-time", type=float, default=0.0)
    parser.add_argument("--action-count", type=int, default=0)
    parser.add_argument("--policy-inference-time", type=float, default=0.0)
    parser.add_argument("--sim-real-time-factor", type=float, default=0.0)
    return parser


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


async def _run(args: argparse.Namespace) -> Path:
    executor = RoboDojoResultExecutor(
        args.input,
        episode_time_s=args.episode_time,
        action_count=args.action_count,
        policy_inference_time_s=args.policy_inference_time,
        sim_real_time_factor=args.sim_real_time_factor,
    )
    plan = BenchmarkPlan(
        task=args.task,
        seeds=(args.seed,),
        policy=args.policy,
        checkpoint=args.checkpoint,
        conditions=(BenchmarkCondition.sync(),),
        metadata={"source_result": str(args.input.resolve())},
    )
    (written,) = await BenchmarkRunner(executor, args.output, git_commit=_git_commit()).run(plan)
    write_summary(summarize_runs(args.output), args.output / "_summary.json")
    return written


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    written = asyncio.run(_run(args))
    print(json.dumps({"run": str(written)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
