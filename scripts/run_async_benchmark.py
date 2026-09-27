#!/usr/bin/env python3
"""通过 ManiMux、AsyncSim server 和 XPolicyLab server 运行异步评测。"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
XPOLICYLAB_ROOT = PROJECT_ROOT / "RoboDojo/XPolicyLab"
for path in (PROJECT_ROOT, XPOLICYLAB_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from async_benchmark import (  # noqa: E402
    BenchmarkCondition,
    BenchmarkPlan,
    BenchmarkRunner,
    ManiMuxBenchmarkExecutor,
    load_profile,
    summarize_runs,
    write_summary,
)
from async_client import AsyncSimClient  # noqa: E402
from async_mux import AsyncMuxInterface  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an AsyncSim benchmark through ManiMux")
    parser.add_argument("--asyncsim-url", default="ws://127.0.0.1:8765")
    parser.add_argument("--policy-url", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="RoboDojo layout ids")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "async_eval_result")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument("--max-actions", type=int, default=10_000)
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--num-envs", type=int, default=1)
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


async def _run(args: argparse.Namespace) -> tuple[Path, ...]:
    from client_server.ws.model_client import WsModelClient

    profile = load_profile(args.profile)

    def mux_factory(_request):
        return AsyncMuxInterface(AsyncSimClient(args.asyncsim_url, timeout_s=args.request_timeout))

    def model_client_factory(request):
        return WsModelClient(
            url=args.policy_url,
            evaluation_id=request.run_id,
            trial_id=request.run_id,
            action_case_id=f"{request.task}_case",
            request_timeout_s=args.request_timeout,
        )

    executor = ManiMuxBenchmarkExecutor(
        mux_factory,
        model_client_factory,
        batch=args.batch,
        env_indices=tuple(range(args.num_envs)),
        timeout_s=args.timeout,
        max_actions=args.max_actions,
    )
    plan = BenchmarkPlan(
        task=args.task,
        seeds=tuple(args.seeds),
        policy=args.policy,
        checkpoint=args.checkpoint,
        conditions=(BenchmarkCondition.asynchronous(profile),),
        metadata={
            "asyncsim_url": args.asyncsim_url,
            "policy_url": args.policy_url,
            "num_envs": args.num_envs,
        },
    )
    runner = BenchmarkRunner(executor, args.output, git_commit=_git_commit())
    written = await runner.run(plan)
    summary = summarize_runs(args.output)
    write_summary(summary, args.output / "_summary.json")
    return written


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    written = asyncio.run(_run(args))
    print(json.dumps({"runs": [str(path) for path in written]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
