#!/usr/bin/env python3
"""Run AsyncSim benchmarks through ManiMux's AsyncSimRuntime."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
import hashlib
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
    load_profile,
    summarize_runs,
    write_summary,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an AsyncSim benchmark through ManiMux")
    parser.add_argument("--experiment", type=Path, required=True, help="ManiMux AsyncSim experiment YAML")
    parser.add_argument("--local", type=Path, help="ManiMux station binding for policy and checkpoint")
    parser.add_argument("--asyncsim-url", help="override the experiment's AsyncSim endpoint")
    parser.add_argument("--policy-url", help="override the experiment's XPolicyLab endpoint")
    parser.add_argument("--task", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--ablation-mode", choices=("stream_async", "fresh_async", "stream_paused", "fresh_paused"), default="stream_async")
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="RoboDojo layout ids")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "async_eval_result")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument("--max-actions", type=int, default=10_000)
    return parser


def _git_commit(root: Path = PROJECT_ROOT) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


async def _run(args: argparse.Namespace) -> tuple[Path, ...]:
    profile = load_profile(args.profile)
    mode = getattr(args, "ablation_mode", "stream_async")
    if mode != "stream_async":
        profile = replace(profile, condition=f"ablation_{mode}")
    manimux_root = PROJECT_ROOT / "manimux"
    if str(manimux_root) not in sys.path:
        sys.path.insert(0, str(manimux_root))
    from async_benchmark.manimux_runtime_executor import AsyncSimRuntimeBenchmarkExecutor

    executor = AsyncSimRuntimeBenchmarkExecutor(
        args.experiment, endpoint=args.asyncsim_url, policy_url=args.policy_url,
        local=args.local,
        timeout_s=args.timeout, request_timeout_s=args.request_timeout,
        max_actions=args.max_actions,
        ablation_mode=mode,
    )
    executor.validate_profile(args.task, profile.streams)
    experiment = args.experiment.expanduser().resolve()
    metadata = {
        "controller": "manimux", "asyncsim_url": executor.config["robot"]["options"]["endpoint"],
        "policy_url": executor.config["policy"]["options"].get("server"),
        "manimux_git_commit": _git_commit(manimux_root),
        "xpolicylab_git_commit": _git_commit(manimux_root / "XPolicyLab"),
        "experiment_path": str(experiment),
        "experiment_sha256": hashlib.sha256(experiment.read_bytes()).hexdigest(),
        "wire_version": "v1", "num_envs": 1, "ablation_mode": mode,
    }
    plan = BenchmarkPlan(
        task=args.task,
        seeds=tuple(args.seeds),
        policy=args.policy,
        checkpoint=args.checkpoint,
        conditions=(BenchmarkCondition.asynchronous(profile),),
        metadata=metadata,
    )
    runner = BenchmarkRunner(executor, args.output, git_commit=_git_commit())
    written = await runner.run(plan)
    summary = summarize_runs(args.output)
    write_summary(summary, args.output / "_summary.json")
    return written


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        written = asyncio.run(_run(args))
    except Exception as exc:
        from manimux.embodiments.asyncsim.client import AsyncSimRemoteError

        if isinstance(exc, AsyncSimRemoteError) and exc.code == "unstable_layout":
            print(f"ERROR: {exc}", file=sys.stderr)
            return 42
        raise
    print(json.dumps({"runs": [str(path) for path in written]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
