#!/usr/bin/env python3
"""Run AsyncSim benchmarks through ManiMux's AsyncSimRuntime."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid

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
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument("--policy-url", help="override the experiment's XPolicyLab endpoint")
    policies.add_argument("--policy-urls", nargs="+", help="one independent policy endpoint per environment slot")
    parser.add_argument("--task", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--profile", type=Path, required=True)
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


def _policy_instance(url: str, timeout_s: float) -> str:
    from manimux.policies.xpolicylab.ws_client import XPolicyLabWsClient

    identity = f"parallel-preflight-{uuid.uuid4().hex}"
    client = XPolicyLabWsClient(
        url=url, evaluation_id=identity, trial_id=identity,
        connect_timeout_s=timeout_s, request_timeout_s=timeout_s,
    )
    try:
        client.connect()
        instance = client.backend_metadata.get("server_instance_id")
        if not isinstance(instance, str) or not instance:
            raise ValueError(f"policy endpoint {url} does not report server_instance_id")
        return instance
    finally:
        client.close()


async def _run(args: argparse.Namespace) -> tuple[Path, ...]:
    profile = load_profile(args.profile)
    manimux_root = PROJECT_ROOT / "manimux"
    if str(manimux_root) not in sys.path:
        sys.path.insert(0, str(manimux_root))
    from async_benchmark.manimux_runtime_executor import AsyncSimRuntimeBenchmarkExecutor

    policy_urls = getattr(args, "policy_urls", None)
    if policy_urls is not None:
        if len(policy_urls) < 2 or len(set(policy_urls)) != len(policy_urls):
            raise ValueError("--policy-urls requires at least two distinct policy endpoints")
        if len(args.seeds) % len(policy_urls):
            raise ValueError("seed count must be a multiple of the policy service count (fixed batches)")
    executor = AsyncSimRuntimeBenchmarkExecutor(
        args.experiment, endpoint=args.asyncsim_url, policy_url=args.policy_url,
        local=args.local,
        timeout_s=args.timeout, request_timeout_s=args.request_timeout,
        max_actions=args.max_actions,
    )
    executor.validate_profile(args.task, profile.streams)
    executors = None
    if policy_urls is not None:
        executors = tuple(AsyncSimRuntimeBenchmarkExecutor(
            args.experiment, endpoint=args.asyncsim_url, policy_url=url, env_index=index, local=args.local,
            timeout_s=args.timeout, request_timeout_s=args.request_timeout, max_actions=args.max_actions,
        ) for index, url in enumerate(policy_urls))
        if any(item.config["policy"]["worker"] != "xpolicylab_ws" for item in executors):
            raise ValueError("--policy-urls requires the xpolicylab_ws policy worker")
        from async_client import AsyncSimClient

        async with AsyncSimClient(
            executor.config["robot"]["options"]["endpoint"], timeout_s=args.request_timeout,
        ) as client:
            health = await client.health()
        if health.get("num_envs") != len(executors):
            raise ValueError("simulator environment count must match --policy-urls")
        if not health["ready"]:
            raise RuntimeError(f"simulator is not ready: {health.get('last_error')}")
        instances = await asyncio.gather(*(
            asyncio.to_thread(_policy_instance, url, args.request_timeout) for url in policy_urls
        ))
        if len(set(instances)) != len(instances):
            raise ValueError("each environment must use a distinct policy server instance")
    experiment = args.experiment.expanduser().resolve()
    metadata = {
        "controller": "manimux", "asyncsim_url": executor.config["robot"]["options"]["endpoint"],
        "policy_url": executor.config["policy"]["options"].get("server"),
        "manimux_git_commit": _git_commit(manimux_root),
        "xpolicylab_git_commit": _git_commit(manimux_root / "XPolicyLab"),
        "experiment_path": str(experiment),
        "experiment_sha256": hashlib.sha256(experiment.read_bytes()).hexdigest(),
        "wire_version": "v1", "num_envs": 1 if executors is None else len(executors),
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
    written = await runner.run(plan) if executors is None else await runner.run_parallel(plan, executors)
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
