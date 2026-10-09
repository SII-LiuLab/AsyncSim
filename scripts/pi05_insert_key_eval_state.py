#!/usr/bin/env python3
"""记录批量评测的完整布局与失败归档，默认沿用 Pi05 RTC 配置。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from async_benchmark import load_profile, profile_sha256
from async_benchmark.runner import BenchmarkCondition, BenchmarkPlan, _run_id

TARGET = 100
CHECKPOINT = "RoboDojo-sim-arx_x5-joint-0/59999"
LAYOUT_SEEDS = (0, 1, 2)
LAYOUT_COUNT = 55


class EvalState:
    def __init__(
        self,
        root: Path,
        profile_path: Path,
        experiment_path: Path,
        layouts_root: Path,
        *,
        task: str = "insert_key",
        layout_count: int = LAYOUT_COUNT,
        target: int = TARGET,
        policy: str = "Pi_05",
        checkpoint: str = CHECKPOINT,
        inference: str = "rtc",
        inference_schedule: str = "deadline",
    ):
        self.root = root
        self.task = task
        self.layout_count = layout_count
        self.target = target
        self.policy = policy
        self.checkpoint = checkpoint
        self.inference = inference
        self.inference_schedule = inference_schedule
        self.profile = load_profile(profile_path)
        self.profile_hash = profile_sha256(self.profile)
        self.experiment_hash = hashlib.sha256(experiment_path.read_bytes()).hexdigest()
        self.condition = BenchmarkCondition.asynchronous(self.profile)
        self.layouts_root = layouts_root
        self.expected = {}
        for eval_seed in LAYOUT_SEEDS:
            for layout_id in range(self.layout_count):
                plan = BenchmarkPlan(self.task, (layout_id,), self.policy, self.checkpoint, (self.condition,))
                run_id = _run_id(plan, self.condition, layout_id, self.profile_hash)
                self.expected[eval_seed, layout_id] = run_id

    def run_dir(self, eval_seed: int, layout_id: int) -> Path:
        return self.root / f"eval_seed{eval_seed}" / self.expected[eval_seed, layout_id]

    def skip_file(self, eval_seed: int, layout_id: int) -> Path:
        return self.root / "skipped" / f"eval_seed{eval_seed}" / f"layout-{layout_id}.json"

    def validate_layouts(self) -> None:
        missing = [str(self.layouts_root / str(eval_seed) / f"{self.task}_{layout_id}.json")
                   for eval_seed, layout_id in self.expected
                   if not (self.layouts_root / str(eval_seed) / f"{self.task}_{layout_id}.json").is_file()]
        if missing:
            raise ValueError(f"missing RoboDojo layouts: {missing[:5]}")

    def scan(self) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], dict], list[tuple[int, int]]]:
        completed: dict[tuple[int, int], float] = {}
        skipped: dict[tuple[int, int], dict] = {}
        partial: list[tuple[int, int]] = []
        for eval_seed in LAYOUT_SEEDS:
            directory = self.root / f"eval_seed{eval_seed}"
            expected_names = {self.expected[eval_seed, seed]: seed for seed in range(self.layout_count)}
            if directory.exists():
                for item in directory.iterdir():
                    if item.name == "_summary.json" and item.is_file():
                        continue
                    if not item.is_dir() or item.name not in expected_names:
                        raise ValueError(f"unexpected benchmark artifact: {item}")
                    layout_id = expected_names[item.name]
                    manifest_file, result_file = item / "_manifest.json", item / "_result.json"
                    if not manifest_file.is_file() or not result_file.is_file():
                        partial.append((eval_seed, layout_id))
                        continue
                    manifest = json.loads(manifest_file.read_text())
                    if (manifest.get("run_id"), manifest.get("seed"), manifest.get("task"),
                        manifest.get("policy"), manifest.get("checkpoint"), manifest.get("condition"),
                        manifest.get("profile_sha256"), (manifest.get("metadata") or {}).get("experiment_sha256")) != (
                        item.name, layout_id, self.task, self.policy, self.checkpoint, self.condition.name,
                        self.profile_hash, self.experiment_hash,
                    ):
                        raise ValueError(f"run does not match experiment/profile: {item}")
                    result = json.loads(result_file.read_text())
                    rate = result.get("success_rate")
                    if (result.get("episode_count") != 1 or isinstance(rate, bool)
                        or not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 0 <= rate <= 1):
                        raise ValueError(f"invalid episode result: {result_file}")
                    completed[eval_seed, layout_id] = float(rate)
            skip_dir = self.root / "skipped" / f"eval_seed{eval_seed}"
            if skip_dir.exists():
                for item in skip_dir.iterdir():
                    if not item.is_file() or not item.name.startswith("layout-") or item.suffix != ".json":
                        raise ValueError(f"unexpected skip artifact: {item}")
                    try:
                        layout_id = int(item.stem.removeprefix("layout-"))
                        run_id = self.expected[eval_seed, layout_id]
                    except (ValueError, KeyError) as exc:
                        raise ValueError(f"unknown skipped layout: {item}") from exc
                    record = json.loads(item.read_text())
                    if (record.get("eval_seed"), record.get("layout_id"), record.get("run_id"),
                        record.get("code"), record.get("profile_sha256"), record.get("experiment_sha256")) != (
                        eval_seed, layout_id, run_id, "unstable_layout", self.profile_hash, self.experiment_hash,
                    ) or record.get("attempts") != 2:
                        raise ValueError(f"skip does not match experiment/profile: {item}")
                    skipped[eval_seed, layout_id] = record
        if completed.keys() & skipped.keys() or set(partial) & skipped.keys():
            raise ValueError("completed, partial and skipped layout records conflict")
        if len(completed) > self.target:
            raise ValueError(f"found {len(completed)} complete results, target is {self.target}")
        return completed, skipped, partial

    def archive(self, eval_seed: int, layout_id: int, reason: str) -> Path:
        source = self.run_dir(eval_seed, layout_id)
        if not source.is_dir() or ((source / "_manifest.json").is_file() and (source / "_result.json").is_file()):
            raise ValueError(f"no incomplete run to archive: {source}")
        attempts = self.root / "attempts" / f"eval_seed{eval_seed}" / f"layout-{layout_id}"
        attempts.mkdir(parents=True, exist_ok=True)
        index = 1
        while (attempts / f"attempt-{index}").exists():
            index += 1
        target = attempts / f"attempt-{index}"
        source.rename(target)
        (target / "_attempt.json").write_text(json.dumps({"reason": reason, "eval_seed": eval_seed,
                                                           "layout_id": layout_id}, indent=2) + "\n")
        return target

    def mark_skipped(self, eval_seed: int, layout_id: int) -> Path:
        completed, skipped, partial = self.scan()
        key = eval_seed, layout_id
        if key in completed or key in skipped or key in partial:
            raise ValueError(f"cannot skip a complete or incomplete run: {key}")
        attempts = self.root / "attempts" / f"eval_seed{eval_seed}" / f"layout-{layout_id}"
        unstable_count = sum(json.loads(path.read_text()).get("reason") == "unstable_layout"
                             for path in attempts.glob("attempt-*/_attempt.json"))
        if unstable_count < 2:
            raise ValueError(f"skip requires two preserved unstable attempts: {attempts}")
        marker = self.skip_file(eval_seed, layout_id)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"eval_seed": eval_seed, "layout_id": layout_id,
                                      "run_id": self.expected[key], "code": "unstable_layout", "attempts": 2,
                                      "profile_sha256": self.profile_hash,
                                      "experiment_sha256": self.experiment_hash}, indent=2) + "\n")
        return marker

    def pending(self) -> list[tuple[int, int]]:
        completed, skipped, _ = self.scan()
        return [key for key in self.expected if key not in completed and key not in skipped]

    def verify(self) -> dict:
        completed, skipped, partial = self.scan()
        if len(completed) != self.target or partial:
            raise ValueError(
                f"expected {self.target} complete results and no partial runs; "
                f"got {len(completed)}, {len(partial)}"
            )
        counts = {str(eval_seed): sum(seed == eval_seed for seed, _ in completed) for eval_seed in LAYOUT_SEEDS}
        summary = {"task": self.task, "policy": self.policy, "checkpoint": self.checkpoint,
                   "inference": self.inference, "inference_schedule": self.inference_schedule,
                   "profile_sha256": self.profile_hash, "experiment_sha256": self.experiment_hash,
                   "eval_seed_layout_counts": counts, "episode_count": self.target,
                   "mean_success_rate": sum(completed.values()) / self.target,
                   "completed_layouts": [{"eval_seed": seed, "layout_id": layout}
                                         for seed, layout in sorted(completed)],
                   "skipped_layouts": [skipped[key] for key in sorted(skipped)]}
        (self.root / "combined-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--experiment", required=True, type=Path)
    parser.add_argument("--layouts-root", required=True, type=Path)
    parser.add_argument("--task", default="insert_key")
    parser.add_argument("--layout-count", default=LAYOUT_COUNT, type=int)
    parser.add_argument("--target", default=TARGET, type=int)
    parser.add_argument("--policy", default="Pi_05")
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--inference", default="rtc")
    parser.add_argument("--inference-schedule", default="deadline")
    parser.add_argument("command", choices=("plan", "pending", "count", "prepare", "archive", "skip", "verify"))
    parser.add_argument("eval_seed", nargs="?", type=int)
    parser.add_argument("layout_id", nargs="?", type=int)
    parser.add_argument("reason", nargs="?", choices=("interrupted", "unstable_layout", "gpu_allocation_failure"))
    args = parser.parse_args()
    state = EvalState(
        args.root,
        args.profile,
        args.experiment,
        args.layouts_root,
        task=args.task,
        layout_count=args.layout_count,
        target=args.target,
        policy=args.policy,
        checkpoint=args.checkpoint,
        inference=args.inference,
        inference_schedule=args.inference_schedule,
    )
    if args.command in {"prepare", "archive", "skip"}:
        key = args.eval_seed, args.layout_id
        if key not in state.expected:
            parser.error("archive/skip require a known eval_seed and layout_id")
        if args.command == "prepare":
            _, _, partial = state.scan()
            if key in partial:
                print(state.archive(*key, "interrupted"))
        elif args.command == "archive":
            if args.reason is None:
                parser.error("archive requires a reason")
            print(state.archive(*key, args.reason))
        else:
            print(state.mark_skipped(*key))
        return 0
    if args.command == "verify":
        print(json.dumps(state.verify(), indent=2))
        return 0
    completed, skipped, partial = state.scan()
    if args.command == "count":
        print(len(completed))
    elif args.command == "pending":
        for eval_seed, layout_id in state.pending():
            print(eval_seed, layout_id)
    else:
        state.validate_layouts()
        print(f"Completed: {len(completed)}/{state.target}; skipped: {len(skipped)}; "
              f"partial to archive on resume: {len(partial)}; available: {len(state.pending())}.")
        if len(completed) + len(state.pending()) < state.target:
            raise ValueError("not enough remaining layouts to reach 100 complete episodes")
        for eval_seed, layout_id in partial:
            print(f"  partial: eval-seed {eval_seed}, layout {layout_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
