#!/usr/bin/env python3
"""汇总一个或多个 sync/async benchmark 根目录。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from async_benchmark import discover_runs, summarize_runs, write_summary  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize comparable sync and async benchmark artifacts")
    parser.add_argument("roots", type=Path, nargs="+", help="run directory or a root containing run directories")
    parser.add_argument("--baseline-condition", default="sync")
    parser.add_argument("--output", type=Path)
    return parser


def _run_directories(roots: list[Path]) -> tuple[Path, ...]:
    directories = []
    for root in roots:
        if (root / "_manifest.json").is_file() and (root / "_result.json").is_file():
            directories.append(root)
        else:
            directories.extend(discover_runs(root))
    return tuple(directories)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    summary = summarize_runs(_run_directories(args.roots), baseline_condition=args.baseline_condition)
    if args.output is not None:
        write_summary(summary, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
