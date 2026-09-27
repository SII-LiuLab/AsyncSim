#!/usr/bin/env python3
"""校验一次异步运行的 packet/action 审计时间线。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from async_benchmark import ReplayTrace  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and inspect an AsyncSim replay trace")
    parser.add_argument("run", type=Path)
    args = parser.parse_args(argv)
    trace = ReplayTrace.load(args.run)
    issues = trace.validate()
    payload = {
        "episode_id": trace.episode_id,
        "packet_count": len(trace.packets),
        "event_count": len(trace.events()),
        "consistent": not issues,
        "issues": list(issues),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
