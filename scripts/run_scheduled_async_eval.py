#!/usr/bin/env python3
"""Run fixed PhysicsScene trial groups against one existing model service."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "manimux"):
    sys.path.insert(0, str(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "async_config/scheduled_eval.yml")
    parser.add_argument(
        "--check", action="store_true", help="validate paths/profile/config without connecting services"
    )
    args = parser.parse_args(argv)
    from async_benchmark.scheduled_eval import load_scheduled_config, prepare_scheduled_config, run_scheduled_eval

    settings = load_scheduled_config(args.config)
    if args.check:
        prepare_scheduled_config(settings)
        print(json.dumps({"valid": True, "num_envs": settings["num_envs"], "trials": len(settings["seeds"])}))
        return 0
    result = run_scheduled_eval(settings)
    print(json.dumps(result, indent=2))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
