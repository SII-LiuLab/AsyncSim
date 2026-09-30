#!/usr/bin/env python3
"""Detect new Isaac RTX allocation failures within one simulator process log."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time


GPU_FAILURE_MESSAGES = (
    b"[gpu.foundation.plugin] Unable to allocate descriptor sets.",
    b"Failed to allocate ParameterBlock resources",
)


def gpu_allocation_failed(log: Path, start_offset: int) -> bool:
    if start_offset < 0:
        raise ValueError("start_offset must be non-negative")
    try:
        with log.open("rb") as stream:
            stream.seek(start_offset)
            content = stream.read()
            return any(message in content for message in GPU_FAILURE_MESSAGES)
    except FileNotFoundError:
        return False


def run_watched(command: list[str], sim_log: Path, start_offset: int, runner_log: Path) -> int:
    with runner_log.open("ab") as output:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   start_new_session=True, bufsize=0)
        assert process.stdout is not None
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        detected = False
        terminate_at: float | None = None
        try:
            while selector.get_map():
                for key, _ in selector.select(timeout=0.5):
                    data = os.read(key.fd, 65536)
                    if data:
                        sys.stdout.buffer.write(data)
                        sys.stdout.buffer.flush()
                        output.write(data)
                        output.flush()
                    else:
                        selector.unregister(key.fileobj)
                if not detected and process.poll() is None and gpu_allocation_failed(sim_log, start_offset):
                    detected = True
                    terminate_at = time.monotonic()
                    print("GPU render allocation failure detected; stopping current layout.", flush=True)
                    os.killpg(process.pid, signal.SIGTERM)
                if detected and terminate_at is not None and time.monotonic() - terminate_at > 5:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                    break
            status = process.wait()
            if detected:
                return 44
            return status
        finally:
            selector.close()
            process.stdout.close()
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-log", required=True, type=Path)
    parser.add_argument("--start-offset", required=True, type=int)
    parser.add_argument("--runner-log", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.check_only:
        return 0 if gpu_allocation_failed(args.sim_log, args.start_offset) else 1
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.runner_log is None:
        parser.error("a runner command and --runner-log are required")
    return run_watched(command, args.sim_log, args.start_offset, args.runner_log)


if __name__ == "__main__":
    raise SystemExit(main())
