"""Observe real control progress without making simulator or policy requests."""
from __future__ import annotations

import math
from pathlib import Path
import re
import time


ANSI = re.compile(r"\x1b\[[0-9;]*m")
STEP = re.compile(r"env\d+ step:\s*(\d+)\s*/\s*(\d+)")


class EvaluationStalled(TimeoutError):
    pass


class ControlProgressWatchdog:
    def __init__(self, log: Path, *, started: float | None = None,
                 startup_timeout_s=1200., stall_timeout_s=600., finish_timeout_s=180.):
        self.log = Path(log)
        for value in (startup_timeout_s, stall_timeout_s, finish_timeout_s):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("watchdog deadlines must be finite and positive")
        self.started = time.monotonic() if started is None else started
        self.last_progress = self.started
        self.startup_timeout_s = startup_timeout_s
        self.stall_timeout_s = stall_timeout_s
        self.finish_timeout_s = finish_timeout_s
        self.step = None
        self._carry = ""
        self._offset = self.log.stat().st_size if self.log.exists() else 0

    def observe(self, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        if self.log.exists():
            size = self.log.stat().st_size
            if size < self._offset:
                self._offset = 0
                self._carry = ""
            with self.log.open("rb") as stream:
                stream.seek(self._offset)
                while block := stream.read(65536):
                    text = self._carry + block.decode(errors="replace")
                    complete = text.replace("\r", "\n").split("\n")
                    self._carry = complete.pop()[-4096:]
                    for line in complete:
                        for match in STEP.finditer(ANSI.sub("", line)):
                            step = tuple(map(int, match.groups()))
                            if step != self.step:
                                self.step = step
                                self.last_progress = now
                self._offset = stream.tell()
        return self.snapshot(now)

    def snapshot(self, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        return {"sim_log": str(self.log), "step": self.step,
                "elapsed_s": now - self.started,
                "no_progress_s": now - self.last_progress,
                "startup_timeout_s": self.startup_timeout_s,
                "stall_timeout_s": self.stall_timeout_s,
                "finish_timeout_s": self.finish_timeout_s}

    def check(self, now: float | None = None) -> dict:
        current = self.observe(now)
        if self.step is None:
            if current["elapsed_s"] > self.startup_timeout_s:
                raise EvaluationStalled("Simulator did not reach its first control step")
        else:
            terminal = self.step[0] >= self.step[1]
            limit = self.finish_timeout_s if terminal else self.stall_timeout_s
            if current["no_progress_s"] > limit:
                phase = "result finalization" if terminal else "control stepping"
                raise EvaluationStalled(f"Simulator stalled during {phase}: {self.step}")
        return current
