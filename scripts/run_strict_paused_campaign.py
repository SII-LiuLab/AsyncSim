#!/usr/bin/env python3
"""Rerun paused ablations with physics gated on native chunk availability."""

from pathlib import Path

import run_native_ablation_campaign as ablation
from async_server.ablation import IDLE_PAUSE_EXECUTION
from validate_strict_idle_pause import validate_strict_idle_audit

_evaluation_type = ablation.evaluation_type
_validate_audit = ablation.validate_ablation_audit


def validate_audit(audit, action_space, mode):
    _validate_audit(audit, action_space, mode)
    validate_strict_idle_audit(audit)


class StrictPauseMixin:
    def __init__(self, args):
        super().__init__(args)
        self.binding["idle_pause_execution"] = IDLE_PAUSE_EXECUTION

    def start(self, command, log, *, gpu=None):
        if any(Path(str(part)).name == "run_robodojo_async_server.py" for part in command):
            command = [*command, "--pause-when-idle"]
        return super().start(command, log, gpu=gpu)


def evaluation_type(model, mode):
    if mode not in ablation.PAUSED:
        raise ValueError("strict idle rerun supports only the two paused conditions")
    base = _evaluation_type(model, mode)

    class StrictPausedEvaluation(StrictPauseMixin, base):
        pass

    return StrictPausedEvaluation


ablation.evaluation_type = evaluation_type
ablation.validate_ablation_audit = validate_audit


if __name__ == "__main__":
    raise SystemExit(ablation.main())
