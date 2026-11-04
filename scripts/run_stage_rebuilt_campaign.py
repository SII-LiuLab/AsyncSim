#!/usr/bin/env python3
"""Fresh aligned, strictly paused native-control evaluation with clean stages."""

import run_strict_paused_campaign as strict

LIFECYCLE = "rebuild_stage_per_episode_v1"
_evaluation_type = strict.ablation.evaluation_type
_validate = strict.ablation.validate_ablation_audit


def validate_audit(audit, action_space, mode):
    _validate(audit, action_space, mode)
    lifecycle = audit.get("episode_lifecycle", {})
    if lifecycle.get("execution") != LIFECYCLE:
        raise ValueError("missing per-episode stage rebuild contract")
    if any(type(lifecycle.get(key)) is not int or lifecycle[key] < 1
           for key in ("runtime_generation", "reset_attempts")):
        raise ValueError("invalid stage lifecycle counters")


def evaluation_type(model, mode):
    if mode != "fresh_paused":
        raise ValueError("this campaign reruns only fresh_paused")
    base = _evaluation_type(model, mode)

    class StageRebuiltEvaluation(base):
        def __init__(self, args):
            super().__init__(args)
            if self.plan.get("episode_lifecycle") != LIFECYCLE:
                raise ValueError("plan does not request stage rebuilding")
            self.binding["episode_lifecycle"] = LIFECYCLE

    return StageRebuiltEvaluation


strict.ablation.evaluation_type = evaluation_type
strict.ablation.validate_ablation_audit = validate_audit

if __name__ == "__main__":
    import os
    os.environ["ASYNCSIM_KIT_EXT_FOLDERS"] = '/inspire/hdd3/project/agent-driven-world-model/ky26325/official_rebuild_20261010/home/miniconda3/envs/RoboDojo/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/exts/3'
    os.environ["ASYNCSIM_KIT_OFFLINE"] = "1"
    raise SystemExit(strict.ablation.main())
