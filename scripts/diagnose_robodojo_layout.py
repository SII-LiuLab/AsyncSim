#!/usr/bin/env python3
"""Replay a saved layout without policy actions, preserving official stability checks."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / 'RoboDojo'):
    sys.path.insert(0, str(directory))
sys.path.append(str(ROOT / 'RoboDojo/XPolicyLab'))
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')


def values(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    import numpy as np
    return np.asarray(value).reshape(-1).tolist()


def rotation_degrees(first, current):
    norm = math.sqrt(sum(x*x for x in first) * sum(x*x for x in current))
    cosine = min(1., abs(sum(a*b for a, b in zip(first, current))) / norm)
    return math.degrees(2 * math.acos(cosine))


def instrument(manager):
    poses, saved = {}, {}
    original_pose, original_check = manager.get_instance_pose, manager.check_layout_stability
    active = False

    def get_pose(*args, **kwargs):
        result = original_pose(*args, **kwargs)
        if active:
            key = str(kwargs['env_idx']) + ':' + kwargs['inst_name']
            poses.setdefault(key, []).append([values(result[0]), values(result[1])])
        return result

    def check(env, *args, **kwargs):
        nonlocal active
        for kind in ('Rigid', 'Articulation'):
            for index, records in enumerate(manager.object_records_by_type[kind].layout_records_by_env):
                for record in records:
                    saved[str(index) + ':' + record['inst_name']] = record
        active = True
        try:
            return original_check(env, *args, **kwargs)
        finally:
            active = False

    manager.get_instance_pose = get_pose
    manager.check_layout_stability = check
    return poses, saved


class ResetOnlyClient:
    def __init__(self, **kwargs):
        pass

    def call(self, **kwargs):
        if kwargs != {'func_name': 'reset'}:
            raise RuntimeError('Diagnostic must not request policy inference')
        return {}

    def close(self):
        pass


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True)
    parser.add_argument('--eval-seed', type=int, required=True)
    parser.add_argument('--layout-id', type=int, required=True)
    parser.add_argument('--mode', choices=('official', 'async'), required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--process-exit', action='store_true')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    add_zero_delay_kit_args(args)
    app = AppLauncher(args).app
    env = None
    report = dict(mode=args.mode, task=args.task, eval_seed=args.eval_seed, layout_id=args.layout_id)
    try:
        from async_server.robodojo import build_robodojo_config, create_async_robodojo_env
        config = build_robodojo_config(args.task, eval_seed=args.eval_seed, num_envs=1)
        if args.mode == 'official':
            from omegaconf import OmegaConf
            from src.eval_client import eval_env
            OmegaConf.update(config, 'deploy_cfg', {'port': 29999, 'policy_name': 'reset-only'}, force_add=True)
            OmegaConf.update(config, 'eval_cfg.policy_name', 'reset-only', force_add=True)
            OmegaConf.update(config, 'eval_cfg.config_name', 'arx_x5', force_add=True)
            with patch.object(eval_env, 'WsModelClient', ResetOnlyClient):
                env = eval_env.create_eval_env(config, app)
        else:
            env = create_async_robodojo_env(config, app)
        poses, saved = instrument(env.scene_manager.layout_manager)
        try:
            env.reset(seed=[args.layout_id])
            report.update(stable=True)
        except Exception as error:
            report.update(stable=False, error_type=type(error).__name__, error=str(error))
        actors = {}
        for key, history in poses.items():
            first_pos, first_rot = history[0]
            actors[key] = dict(samples=len(history), first=history[0], last=history[-1],
                saved=saved.get(key),
                maximum_axis_translation_m=max(max(abs(a-b) for a, b in zip(pos, first_pos)) for pos, _ in history),
                maximum_rotation_degrees=max(rotation_degrees(first_rot, rot) for _, rot in history),
                minimum_z_m=min(pos[2] for pos, _ in history), trajectory=history)
        report.update(actors=actors, success=list(env.success), end_flag=list(env.end_flag),
                      table_info=env.scene_manager.layout_manager.table_info)
    except Exception as error:
        report.update(setup_error_type=type(error).__name__, setup_error=str(error))
        raise
    finally:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, default=str, indent=2) + '\n')
        print('LAYOUT_DIAGNOSIS', json.dumps({key: value for key, value in report.items() if key != 'actors'}), flush=True)
        if args.process_exit:
            # Each probe owns a fresh process; avoid Kit's slow/crashing teardown.
            os._exit(2 if 'setup_error' in report or report.get('error_type') not in
                     (None, 'UnStableError', 'UnstableLayoutError') else 0)
        if env is not None:
            env.close()
        app.close()


if __name__ == '__main__':
    main()
