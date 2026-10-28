#!/usr/bin/env python3
"""Bounded local smoke of the production scene runtime, without a policy/QZ job."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--python", default=str(Path.home() / "miniconda3/envs/RoboDojo/bin/python"))
    result.add_argument("--task-name", default="align_blocks")
    result.add_argument("--gpu-dynamics", action="store_true")
    result.add_argument("--control-chain", choices=("joint", "native_joint"), default="joint")
    result.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return result


def launch():
    import isaacsim
    from isaacsim import SimulationApp

    original = sys.argv
    sys.argv = [
        original[0],
        "--portable-root",
        str(Path(os.environ["ASYNCSIM_STARTUP_ROOT"]) / "kit"),
        "--/app/extensions/fsWatcherEnabled=false",
        "--/renderer/multiGpu/enabled=false",
        "--/renderer/multiGpu/autoEnable=false",
        "--/app/updateOrder/checkForHydraRenderComplete=1000",
        "--/app/renderer/waitIdle=true",
        "--/app/hydraEngine/waitIdle=true",
    ]
    ext_dir = Path.home() / ".local/share/ov/data/exts/v2"
    if ext_dir.is_dir():
        sys.argv.extend(["--ext-folder", str(ext_dir)])
    app = SimulationApp(
        {"headless": True, "multi_gpu": False},
        experience=str(Path(isaacsim.__file__).parent / "apps/isaacsim.exp.base.zero_delay.kit"),
    )
    sys.argv = original
    sys.path.insert(0, str(ROOT / "RoboDojo"))
    return app


def run_worker(args):
    import faulthandler

    faulthandler.enable()
    faulthandler.dump_traceback_later(90, repeat=True)
    app = env = None
    report = {"passed": False, "task": args.task_name, "gpu_dynamics": args.gpu_dynamics}
    try:
        app = launch()
        from dataclasses import replace

        import numpy as np
        from PIL import Image

        from async_benchmark.profile_loader import load_profile
        from async_benchmark.scheduled_robodojo_runtime import ScheduledRoboDojoRuntime
        from async_runtime.action_chunk import CanonicalActionChunk
        from async_runtime.adapters.scheduled_env import ScheduledRoboDojoMixin
        from async_runtime.canonical_command import CanonicalCommand
        from async_runtime.env_execution_gate import RequestIdentity
        from async_server.robodojo import build_robodojo_config, create_async_robodojo_env

        config = build_robodojo_config(args.task_name, num_envs=2, topology="multi_physics_scene")
        for robot in config.robot.robots:
            robot.need_planner = False
        env = create_async_robodojo_env(
            config, app, environment_mixin=ScheduledRoboDojoMixin, gpu_dynamics=args.gpu_dynamics
        )
        profile = load_profile(ROOT / "async_config/profiles/manimux_zero_delay.yml")
        group = ScheduledRoboDojoRuntime(env, profile, control_chain=args.control_chain)
        prepared = group.prepare([0, 1], episode_ids=["probe0", "probe1"])
        print(json.dumps({"event": "group_prepared", "environments": prepared}), flush=True)
        report["prepared"] = prepared
        report["ownership_counts"] = env.scene_physics.validate_owners()
        report["scene_paths"] = env.scene_physics.scene_paths
        import carb
        import omni.physx
        from omni.physx.bindings._physx import PhysicsSceneStats
        from pxr import PhysxSchema

        report["pipeline"] = {
            "tensor_device": str(env.scene_states.data[0][0].device),
            "suppress_readback": carb.settings.get_settings().get("/physics/suppressReadback"),
            "scenes": [],
        }
        for path, code in zip(env.scene_physics.scene_paths, env.scene_physics.scene_ids):
            stats = PhysicsSceneStats()
            assert omni.physx.get_physx_statistics_interface().get_physx_scene_statistics(
                env._scheduled_backend.scene.stage_id, code, stats
            )
            api = PhysxSchema.PhysxSceneAPI(env.stage.GetPrimAtPath(path))
            report["pipeline"]["scenes"].append(
                {
                    "gpu_heap_bytes": stats.gpu_mem_heap,
                    "invert_collision_group_filter": api.GetInvertCollisionGroupFilterAttr().Get(),
                }
            )
            assert (stats.gpu_mem_heap > 0) == args.gpu_dynamics
        report["env_origins"] = env.env_origins.tolist()
        group.start()
        # Pacing remains centralized even with a realtime profile. This bounded
        # capability probe deliberately runs its physical ticks without sleeps.
        group.stepper.realtime = False
        group.tick()
        for c in group.contexts:
            packet = c.runtime.get_latest("proprio.canonical_joint_state")
            groups = packet.payload[c.env_index]
            groups = {k: [v[0] + (0.03 if c.env_index == 0 else -0.03), *v[1:]] for k, v in groups.items()}
            command = CanonicalCommand(
                c.runtime.episode_id, 1, c.sim_ts, c.sim_ts, c.sim_ts + 30.0, "same-plan", "joint_position", groups
            )
            if args.control_chain == "native_joint":
                chunk = CanonicalActionChunk((command, replace(command, command_seq=2)), 0.04)
                assert c.runtime.submit_action_chunk(chunk)["accepted"]
            else:
                assert c.runtime.submit_command(command)["accepted"]
        for _ in range(10):
            group.tick()
        assert all(c.error is None for c in group.contexts), [c.error for c in group.contexts]

        def truth(i):
            return np.concatenate(
                [
                    np.concatenate(
                        (
                            d.joint_pos.numpy().ravel().copy(),
                            d.joint_vel.numpy().ravel().copy(),
                            d.body_link_pose_w.numpy().ravel().copy(),
                        )
                    )
                    for d in env.scene_states.data[i]
                ]
            )

        idle = group.contexts[1]
        identity = RequestIdentity(1, idle.runtime.episode_id, idle.generation, "probe-handoff")
        idle.gate.begin(identity, time.monotonic())
        before, ts, step = truth(1), idle.sim_ts, idle.physics_step_id
        cache = [d._sim_timestamp for d in env.scene_states.data[1]]
        seq = {s: idle.runtime.get_latest(s).seq for s in profile.streams}
        for _ in range(12):
            group.tick()
        assert idle.error is None and idle.sim_ts == ts and idle.physics_step_id == step
        assert [d._sim_timestamp for d in env.scene_states.data[1]] == cache
        assert seq == {s: idle.runtime.get_latest(s).seq for s in profile.streams}
        drift = float(np.max(np.abs(truth(1) - before)))
        assert drift == 0.0, drift
        assert idle.gate.forwarded(identity, time.monotonic())
        group.tick()
        assert idle.physics_step_id == step + 1
        report["pause_resume"] = {
            "drift": drift,
            "cache_unchanged": True,
            "stream_seq_unchanged": True,
            "scene_steps": [c.physics_step_id for c in group.contexts],
        }
        if args.control_chain == "native_joint":
            for _ in range(20):
                group.tick()
            audits = [c.action_adapter.audit() for c in group.contexts]
            assert all(a["native_physics_ticks"] == 20 for a in audits), audits
            assert all(c.runtime.action_chunks.inflight is None for c in group.contexts)
            report["native_chunks"] = audits
        for c in group.contexts:
            for stream in profile.streams:
                if stream.startswith("camera.") and stream.endswith(".rgb"):
                    packet = c.runtime.get_latest(stream)
                    frame = np.asarray(packet.payload[c.env_index])
                    assert frame.ndim == 3 and frame.shape[-1] == 3 and frame.std() > 2
                    Image.fromarray(frame).save(args.output / f"env{c.env_index}-{stream}.png")
        # Check original mutable reset buffers survive scheduled read adapters.
        for c in group.contexts:
            c.gate.stop("group_reset_test")
        second = group.prepare([0, 1], episode_ids=["probe0", "probe1"])
        assert [item["generation"] for item in second["environments"]] == [2, 2]
        group.start()
        group.tick()
        assert all(c.error is None and c.physics_step_id == 1 for c in group.contexts)
        report["second_group_reset"] = True
        report["passed"] = True
    except Exception:
        report["error"] = traceback.format_exc()
        traceback.print_exc()
        if env is not None and getattr(env, "scene_physics", None) is not None:
            report["failure_objects"] = [
                {
                    name: {
                        "pose": [value.tolist() for value in obj.get_local_pose()],
                        "owner": str(
                            obj.stage.GetPrimAtPath(obj.prim_path)
                            .GetRelationship("physics:simulationOwner")
                            .GetTargets()
                        ),
                    }
                    for name, obj in row.items()
                    if hasattr(obj, "get_local_pose")
                }
                for row in env.scene_manager._rigid_and_dynamic_objects
            ]
    finally:
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"event": "production_probe_finished", "passed": report["passed"]}), flush=True)
        try:
            if env is not None:
                env.close()
        finally:
            if app is not None:
                app.close()
    return 0 if report["passed"] else 1


def main():
    args = parser().parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        return run_worker(args)
    if (args.output / "report.json").exists():
        raise FileExistsError("use a fresh output directory to retain previous evidence")
    sys.path.insert(0, str(ROOT / "scripts"))
    from qz_startup import isolate_startup, run_logged_probe

    env = dict(
        os.environ,
        OMNI_KIT_ACCEPT_EULA="YES",
        ACCEPT_EULA="Y",
        PRIVACY_CONSENT="Y",
        CUDA_VISIBLE_DEVICES="0",
        PYTHONUNBUFFERED="1",
        VK_DRIVER_FILES="/usr/share/vulkan/icd.d/nvidia_icd.json",
        VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json",
    )
    env = isolate_startup(env)
    command = [
        args.python,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--output",
        str(args.output),
        "--task-name",
        args.task_name,
        "--control-chain",
        args.control_chain,
    ]
    if args.gpu_dynamics:
        command.append("--gpu-dynamics")
    result = run_logged_probe(command, env=env, cwd=ROOT, log=args.output / "run.log", timeout=900)
    result.pop("stdout", None)
    report_path = args.output / "report.json"
    result["verified"] = (
        not result["timed_out"]
        and result["returncode"] == 0
        and report_path.is_file()
        and json.loads(report_path.read_text()).get("passed") is True
    )
    (args.output / "process.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0 if result["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
