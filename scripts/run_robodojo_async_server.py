#!/usr/bin/env python3
"""启动持有 RoboDojo/Isaac 环境的长期 AsyncSim 服务进程。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROBODOJO_ROOT = PROJECT_ROOT / "RoboDojo"
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
for path in (PROJECT_ROOT, ROBODOJO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the RoboDojo-backed AsyncSim server")
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--env-cfg", default="arx_x5")
    parser.add_argument("--profile", type=Path, default=PROJECT_ROOT / "async_config/profiles/manimux_zero_delay.yml")
    parser.add_argument("--eval-seed", type=int, default=0, help="RoboDojo Eval_Layout seed directory")
    parser.add_argument("--topology", choices=("single", "multi_physics_scene"), default="single")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--scene-dynamics", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--handoff-timeout", type=float, default=10.0)
    parser.add_argument("--control-chain", choices=("joint", "motor", "native_joint", "native_eef"), default="joint",
                        help="motor applies physical targets already planned by the client")
    parser.add_argument("--export-motor-config", type=Path,
                        help="write robot metadata for the client's isolated IK worker")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--tick-interval", type=float, default=0.0)
    parser.add_argument("--startup-timeout", type=float, default=900.0)
    parser.add_argument("--clutter-env-limit", type=int,
                        help="Override the native parallel environment cap for randomized tasks")
    parser.add_argument(
        "--recording-root", type=Path, default=PROJECT_ROOT / "async_eval_result",
        help="allow per-eval video output only beneath this directory",
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser


def _serve(args: argparse.Namespace, simulation_app) -> None:
    from async_benchmark import build_robodojo_runtime, load_profile
    from async_server.robodojo import build_robodojo_config, create_async_robodojo_env, layout_seed_batch
    from async_server.runtime import SimulatorLoop
    from async_server.server import AsyncSimServer
    from async_server.transport import WebSocketTransport, WebSocketTransportThread

    profile = load_profile(args.profile)
    scheduled = args.topology == "multi_physics_scene"
    if args.num_envs < 1:
        raise ValueError("--num-envs must be positive")
    if args.num_envs != 1 and not scheduled:
        raise ValueError("AsyncSim supports only --num-envs 1")
    if args.control_chain.startswith("native_") and not scheduled:
        raise ValueError("this launcher exposes native control only in scheduled mode")
    if args.export_motor_config is not None and args.control_chain != "motor":
        raise ValueError("--export-motor-config requires --control-chain motor")

    def runtime_factory():
        env = None
        try:
            config = build_robodojo_config(
                args.task_name,
                env_cfg_type=args.env_cfg,
                num_envs=args.num_envs,
                device_id=args.device_id,
                eval_seed=args.eval_seed,
                topology=args.topology,
                clutter_env_limit=args.clutter_env_limit,
            )
            if args.control_chain in {"motor", "native_joint"}:
                for robot in config.robot.robots:
                    robot.need_planner = False
            if scheduled:
                from async_runtime.adapters.scheduled_env import ScheduledRoboDojoMixin
                env = create_async_robodojo_env(config, simulation_app, environment_mixin=ScheduledRoboDojoMixin,
                                               gpu_dynamics=args.scene_dynamics == "gpu")
            else:
                env = create_async_robodojo_env(config, simulation_app)
            if args.export_motor_config is not None:
                from async_runtime.adapters.motor_joint_mapper import motor_control_config

                args.export_motor_config.parent.mkdir(parents=True, exist_ok=True)
                args.export_motor_config.write_text(
                    json.dumps(motor_control_config(env.robot_manager, sys.executable), indent=2) + "\n",
                )
            if scheduled:
                from async_benchmark.scheduled_robodojo_runtime import ScheduledRoboDojoRuntime
                return ScheduledRoboDojoRuntime(env, profile, control_chain=args.control_chain,
                                               handoff_timeout_s=args.handoff_timeout)
            bundle = build_robodojo_runtime(
                env, profile, seed_transform=layout_seed_batch, control_chain=args.control_chain,
            )
            return bundle.runtime
        except BaseException:
            traceback.print_exc()
            if env is not None:
                try:
                    env.close()
                except Exception:
                    traceback.print_exc()
            raise

    loop_type = SimulatorLoop
    if scheduled:
        from async_server.scheduled_runtime import ScheduledSimulatorLoop
        loop_type = ScheduledSimulatorLoop
    simulator = loop_type(
        runtime_factory,
        tick_interval_s=args.tick_interval,
        command_timeout_s=args.startup_timeout,
        rebuild_on_reset=not scheduled,
        **({"rebuild_on_group": True} if scheduled else {}),
    )
    transport = WebSocketTransportThread(
        WebSocketTransport(
            AsyncSimServer(simulator, recording_root=args.recording_root),
            host=args.host, port=args.port,
            ping_timeout_s=max(20.0, args.startup_timeout),
        ),
        startup_timeout_s=args.startup_timeout,
    )

    def announce_ready() -> None:
        transport.start()
        print(
            f"[AsyncSim] ready uri={transport.uri} task={args.task_name} "
            f"profile={profile.name} eval_seed={args.eval_seed}",
            flush=True,
        )

    def request_stop(_signum, _frame):
        simulator.request_stop()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        # Isaac/Kit requires environment construction, reset, stepping, and close
        # on the process main thread. The WebSocket layer remains on its own
        # asyncio thread and submits commands through SimulatorLoop.call().
        simulator.run_forever(on_started=announce_ready)
    finally:
        try:
            transport.close(timeout_s=args.startup_timeout)
        finally:
            simulator.close(timeout_s=args.startup_timeout)


def main(argv: list[str] | None = None) -> int:
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    args = _parser().parse_args(argv)
    if args.device_id < 0:
        raise ValueError("--device-id must be non-negative")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    from qz_startup import isolate_kit
    isolate_kit(args)
    add_zero_delay_kit_args(args)
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    try:
        _serve(args, simulation_app)
    finally:
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
