# Runtime-Owned RoboDojo-Compatible Control

The optional motor path moves EEF IK and native-compatible interpolation into
ManiMux. RoboDojo and XPolicyLab sources remain unchanged. Existing experiments
retain their canonical-joint behavior unless the new adapter and server motor
interface are explicitly selected.

## Ownership

- `OpenWAMMotorEEFAdapter` preserves the model's 25 Hz absolute EEF chunk. It
  builds the original seven-coordinate model observation from visible native
  joint/EEF streams; physical motor feedback is a separate eight-coordinate
  stream (six arm joints and two physical fingers).
- `AsyncSimRuntime` keeps its existing worker, request scheduler and source
  timeline. An optional adapter-provided command controller replaces only
  source-to-command conversion. No alternative evaluation or inference loop is
  introduced.
- `RoboDojoMotorController` requests one IK solve per source row using the latest
  visible measured motor state. Its isolated `MotorIKClient` process owns the
  independent cuRobo solver and compatible interpolation implementation.
- The controller samples the resulting ten-point sequence at 250 Hz in
  simulation time. The first eight points use alpha 1/9 through 8/9; the final
  two hold the target. It applies native-compatible measured-state gripper
  limiting and mimic mapping before sending physical targets.
- AsyncSim applies each physical target directly and advances physics. It does
  not import ManiMux or perform IK, rescaling, or another interpolation pass.
  The last applied gripper target still updates native observation bookkeeping.
  Scoring and camera collection remain on their 40 ms clock.

## Timing

This is ordinary asynchronous execution, not a capture/pause ablation. Images
and state retain their independently scheduled capture timestamps. No fresh
render, image/state alignment, inference pause or IK pause RPC is requested.
Physics continues while inference and IK run; the previous target is held until
a usable result exists. The selected interpolation point follows current
simulation time. Expired points are not replayed, and results belonging to an
expired source row or an old plan are discarded. A 250 Hz target does not
guarantee 250 commands per wall-clock second or complete delivery of all ten
points under transport/IK overruns.

The first integration supports serial, unblended OpenWAM chunks, a direct
executor, 25 Hz source actions, 250 Hz commands and one simulation environment.
RTC, blending and multi-inflight inference are rejected rather than silently
changing their meaning. The default Pi05 and existing OpenWAM paths are not
changed, and existing remote evaluation jobs are not restarted by this change.

## Configuration

Start the simulator using its existing Isaac/RoboDojo environment:

```bash
python scripts/run_robodojo_async_server.py \
  --task-name insert_key --num-envs 1 \
  --control-chain motor \
  --export-motor-config /tmp/robodojo-x5-motor.json \
  --profile async_config/profiles/manimux_motor_zero_delay.yml \
  --port 18865 --headless --enable_cameras
```

The export contains the actual environment's robot bases, cuRobo asset paths,
joint ordering, gripper scale/sign/mimic and the simulation Python executable.
The executable is used by a separate client-owned IK process; it must have the
same compatible cuRobo/PyTorch setup and access to the same robot assets. To use
another solver environment, set `worker_python` in this exported JSON before
starting the client. Optional `startup_timeout_s` and `solve_timeout_s` bound
worker initialization and individual IK requests. Relative `yml_path` values
resolve against the exported JSON directory.

Use the existing benchmark entry with:

```text
--experiment manimux/manimux/configs/experiments/asyncsim/robodojo_openwam_insert_key_motor.yaml
--profile async_config/profiles/manimux_motor_zero_delay.yml
```

The normal checkpoint, policy URL, station binding, seeds and output arguments
still apply. `robot.options.motor_control_config` must point to the exported JSON
as seen by the client. The example uses `/tmp/robodojo-x5-motor.json`; different
hosts need a shared/copied metadata file and client-accessible robot assets.
Neither models nor assets are downloaded by these entry points.

## Verification

```bash
.venv/bin/python -m unittest tests.test_runtime_motor_control
```

CPU tests execute the unmodified native interpolation method extracted with
Python AST and compare all motor targets, check measured-state seeding, IK
failure hold, stale-result rejection, gripper handling, worker-crash cleanup,
physical-state export, fixed scoring cadence and normal asynchronous runtime
execution without any pause/capture API. A real GPU cuRobo/Isaac closed-loop
run is a separate deployment validation, not claimed by these CPU tests.
