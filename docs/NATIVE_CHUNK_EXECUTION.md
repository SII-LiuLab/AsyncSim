# Native Chunk Execution

The opt-in `run.native_chunk_execution: true` path sends an entire unmodified
model chunk to AsyncSim. It is supported by the native joint and native EEF
bridges. RoboDojo source, IK, per-action interpolation and scoring are unchanged.

## Execution Contract

- Without replacement, execute every row once, in source order. Polling/RPC
  delays cannot skip, resample, expire or repeat rows of an admitted chunk.
- Native interpolation of one started row is non-preemptible. At 25Hz model
  actions and 250Hz physics it consists of ten native physics targets.
- A new chunk waits for the executing row's last physical tick, discards only
  the old chunk's unstarted rows and starts its own row zero at the next tick.
- If several new chunks arrive before that boundary, retain the latest whole
  pending chunk. Do not merge points from multiple chunks.
- Admission expiry applies before chunk execution starts, not separately to
  later rows of a chunk already executing.
- Explicit safe hold/disconnect, reset, episode termination and simulator
  failures remain cancellation boundaries. This is not a safety-stop lock.

The wire format is independent of ManiMux and policy implementations:
`CanonicalActionChunk` carries consecutive canonical targets and action period.
The simulator owner thread alone admits, plans, applies and completes actions.
It obtains completion from the native control queue after the corresponding
physical `sim_step` has returned, rather than from an estimated timeline.

OpenWAM rows remain native EEF targets; RoboDojo solves IK and interpolates.
Pi05 rows remain native joint targets; RoboDojo interpolates. Normalized previous
gripper control remains Pi05's model input, not physical measured opening.

## Physical Feedback And Serial Requests

AsyncSim health/get_metrics expose `action_chunk` containing:

- active/pending plan IDs, executing command sequence, next action index;
- last physically completed command and completed chunk plan IDs;
- `busy`, including pending chunks and an incomplete final interpolation;
- bottom-level `physics_step_id`, interpolation tick/count and completion flag.

The client requires this feedback in native-chunk mode. Missing feedback is an
error, not permission to fall back to a timeline estimate. Serial request
admission requires an idle execution buffer and completion of the last
submitted plan. Only then can the next model input be captured/submitted.
Periodic state/image streams continue independently. Main does not enable the
observation-alignment or inference-pause ablations. Timeline bookkeeping is retained for
plan/audit compatibility, but it no longer dispatches rows or decides serial
physical completion on this path. Legacy single-target paths retain defaults.

## Verification

CPU tests execute actual frozen RoboDojo control methods (without Isaac/GPU),
compare every physical target for 32/50-row joint and EEF chunks, replace at
interpolation offsets1..9, exercise real WebSocket serialization, and run serial
inference with deliberately slow control RPCs. A serial
request is rejected in tests if any previous physical interpolation is pending.

Audits record every command's source sequence, native start physics step,
executed interpolation count, chunk history and physical progress preceding
each inference. Validation rejects skipped/reordered rows, premature chunk
completion, partial interpolation preemption and inference before completion.

GPU rollout still requires node/camera, real model readiness and valid episode
artifacts on QZ. CPU tests alone do not establish end-to-end GPU correctness.

## Integration

ManiMux production changes are confined to `manimux/runtime/asyncsim.py`,
`manimux/runtime/scheduling.py` and `manimux/runtime/native_chunk.py`.
The runtime uses the unchanged client's public `request()` method; neither
the robot interface nor the client needs a chunk-specific method.

Enable `run.native_chunk_execution: true` with serial inference, an unlimited
direct executor, zero blending and zero handoff skipping. The default remains
the legacy single-command path. Set `robot.options.command_action_space` to
`joint_position` or `eef_pose` explicitly for the corresponding server adapter.
Native execution bypasses any runtime motor-controller factory: EEF remains EEF
on the wire, and the simulator owns IK/interpolation. Existing adapters may still
prepare model observations and decode source chunks without executing motor IK.

An integration using `NativeJointActionAdapter` or `NativeEEFActionAdapter`
must bind an official native EvalEnv (marked `native_eef_control`) to the episode
runtime. Custom simulator adapters can instead register `ready`, `progress` and
`chunk_action_dt_s` with `set_command_handlers()`. Completion callbacks must be
updated after the real physics step, including shared-scene steps. Health is
scoped to the session's environment; reset and safety hold clear pending chunks.
