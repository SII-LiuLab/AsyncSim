# Strict Paused Ablations

Contract: `native_chunk_idle_pause_v1`. Opt in with the simulator argument
`--pause-when-idle`, or the `run_strict_paused_campaign.py` campaign wrapper.
Ordinary asynchronous conditions retain independent physics stepping.

The simulator owner thread checks its native chunk buffer before each physical
step. An accepted chunk executes every native interpolation tick, then physics
stops immediately when no actions remain. Client polling, observation capture,
model inference and RPC turnaround cannot consume additional physical ticks.
Reset publishes the first scheduled sensor samples at simulation time zero,
without an idle physical step. Normal scene-reset settling is unchanged.

`stream_paused` still reads periodic streams; `fresh_paused` still explicitly
renders a fresh image/state snapshot. The idle gate does not force observation
alignment on the former. Both retain 250 Hz physics/state, 25 Hz cameras and
model waypoints, serial inference, and RoboDojo-native control/interpolation.

The strict mode requires deterministic simulation time, native chunk execution,
and zero injected command delay. Future-dated chunks and individual commands
are rejected instead of silently deadlocking a frozen clock. Reset, termination
and explicit safe hold continue to cancel actions as before.

Saved trials must pass the prior native/atomic/chunk checks plus all of:

- Reported total physical ticks equal executed native interpolation ticks.
- Consecutive native actions have no physical-step gaps, including chunk handoff.
- The first inference observes simulation time zero; every subsequent inference
  observes exactly the previous chunk's physical completion time.

Only the two paused conditions are rerun, with eight shards per condition and
sixteen per model. New plans preserve the same task/layout/seed/repeat identities
and self-trained checkpoints. Results from the old timing contract are not reused.
