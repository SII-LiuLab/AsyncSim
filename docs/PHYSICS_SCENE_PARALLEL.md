# PhysicsScene Parallel Evaluation

Branch: `feature/physics-scene-parallel` (AsyncSim and ManiMux).

## Implemented Boundary

One Kit process, stage, and SimulationContext contain one PhysicsScene per env.
Scenes have `updateType=Disabled`. The simulator owner selects a due, permitted
scene, applies controls, calls `simulate_scene` / `fetch_results_scene`, updates
that scene's USD transforms and cache, and publishes its independent streams.
The owner submits physical work sequentially; this is not a claim of concurrent
PhysX kernels or an established throughput improvement.

Handoff stops only scene stepping. It does not rewrite poses or velocities,
sleep actors, clear an atomic action, or stop the global timeline. The AsyncSim
request scheduler groups already-visible observations. The backend IO owner
emits a separate forwarded event after the complete action-request frame is
sent. That event resumes the corresponding scenes without waiting for inference.
Beginning handoff does not trigger another observation read or capture.

Each env has its own clock, stream sampling/sequence/delivery/buffers, command
buffers, action chunks, task state, ManiMux strategy, timeline, safety state, and
controller. IK jobs additionally carry env/episode/generation/epoch/sequence
identity. Commands are acknowledged as physically complete only after their
scene fetch succeeds. An unsuccessful fetch does not advance its local clock.

The default single-env entry remains unchanged. Multi-env routing is enabled
only by the explicit topology. A session cannot read or control another env,
and an old generation cannot resume a new episode. Closing a session stops its
scene, not its peers. Completed groups replace the whole stage and runtime once;
no individual env reset closes a shared stage. See
[Episode Stage Lifecycle](EPISODE_STAGE_REBUILD.md). No dynamic trial refill is used.
Inactive slots support partial final groups and resuming partially saved groups.

## Current Restrictions

- CPU tensor/readback and `use_fabric=False` are mandatory. GPU tensor views
  alias scene state on the tested Isaac 5.1 / PhysX 107.3 build and are rejected.
- GPU dynamics is the default as of 2026-10-31, with CPU tensor/readback retained.
  Explicit CPU dynamics remains available for diagnostics. Earlier validation of
  GPU heaps, independent stepping, native chunks, and RGB passed, but the second
  `align_blocks` reset was rejected by the original layout stability predicate
  in two runs. Its threshold was not relaxed. This default does not establish
  CPU/GPU trajectory or policy-success parity.
- The raw physical control path requires `decimation=1`; other values are
  rejected rather than silently changing the native control period.
- Native garment/fluid particle objects are explicitly bound to their env's
  PhysicsScene under GPU dynamics. Cross-env shared systems, unknown deformables,
  unowned colliders and cross-scene joints remain rejected. See
  [particle ownership and validation](PARTICLE_SCENES.md).
- The current public batch CALL contract is `update_obs_batch(observations)`
  followed by `get_action_batch(env_indices)`. It has no argument for per-member
  RTC/PAINT/AAC conditions. Those modes fail explicitly. No sampling conditions
  are discarded, and there is no fallback to N single calls.
- Backend implementations must be stateless or explicitly env-keyed, and must
  implement their own batch kernel. The pinned Pi05 fork uses one model call for
  multi-env default inference with identity-safe subset/reorder handling. See
  [Pi05 batch validation and precision limits](PI05_TRUE_BATCH.md).
- One dedicated backend connection owns each update/action transaction and the
  group-level reset. Other evaluation clients must not share that model service.
- Motor control keeps its existing serial 250Hz/25Hz and no-blend restrictions.
  `ik_devices` explicitly selects each worker's CUDA visibility; env indices are
  not GPU assignments. Policy GPU placement belongs to the existing backend.
- Native robot writes support stateless implicit actuators. Other actuator
  models, external articulation wrench composers, and additional InteractiveScene
  rigid assets are rejected until their state/write scopes are implemented.

## Historical Native-Bridge Example

These commands describe the earlier native bridge, not the required
ManiMux-runtime-owned RoboDojo-compatible motor chain. They are retained for
interpreting old results; do not use them as a new evaluation recipe without
explicit authorization for that alternate chain. CPU dynamics is also historical.

Start a dedicated existing model service with the public batch methods. Configure
`async_config/scheduled_eval.yml`, including the exact backend identity and
`model_root`. The example is a template, not a model readiness certificate.

Start the simulator with the RoboDojo Python environment:

```bash
python scripts/run_robodojo_async_server.py \
  --topology multi_physics_scene --num-envs 2 --task-name insert_key \
  --profile async_config/profiles/manimux_pi05_zero_delay.yml \
  --control-chain native_joint --scene-dynamics cpu --device-id 0 \
  --port 18765 --handoff-timeout 10 --headless --enable_cameras
```

The profile and handoff timeout must match the evaluator. The simulator owns
rendering and simulation on one selected GPU/CPU configuration; N scenes do not
allocate N GPUs. All sensor rates and latency semantics are retained per env.

```bash
.venv/bin/python scripts/run_scheduled_async_eval.py --config async_config/scheduled_eval.yml --check
.venv/bin/python scripts/run_scheduled_async_eval.py --config async_config/scheduled_eval.yml
```

`--check` validates configuration/profile wiring without contacting services.
Running checks the live backend identity/capabilities and simulator topology,
group size, profile hash, and handoff timeout before preparing trials. It does
not start QZ jobs, download checkpoints, or launch model processes.

Each trial uses `seed-XXXXXX/attempt-XXXX/` with standard manifest/result/profile,
metrics, audit, packet index, config, and camera artifacts. Completed trial
artifacts are saved immediately and never overwritten. A resume skips completed
members, freezes their inactive slots, and creates a fresh attempt for incomplete
members. An incomplete backend transaction stops the campaign without automatic
retry. Fixed-layout file hashes are checked across reset and retained in results.

## Local Evidence (2026-10-29)

Ignored raw evidence: `async_eval_result/multiscene_implementation_20261029/`.

| Run | Result |
| --- | --- |
| `cpu-09` | Real `align_blocks`, two envs, four X5 robots, six original cameras; owner routing, local streams, pause/resume, and second group reset passed |
| `cpu-native-01` | Same real task; same plan/command IDs in both envs, different targets, two-row native chunks, 20 physical interpolation ticks per env, zero paused drift, and second group reset passed |
| `cpu-native-final` | Final scene-local actuator/state write path, deferred physical clocks, layout hashes, native chunks, streams, and second group reset passed |
| `gpu-native-01`, `gpu-native-02` | CPU readback with real GPU dynamics; first-group physical/native/RGB checks passed; second reset failed the original env 1 prism stability check |

The paused robot/cache/stream changes were zero. Native completion came from the
corresponding scene's physical step, with no discarded interpolation ticks.
Screenshots were inspected; this validates rendering, not task success rates.
Failed startup/integration runs remain present as counterexamples.

The real task integration exposed two additional lifecycle constraints: new
actors need scene ownership before native tensor-read constructors, and topology
changes invalidate old SimulationViews. AsyncSim initialization hooks refresh
those handles while retaining mutable robot data, without detaching the stage or
recreating the context. No RoboDojo task, reward predicate, or solver algorithm
was edited.

Unit tests cover independent clocks/gates/streams, native planner parity and
queues, scoped rewards, timer/RNG isolation, binding/disconnect/generation fences,
IK identity, partial-group artifact resume, and legacy single-env behavior.
The real WebSocket/codec integration test uses synthetic physics and a delayed
batch backend; it verifies one shared batch service and physical progress before
the model result arrives. It is not a real-model evaluation.

Full task success parity, true model batch kernels, RTC batch transport, 4/8 env
resource/performance measurements, and real multi-env IK GPU contention remain
separate acceptance work. No full-task policy evaluation or QZ job was launched.

## Final Regression Checks (2026-10-29)

- Selected main-repository runtime, protocol, scheduled evaluation, native action,
  recording, and control tests: 138 run, 133 passed, 5 skipped. Torch-dependent
  state/event tests were separately run with the RoboDojo environment: 6 passed.
- Original ManiMux `test_asyncsim_runtime.py`: 46 passed. New driveable-session
  and batch transport tests are included in the main-repository selection.
- Scheduled CLI `--check`, Ruff undefined/unused-name checks on changed production
  Python, and both repositories' `git diff --check`: passed.
- Full main-repository discovery: 361 run, 10 errors, 33 skipped. The same existing
  gaps remain: missing `scripts.verify_async_overlap`,
  `scripts.pi05_insert_key_eval_state`, `scripts.plot_asyncsim_chunk_handoff`, and
  seven VPP2 failures importing the unavailable `mink` dependency. The full suite
  is not green; no unrelated scripts or dependencies were changed to mask this.

The lightweight `.venv` has no Torch installation. Use the actual RoboDojo Python
environment for Torch/Isaac checks; offline CLI validation does not certify them.
