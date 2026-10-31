# Pi05 True Batch Inference

The serving entry `manimux.servers.asyncsim_pi05` imports
`manimux/XPolicyLab/policy/Pi_05/model.py`. The distinct adapter under
`RoboDojo/XPolicyLab` is not the serving source for this campaign and remains
unchanged. The CPU timeline diagnostic now inspects the serving adapter.

`get_action_batch` maps requested environment IDs to the most recently uploaded
observation rows, stacks those observations and calls `Policy.infer` once.
The existing JAX `sample_actions` evaluates the visual prefix and each diffusion
iteration over the batch. Tokenization and action unpacking remain per member.
An empty request returns no actions; duplicate/unknown IDs, malformed noise,
invalid batch outputs and nonfinite actions fail explicitly. There is no serial
fallback. Single-member calls retain the unbatched policy interface.

Batch inference preserves the configured sampling steps, checkpoint, input
transforms, normalization and action decoding. Optional noise is supplied in
requested-environment order as `[B, horizon, model_action_dim]`. Batched default
noise is sampled by the existing model; a global seed does not promise identical
noise across different batching schedules. Fixed per-member noise is used for
the numerical comparison.

`warmup_batch_sizes: [1, 2, 3, 4]` precompiles these shapes before the server
listens. Warmup restores both RNG and observation state even on failure.
`policy_timing.infer_ms` includes waiting for host action conversion, rather than
timing only asynchronous device dispatch.

## Validation

- CPU adapter tests cover one call per batch, reordered/subset IDs, fixed noise,
  malformed outputs and RNG restoration.
- The differential timeline probe now records one call for four observations.
  With a controlled 100 ms batch response, all four conditions have zero extra
  physical ticks relative to independent 100 ms responses.
- This does not establish unconditional timeline equality: queue handoff
  freezing still changes nonpaused timelines, and real B=4 latency may exceed
  B=1 latency. Strict paused CPU replay excludes queue/inference wait ticks.
- The archived `validate_pi05_true_batch.py` diagnostic in the ablation workspace
  is QZ-only. It tests the real checkpoint
  using synthetic RGB/state and four task instructions, identical per-env noise,
  preprocessing equality, action deltas and synchronized B=1/2/3/4 latency.
  Real rollout acceptance is separate from this numerical probe.

On the 48 GiB 4090 diagnostic node, warmed end-to-end model-call medians were
81/125/169/209 ms for B=1/2/3/4 (no concurrent simulator in this measurement).
B=4 throughput was 19.1 observations/s versus 12.4 for B=1, about 1.54x. These
numbers do not establish independent-single-GPU response-time equivalence.

All transformed inputs matched exactly, and permuting B=4 inputs/noise permuted
outputs with zero error. The original BF16 computation had a maximum joint
delta of 0.00384 radians and gripper delta of 0.03822 on synthetic observations;
the initial absolute 0.01 test threshold failed and that failure is retained.
Changing only the model's dtype option left some low-precision parameter paths.
Representing the SAME BF16-quantized weight values as FP32, with FP32 compute
and highest matrix precision, reduced B=1/B=4 maximum error to 3.10e-6 and mean
error to 5.74e-8. This isolates numerical precision effects rather than an input
mapping or batch-axis semantic change. Production keeps the original BF16
precision. The precision probe is not a production model change or a claim of
bitwise equality for BF16. Evidence: `deployment/true_batch_parallel_20261030_v2/gpu-numerical-evidence.json`.

The shared YAM input transform also preserves image/mask batch axes, including
B=3 where the old transform mistook the leading batch axis for RGB channels.
The RoboDojo ALOHA transform itself is unchanged.

## Historical Campaign (2026-10-30)

The 2026-10-30 deployment uses 16 one-GPU shards per model, four environments
per shard and three sequential conditions: `stream_async`, `fresh_async`, and
strict `stream_paused`. This explicitly continues the historical native-control
comparison: Pi05 joints and OpenWAM EEF, simulator-owned native interpolation,
serial inference after complete physical chunk execution, whole-group stage
rebuilds. It does not change the default control contract for other evaluations.

Nine rigid-body tasks have 890 unique layouts per model and condition. Layout
identity includes task, eval-seed directory, layout ID and SHA256. The two cloth
tasks were initially pending (100 `fold_clothes`, 90 `fold_clothes_random`); that
deployment's independently stepped PhysicsScene implementation rejected particle cloth. They
are not counted as completed, dropped from the overall requested scope, or
replaced with old single-env results.

The subsequent particle ownership/lifecycle support is now synchronized into
the primary workspace, with GPU dynamics enabled by default. See
[particle scene support and its validation boundary](PARTICLE_SCENES.md).
Historical campaign progress above is not a statement of current job status.

Canonical local preparation and submission evidence lives under
`deployment/true_batch_parallel_20261030_v2` (v1 attempts are retained under
`deployment/true_batch_parallel_20261030`). Pilot outputs are separate from the
formal results. GPU verification and rollout status must be read from current
receipts, not inferred from CPU tests or a QZ Running state.
