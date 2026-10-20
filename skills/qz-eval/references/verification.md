# Verification and Accounting

Contents: readiness; layout/time semantics; completion/skips; resume/comparison;
reporting. Check current source before interpreting historical artifacts.

## Evidence Ladder

Verify every shard/worker separately and save timestamped evidence:

1. QZ accepted intended project, priority, image, dataset and resources. Queue
   status is not model startup or rollout; inspect allocation events.
2. The container sees expected GPU UUIDs/memory, actual host driver, read-only
   dataset and assets. Container CUDA libraries do not select the host driver.
3. CUDA allocation/readback and a real nonblank Kit RGB frame pass.
   `scripts/probe_qz_robodojo_node.py` requires both successful process exit
   and success markers. Keep `node-gate.json`, logs and frame evidence. Its
   inspected driver allowlist is 570.124.06 / 570.195.03; do not bypass it or
   infer that all unlisted drivers are inherently unsupported. Validate a new
   combination separately.
4. The real model runs on assigned CUDA devices, without CPU fallback. Pi05
   needs JAX execution and loaded-parameter device checks, not just Torch.
   Verify checkpoint/normalization identity, finite action shapes and required
   sampler support. Async services need distinct instance IDs. Synthetic
   black-image warmup proves preparation, not a task result.
5. Real observations, evaluation steps, requests and actions advance. Heartbeats
   and open ports alone do not prove rollout; inspect errors and timestamps.
   Allow cold-start compilation separately from active-rollout stalls.
6. Terminated trials have complete validated artifacts. Observe at least one
   real completion per active worker before calling the campaign healthy;
   report any later stalled/pending workers separately.

## Layout and Time Semantics

`--eval-seed` chooses the `Eval_Layout` directory; async `--seeds` are saved
layout IDs there, not arbitrary generation seeds. Bind task, both indices,
layout hash, trial/repeat and plan. Common arx_x5 recipes use 4 ms physics and
40 ms evaluation/control, but inspect actual env/task/experiment values and
official task limits. Do not apply a universal 300/500/700-step budget.

Async evaluation steps consume simulated time during inference/hold/no-command
intervals too. `action_count` can mean evaluation steps, not delivered commands;
command submissions/applies and physical ticks are separate fields. Preserve
that distinction. Server/runner profile hashes must match; they are not
negotiated. Injected packet delay, inference latency, RPC timeout, simulated
time and wall-clock pacing differ. Record tick interval and actual sim/wall
ratio before comparing performance.

## Completion and Skips

Native sync needs raw `_result.json`, native logs and layout-to-trial mapping;
validate details/counts and layout IDs. The native wrapper's `completed.json`
binds result, layout, checkpoint/source/plan hashes. Do not invent an AsyncSim
audit for native execution or treat partial logs as completed trials.

Async runs save `_result.json`, `_manifest.json`, `_audit.json`,
`_async_metrics.json`, effective config/profile and optional packet index.
The supervisor binds result/manifest/audit and layout hashes in `completed.json`.
Use launcher completion checks, not directory/file counts, before resume or
aggregation. Preserve required videos and check decodable nonblank frames.
Importing a sync summary cannot create missing video/provenance/audit evidence.

CPU tools for **existing** async artifacts:

```bash
"$RUNTIME_PYTHON" scripts/replay_async_run.py "$RUN_DIR"
"$RUNTIME_PYTHON" scripts/verify_async_overlap.py "$RUN_DIR/_audit.json"
"$RUNTIME_PYTHON" scripts/summarize_async_benchmark.py "$RESULT_ROOT" \
  --output "$REPORT_JSON"
```

Use overlap checks only for modes expected to overlap old plan execution with
new inference, not native sync or intentionally serial inference. A pass proves
command ordering, not physical application timing or task success. Replay
checks available packet/selection audit consistency, not model correctness.

Distinguish completed success/failure, evidence-backed unstable skip and
unresolved infrastructure failure. Current campaigns can write `skipped.json`
with `reason=unstable_layout` and `excluded_from_scores=true`, then visit the
next frozen candidate until the valid target is met or candidates are exhausted.
Skips are not scored zeros or permission to add easier layouts. Retry policy
varies by launcher; do not universally copy an old ablation retry count.

`scripts/eval_layout_progress.py` reports progress, **not full artifact integrity**.
`passed=true` can mean `layouts_exhausted` with `completed < target`. Check
`target_met`, requested/actual target, candidate/processed/skipped counts and
pending trials. Exhaustion with zero pending candidates does not prove the
requested valid-result count; explicitly report its shortfall.

## Resume, Comparisons and Reporting

Resume only compatible declared plans and validated completion bindings.
Changes to source, checkpoint, normalization, mode/profile or topology can
invalidate reuse. Stop authorized old writers before migration/replacement;
retain immutable references and migration provenance. Native/async migration
schemas differ: inspect the selected helper. Never count migrated originals
twice or replace old failed-job records with the replacement's state.

Pair by model/checkpoint and original layout identity/hash, not output order or
trial number alone. Paired statistics use the intersection of valid completions;
show unpaired results, skips and unresolved trials separately. Native/async
control interpolation and timing can differ; matched layouts/checkpoints alone
do not establish a pure inference-latency ablation. Preserve raw score and
success separately and verify scaling.

`scripts/summarize_async_benchmark.py` pairs its imported/async schema by task,
policy, checkpoint, condition and seed. Check frozen-layout identity separately;
do not assume it reads every campaign/native marker. Without a compatible sync
baseline, `async_penalty` is null, not zero.

Maintain a canonical receipt with current/predecessor IDs, mode, source and
checkpoint/plan/config hashes, topology, per-shard result roots and checked-at
time. Report valid completions/requested target, score denominators, skips,
pending and shortfall. Measure throughput/ETA from completed episodes; separate
startup-inclusive episodes/hour and GPU-hours. Query actual reclamation settings
when diagnosing utilization stops; old thresholds are not current guarantees.
Do not promise monitoring without an installed, verified, authorized coordinator.
On cancellation confirm terminal state, disable only owned authorized relaunchers,
and preserve evidence.
