---
name: qz-deploy
description: Deploy, inspect, diagnose, and resume AsyncSim/RoboDojo GPU evaluation jobs on the QZ platform. Use for QZ task submission, node/image compatibility, rollout readiness, sharding, and checkpointed recovery; not for local model inference or unrelated cloud deployment.
---

# QZ Evaluation Deployment

Deploy reproducible evaluations, preserve completed results, and verify actual
rollouts rather than merely obtaining a running container.

Read [the operational reference](references/operations.md) for platform IDs,
existing deployment entry points, transport, API behavior, and failure handling.
Treat dated paths and validated versions as evidence to recheck, not universal
platform requirements.

## Scope and Ownership

- Use project `embodied-world-model` and submission priority **10** for this
  workspace, unless the user explicitly changes those requirements. Do not
  switch to `intern-kaifeng` to find capacity.
- Match the requested models, job count, trials, and concurrency. An XR1-only
  request does not authorize relaunching OpenWAM. A documentation or planning
  request does not authorize submitting or stopping jobs.
- Attach the shared `robodojo` dataset version `v1` when creating QZ jobs for
  this repository, including preparation/download jobs. Use the verified
  `dataset_info` binding in the operational reference and check the mount in
  the allocated container. Reuse the read-only dataset instead of downloading
  another copy; keep generated data and checkpoints under the shared user base.
- Keep experiments on QZ when requested. Local CPU tests and source packaging
  are fine; do not run GPU probes, load policies, or start Isaac locally.
- Read the worktree state first. Keep experimental ablation changes on its
  separate branch/worktree; do not copy them into `main` for convenience.
- Stop only identified, owned jobs covered by the current recovery request.
  Leave unrelated evaluations, notebooks, source trees, and shared assets alone.

## Driver and Image Model

The host node supplies the NVIDIA kernel driver. The container image supplies
CUDA/PyTorch/Isaac user-space dependencies, while the NVIDIA container runtime
exposes the GPU and host driver components. Selecting another image does not
upgrade or downgrade the host kernel driver.

The scheduler's compute group and runtime attributes influence node selection;
a `compute-stack=cuda12.8` label is not a guarantee of an exact driver release.
Record the actual node, driver, GPU memory, image, and Vulkan ICD on allocation.
`nvidia-smi` succeeding, or its displayed "CUDA Version", does not prove that
Isaac rendering works or identify the Python environment's CUDA toolkit.

## Deployment Workflow

1. **Discover current state.** Read the canonical submission receipt and query
   its current job IDs. Check progress timestamps, not just platform status.
   Identify the exact failed/stalled subset and the authorized target job count.
2. **Prepare once.** Reuse the official, verified image, checkpoints, assets,
   and separate sim/model/runtime interpreters. If preparation is missing,
   follow official RoboDojo installation instructions in a preparation job,
   validate and persist the environment, then launch evaluation workers.
   Do not repeatedly download/install inside every rollout job.
3. **Pin the deployment.** Create an isolated, versioned remote source root.
   Record source/config/checkpoint/layout hashes and repository revisions.
   Verify packaged bytes remotely and set the new root and its ManiMux tree
   explicitly in `PYTHONPATH`, avoiding stale editable installs.
4. **Preflight without GPU rollout.** Validate plans using the intended remote
   runtime interpreter. Check official task budgets, task/range coverage,
   disjoint assignments, and sampling/action settings. For paired ablations,
   keep layout hashes, evaluation seeds, condition rotation and trial counts.
5. **Submit only the requested shards.** Save each request and returned job ID
   immediately, validate API business errors, and reconcile ambiguous submits
   before retrying. Set priority 10 explicitly; verify reported priority too.
6. **Gate each allocated node.** Require CUDA allocation and a real, nonblank
   official Kit RGB frame before loading the large policy. Require both a
   positive probe marker and a successful exit. Validate host NVIDIA Vulkan
   ICD metadata and graphics capabilities; do not fabricate manifests or
   replace host libraries to make the check appear to pass.
7. **Prove rollout.** Follow allocation, camera pass, model-on-CUDA readiness,
   simulator readiness, advancing episode/observation counters, then completed
   result/audit artifacts. Check every shard, not just one successful worker.

## Recovery and Evidence

- Classify failures before restarting: allocation/reclamation, driver/rendering,
  host OOM, CUDA OOM, startup, reset instability, or a stalled policy/simulator.
  Policy failure at a normal episode end is a valid result, not a failed job.
- Recover failed/stalled shards only. Use a new immutable source/output root
  for changed code; do not overwrite live sources or completed result files.
  Confirm old writers are stopped before migrating results or replacing shards.
- Resume only validated completion markers. Check layout, result, and audit
  hashes. Retain original videos and provenance; references to immutable old
  files can avoid copying large videos. Never delete a referenced old root.
- Retry infrastructure/reset faults with a bounded budget and the **same**
  layout. Restart owned child process groups and persist every failed attempt.
  If the budget is exhausted, retain the pair as pending, continue other pairs
  only if the launcher supports that policy, and report the unresolved work.
  Do not substitute easier layouts, score infrastructure faults as zero, or
  create endless replacement jobs for an unchanged failure.
- Add progress/timeout checks where needed. Distinguish cold-start time from
  active-rollout stalls; paused-condition inference is an intentional pause.
  Do not change asynchronous physics, action semantics, IK, or scoring as an
  incidental deployment fix.
- Update the canonical receipt with predecessor IDs and **per-shard** remote
  result roots. Old failed job records remain failed after a replacement is
  launched. Aggregate current shards without double-counting migrated results;
  paired comparisons include only fully completed condition sets.
- Save a timestamped status/progress/verification snapshot. Report active,
  queued, initializing, rolling-out, retrying, completed, and pending states
  separately. Estimate remaining wall time from observed throughput, not from
  simulated episode duration. Do not promise periodic monitoring unless an
  actual authorized scheduler/watchdog has been configured and verified.
