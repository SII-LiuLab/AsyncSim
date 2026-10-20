---
name: qz-train
description: Prepare, deploy, diagnose, resume, and audit RoboDojo/XPolicyLab model training on QZ, including Pi0.5, Xiaomi XR1, and OpenWAM. Use for training data and base-checkpoint preparation, official train.sh entry points, GPU job scheduling, and training-recipe comparisons; not simulator evaluation or unrelated cloud deployment.
---

# QZ RoboDojo Model Training

Use native XPolicyLab training entry points with verified local assets. Separate
deployment adaptations from changes to the training method, and prove optimizer
progress rather than treating an allocated container as successful training.

## Scope and Defaults

- This repository uses project `embodied-world-model`. Preserve the user's
  model, workspace, GPU count, experiment count, initialization, and priority.
  Priority 10 is the repository default; priority 4 was explicitly authorized
  for the October 2026 training batch, not for every future request.
- A request for status, an audit, documentation, or a skill does not authorize
  creating/stopping jobs, installing remote packages, or restarting training.
- Use the unmodified policy-level `train.sh` whenever it supports the task.
  Put QZ environment, paths, dataset checks, and logging outside it. Express
  settings through supported environment variables/Hydra overrides; do not
  reconstruct torchrun or import a trainer's `main()` for convenience.
- Initialize from the requested original model pretraining, not a released
  RoboDojo fine-tuned checkpoint. A released SFT config/statistics artifact is
  a recipe reference, not permission to load its model weights.
- Attach `robodojo/v1` to every created job, including preparation jobs.
  Reuse the read-only mount. Keep generated data, caches, environments, and
  checkpoints under `/inspire/hdd3/project/agent-driven-world-model/ky26325`.
- Keep GPU execution on QZ. CPU-only local tests and packaging are fine.
  Training alone does not require Isaac/Kit rendering or Vulkan camera gates.

For status-only requests, inspect live jobs/logs and report their phase; do not
run the submission workflow. For audits, follow the comparison procedure in
the diagnosis reference. For preparation-only requests, respect the requested
stage: downloading data does not imply converting it, downloading weights,
or submitting training. Follow the deployment workflow for authorized launches
and the recovery guidance only for authorized replacements.

## References

Read only the references relevant to the request:

- [QZ Platform](references/qz-platform.md): resource bindings, dataset mount,
  transport, create/stop semantics, workspace moves, and durable receipts.
- [Model Recipes](references/model-recipes.md): native entry points, required
  data formats, original weights, and dated Pi0.5/XR1/OpenWAM settings.
- [Diagnosis and Audit](references/diagnosis-and-audit.md): worker hangs,
  environment fixes, utilization/reclamation, batch accounting, recipe audits,
  normalization equivalence, and checkpoint IO costs.

## Deployment Workflow

1. **Discover the actual run.** Read the canonical receipt, then query QZ.
   Search the authorized project's relevant workspaces for replacements or
   console copies if that receipt is stale. Match job ID, command, source and
   output roots, GPU allocation, and current log timestamps. A `_copy` job
   can be the actual writer while every locally recorded predecessor is stopped.
2. **Check assets before allocating training GPUs.** Inspect the dataset mount,
   required format, original-weight provenance, sizes/hashes, tokenizer/VLM
   assets, and writable output paths. Do not download another dataset copy
   or model weights already verified on shared storage. If data comparison
   is requested against ModelScope, use ModelScope revisions/manifests, not
   Hugging Face as a substitute reference.
3. **Pin the recipe.** Compare the released RoboDojo checkpoint's resolved
   config with the intended run, not just generic `configs/train.yaml`.
   Record model/freeze/loss, data transforms, normalization, optimizer,
   precision, global batch, optimizer-update horizon, LR, save units, and
   seed. Mark historical settings not established by published artifacts as
   unknown; do not invent the authors' GPU count or environment lock.
4. **Prepare an isolated deployment.** Preserve unrelated worktree changes.
   Freeze a versioned source/config manifest, record any patches explicitly,
   and select the intended interpreter and source paths. Never edit sources
   shared by a queued/running job. Reuse verified dependencies without
   modifying another model's environment.
5. **Run bounded CPU preflight.** Validate imports and console-script
   interpreter selection, native CLI/config parsing, a real transformed
   sample, and spawned-worker batches when multiprocessing is involved.
   Use enough host memory for the worker count. Keep these tests separate
   from formal training and never silently change the training batch or
   initialization to make them pass.
6. **Submit only authorized jobs.** Use the dataset-preserving console API
   when applicable. Save request and response immediately; validate API
   business errors and returned workspace/quota/priority/dataset binding.
   Reconcile ambiguous submissions before retrying. Verify the mount and
   CUDA devices after allocation, then run the official entry point.
7. **Verify real training.** Distinguish queue, allocation, environment/data
   startup, compilation, first finite optimization, advancing updates, and
   checkpoint completion. Check current logs and saved trainer state. Do
   not call a CPU sample test or a job's `running` status GPU-training proof.

## Recovery and Reporting

- Classify the failure before replacing a job. Fix the environment or launch
  problem in a new deployment rather than retrying the same failure unchanged.
  Bound diagnostic/startup waits; choose limits based on real cold-start cost.
- Stop only identified writers authorized by the request. Confirm terminal
  state before replacing a queued job or reusing its output root. If a job
  has trained, explicitly choose validated full-state resume versus a new
  experiment from original pretraining; they are not interchangeable.
- Do not queue both workspaces or kill a baseline unless the user authorized
  that strategy. An authorized queue race needs an atomic winner claim,
  verified ownership, agreed readiness checks, separate outputs, and a
  real, verified cleanup coordinator rather than a promise to monitor.
- Save current/predecessor IDs, source/config hashes, actual command, model
  origin, workspace, resources, dataset binding, remote outputs, step units,
  and checked-at time. Update canonical receipts without overwriting other
  models' records or allowing an old submitter to resurrect a predecessor.
- State what is verified and what is pending. Estimate throughput/ETA from
  observed progress in optimizer-update units. Never claim exact historical
  checkpoint equivalence from matching a config alone.
