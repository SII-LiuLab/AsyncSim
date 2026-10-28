---
name: qz-eval
description: Prepare and launch RoboDojo native synchronous or AsyncSim/ManiMux asynchronous evaluations on QZ, including Pi05, Xiaomi XR1, and OpenWAM. Use for native sync versus async serial/RTC, frozen-layout campaigns, GPU placement, rollout readiness, and result verification; not model training.
---

# QZ RoboDojo Evaluation

Run the requested evaluation without confusing inference scheduling with
simulation synchronization. Prove attributable completed episodes, not merely
a running container. Source behavior below was inspected on 2026-10-28;
recheck the selected launcher before use.

## Scope and References

- A plan, status, diagnosis, or skill request does not authorize creating,
  stopping, resuming, or expanding jobs. Respect explicit cancellations;
  historical receipts are not permission to restart a cancelled campaign.
- Preserve checkpoint origin (released or locally trained), model, tasks,
  trials, condition, delay profile, concurrency and GPU budget. Ask only when
  an unspecified choice changes the comparison or resource allocation. Do not
  add RTC or another model to a sync-only request.
- Keep GPU execution on QZ. Do not modify RoboDojo, policy logic, scoring,
  IK, task budgets or simulation timing as an incidental deployment fix.
  Pin and disclose any necessary environment/launch changes.
- Before remote operations, read [qz-deploy](../../.agents/skills/qz-deploy/SKILL.md)
  and its [platform reference](../../.agents/skills/qz-deploy/references/operations.md).
  They own project/image/dataset/transport bindings, submission, node gates,
  cancellation and recovery. Defaults are project `embodied-world-model`,
  priority **10**, and the `robodojo/v1` dataset binding. Historical training
  priority 4 is not an evaluation default.
- Read [Launch Recipes](references/launch-recipes.md) for mode-specific entry
  points, assets/interpreters, GPU placement and command examples.
- Read [Verification](references/verification.md) before formal rollout,
  reporting completion, comparing modes or resuming results.

## Choose the Actual Mode

| Mode | Entry path | Physics during inference |
|---|---|---|
| Native synchronous | RoboDojo native policy server and `src/eval_client/main.py` | Native client waits for policy; no independent AsyncSim stepping |
| Async serial/default | AsyncSim + ManiMux `algorithm=serial` | Continues; next inference follows the configured chunk |
| Async RTC | AsyncSim + ManiMux RTC experiment | Continues; RTC conditions on unfinished trajectory |
| Paused/zero-delay ablation | Explicitly requested, supported ablation launcher only | Verify its implementation |

`async_serial` is **not** native synchronous evaluation. Zero injected delay
does not remove real inference/transport time. A paused AsyncSim ablation is
not automatically equivalent to the native baseline. Do not change execution
paths just to fit a convenient existing script.

## Launch Workflow

1. **Find current writers; freeze the contract.** Read worktree changes and
   canonical receipts, then query relevant live jobs for an existing campaign.
   Record tasks, checkpoint, condition, topology and result targets. Use fresh
   versioned source/output roots for changes; never edit queued/live sources.
2. **Prepare before allocating rollout GPUs.** Reuse the verified robodojo-eval
   image, shared assets and environments. Verify checkpoint shards, config,
   normalization, tokenizer/VLM processor, provenance and hashes. Downloaded
   weights alone are not readiness. For this workspace's released Pi05, reuse
   the verified ModelScope snapshot; fetch missing files from ModelScope unless
   the user changes that source. Never substitute released weights for a
   requested locally trained checkpoint.
3. **Freeze layouts and denominators.** Bind each trial to `(task, eval_seed,
   layout_id, layout_sha256, trial)` and any repeat ordinal. Share the same
   immutable plan across compared modes; partition shards without overlaps.
   Derive all-task scope from the requested catalog. The historical 54 x 100
   plan and its repeated layouts are not defaults for every new campaign.
4. **Select launcher and GPU mapping.** Use native execution for native sync,
   ManiMux for async. Explicitly map simulator, model processes, ports and
   allocated GPUs. Async evaluation uses one Isaac instance, one environment
   and one policy service per process group. The previous vectorized N-service
   design is removed. Native synchronous batching remains supported. Use
   independent jobs for authorized task sharding; do not revive retired vector
   launchers or implement the proposed scheduler/batching design implicitly.
5. **Run CPU preflight.** Hide GPUs for remote config/import checks with the
   intended interpreters; do not import Kit as a generic CPU dependency test.
   Validate official task budgets, joint/EE contracts, server/runner profile
   hashes, backend identity expectations, layouts, offline caches, free ports
   and recording paths. CPU checks do not prove a GPU forward or rollout.
6. **Submit only authorized work.** Pin source/checkpoint/plan/config manifests,
   include every imported helper and native/async source tree, attach the
   dataset, and save the request and returned job ID immediately. Reconcile
   ambiguous submissions before retrying. Inspect generated commands and
   resources instead of trusting dated script defaults.
7. **Gate and prove progress.** On every allocation require driver/CUDA and real
   nonblank Kit RGB gates. Exercise the actual model backend on assigned GPUs
   (JAX for Pi05, not only Torch), verify identity and requested sampler support,
   then observe advancing episode steps and valid completed trials. Synthetic
   warmup/JIT is preparation evidence, never a scored episode.

## Completion and Recovery

Preserve logs, native results, async audits, videos, effective configuration and
provenance. Resume only validated completion bindings; changes to mode,
checkpoint, profile, source or topology must not silently consume old markers.
Stop only authorized old writers before replacing/migrating work.

Count ordinary policy failure as a completed failure; keep infrastructure faults
pending. Current campaign launchers can record evidence-backed unstable layouts
as `skipped.json` without scores and continue through frozen candidates. Follow
the declared skip/retry policy, not an invented replacement-layout strategy.

Report queue/startup/rollout/completed/skipped/pending separately, with checked-at
time, per-shard remote result roots and observed throughput. `passed=true` can
mean candidate exhaustion below the requested valid-result count: inspect
`target_met` and report the shortfall. Read the verification reference before
claiming all requested evaluations or a paired comparison are complete.
