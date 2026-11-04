# Single-Environment Experiment Snapshot

This revision restores the evaluation source used by the current single-env
eleven-task campaign. Its source of truth is the frozen
`stage_rebuilt_kitfix_20261029_v1` snapshot, copied unchanged into
`paper_t4_single11_20261103_v2` for the November 3 rerun.

The Git history starts from the October 29 reset-rebuild commit `feecce8`, but
that commit alone did not contain all deployed ablation entry points, pause and
alignment changes, or the Kit startup repair. This restoration records those
deployed bytes as versioned source and pins the corresponding dependencies.
It keeps the later parallel implementation in Git history.

## Execution

| Condition | Entry Point |
| --- | --- |
| Async | `scripts/run_native_ablation_campaign.py` |
| Async + Pause | `scripts/run_strict_paused_campaign.py` |
| Async + Align + Pause | `scripts/run_stage_rebuilt_campaign.py` |

Each uses `--num-envs 1 --gpus 1 --policy-gpus 0` with its frozen evaluation plan.
The simulator uses `SimulatorLoop(rebuild_on_reset=True)`. Each subsequent reset
closes the prior runtime and native environment, verifies stage teardown, and
recreates the environment, cameras, adapters, observation buffers and runtime.
The Kit application and model service can remain alive across episodes.

Pi05 emits native joint targets and OpenWAM emits native EEF targets. RoboDojo
owns interpolation and the necessary EEF IK. The source-action/chunk completion
feedback, observation alignment and strict pause behavior are the historical
single-environment implementations. The later scheduled multi-scene runtime is
not part of these entry points. GPU dynamics follows native RoboDojo setup.

An external campaign driver may run these CLI processes sequentially on each
GPU. That driver does not schedule simulator physics, observations or policy
inference. It is not required to run the individual entry points.

## Dependencies And Deployment

- RoboDojo is pinned to `f7051c4b16c54c6f336edcd437b569c647a00566`.
- ManiMux contains the frozen runtime and adapter files on top of `7ecbb382`;
  use the exact gitlink recorded by this superproject.
- The policy-serving XPolicyLab under ManiMux is pinned to
  `1259a66e6d82dbdcb5c6c2d9db90a8b9beb784c3`. The independent RoboDojo XPolicyLab
  pin remains `34d6135d609d46a10ccb81da24d5ddad0b4c1f7a`.
- Checkpoints remain Pi05 step59999 and OpenWAM step240000. Weights, task assets,
  environment installations, live jobs and result files are not bundled in Git.

QZ launchers retain their prepared runtime paths and dataset guards. For the
prepared Isaac installation, all three entry points need the verified extension
folder in `ASYNCSIM_KIT_EXT_FOLDERS` and `ASYNCSIM_KIT_OFFLINE=1`. The aligned,
paused launcher sets these itself; the current campaign exports them for all
entry points. Keep the real simulator and camera probe settings consistent.

The two model snapshots differed in ancillary helpers. This repository retains
the Pi05 result-migration helper and the OpenWAM campaign helper that supports
one colocated simulator/model GPU. The three ablation entry points, common
runtime, model adapters and control code retain the deployed source bytes.

## Validation

CPU checks cover episode stage replacement, native action completion, strict
pause and aligned observations, transport, and Kit extension discovery. Source
hash comparison establishes the restored code's identity; CPU checks do not
constitute a new Isaac/GPU rollout. Existing remote experiments continue with
their frozen source and original result provenance.

For this restoration, 134 focused CPU tests passed. RoboDojo's task inventory
also passed for all 54 configured tasks. A broader discovery run executed 370
tests and reported four failures, 25 errors and 29 skips. That run includes
legacy tests for interfaces absent from the selected snapshot (for example the
newer native-sync progress watchdog and motor-control export), model/asset path
assumptions, and optional local dependencies such as Mink and OmegaConf. It is
not a passing whole-repository test result. These tests and the frozen runtime
were retained rather than changing experiment behavior to satisfy another
version's expectations. The isolated checkout has no downloaded Isaac task
assets, so its installation doctor cannot establish GPU evaluation readiness.
