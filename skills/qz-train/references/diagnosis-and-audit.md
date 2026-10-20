# Training Diagnosis and Recipe Audit

Contents: readiness, environment/worker failures, utilization, restart
decisions, official-method audits, and normalization/checkpoint pitfalls.

## Readiness and Failure Classification

Track these separately: data mounted, original weights verified, conversion
complete, environment/imports pass, real sample/worker batches pass, job
queued, GPUs allocated, native trainer initialized, first finite update,
advancing optimizer updates, and completed checkpoints. A stale preparation
state file or a successful CPU preflight does not prove current GPU progress.

For a stalled run, inspect current instance events, complete/paginated logs,
process stacks, host memory/OOM events, device metrics and checkpoint
timestamps. Distinguish scheduler wait, image pull, environment setup,
data-worker startup, JIT compilation, IO stalls, CUDA OOM and platform
reclamation. Do not restart repeatedly without a changed diagnosis/fix.

## Pi0.5 OpenCV / Spawn Failure

Observed October 2026 failure chain:

1. GUI and headless OpenCV distributions coexisted; the actual `cv2` binary
   was GUI-built and failed on missing `libGL.so.1`.
2. An optional video-interface import swallowed that failure, but OpenCV's
   bootstrap left its private `cv2` directory ahead of the stdlib in `sys.path`.
3. Spawned workers imported `cv2/typing` instead of stdlib `typing`, failing
   before reading their serialized Dataset.
4. The parent blocked in `multiprocessing/popen_spawn_posix.py` while writing
   the startup payload. PyTorch's worker-failure handler was not registered
   yet, so this looked like a data-loading hang with idle GPUs.

Do not infer a corrupt dataset or inadequate batch from this symptom. Check
the real import binary, build information, stdlib module resolution and
parent/worker stacks. In an isolated environment, the following was a useful
guard (the OpenCV version is a known-good Pi0.5 pin, not a universal model pin):

```python
from pathlib import Path
import importlib.metadata
import re
import sys
import sysconfig
import cv2
import typing

assert importlib.metadata.version("opencv-python-headless") == "4.11.0.86"
assert cv2.__version__ == "4.11.0"
assert Path(cv2.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert re.search(r"^\s*GUI:\s+NONE\s*$", cv2.getBuildInformation(), re.MULTILINE)
assert Path(typing.__file__).resolve() == (
    Path(sysconfig.get_path("stdlib")) / "typing.py"
).resolve()
assert not any(Path(p).name == "cv2" for p in sys.path)
```

Verify the GUI distribution is absent too; package metadata saying headless is installed
does not establish which files won overlapping wheel installations.

The successful repair used a new venv that reused verified dependencies but
excluded both old OpenCV variants, their libraries, and stale editable
registrations, then installed only headless 4.11.0.86. The shared environment
was not modified. Removing the leaked path alone was diagnostic evidence,
not the deployed fix. The native training source needed no lazy-import patch
once its complete source layout and repaired environment were validated.

Run a real multi-worker test before using training GPUs. Eight spawned
workers returning two batches of eight from the real Pi0.5 dataset passed
on a 4-CPU/16-GB preparation notebook. Expected diagnostics were three
224x224 RGB cameras and actions `[8, 50, 32]`, with finite states/actions.
That diagnostic batch eight does not change formal global batch 256.
Use subprocess/process-group timeouts and enough RAM; a 4-GB notebook OOM
does not establish a training-node data-loader defect.

## Environment Isolation and Native Launch

- Pin source import paths and verify the selected interpreter. Reusing package
  files does not guarantee correct editable imports or console-script shebangs.
- Avoid simultaneous GUI/headless OpenCV file ownership. Headless 5.0.0.93
  was used for XR1/OpenWAM, while Pi0.5 used 4.11.0.86; do not apply one
  model's environment repair indiscriminately to all three.
- Notebook environments can export `MPLBACKEND=module://matplotlib_inline...`.
  Standalone Lightning/TorchMetrics imports failed without that notebook
  backend. Set `MPLBACKEND=Agg` in the training/preflight child environment.
- Precache tokenizers/VLM assets before enabling offline mode. Offline W&B
  avoids login prompts; it is distinct from Hugging Face data/model offline
  flags. Do not enable offline model access while required assets are missing.
- Keep native entrypoints intact. Optional bounded startup/progress supervision
  belongs outside the trainer and should not change model math or initialize
  the formal run from a diagnostic checkpoint. Account for legitimate cold
  data reads and compilation when choosing timeouts.

## Utilization and Reclamation

The distributed-training workspace reclaimed one Pi0.5 run after GPU
utilization below 40% for three hours; its samples were all zero because
workers had never reached optimization. This was a verified dated policy,
not a platform-wide 80% utilization threshold. Check current workspace
rules and actual events before diagnosing why a task stopped.

Inspect per-device memory/utilization over a window. Memory occupancy is not
compute utilization; aggregate percentages can hide idle ranks. Distinguish
startup/compilation/checkpoint IO from steady-state training. Do not create
synthetic GPU load to evade policy or kill unrelated processes.

For an authorized throughput experiment, measure GPU/host memory headroom,
data wait and time per optimizer update before changing microbatch. Preserve
the intended global batch via accumulation and keep baseline and candidate
outputs separate. A larger batch is not automatically faster if the data
loader or storage is limiting throughput. Stop/replace the baseline only
under the user's agreed handoff conditions.

## Resume Versus Restart

Inspect completed, validated artifacts before deciding to resume. Weights-only
warm-start resets optimizer/scheduler/RNG and is not continuation of the same
run. A genuine resume needs compatible full state, normalization, source,
topology assumptions and data position. Do not call a model directory a valid
checkpoint just because it exists. A failed smoke with no completed optimizer
step should not become the initializer of a fresh official reproduction.

For queued replacements, recheck allocation immediately before stopping,
confirm terminal state, and ensure no writer/start marker appeared during
the race. If training began, inspect recoverable state rather than replaying
a native `--overwrite` command against it. Preserve original failure evidence
and use a new source/output root for changed code.

## Official-Method Audit

Use this evidence order:

1. Query the actual current job; stale receipts and console copies are common.
   Match its command, environment, frozen source root and output directory.
2. Compare deployed file hashes with the frozen manifest and committed
   XPolicyLab source, not a dirty working file that already contains a patch.
   Separate launch patches from model/loss/data/optimizer changes.
3. Structurally diff the released SFT checkpoint's config, effective launch
   config and saved run config. Resolve interpolation in the proper context.
   Generic training defaults are not the released benchmark recipe.
4. Check actual initialization logs and original checkpoint provenance. Verify
   which weight file the native loader selected, not only the configured folder.
5. Compare active transforms, augmentation, action/state conventions, padding,
   task/episode coverage, loss/masks, freeze list, precision and optimizer.
6. Verify micro-step versus optimizer-update units, epoch-boundary accumulation,
   LR progression and save frequency from runtime state, not configuration
   arithmetic alone. Test sampler/scheduler interactions after framework wrapping.
7. Classify differences as algorithmic, numerical/sampling, operational/IO,
   or unverified historical settings. Matching public configuration is not
   proof of bitwise reproduction of the authors' historical checkpoint.

The October 2026 OpenWAM audit verified 533 frozen source files. Its only
corresponding committed-source difference was the accumulation-plugin change
in native `scripts/train.py`; trainer, loss/model, optimizer, scheduler and
data-loader source were unchanged. The saved config matched the effective
launch config. At micro-step 48000, saved state recorded optimizer step
12000; the live LR near optimizer step 13292 matched the expected cosine
value at displayed precision. These are historical audit results to recheck,
not unconditional guarantees about future jobs.

## Normalization Semantics

Compare the fields actually consumed by the configured mode, plus the real
normalizer's forward AND inverse transforms. A different `.npy` hash may be
metadata or unused vectors, while an equal mode name can hide different
scales, coordinate frames, gripper conventions or action maps.

In the OpenWAM audit, regenerated stats had different mean/std, quantiles and
metadata, but every active min/max value was exactly equal to the published
artifact. Both directions matched exactly on 1000 diagnostic inputs under
the real min-max Normalizer. That did not change the current transform.
Do not generalize this to quantile/z-score training or other datasets.

The regenerated metadata counted 3500 fewer action rows and 3500 fewer state
rows than the published stats, exactly one per episode. This can reflect
boundary/statistics conventions; by itself it proves neither missing episodes
nor historical sample-order equivalence. Count actual episodes/tasks/windows
separately. Reuse official conversion/decoding helpers; do not add an RGB/BGR
swap or change frame/action semantics as an incidental deployment fix.

## Checkpoint IO Is a Separate Tradeoff

OpenWAM's published SFT config disabled `save_full_states_for_resume`; the
deployment enabled it for recovery. In the audited run, each save wrote about
24.81 GB of weight data plus 109.84 GB of additional full state. This is a
meaningful disk/IO cost, not a loss-function change. File mtime spans are not
direct measurements of the training pause.

Choose resumability, retention and save frequency explicitly for the user's
storage/recovery needs. Do not silently enable full states, alter save units,
or promise weights-only checkpoints can resume optimizer training. Compare
steady-state speed separately from checkpoint stalls. Record environment
versions but do not claim they match a historical lock that was never published.
