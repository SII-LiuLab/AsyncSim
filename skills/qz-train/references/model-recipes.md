# Native Model Training Recipes

Contents: recipe authority, Pi0.5, Xiaomi XR1, OpenWAM, and deployment evidence.
Commands below describe the October 2026 reproduction settings, not universal
model defaults. Re-read the checkout's shell/config and current user choices
before submitting. `POLICY` denotes the selected policy directory within the
new versioned deployment; `ROOT` denotes that deployment root.

## Recipe Authority and Batch Units

Use the released RoboDojo SFT checkpoint's resolved configuration as the
hyperparameter reference. Generic native wrappers may choose different batch,
epoch, step or save defaults. Read configuration and normalization artifacts
without loading SFT model weights into a from-pretraining run.

Record these independently:

```text
global_batch = data_parallel_replicas * per_replica_microbatch * accumulation
```

For ordinary OpenWAM/XR1 data parallelism, replicas equal GPU world size.
For model-sharded training such as Pi0.5 FSDP, use the framework's batch
semantics; do not multiply a configured global batch by GPUs again.

Determine whether `max_steps`, saves, logs, warmup and scheduler horizons
count micro-steps or optimizer updates in the actual trainer. Accumulation
requires converting units consistently, not multiplying every step field
blindly. Prove behavior from trainer state and learning rates.

## Pi0.5

Native entry point:
`RoboDojo/XPolicyLab/policy/Pi_05/train.sh`.
It runs `uv run scripts/train.py` inside the vendored `openpi` tree.

Original initialization:
`checkpoints/pretrained/pi05-base-jax/params` under the shared user base,
corresponding to `gs://openpi-assets/checkpoints/pi05_base/params`.
Use JAX weights for the JAX recipe; an evaluation PyTorch conversion or
RoboDojo-trained checkpoint is not an interchangeable initialization.

Dated reproduction settings: four H200s, seed 0, global batch 256, 60000
optimizer updates, FSDP devices 2. The native recipe
`pi05_base_aloha_full_sim_arx-x5_seed_0` already encodes these hyperparameters.

```bash
export OPENPI_TRAIN_CONFIG_NAME=pi05_base_aloha_full_sim_arx-x5_seed_0
export OPENPI_LEROBOT_REPO_ID=RoboDojo_sim_arx-x5_v30
export OPENPI_FSDP_DEVICES=2
export HF_LEROBOT_HOME="$ROOT/cache/lerobot"
export OPENPI_DATA_HOME="$ROOT/cache/openpi"
export OPENPI_LOCAL_CACHE_ROOT="/tmp/pi05-native-$(hostname)"
export UV_PROJECT_ENVIRONMENT="$ROOT/environment"
export UV_NO_SYNC=1 UV_PYTHON_DOWNLOADS=never
export PYTHONPATH="$POLICY/openpi/src:$POLICY/openpi/packages/openpi-client/src"
export PATH="$ROOT/environment/bin:$ROOT/tools/bin:$PATH"
bash "$POLICY/train.sh" RoboDojo sim arx_x5 joint 0 0,1,2,3
```

`UV_NO_SYNC=1` deliberately reuses a prevalidated environment; validate that
environment first. It prevents native `uv run` from reinstalling GUI OpenCV
and reintroducing the worker-startup failure. Install/use the real `uv` tool,
not a replacement launcher. Check which interpreter it actually selects.

Set up the repo-ID alias in `HF_LEROBOT_HOME` to resolve to the mounted
`RoboDojo_lerobot_v30_video`. Preserve the full native directory layout so
`openpi/assets/RoboDojo_assets/arx_x5_sim/norm_stats.json` resolves correctly.
Also prepare the PaliGemma tokenizer. Verify the normalization artifact rather
than silently recomputing it with a different converter or corpus.

The official downloader resolves its cache entry and then calls
`relative_to(cache_root)`. A symlink from that entry to weights outside the
cache root fails even though the target exists. A verified solution was a
physical native cache directory
`openpi-assets/checkpoints/pi05_base/params` with hardlinked original parameter
files on the same filesystem. Verify identity/inodes and protect the source
weights from writes; hardlinks are shared data, not independent copies.
Do not patch the downloader just to conceal a broken cache mapping.

The native shell uses `--overwrite`. Use a fresh output/source root and a
writer/start marker to prevent accidentally replaying it over valid training.
Its checkpoint directory is policy-relative; record the resulting path, not
the old Python wrapper's former output convention.

## Xiaomi Robotics 1

Native entry point:
`RoboDojo/XPolicyLab/policy/Xiaomi_Robotics_1/train.sh`.
It invokes vendored `xiaomi_robotics_1/xr1/scripts/train.sh`, then torchrun,
`tools/train.py`, Lightning and DeepSpeed.

Original initialization: model `XiaomiRobotics/Xiaomi-Robotics-1-5B`, prepared
as `checkpoints/pretrained/xiaomi-xr1-5b/model_states.pt` under the shared user
base. Verify the source revision/hash and expected `module`/`model.*` key
layout. Prepare the required Qwen processor/backbone assets too. Do not use
the similarly named RoboDojo XR1 checkpoint.

XR1 needs converted JSON/video data, not raw HDF5. Use official conversion
functions and validate the generated config, sample collation, action/state
dimensions and image convention. Reuse completed conversions with manifests
and stable episode indices. The October deployment put its conversion under
`datasets/RoboDojo_xr1_modelscope_v1` and used released normalization values.
Do not launch a second conversion merely because the previous log's progress
counter is stale; inspect completion markers and actual outputs.

Dated reproduction settings: eight H200s, microbatch 8, accumulation 4,
global 256, seed 42, 60000 optimizer updates, save every 20000 updates,
`async_train=true`. The generic top-level shell defaults to 30000 steps and
save interval 10000; the following overrides are intentional.

```bash
export OUTPUT_DIR="$ROOT/converted/RoboDojo-all-arx_x5-ee"
export DATA_CONFIG_NAME=robodojo_official_qz
export PRETRAINED_PATH="$ROOT/assets/xiaomi/model_states.pt"
export RUN_ROOT="$ROOT/runs" PROJECT=xr1_robodojo_reproduction
export MAX_STEPS=60000 SAVE_INTERVAL=20000 ASYNC_TRAIN=true MAX_LENGTH=20000
export WANDB_MODE=offline MPLBACKEND=Agg
export RESOURCE_GPU=8 WORLD_SIZE=1 RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500
export HF_HOME="$ROOT/cache/huggingface" HF_HUB_OFFLINE=1
export PYTHONPATH="$POLICY/xiaomi_robotics_1/xr1:$ROOT/RoboDojo"
export PATH="$ROOT/environment/bin:$ROOT/tools/bin:$PATH"
bash "$POLICY/train.sh" RoboDojo all arx_x5 ee 42 0,1,2,3,4,5,6,7 \
  trainer.num_nodes=1 trainer.accumulate_grad_batches=4 \
  trainer.enable_progress_bar=false
```

`DATA_CONFIG_NAME` is a config basename under the native XR1 config directory;
`OUTPUT_DIR` alone does not rewrite its dataset paths. Ensure they agree.
Use EE action type; the adapter's packed output does not support joint-space
deployment. Native checkpoint links resolve to artifacts under `RUN_ROOT`.

The vendored shell reads `WORLD_SIZE` as node count before torchrun sets
worker world size. For a single node, pass 1 here and set `RESOURCE_GPU=8`.
Do not confuse scheduler GPU world size with this launcher's node variable.

A venv created with reused site-packages may lack `bin/torchrun`; PATH then
finds the container's executable with the wrong interpreter. Verify both the
executable path and shebang. Install the standard Torch console entry point
from its distribution metadata into the isolated environment/tool directory
if needed, rather than rebuilding a custom training command. Adding an old
site-packages directory to a `.pth` file does not recursively process all
`.pth` files inside that directory; validate nested dependency reuse.

## OpenWAM

Native entry point: `RoboDojo/XPolicyLab/policy/OpenWAM/train.sh`, invoking
vendored `OpenWAM/scripts/train.sh` -> `scripts/train.py` -> `OpenWAMTrainer`.
Use `OPENWAM_DATASET_DIR`, `OPENWAM_FINETUNE_CKPT_PATH`, and
`OPENWAM_TRAIN_OVERRIDES` to provide the native dataset, original weights
and explicit recipe. `OPENWAM_RESUME_CKPT_PATH` is only for a true continuation.

Original initialization:
`checkpoints/pretrained/openwam-alpha-pretrain-foundation` under the shared
user base, containing the released Foundation `checkpoint_step_154000.safetensors`
and self-contained config/tokenizer. Do not initialize from
`OpenWAM-Alpha-Sim-RoboDojo`; read its config/statistics as the SFT reference.

Native HDF5 is consumed directly: no LeRobot or XR1 conversion is needed.
The released recipe uses arx_x5 EEF mapped from raw 20-D into shared 80-D,
33 raw frames, video stride 4 (9 frames), 32 action targets, a 384x320
three-camera canvas, min-max normalization and color jitter 0.2/0.2/0.2.

The published SFT config differs from generic `train.yaml`: use 60000
optimizer updates, step-only training, seed 42, LR 1e-4, AdamW betas
0.9/0.95, weight decay 0.01, clip norm 1, bf16, ZeRO-2, video/action loss
weights 1/1, 5% warmup, cosine decay to 1e-6. Preserve model, freeze list
and gradient-checkpointing settings from that released config too.

Batch adaptations used in this deployment:

| GPUs | Microbatch | Accumulation | Global Batch | Loop Micro-Steps | Save Micro-Steps |
| --- | --- | --- | --- | --- | --- |
| 8 | 4 | 8 | 256 | 480000 | 16000 |
| 8 | 8 | 4 | 256 | 240000 | 8000 |

Both rows represent 60000 optimizer updates and saving every 2000 updates.
Global 256 was user-confirmed; the published config records batch 4 and
accumulation 1 but not the historical GPU world size.

The approved accumulation experiment patched only the native accelerator
construction to support
`GradientAccumulationPlugin(sync_with_dataloader=False)`, retaining partial
accumulations across epoch boundaries. Do not replace this with stock native
code without checking epoch-boundary/update behavior. Prefer expressing the
approved adaptation behind the native shell entry point; document the patch
and verify it on CPU plus the real distributed runtime. No need to rewrite
the model, loss, data loader or optimizer to support deployment.

The trainer counts loop steps as micro-steps, whereas LR horizons use
optimizer updates. Accelerate/DeepSpeed scheduler wrapping may also affect
step advancement. Inspect the actual installed code, test epoch boundaries,
and compare live LR/checkpoint state; a toy CPU test alone is not proof of
the distributed optimizer's behavior.

## Evidence, Not Automatic Relaunch Instructions

Record checkpoint provenance and the actual resolved configuration. Verify
native shell argument forwarding with launcher stubs in CPU tests and test
the real native CLI/config imports in the intended remote environment.
GPU first-step verification remains separate. Dated helper scripts in
gitignored deployment folders are evidence to inspect, not safe defaults
to replay over a current canonical run.
