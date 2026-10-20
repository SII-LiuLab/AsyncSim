# Launch Recipes

Contents: assets/environments; native sync; async serial/RTC; GPU mapping;
submission. Source paths below are repository-relative. Shell examples run
**inside an authorized QZ job** from a new deployed AsyncSim root, not locally
or against a cancelled campaign.

## Assets and Environments

Keep `SIM_PYTHON` (RoboDojo/Isaac), `MODEL_PYTHON` (chosen policy backend) and
`RUNTIME_PYTHON` (controller/orchestration, including X5 EE IK dependencies such
as `mink`) explicit. Reuse verified environments; never assume the simulator
interpreter can run every model/controller. Native sync resolves
`RoboDojo/XPolicyLab`; async resolves `manimux/XPolicyLab` through the ManiMux
server. Inspect `XPolicyLab.__file__` in the selected interpreter. Avoid stale
editable installs and mixed native/async adapters.

Use qz-deploy's prepared image, historically
`docker.sii.shaipower.online/inspire-studio/pytorch25.06-py3-robodojo-eval:v2-20261010`.
A generic PyTorch image with working `nvidia-smi` is not equivalent. Attach
`robodojo/v1` and verify `/inspire/dataset/robodojo/v1/data`. Evaluation needs
assets (`Robots`, `Object`, `Material`, `Eval_Layout`) and checkpoints, not a new
download of training demonstrations. Reuse read-only shared assets; outputs,
caches and conversions belong under the shared user base, not the dataset.

Pi05 needs checkpoint `params/`, metadata, matching
`assets/arx_x5_sim/norm_stats.json` and
`cache/openpi/big_vision/paligemma_tokenizer.model`; set `OPENPI_DATA_HOME`
consistently. XR1 needs matching weight format, `config.py` and VLM processor;
OpenWAM needs its checkpoint/config and required base-model assets. Precache
nested loads before enabling `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
Disabling the network does not prove offline readiness.

Inspect these historical helpers before reuse:

- `scripts/prepare_pi05_qz_eval.py`: official-checkpoint packager with dated
  roots/predecessor, fixed plan and Hugging Face downloader. Do not run its
  default submit/downloader for a new or ModelScope-only request. Its source
  list does not include every newer campaign/native helper.
- `scripts/stage_pi05_offline_assets.py` and
  `scripts/verify_pi05_eval_assets.py`: pinned released-Pi05 manifests and
  ModelScope provenance, not generic trained-checkpoint preparation. The
  verifier enforces the historical 54 x 100 plan and 140 planned repeats;
  do not apply it unchanged to another plan.
- Campaign wrappers require checkpoint manifests with `root` and
  `files[].relative`; the old official downloader's manifest is not directly
  interchangeable. Verify files/hashes and record checkpoint origin explicitly.

## Native Synchronous

Prefer `RoboDojo/XPolicyLab/policy/<policy>/eval.sh` when it supports the request.
Read its `setup_eval_policy_server.sh` and `setup_eval_env_client.sh`: argument
order, checkpoint interpretation and environment selection differ by policy.
The native path runs `RoboDojo/XPolicyLab/setup_policy_server.py` and
`RoboDojo/src/eval_client/main.py`, not the AsyncSim benchmark.

| Existing launcher | Actual scope |
|---|---|
| `scripts/run_pi05_native_sync_eval.py` | Pi05 or `--policy OpenWAM`; frozen layouts, one model service, multiple native envs |
| `scripts/run_pi05_eval_campaign.py --mode native_sync` | Pi05 node/JAX gates and campaign; fixed interpreter paths and trained-checkpoint manifest |
| `scripts/run_openwam_eval_campaign.py --mode native_sync` | OpenWAM campaign; fixed environment and step-240000 recipe |
| `scripts/run_xr1_put_bottles_official_sync_100.py` | XR1 **put_bottles only**, special two-seed native plan; not generic all-task or matched async-plan evaluation |

For a prepared frozen deployment, the native scheduler command shape is:

```bash
"$RUNTIME_PYTHON" scripts/run_pi05_native_sync_eval.py \
  --policy Pi_05 --plan "$PLAN" --checkpoint "$CHECKPOINT_DIR" \
  --model-python "$MODEL_PYTHON" --sim-python "$SIM_PYTHON" \
  --num-envs 2 --policy-gpu 1 --port 21666 --output "$OUTPUT"
```

Bind all variables to existing verified paths. `CHECKPOINT_DIR` is the actual
checkpoint directory, not the async checkpoint base. This scheduler requires
source/checkpoint manifests under `deployment/` and has **no built-in camera
gate**: gate the job first, or use a compatible campaign wrapper. This example
uses allocated GPU0 for simulation and GPU1 for the model.

Native shared-model requests can serialize per-env forwards; this is not N
independent services. Preserve native layout enumeration and its exact mapping
to frozen trial IDs, task-specific `eval_nums`, budgets and raw results.
Resume/partition exclusions are not unstable layouts or scored failures.

These wrappers are recipe-specific: native Pi05 pins checkpoint 59999, training
config and `arx_x5_sim` statistics; native OpenWAM expects
`checkpoint_step_240000.safetensors`. Prepare a versioned launch recipe for
another step rather than relabeling a run. The XR1 special launcher's `--check`
checks its own plan, not equivalence to the QZ asynchronous plan.

## Async Serial and RTC

Use ManiMux's policy servers with `scripts/run_async_benchmark.py`, not the
native RoboDojo server. Bind task, checkpoint/normalization identity, joint/EE
contract, sampler and control interval in a verified experiment/station pair.

For one Pi05 env, bind `EXPERIMENT` to the requested algorithm/task YAML and
`STATION` to its checkpoint/endpoint paths. Bind `TASK`, `CHECKPOINT_ID`,
`EVAL_SEED`, `LAYOUT_ID` and `OUTPUT` to the frozen trial. Use the same `PROFILE`
for simulator and runner. Export `PYTHONPATH="$PWD/manimux:$PWD"` for the async
model/runtime. Start these as separate owned processes; foreground commands
alone do not supervise each other.

```bash
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$MODEL_PYTHON" -m manimux.servers.asyncsim_pi05 \
  --experiment "$EXPERIMENT" --local "$STATION"

CUDA_VISIBLE_DEVICES=0 "$SIM_PYTHON" scripts/run_robodojo_async_server.py \
  --task-name "$TASK" --env-cfg arx_x5 --profile "$PROFILE" \
  --eval-seed "$EVAL_SEED" --num-envs 1 --device-id 0 \
  --host 127.0.0.1 --port 20765 --tick-interval 0.004 \
  --recording-root "$OUTPUT" --headless --enable_cameras \
  --kit_args '--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false'

"$RUNTIME_PYTHON" scripts/run_async_benchmark.py \
  --experiment "$EXPERIMENT" --local "$STATION" \
  --asyncsim-url ws://127.0.0.1:20765 --policy-url ws://127.0.0.1:20766 \
  --task "$TASK" --policy Pi_05 --checkpoint "$CHECKPOINT_ID" \
  --profile "$PROFILE" --seeds "$LAYOUT_ID" --output "$OUTPUT"
```

Station bindings must select listening port 20766; a runner URL does not set
the model server port. Change all matching port bindings if occupied; never
kill unrelated services. XR1/OpenWAM use `manimux.servers.asyncsim_xr1` /
`asyncsim_openwam`, their model environments and corresponding experiments,
policy identities and checkpoint contracts. Check support before substitution.

For a prepared multi-env Pi05 deployment, the supervisor command shape is:

```bash
"$RUNTIME_PYTHON" scripts/run_pi05_parallel_eval.py \
  --plan "$PLAN" --checkpoint-base "$CHECKPOINT_BASE" \
  --model-python "$MODEL_PYTHON" --sim-python "$SIM_PYTHON" \
  --runner-python "$RUNTIME_PYTHON" --output "$OUTPUT" \
  --num-envs 3 --gpu-count 4 --policy-gpus 1 2 3 \
  --algorithm serial --episodes 100
```

This uses a four-GPU allocation: GPU0 sim and three independent policies on
GPU1/GPU2/GPU3. Recheck the available platform spec before submitting; do not
assume arbitrary GPU counts can be requested just because the CLI accepts them.
`CHECKPOINT_BASE` contains `checkpoints/RoboDojo-sim-arx_x5-joint-0/59999/`.
The default algorithm is **RTC**: pass `--algorithm serial` or `--algorithm rtc`
explicitly. This supervisor fixes the zero-delay Pi05 profile and checkpoint
ID; it has no generic `--profile` option. Use a verified experiment/new launch
wrapper for another condition or checkpoint, not an invented CLI flag.

`--check` validates configs with no GPU rollout but writes configs to the
specified output and requires the plan/source manifest/controller dependencies.
It is not a read-only status command. Formal standalone CLI rollout requires a
matching `deployment/preparation-ready.json`. Generate it using the real
`--prepare-only` path with one service, same algorithm/model interpreter and
matching plan/source/assets; never fabricate it. Preparation consumes a GPU,
exercises synthetic forward/JIT and scores zero episodes. Another algorithm's
receipt is not automatically compatible. Still gate each formal node and
warm up each independent policy.

Pi05/OpenWAM `run_*_eval_campaign.py --mode async_serial` wrap node gates and
call evaluation classes directly; they have a different preparation contract.
They accept `--plan`, `--output`, `--gpus`, `--num-envs`, `--policy-gpus`, not
generic RTC/profile/checkpoint overrides. Their environment paths and manifests
are deployment-bound; inspect source instead of copying dated commands.

## GPU Placement and Vectorization

- GPU indices are allocation-local. Record visible UUIDs and parent/child
  `CUDA_VISIBLE_DEVICES` mappings. A policy exposing only allocated GPU7 sees
  its device as `cuda:0`, not the simulator's allocated GPU0.
- Pi05 supports repeated policy indices. `--num-envs 8 --gpu-count 8
  --policy-gpus 1 2 3 4 5 6 7 7` means one Isaac on GPU0 plus eight policies,
  two sharing GPU7. Legacy defaults `0..N-1` share GPU0 with policy0. One policy
  per dedicated GPU plus a dedicated simulator needs N+1 GPUs.
- Native sync has one model service: the campaign all-GPUs-assigned rule permits
  one or two allocated GPUs for Pi05, and two for current OpenWAM. OpenWAM async
  requires distinct policy GPUs excluding GPU0; repeated Pi05 placement indices
  are not supported by the current OpenWAM campaign.
- Colocated services retain independent weight copies, RNG/history and ports,
  not shared weights. Disable JAX preallocation; measure steady-state and
  compile/render VRAM peaks and actual episodes/GPU-hour. Pi05 loads/warms
  services sequentially per shared GPU. Sharing guarantees neither simultaneous
  GPU execution nor improved throughput. Never generate synthetic GPU load.
- A density pilot needs authorization and separate results. The October 16
  four-GPU pilot was cancelled while queued: its proposed `1 1 1 1 2 2 3 3`
  policy placement has no measured rollout result. Do not restart it or call
  it validated based on configuration tests alone.
- Vector slots share a task/profile/experiment/checkpoint per fixed batch and
  collective reset. No dynamic refill, heterogeneous tasks or shared-weight
  server is implemented. Raw benchmark needs complete batches; the supervisor
  handles tails with a smaller-width simulator. Terminal slots retain results
  while the shared physical scene continues; there is no independent PhysX pause.

## Submission Boundary

Runtime launchers above do not submit QZ jobs. Use qz-deploy to wrap the selected
command in the intended image/dataset/resources and save actual commands,
hashes, topology and returned job IDs. Package all imported helpers, including
`eval_layout_progress.py`, native scheduler and model-specific sources. Do not
use training submitters or an ablation script's default multi-model submit for
a single-model eval. CPU transport stages/preflights files; GPU rollout belongs
in the owned training job.
