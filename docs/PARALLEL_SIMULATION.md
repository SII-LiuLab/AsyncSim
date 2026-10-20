# One Isaac Sim Instance, N Environments, N Policy Services

This mode runs one RoboDojo vector environment in one Isaac Sim process. Each
environment slot has an independent ManiMux controller, transport worker and
external XPolicyLab policy service. Models are not loaded into AsyncSim.

```text
One Isaac Sim process / AsyncSim server
  env 0 <-> ManiMux controller 0 <-> policy process 0
  env 1 <-> ManiMux controller 1 <-> policy process 1
  ...
  env N-1 <-> ManiMux controller N-1 <-> policy process N-1
```

## Execution Contract

- The simulator owner thread applies due commands for all active slots, advances
  physics once, then captures and delivers observations. It never waits for model
  inference. Network threads and policy workers never modify Isaac objects.
- Each slot owns its episode ID, command queue, visible stream buffers, latency
  RNG, metrics and task result. A client session binds to one `env_index` at reset
  and cannot switch slots afterward. Canonical commands keep their existing schema.
- Camera rendering and raw observations are shared within a physical tick, then
  payloads are split by slot. Catch-up sensor events sample the current post-step
  scene, retaining the scheduler's nominal packet timestamps; past physical states
  are not reconstructed.
- Each controller retains the selected experiment's adapter, inference strategy,
  timeline and executor. A slow policy service does not put other controllers
  behind its model lock. GPU scheduling, memory pressure, rendering and Python
  CPU work can still affect all participants on shared hardware.
- A terminal slot stops advancing its episode clock, sampling streams and counting
  task steps. Its task result is fixed while peers continue. The underlying shared
  scene still advances; this is not a per-slot PhysX pause.

## Fixed Batches

The first version deliberately uses collective reset, not partial reset or dynamic
slot replacement. All slots use the same task, profile, experiment and checkpoint.

1. Every controller starts its own policy worker and resets its slot.
2. Reset acknowledges a READY episode; early slots have no visible observations
   yet. Existing ManiMux initial-stream polling waits for the batch.
3. Once all N reset requests arrive, RoboDojo resets once with N layout IDs and
   physics starts. Earlier episodes cannot supply observations to the new batch.
4. The benchmark waits for every controller in the batch to finish before starting
   another batch. Seed count must be divisible by N. Successful peers save their
   artifacts even when another controller fails; the runner then reports the error.

For N=2, `--seeds 0 1 2 3` maps `(0, 1)` to the first batch and `(2, 3)` to the
second. The first `--policy-urls` entry always owns slot 0, the second owns slot 1.
These seeds are saved layout IDs in the selected `--eval-seed` dataset, not arbitrary
scene-generation seeds.

## Two-Environment Pi_05 Example

Run all commands from the AsyncSim workspace root. Complete the environment,
assets, checkpoint and normalization setup in the [README](../README.md) first.
Use the model interpreter for policy processes, the RoboDojo interpreter for Isaac,
and the runner interpreter for ManiMux. No services are started automatically by
the benchmark command.

### Policy Processes

Create two private station files beside the existing
`manimux/manimux/configs/local/asyncsim_pi05.example.yaml`. Keep their checkpoint
paths identical and give their policy endpoints different ports:

```yaml
# asyncsim_pi05_env0.yaml; use port 18776 in asyncsim_pi05_env1.yaml.
services:
  policy:
    endpoint: ws://127.0.0.1:18766
paths:
  checkpoints: ../../../../RoboDojo/XPolicyLab/policy/Pi_05
```

Launch the existing server in two separate terminals. This example assigns GPU 0
to simulation, GPU 1 to policy 0, and GPU 2 to policy 1; adjust to available resources.
The launcher resolves the port from the station file, not from a `--port` argument.
Each model service retains the recipe's `num_envs: 1`.

```bash
POLICY_PYTHON="$PWD/manimux/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python"
EXPERIMENT=manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_tubes_rtc.yaml

# Terminal 1
PYTHONPATH="$PWD/manimux" CUDA_VISIBLE_DEVICES=1 "$POLICY_PYTHON" \
  -m manimux.servers.asyncsim_pi05 --experiment "$EXPERIMENT" \
  --local manimux/manimux/configs/local/asyncsim_pi05_env0.yaml

# Terminal 2; define POLICY_PYTHON and EXPERIMENT there as well.
PYTHONPATH="$PWD/manimux" CUDA_VISIBLE_DEVICES=2 "$POLICY_PYTHON" \
  -m manimux.servers.asyncsim_pi05 --experiment "$EXPERIMENT" \
  --local manimux/manimux/configs/local/asyncsim_pi05_env1.yaml
```

The services load independent model copies and hold independent history/RNG state.
Reserve these instances for this run; another rollout must not share their models.
Multiple endpoints pointing to the same service instance are rejected, including
aliases or proxies reporting the same `server_instance_id`. Preflight uses HELLO
only; it does not reset a model. Normal worker startup still validates the pinned
backend identity and sampling capabilities.

### Simulator And Benchmark

With `ROBODOJO_PYTHON` and `RUNNER_PYTHON` set to the installed interpreters:

```bash
# Terminal 3: one Isaac Sim process, two environment slots.
"$ROBODOJO_PYTHON" scripts/run_robodojo_async_server.py \
  --task-name insert_tubes --env-cfg arx_x5 \
  --profile async_config/profiles/manimux_pi05_zero_delay.yml \
  --eval-seed 0 --num-envs 2 --device-id 0 \
  --host 127.0.0.1 --port 18765 --headless \
  --batch-reset-timeout 900

# Terminal 4: four episodes in two batches, using existing ManiMux controllers.
"$RUNNER_PYTHON" scripts/run_async_benchmark.py \
  --experiment manimux/manimux/configs/experiments/asyncsim/robodojo_pi05_insert_tubes_rtc.yaml \
  --local manimux/manimux/configs/local/asyncsim_pi05_env0.yaml \
  --asyncsim-url ws://127.0.0.1:18765 \
  --policy-urls ws://127.0.0.1:18766 ws://127.0.0.1:18776 \
  --task insert_tubes --policy Pi_05 \
  --checkpoint RoboDojo-sim-arx_x5-joint-0/59999 \
  --profile async_config/profiles/manimux_pi05_zero_delay.yml \
  --seeds 0 1 2 3 --output async_eval_result/pi05_parallel
```

`--policy-urls` requires at least two distinct XPolicyLab services and is mutually
exclusive with `--policy-url`. The simulator health `num_envs` must match the URL
count. `--local` supplies the common checkpoint/identity binding; URL overrides
select each slot's endpoint. The CLI does not choose GPU placement or launch models.

Every seed writes the existing result, audit, effective configuration, metrics and
video files to its own run directory. Its manifest additionally records `num_envs`,
`env_index` and the actual `policy_url`. One `_summary.json` covers all saved runs.
Existing nonempty run directories are not overwritten or automatically skipped.
Use the same profile on simulator and runner; profile hashes are not negotiated.

For one environment, keep `--num-envs 1` and the original `--policy-url` invocation.

## Failure Handling And Limits

- `--batch-reset-timeout` is wall time from the first pending reset while waiting
  for remaining slots, default 900 seconds. A preparation timeout, disconnected
  waiting controller or reset failure clears the pending batch and surfaces an
  error to peers. It does not start an incomplete batch or retry model operations.
  Unstable layouts retain the `unstable_layout` error code for waiting peers and
  the benchmark CLI's existing exit code 42.
- During an active batch, a disconnected slot releases its command and enters
  safe hold; other slots continue. Fixed-period task evaluation still consumes its
  task budget. A slow request does not pause episode time.
- The runner's `--timeout` includes worker startup and initial-stream waiting.
  `--request-timeout` must allow scene reset and simulator RPCs to finish. These
  limits are separate from simulated sensor/command delays and task step limits.
- After a failed preparation, the CLI health preflight refuses an unready server.
  For a CLI rerun, close the failed controllers and restart the simulator owned by
  that run. The lower-level API can prepare a fresh full batch using new resets;
  no automatic recovery or per-slot reconnect/resume is provided.
- A simulator step failure affects the shared scene and stops automatic stepping;
  restart that simulator rather than treating it as an isolated policy failure.
- Independent model processes multiply weight memory and may reserve GPU memory
  independently. One GPU can be used only when it has sufficient capacity for
  Isaac and all services. Separate services do not guarantee simultaneous GPU
  execution or a speedup. Measure rollout throughput, latency and VRAM on the
  intended machine. Single-environment and parallel results can differ because
  actual resource contention changes inference delay.
- No shared weights, central inference queue, batching, heterogeneous tasks,
  partial final batch or independent slot reset are implemented.

## Colocated Policy Processes

The Pi05 supervisor accepts `--policy-gpus` (one allocated GPU index per service)
and `--gpu-count` (the physical allocation, independent of `--num-envs`). For a
four-GPU allocation, use `--num-envs 8 --gpu-count 4 --policy-gpus 1 1 1 1 2 2 3 3`:
GPU0 runs Isaac, GPU1 hosts four independent policies, and GPU2/GPU3 host two each.
Every service retains its own port, model weights, RNG and history. Loading and
real default/RTC compilation are sequential on each shared GPU; different GPUs
start independently. JAX preallocation remains disabled. This does not guarantee
simultaneous GPU execution or protect against runtime memory peaks.

Custom placement is recorded in completion bindings and warmup evidence. It
cannot silently resume results with another placement. Node gates validate the
physical GPU allocation rather than the number of environments. A brief
`--prepare-only` pass may validate one policy on a larger allocation before all
services start; normal rollout requires every allocated GPU to be assigned.

For a separate pilot, `--episodes 8 --trial-ids 0 3 6 9 12 15 18 21` selects eight
original seed-0 trials from the frozen plan without changing their layouts. Use a
new output directory and keep pilot results separate from formal aggregation.
Compare sampled memory peaks, inference latency and completed episodes per GPU
hour before increasing density; leave memory headroom for compilation and scenes.

## Serial Pi05 Inference

Use `--algorithm serial` on `scripts/run_pi05_parallel_eval.py` for a complete
50-step action chunk followed by the next inference. This selects
`first_step_when_ready`, disables blending and exercises only the default
sampler during warmup. Physics continues while each policy is busy. Serial
scheduling is per environment; services for different environments remain
independent. This is not a physics-paused synchronous evaluation.

The topology remains one Isaac process on GPU0, N environment slots and N model
services. It is not one simulator per allocated GPU. For eight cards and eight
services, `--num-envs 8 --gpu-count 8 --policy-gpus 1 2 3 4 5 6 7 7`
leaves GPU0 for Isaac and places two independent model services on GPU7.
The legacy CLI default remains RTC, so serial campaigns must select the
algorithm explicitly. Algorithm and placement are included in resume bindings;
old RTC completions cannot be reused as serial results.

`scripts/run_pi05_native_sync_eval.py` separately schedules the unchanged native
RoboDojo Pi05 batch client. It retains native layout indices and task budgets,
selecting a frozen partition through the native resume exclusion mechanism.
Exclusions made for partition selection are not instability or failed episodes.
The native batch adapter uses one shared model and sequential per-environment
forwards, unlike the independent services used by the asynchronous path.

## Validation

Focused tests include real WebSocket transport and existing ManiMux worker
processes connected to two mock policy services. While one service waits for its
inference result, the other environment applies its action and completes, and the
simulator clock keeps advancing. Tests also cover collective reset, single physical
step, independent stream payloads, catch-up/dropout sampling, terminal results,
multi-batch cleanup, ownership, reset failures, timeout, CLI checks and artifacts.

```bash
.venv/bin/python -m unittest \
  tests.test_parallel_simulation tests.test_async_runtime tests.test_async_server \
  tests.test_canonical_robodojo tests.test_manimux_benchmark
PYTHONPATH=manimux .venv/bin/python -m unittest discover \
  -s manimux/tests/unit -p test_asyncsim_runtime.py
```

This validates orchestration and interfaces, not real model forward, Isaac rendering
on a GPU, isolation of scene collisions, task success or performance scaling. The
real N-environment / N-model rollout has not been executed for this change.
