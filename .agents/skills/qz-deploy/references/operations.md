# QZ Operational Reference

Sections: workspace inventory, transport, API behavior, node/image compatibility,
packaging/submission entry points, and diagnosis/resume.

## Workspace Inventory

These are known AsyncSim resources as of 2026-10-14. Verify access, existence,
ownership, and compatibility before reuse. IDs are not credentials; access
tokens, signed notebook URLs, SSH private keys, and raw auth responses must
not be committed, copied into skills, or printed in reports.

| Resource | Known Binding |
|---|---|
| Project | `embodied-world-model` / `project-7e1061b9-ba1f-4cea-a850-9e0ec009aff9` |
| Workspace | `ws-6040202d-b785-4b37-98b0-c68d65dd52ce` |
| Compute group | `4090-2-cuda12.8` / `lcg-cd05d6f9-913c-4665-a11f-1c01a97eb954` |
| Prepared image | `docker.sii.shaipower.online/inspire-studio/pytorch25.06-py3-robodojo-eval:v2-20261010` |
| Ablation resource spec | `951e852d-7227-49b8-8611-8ff0863c5f2e` |
| That spec's observed allocation | One 48 GiB RTX 4090, 100 GiB host RAM, 10 CPUs |
| Shared project base | `/inspire/hdd3/project/agent-driven-world-model/ky26325` |
| Owned CPU transport notebook | `ac249e85-192a-4145-be2e-fe95359a49e4` |
| Local authenticated CLI | `/home/jw/.local/bin/qz` |
| Experimental worktree | `/home/jw/Documents/AsyncSim-ablation`, branch `ablation` |

Resource specs differ between deployments: do not reuse the ablation spec
blindly for multi-GPU, parallel-environment, or larger-memory work.

Under the shared base, inspect these existing resources rather than rebuilding:

- `preconfigure_20261010/activate_robodojo.sh`: prepared bootstrap; inspect its
  environment bindings before reuse.
- `official_rebuild_20261010/RoboDojo`: official installation and shared
  `Assets`, `third_party`, and `XPolicyLab` resources.
- `official_eval_20261010/{xr1,openwam}/deployment/envs/{sim,model,runtime}/bin/python`:
  separate interpreters. The controller needs its own dependencies, including
  `mink`; the sim interpreter is not a substitute for the runtime interpreter.
- `official_eval_20261010/{xr1,openwam}/manimux/checkpoints/`: existing official
  weights/processors. Resolve symlinks and verify revision/config/norm stats
  against the requested checkpoint, not merely a similar directory name.

The main worktree's optional transport helpers are
`async_eval_result/official_qz_resume_20261010/{recovery_tools,notebook_access}.py`.
That results directory is gitignored and may be absent in a clean checkout.
Use it read-only when present; otherwise use the authenticated CLI and a
supported transport. Do not assume these helpers are installed packages.

## RoboDojo v1 Dataset Mount

Include the public RoboDojo v1 dataset when creating jobs for this repository.
The following binding was verified in the user's running `test` notebook on
2026-10-16. Both `train.CreateJob` and `notebook.CreateNotebook` expose this
`dataset_info` request field:

```json
{
  "dataset_info": [
    {
      "dataset_id": "robodojo",
      "version_id": "v1",
      "path": "downloader-1/huggingface/RoboDojo-Benchmark/RoboDojo"
    }
  ]
}
```

The `path` value is platform dataset metadata, not the container mount point.
The container data root is `/inspire/dataset/robodojo/v1/data`. Verify the
returned dataset binding and the actual directory after allocation; a mount
in an existing notebook does not automatically carry into a new job. Check
the target API's schema before using a different job type; do not silently
omit the requested dataset if that API cannot attach it.

As of 2026-10-16, the CPU workspace
`ws-6e6ba362-e98e-45b2-9c5a-311998e93d65` rejected `train.CreateJob` because
`predef_train_spec` was not configured. `hpc.CreateJob` rejected `dataset_info`
as an unknown field, despite `hpc.GetJob` exposing it in responses. Do not
infer create support from a response schema or a CLI dry run. Independent CPU
notebooks support this mount and can host background preparation/download
tasks; disclose that these are notebook instances, not training/HPC jobs.

Use `data/RoboDojo` for native HDF5 consumers and the appropriate mounted
LeRobot directory for LeRobot consumers. The mount is read-only: place any
required conversions, indexes, caches, and checkpoints under
`/inspire/hdd3/project/agent-driven-world-model/ky26325`, not in the mount.
Reusing the dataset avoids another download, but does not by itself prove
that every policy's required training format or environment is ready.

## Control and Remote Transport

Prefer existing authenticated access. Do not start a new GPU notebook just to
read shared files or upload source.

The user's SSH forward was `ssh root@localhost -p 2228 -i ~/.ssh/qz`.
It may be stopped or point at a replacement container. Check reachability and
identity; an SSH failure does not establish that the QZ API or GPU is broken.
For a changed host key, first verify the intended replacement and fingerprint
through a trusted channel. Only then remove the specific obsolete known-hosts
entry. Do not disable host-key checking globally.

If SSH is unavailable, the existing CPU notebook can perform uploads,
preflight and shared-file inspection. The helper pattern is:

```python
import sys
sys.path.insert(0, "/home/jw/Documents/AsyncSim/async_eval_result/official_qz_resume_20261010")
import notebook_access as access
access.NOTEBOOK = "ac249e85-192a-4145-be2e-fe95359a49e4"
print(access.execute("print('transport_ready')", timeout=90))
```

The helper validates notebook ownership/project, obtains temporary access and
cleans up its temporary kernel. Do not stop the notebook itself. Long-running
GPU evaluations belong in training jobs, not in this temporary kernel.
An exception in remote code can discard previously captured output: persist
diagnostic JSON/logs before raising, and allow realistic preflight/upload time.

QZ control calls worked with proxy variables removed from the **child command
environment**. Do not erase the user's global proxy configuration. Downloads
can require a different network environment from the QZ API or local WebSocket
traffic. Enable HF offline mode only after verifying all required assets exist.

## API Behavior

Example read-only queries, with the target job ID substituted:

```bash
qz train GetJob --data '{"job_id":"job-ID"}'
qz train ListJobInstances --data '{"job_id":"job-ID","page_size":10,"PageNumber":1}'
qz train ListJobInstanceEvents --data '{"job_id":"job-ID","instance_name":"job-ID-worker-0"}'
qz train GetJobLog --data '{"page_num":1,"page_size":300,"filter":{"podNames":["job-ID-worker-0"]}}'
```

Parse JSON instead of grepping arbitrary stdout:

- CLI exit 0 is insufficient: check `ResponseMetadata.Error`, then the returned
  `Result`. Report authentication/authorization failures explicitly.
- Successful `StopJob` responses can omit `Result`; the old `recovery_tools.call`
  then raises `KeyError("Result")`. Inspect the response and confirm terminal
  state through `GetJob`; do not swallow unrelated `KeyError` or API failures.
- `CreateJob` uses `task_priority: 10`; observed `GetJob` responses had
  `priority_name: "10"` alongside `task_priority: 0`. Do not mistake that
  response representation for an actual priority downgrade.
- Save the request and response for every authorized create. Serialize receipt
  updates; after a timeout, reconcile existing jobs before submitting again.
- Paginate logs and inspect instance events. A truncated log excerpt is not
  evidence of no errors. Deduplicate log IDs and sort fractional timestamps
  numerically or with normalized fractional precision.
- `ListLogicComputeGroups` returned `AccessForbidden` for this account. Use
  verified existing bindings or request access; do not change projects or loop
  indefinitely on the same forbidden discovery call.

## Node and Image Compatibility

Read-only checks on the allocated QZ GPU container:

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
cat /proc/driver/nvidia/version
```

Record the node from `GetJob` / `ListJobInstances` as well. An image tag and a
compute-group name do not identify the actual host driver. The displayed CUDA
version in `nvidia-smi` describes driver capability, not the installed toolkit;
check the selected interpreter's `torch.version.cuda` and an actual allocation
for the compute path.

For the prepared Isaac Sim 5.1 image, drivers `570.124.06` and `570.195.03`
passed real rendering. Two allocations on `595.71.05` failed with
`ERROR_INCOMPATIBLE_DRIVER`, `vkCreateInstance failed`, no GPU foundation, and
then invalid/None camera buffers. This establishes a failure of the observed
image/runtime/node combination, not that all 595 drivers or all newer drivers
are inherently unsupported.

The recovery request used this scheduling hint **plus** a startup driver guard
and real camera gate; the hint alone is not a version pin:

```json
{"runtime_attributes": [{"key": "compute-stack", "values": ["cuda12.8"]}]}
```

Use `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display` for this
prepared rendering stack. Inspect actual NVIDIA JSON manifests in
`/etc/vulkan/icd.d`, `/usr/share/vulkan/icd.d`, and
`/usr/local/share/vulkan/icd.d`. Parse `ICD.library_path`, `ICD.api_version`
and `file_format_version`; set `VK_DRIVER_FILES` / `VK_ICD_FILENAMES` to a
validated manifest. Do not assume its filename or create a fake manifest.

Run a bounded probe with the sim interpreter, official AppLauncher and zero-delay
render settings. Require CUDA tensor allocation/readback and an actual RGB
frame of the expected dimensions with nonzero image variation. Allow initial
buffers to warm up, but require the explicit success marker **and** exit 0.
The ablation probe used 128x128 RGB, pixel standard deviation above 2, and a
600-second outer process timeout. Inspect its code before reusing these limits
for another scene. Do not install a driver inside a job or downgrade the host
as an incidental recovery action.

## Packaging and Submission Entry Points

Inspect the selected deployment script's current `--help` and implementation.
The ablation worktree contains `scripts/deploy_qz_ablation.py`,
`scripts/run_ablation.py`, `scripts/probe_ablation_camera.py`, and
`docs/ABLATION.md`. They are experimental branch resources, not main APIs.

Important ablation deployment arguments:

| Action / Argument | Purpose / Caveat |
|---|---|
| `package --output ...` | Committed-source archive and file-hash manifest; do not commit unrelated user changes just to satisfy packaging |
| `--base-manifest ...` | Delta archive against a verified earlier source snapshot |
| `upload --remote ... --reuse-source ...` | Create a new remote tree, reconstruct and verify all files, link existing assets |
| `--transport-dir ... --notebook ...` | Use the existing owned transport explicitly |
| `submit --model xr1` | Select XR1 explicitly; omitting the model can submit both XR1 and OpenWAM |
| `--shards-per-model 8 --shards ...` | Keep the eight-way plan but submit only selected shard indices |
| `--validated-nodes` | Request the known compute stack and run driver/camera gates |
| `status --output ...` | Query the job IDs in that receipt; not proof of episode progress |

Always set fresh output/remote paths explicitly for changed code. Never run a
default submit blindly against an old deployment. GPU `node-run` is QZ-only.
Run CPU-only plan preparation separately before submission, using the same
station, interpreter bindings, source manifest, tasks and trial ranges.

Preserve archive path prefixes when combining repositories. Git tar entries
can have PAX `path` headers that override a rewritten `TarInfo.name`; update
those consistently before extraction. Use structured archive APIs, safe path
checks, and per-file hashes. Upload large payloads in bounded chunks. Avoid
shipping weights, videos, caches or environment trees with a source update.
Retain licenses when packaging upstream code.

## Diagnose and Resume

| Evidence | Interpretation / Response |
|---|---|
| Queued / creating, no rollout logs | Inspect allocation and image-pull events; do not label it a policy failure |
| `nvidia-smi` works, Kit camera fails | Check runtime graphics exposure, host ICD and image/driver compatibility |
| OS kill, exit 137, cgroup OOM | Check host RAM limits and peak RSS; distinguish host OOM from CUDA OOM before increasing VRAM |
| Reset `unstable_layout`, runner exit 42 | Retry the same layout after owned simulator restart; do not terminate the whole shard immediately |
| Capture rejected after episode termination | Recheck health; only the expected terminal race with no simulator error is a normal end, not every RPC error |
| Running job, no completed episodes for a long time | Check current phase, sim timestamp, policy captures, pause state, RPC errors and child liveness |
| Platform reclamation / external stop | Preserve complete artifacts and replace only the affected shard within the requested job budget |
| Missing/corrupt result or audit | Leave pending; a result-looking directory alone is not a validated completion |

The tested ablation supervisor records health every 30 seconds, uses a
300-second no-progress threshold, and permits three retries. These are a
validated starting point, not universal timeouts for all models. A paused
condition can intentionally freeze physics during inference/decoding; monitor
capture/lease state and allow realistic policy latency. Preserve serial/async
semantics while diagnosing stalls.

If utilization causes reclamation, distinguish actual utilization from
initialization or download time. When authorized and memory-safe, independent
evaluation processes may share a GPU with separate outputs, ports and ownership.
Do not implement this as alternation between one process's inference and the
other's simulation, change asynchronous physics, or generate synthetic GPU load.
Validate memory/throughput on a small run before increasing parallelism.

For recovery, stop the affected writer, validate the new plan's invariant
settings and saved artifact hashes, migrate completion markers with provenance,
then submit only missing shards. Stop automatic resubmission when the same
failure persists without a new fix or after the explicit retry budget. Report
pending work instead of extending the budget indefinitely.

Maintain one canonical receipt with each current shard's job ID, predecessor,
assignment, source version, remote root and result directory. A replacement
does not erase the old failed platform job. Read **per-shard** roots when runs
span multiple deployment directories; do not count both migrated markers and
their original artifacts as independent episodes. Keep incomplete three-mode
pairs out of paired success rates and show the pending count separately.

Historical XR1 ablation receipts are in the ablation worktree under
`async_eval_result/qz_ablation_xr1_20261014_8jobs/` (canonical) and
`async_eval_result/qz_ablation_xr1_20261014_recovery/` (replacement requests and
verification). Query live state rather than repeating their dated snapshots.
