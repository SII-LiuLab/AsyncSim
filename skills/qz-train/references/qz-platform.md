# QZ Training Platform

Contents: resource inventory, dataset binding, transport, API handling,
workspace moves, and receipts. Bindings below were used in October 2026;
verify current access and resource specifications before reuse.

## Resource Inventory

| Resource | Known Binding |
| --- | --- |
| Project | `embodied-world-model` / `project-7e1061b9-ba1f-4cea-a850-9e0ec009aff9` |
| Distributed-training workspace | `ws-9dcc0e1f-80a4-4af2-bc2f-0e352e7b17e6` |
| Distributed H200 group | `lcg-5db9d11b-52f2-4737-9267-108f1ac4596d` |
| Distributed 4-H200 quota | `8a53ac21-299a-4dee-85e9-9c04a544cf8d` |
| Distributed 8-H200 quota | `7166bd2e-6cbe-4bd9-be38-762d11003e7f` |
| World-model specialty workspace | `ws-2338d5b1-fe44-450f-90c6-35cc0cf03a9f` |
| World-model H200 group | `lcg-66732043-4b17-46ba-b0d0-dc5cd90b7caf` |
| World-model 8-H200 quota | `8af4fa47-662a-4050-a4db-ad7990fa67db` |
| Training image used | `docker.sii.shaipower.online/inspire-studio/pytorch:25.06-py3` |
| Shared user base | `/inspire/hdd3/project/agent-driven-world-model/ky26325` |
| Authenticated local CLI | `/home/jw/.local/bin/qz` |

Observed requests paired four H200s with 80 CPUs / 900 GiB RAM, and eight
with 160 CPUs / 1800 GiB RAM; both requested 64 GiB SHM. These are verified
quota examples, not minimum resource requirements. Query resource prices
for the selected workspace/project/group/priority rather than transplanting
another workspace's quota ID.

The world-model group was labelled CUDA 13.2 and distributed CUDA 12.8.
A label or `nvidia-smi` CUDA version does not establish the installed Torch
toolkit or exact host driver. Record actual node, driver, Torch/CUDA/JAX
versions and a real device computation when checking compatibility. Changing
the container image does not change the host kernel driver.

## Dataset Binding

Include this in job creation, including preparation/download jobs:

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

The metadata path contains `huggingface`; that is not a new download source
selection. The actual read-only mount is `/inspire/dataset/robodojo/v1`:

- Native HDF5: `data/RoboDojo/<task>/arx_x5/data/episode_*.hdf5`.
- Pi0.5 LeRobot v3 video data: `data/RoboDojo_lerobot_v30_video`.

Inspect the actual mount with `findmnt -J -T` and `os.statvfs(...).f_flag &
os.ST_RDONLY`; directory existence alone is insufficient. Check the returned
API binding too. The Oct 2026 arx_x5 simulation corpus held 35 tasks / 3500
episodes, not the benchmark's full 54-task evaluation inventory. Recount
from the selected format/embodiment/version instead of hardcoding this
count as a universal RoboDojo property.

Keep conversions under the shared user's `datasets/`, and original weights
under `checkpoints/pretrained/`. Avoid putting raw training data inside an
XR1 run directory. Generate normalization files, indexes, mmap caches and
training outputs outside the read-only mount.

The mounted corpus was compared with a pinned ModelScope inventory, sizes,
and sampled content hashes. A pinned revision is not automatically latest;
requery ModelScope revisions/commit history for freshness requests. An update
timestamp may concern documentation or checkpoint assets rather than data.
Do not describe sampled verification as an exhaustive content-hash proof.

## Asset Downloads

Inspect existing mounted/shared assets before downloading anything. If the
required assets are absent, prefer the model's supported download/weight
conversion tools with pinned revisions and a manifest. For a verified
ModelScope mirror, resumable tools such as `aria2c` were useful for large
files; verify final length/hash before publishing a ready marker. A partial
file's existence or apparent full size is not completion proof.

When the user requests separate preparation jobs per model, preserve that
separation. Concurrent jobs can still compete for storage or shared network
egress; separate instances do not guarantee independent download bandwidth.
Use CPU preparation resources when feasible rather than leaving training
GPUs idle during downloads. Respect data-only or download-only instructions.

Run long downloads in an owned background process or platform job with logs,
resume state, a recorded identity and completion evidence. Estimate ETA from
observed byte growth/rate and report a rough range; do not repeatedly poll
when the user asked to leave it running. Check downloader retry/deadline,
notebook/job wall-time, and allocation/reclamation limits independently.
Disabling a downloader's total deadline does not make its platform job
unlimited. The training examples used a seven-day wall-time; inspect current
API support before changing limits, and retain resumability across expiry.

## Submission and Access

The web `train.CreateJobConsole` route preserved `dataset_info` in the
training deployments. A simplified `CreateJob` route previously dropped it.
Inspect the current API schema and returned binding; a dry run or CLI exit
zero is not proof that the dataset is attached.

For resource lookup, the verified action was
`resource-price.GetLogicComputeGroupResourceSpecPrices` with workspace,
project, compute group, task priority, and
`schedule_config_type=SCHEDULE_CONFIG_TYPE_TRAIN`.

`hpc.CreateJob` previously rejected `dataset_info`; a CPU workspace's
`train.CreateJob` lacked `predef_train_spec`. An independent CPU notebook
with the mount was used for preparation instead. Report that distinction
honestly; do not silently omit a dataset or allocate an unrequested GPU
notebook as a transport workaround.

Use existing authenticated CLI/browser access. Do not record tokens, private
keys, signed notebook URLs, or raw login responses. If login is unavailable,
report the missing authentication rather than fabricating a session.

Existing owned CPU notebooks can inspect shared files and stage source with
temporary kernels. Verify notebook identity, project and mount first. Clean
up the temporary kernel, not the notebook itself. A 1-CPU/4-GB notebook was
too small for the Pi0.5 eight-worker test; a 4-CPU/16-GB notebook passed.
Run long training as a platform job, not inside a disposable transport kernel.

Network settings differ between control calls, downloads and notebook
WebSockets. Remove proxy variables only from a child process when required,
not from the user's global environment. A campus CONNECT tunnel used in this
deployment closed after about 120 seconds idle; long notebook operations
must emit heartbeats (15 seconds was sufficient) and have bounded waits.

## API Results and Idempotency

- Parse JSON and inspect `ResponseMetadata.Error` as well as transport status.
  Some successful `StopJob` responses omit `Result`; confirm the job's
  terminal state instead of assuming an empty result means failure.
- Verify `priority_name` in `GetJob`; observed responses reported
  `task_priority: 0` even when the actual priority was 4 or 10.
- `ListJobs` needed the relevant `workspace_id` in this deployment. Include
  project/ownership filters and paginate. Search both relevant workspaces
  when a canonical receipt appears stale; inspect command/root and job
  ownership before treating a console copy as a replacement.
- Save the exact request before create and the returned ID immediately.
  After a timeout, search for the exact intended name/command/owner before
  retrying. Multiple matches require reconciliation, not another create.
- Save returned workspace, quota, GPUs, priority, dataset and command.
  Revalidate them with `GetJob`; success in the console transport is not
  enough. Paginate logs/events and normalize timestamps for comparisons.

## Workspace Moves and Competing Queues

For an authorized move, update workspace, group, quota and compatible runtime
attributes together. Revalidate the destination's resource specification.
If replacing a queued job, confirm no allocation/training, stop only that
job, wait for terminal state and check for output writers before resubmitting.
An unchanged, never-started immutable source root can be reused after its
predecessor stops; a changed source or an already-started output needs a
separate deployment or an explicit validated resume strategy.

Queue racing is a separate authorization from moving one job. Use separate
candidate roots and an atomic shared winner claim when authorized. Define
readiness checks and the exact baseline/loser IDs. A stale winner marker or
a console-copied command can invalidate assumptions; inspect actual state.
Do not claim automatic cleanup unless a persistent coordinator was started
and verified, and do not alter its unrelated jobs during a model-only task.

## Receipts and Existing Helpers

Keep one canonical current receipt per model plus immutable predecessor and
create/stop evidence. Record source/config/checkpoint provenance, command,
workspace/group/quota, dataset, resources, units and remote output root.
Update aggregate reports under a lock, preserving other models' entries.
Prevent legacy submitters from overwriting a new native-entrypoint receipt.

These repo-relative, gitignored artifacts may exist in this workspace; read
them before use, and do not assume they are installed or current:

- `async_eval_result/pi05_training_qz_20261016_h200/console_submit.py`:
  authenticated console transport and canonical-path helpers.
- `async_eval_result/native_training_qz_20261017/`: native launch recipes,
  request/response evidence, entrypoint tests, and XR1 workspace migration.
- `async_eval_result/pretrained_training_qz_20261016/`: asset preparation,
  readiness reports, and the old OpenWAM queue coordinator.
- `async_eval_result/openwam_official_audit_20261017/`: read-only audit evidence.

Dated job IDs and receipt statuses are historical evidence, not durable skill
configuration. Query live state before acting on them.
