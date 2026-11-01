# Evaluation Handoff and Resume Repairs

These generic fixes were ported from the T4 ablation deployment on November 2,
2026. They do not enable ablation modes, choose a control chain, change physics
or scoring, or set a new default environment count in the main workspace.

## Handoff Scheduling

`env_execution_gate.py` separates queue admission from transport dispatch. The
scheduled executor uses the existing policy timeout for queued requests and
the existing handoff timeout once dispatch begins. Both phases are bounded;
duplicate dispatch cannot extend the active send deadline.

`backend_connector.py` and `scheduled_manimux_executor.py` deliver dispatch and
forwarded acknowledgements from the backend IO owner over the group-owner
connection. Another environment's observation RPC or delayed driver polling
does not hold up the acknowledgement. Cleanup joins the connector before
closing its connection.

`protocol.py`, `server.py` and `scheduled_runtime.py` provide bounded group
handoff operations and check session ownership, environment, episode,
generation and request identity. `runtime.py` records command receipt time.
`multi_scene_stepper.py` checks deadlines at the tick boundary, allowing an ACK
received during a slow peer render to be serviced before expiry. No catch-up
physics is introduced. Health exposes gate phase, deadline and failure reason.

## Environment Counts

`run_robodojo_async_server.py` forwards an explicit `--clutter-env-limit` into
`build_robodojo_config`. The override is applied before RoboDojo resolves the
random-task environment count and seed vector. Omitting it preserves the native
cap. The T4 OpenWAM three-env exception is campaign configuration, not a global
default introduced by this patch.

## Resume Provenance

`scheduled_eval.py` accepts existing schema-1 imports and creates schema-2
imports. Repeated migration follows and validates the entire source chain;
cycles, changed hashes, mismatched layouts and unrelated semantic changes are
rejected. Original result files and manifests remain immutable.

A concurrency reduction must be explicitly declared with `from`, `to` and a
non-empty `reason`. Only matching group/batch capacities, same-device IK list
truncation, policy-server capacity and consecutive warmup sizes can change.
Checkpoint, policy, profile, control, scoring and other settings must still
match after path relocation. Stop the old writer before creating an import
and retain every referenced source root.

## Verification

The main workspace passed 83 CPU tests covering real WebSocket handoffs under
slow peer RPCs and delayed polling, three-env batching, owner/generation
rejection, stepper timing, server lifecycle, atomic actions and chained imports.
Three random-task configuration tests passed in the existing RoboDojo Python
environment with CUDA hidden. These tests do not establish GPU rollout or
memory acceptance for any model/task combination.

Production changes are limited to generic scheduling/transport/resume
interfaces and the parameter forwarding entry point. No RoboDojo, XPolicyLab,
checkpoint, experiment artifact or unrelated workspace document was changed.
