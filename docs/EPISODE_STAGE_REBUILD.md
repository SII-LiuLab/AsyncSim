# Episode Stage Lifecycle

The single-environment RoboDojo server enables `rebuild_on_reset=True`.
The first reset uses the startup runtime. Every subsequent reset, including a
retry after a failed layout reset, closes the old environment using RoboDojo's
native stage teardown, collects unreachable simulator/IK objects, and creates
a new environment and complete runtime bundle on the simulator owner thread.

Kit, the WebSocket service and the external policy service remain alive.
Cameras, sensor caches, robot handles, task adapters and command adapters belong
to the new bundle. Native settling during reset is retained; the scored episode
clock restarts at zero. No RoboDojo source, action interpolation, observation
alignment or inference-pause policy is changed by this feature.

A closed runtime releases callbacks and buffered observations and rejects reset.
Automatically generated episode IDs remain unique across runtime generations.
Health and metrics expose `episode_lifecycle` with execution marker
`rebuild_stage_per_episode_v1`, generation and attempted reset count.
A teardown or factory failure disables stepping and requires process restart.
AsyncSim verifies the native teardown postconditions: a different, live USD
stage, no remaining SimulationContext singleton, and a stopped timeline. Native
RoboDojo logs and suppresses some shutdown failures, so returning from its close
method alone is not accepted as proof. Verified transitions are logged as
`robodojo_stage_teardown_verified` for real-rollout audits.

The generic loop defaults to reusing its runtime. The scheduled multi-environment
launcher uses `rebuild_on_group=True` instead of per-environment rebuilding.
`group_prepare` first validates that the previous group has stopped, that no
handoff or physics fetch remains pending, and that the new metadata is valid.
It then closes the old group and stage once, collects stage-bound resources,
and constructs the entire group again before binding new sessions.

The simulator loop owns a monotonically increasing group generation, including
failed initialization attempts. New contexts receive this generation instead
of restarting at one. Old bindings are removed and delayed commands cannot
address the new group. Health and metrics identify this mode as
`rebuild_stage_per_group_v1`. A failed close/factory requires a process restart;
a failed layout initialization can be retried using another clean stage.

An individual finished environment waits for its peers. No replacement layout
is inserted mid-group, and no individual reset closes a shared stage. Native
RoboDojo source and within-episode control semantics are unchanged.

CPU regression coverage is in `tests/test_episode_stage_rebuild.py`. It verifies
teardown/construction order, owner-thread execution, stale-session rejection,
fresh adapters and sensor cache, collection of cyclic resources, and failure
handling. `tests/test_group_stage_rebuild.py` covers group boundaries, resource
collection and stale-generation rejection. Real Isaac camera and planner
behavior still requires GPU rollout.

The earlier unverified per-object subtree deletion experiment is not part of
this lifecycle. Multi-scene actor-construction/view-refresh hooks are retained
for initial group setup; completed groups use full stage replacement.
