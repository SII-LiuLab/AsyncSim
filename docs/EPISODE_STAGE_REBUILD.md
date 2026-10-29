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

The generic loop defaults to reusing its runtime. The primary workspace's
scheduled multi-environment launcher explicitly disables this option: rebuilding
a shared stage during one environment's reset would invalidate other scenes.

CPU regression coverage is in `tests/test_episode_stage_rebuild.py`. It verifies
teardown/construction order, owner-thread execution, stale-session rejection,
fresh adapters and sensor cache, collection of cyclic resources, and failure
handling. Real Isaac camera and planner behavior still requires GPU rollout.
