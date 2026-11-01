"""Group lifecycle and scene routing on the same single simulator owner loop."""

import time

from async_benchmark.scheduled_robodojo_runtime import ScheduledRoboDojoRuntime
from async_runtime.env_execution_gate import GateState, RequestIdentity
from async_server.runtime import EpisodeMismatchError, SimulatorLoop, SimulatorLoopError


class ScheduledSimulatorLoop(SimulatorLoop):
    RUNTIME_TYPE = ScheduledRoboDojoRuntime
    supports_env_routing = True

    def __init__(self, *args, rebuild_on_group=False, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(rebuild_on_group, bool):
            raise TypeError("rebuild_on_group must be a boolean")
        if rebuild_on_group and self._runtime_factory is None:
            raise ValueError("rebuild_on_group requires a runtime factory")
        if self.rebuild_on_reset:
            raise ValueError("scheduled mode rebuilds at group boundaries only")
        self.rebuild_on_group = rebuild_on_group
        self._group_generation = 0
        self._bindings = {}
        self._group_owner = None

    def _episode_lifecycle(self):
        return {
            **super()._episode_lifecycle(),
            "execution": "rebuild_stage_per_group_v1" if self.rebuild_on_group else "reuse_runtime",
            "group_generation": self._group_generation,
        }

    def _dispatch(self, operation, payload):
        group = self.runtime
        env_index = payload.pop("env_index", 0)
        session_id = payload.pop("owner_session", None)
        if isinstance(env_index, bool) or not isinstance(env_index, int) or not 0 <= env_index < group.num_envs:
            raise ValueError("env_index is outside this group")
        if operation == "session_disconnect":
            if self._group_owner == session_id:
                self._group_owner = None
            for i, owner in tuple(self._bindings.items()):
                if owner == session_id:
                    if payload.get("expected_generation") == group.contexts[i].generation:
                        group.contexts[i].gate.stop("session_disconnected")
                    self._bindings.pop(i)
            return {"released": True}
        if operation in {"group_handoff_dispatch", "group_handoff_forwarded"}:
            if not session_id or session_id != self._group_owner:
                raise ValueError("group handoff requires the group owner")
            members = payload.get("members")
            if not isinstance(members, list) or not members or len(members) > group.num_envs:
                raise ValueError("group handoff requires a bounded member list")
            identities = [RequestIdentity(**member) for member in members]
            if len({i.env_index for i in identities}) != len(identities):
                raise ValueError("duplicate group handoff environment")
            for identity in identities:
                if identity.env_index not in self._bindings:
                    raise ValueError("group handoff environment is not bound")
                if not group.contexts[identity.env_index].gate.matches(identity):
                    raise EpisodeMismatchError("group handoff belongs to a previous episode/generation")
            now = group.stepper.wall_clock()
            received = now if self._command_received_wall is None else self._command_received_wall
            accepted = []
            for identity in identities:
                gate = group.contexts[identity.env_index].gate
                if operation == "group_handoff_dispatch":
                    accepted.append(gate.dispatch(identity, now))
                else:
                    accepted.append(not gate.queued and gate.forwarded(identity, received))
            return {"accepted": accepted}
        if operation in {"group_prepare", "group_start"}:
            if self._rebuild_error is not None:
                raise SimulatorLoopError("stage rebuild failed; restart the simulator process")
            if not session_id:
                raise ValueError("group operation requires a session owner")
            if self._group_owner is not None and self._group_owner != session_id:
                raise ValueError("group lifecycle is owned by another session")
            if operation == "group_prepare":
                metadata = {name: payload.get(name) for name in (
                    "episode_ids", "recording_directories", "active_envs",
                )}
                # Reject an early/invalid request without destroying current bindings.
                group.validate_prepare(payload["seeds"], **metadata)
                self._group_owner = session_id
                self._bindings.clear()
                try:
                    if self.rebuild_on_group and self._group_generation:
                        self._rebuild_runtime()
                        group = self.runtime
                    self._group_generation += 1
                    self._reset_attempts += 1
                    if metadata["episode_ids"] is None:
                        metadata["episode_ids"] = [None] * group.num_envs
                    metadata["episode_ids"] = [value or f"group-{self._group_generation:06d}-env-{i}"
                                               for i, value in enumerate(metadata["episode_ids"])]
                    result = group.prepare(payload["seeds"], generation=self._group_generation, **metadata)
                except Exception as exc:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    self.runtime.started = False
                    for context in self.runtime.contexts:
                        context.gate.stop("group_prepare_failed", failed=True)
                    raise
                self._last_error = None
                return result
            self._group_owner = session_id
            if set(self._bindings) != set(group.active_envs):
                raise ValueError("bind one session per active environment before group_start")
            return group.start()
        if operation == "health" and not group.contexts:
            result = {
                "ready": self._last_error is None,
                "last_error": self._last_error,
                "episode_lifecycle": self._episode_lifecycle(),
                "loop_running": True,
                "num_envs": group.num_envs,
                "topology": "multi_physics_scene",
                "group_prepared": False,
                "capabilities": ["group_lifecycle_v1", "env_handoff_v1"],
                "registered_streams": [],
                "handoff_timeout_s": getattr(group, "handoff_timeout_s", 10.0),
            }
            if getattr(group, "profile", None) is not None:
                from async_benchmark.result_schema import profile_sha256

                result["profile_sha256"] = profile_sha256(group.profile)
            return result
        if not group.contexts:
            raise RuntimeError("group_prepare must create the environments first")
        context = group.contexts[env_index]
        runtime = context.runtime
        if operation == "env_bind":
            if env_index not in group.active_envs:
                raise ValueError("environment is an inactive trial slot")
            if group.started:
                raise ValueError("environments must bind before starting the group")
            if not session_id or self._bindings.get(env_index, session_id) != session_id:
                raise ValueError("environment is owned by another session")
            if session_id in self._bindings.values() and self._bindings.get(env_index) != session_id:
                raise ValueError("a session may bind only one environment")
            self._ensure_episode(payload.get("expected_episode"), runtime)
            generation = payload.get("expected_generation")
            if isinstance(generation, bool) or not isinstance(generation, int) or generation != context.generation:
                raise EpisodeMismatchError("environment generation does not match")
            self._bindings[env_index] = session_id
            return {**runtime.info().to_dict(), "env_index": env_index, "generation": context.generation}
        if operation != "health":
            if self._bindings.get(env_index) != session_id:
                raise ValueError("session does not own this environment")
            if payload.pop("expected_generation", None) != context.generation:
                raise EpisodeMismatchError("session belongs to a previous group generation")
            self._ensure_episode(payload.get("expected_episode"), runtime)
        if operation == "reset":
            raise ValueError("scheduled mode only supports group_prepare, not individual resets")
        if operation.startswith("handoff_"):
            identity = RequestIdentity(
                env_index, runtime.episode_id, context.generation, payload["inference_request_id"]
            )
            now = self.runtime.stepper.wall_clock()
            if operation == "handoff_begin":
                if runtime._prepared_tick is not None:
                    raise RuntimeError("handoff attempted during physics fetch")
                if payload.get("streams"):
                    snapshot = runtime.read_snapshot(payload["streams"])
                    if any(item["packet"] is None for item in snapshot["packets"].values()):
                        raise RuntimeError("handoff requires visible observations")
                else:
                    snapshot = None
                context.gate.begin(identity, now, queue_timeout_s=payload.get("queue_timeout_s"))
                return {"queued": True, "forwarded": False, "snapshot": snapshot}
            if operation == "handoff_forwarded":
                received = now if self._command_received_wall is None else self._command_received_wall
                return {"resumed": context.gate.forwarded(identity, received)}
            if operation == "handoff_fail":
                return {"failed": context.gate.fail(identity, payload["reason"])}
            raise ValueError("unknown handoff operation")
        if operation == "safe_hold":
            context.gate.stop("session_closed")
            return runtime.info().to_dict()
        result = self._dispatch_episode(runtime, operation, payload)
        if operation == "health":
            result.update(
                num_envs=group.num_envs,
                topology="multi_physics_scene",
                group_prepared=True,
                capabilities=["group_lifecycle_v1", "env_handoff_v1"],
                env_index=env_index,
                generation=context.generation,
                physics_step_id=context.physics_step_id,
                gate=context.gate.state.value,
            )
            result["handoff_timeout_s"] = context.gate.handoff_timeout_s
            result["handoff"] = {"phase": "queued" if context.gate.queued else context.gate.state.value,
                                 "deadline_wall": context.gate.deadline, "reason": context.gate.reason}
            result["ready"] = self._last_error is None and context.error is None and context.gate.reason != "handoff_timeout"
            gate_error = context.gate.reason if context.gate.state == GateState.FAILED else None
            result["ready"] = result["ready"] and gate_error is None
            result["last_error"] = context.error or gate_error or self._last_error
            if getattr(group, "profile", None) is not None:
                from async_benchmark.result_schema import profile_sha256

                result["profile_sha256"] = profile_sha256(group.profile)
        if operation in {"get_metrics", "get_result"}:
            result.update(
                env_index=env_index,
                generation=context.generation,
                physics_step_id=context.physics_step_id,
                gate=context.gate.state.value,
                scene_error=context.error,
            )
        return result

    def _should_tick(self):
        return self._rebuild_error is None and self.runtime.started and any(
            c.gate.state in {GateState.RUNNABLE, GateState.HANDOFF} for c in self.runtime.contexts
        )

    def _tick_once(self):
        self.runtime.tick()
        delay = self.runtime.stepper.sleep_duration()
        if delay:
            time.sleep(delay)
