"""Drive independent ManiMux sessions and one shared batch backend connection."""

from collections import deque
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
import time
from types import SimpleNamespace

from async_benchmark.backend_connector import BackendConnector
from async_runtime.env_execution_gate import EnvExecutionGate, RequestIdentity
from async_runtime.env_request_scheduler import EnvRequest, EnvRequestScheduler


@dataclass(frozen=True, slots=True)
class EnvBinding:
    env_index: int
    episode_id: str
    generation: int
    seed: int


def _limit_cleanup_timeout(client):
    """Do not reuse a long initialization budget for best-effort close RPCs."""
    client.timeout_s = min(client.timeout_s, 5.0)


class EnvBoundClient:
    """Keep real routing in envelopes and give existing robot/sensors slot zero."""

    def __init__(self, client, binding: EnvBinding):
        self.client, self.binding = client, binding
        self.episode_id = binding.episode_id
        self.streams = []
        self._closed = False

    def connect(self):
        self.client.connect()

    def request(self, operation, payload=None):
        values = dict(payload or {})
        identity = {
            "env_index": self.binding.env_index,
            "episode_id": self.binding.episode_id,
            "generation": self.binding.generation,
        }
        for key, value in identity.items():
            if key in values and values[key] != value:
                raise ValueError(f"cannot override bound {key}")
            values[key] = value
        return self.client.request(operation, values)

    def reset(self, *, seed=None, recording_directory=None):
        if seed is not None and seed != self.binding.seed:
            raise ValueError("logical reset cannot change group layout seed")
        return self.request("env_bind")

    def subscribe(self, streams):
        self.streams = list(streams)
        return self.request("subscribe", {"streams": self.streams})

    def read_snapshot(self, streams):
        snapshot = self.request("read_snapshot", {"streams": streams})
        if snapshot["episode_id"] != self.binding.episode_id:
            raise ValueError("snapshot belongs to another environment episode")
        for entry in snapshot["packets"].values():
            packet = entry["packet"]
            if packet is not None:
                payload = packet["payload"]
                index = self.binding.env_index
                if not isinstance(payload, dict) or not any(key in payload for key in (index, str(index))):
                    raise ValueError("stream payload does not contain its bound env")
                packet["payload"] = {0: payload[index] if index in payload else payload[str(index)]}
        snapshot.update(env_index=self.binding.env_index, generation=self.binding.generation)
        return snapshot

    def health(self):
        return self.request("health")

    def submit_command(self, command):
        return self.request("submit_command", {"command": command})

    def result(self):
        return self.request("get_result")

    def metrics(self):
        return self.request("get_metrics")

    def close(self):
        if not self._closed:
            self._closed = True
            _limit_cleanup_timeout(self.client)
            try:
                self.request("close")
            finally:
                self.client.close()


class RemoteHandoffGate(EnvExecutionGate):
    def __init__(self, client, *, timeout_s, queue_timeout_s=None):
        super().__init__(client.binding.env_index, handoff_timeout_s=timeout_s)
        self.client = client
        self.queue_timeout_s = queue_timeout_s
        self.reset(client.binding.episode_id, client.binding.generation)

    def begin(self, identity, wall_now):
        if not self.matches(identity):
            raise ValueError("stale request identity")
        self.client.request("handoff_begin", {
            "inference_request_id": identity.request_id, "queue_timeout_s": self.queue_timeout_s,
        })
        return super().begin(identity, wall_now, queue_timeout_s=self.queue_timeout_s)

    def forwarded(self, identity, wall_now):
        if self.pending != identity:
            return False
        if self.queue_timeout_s is not None:
            # The connector already delivered the group ACK on its own wire.
            return super().forwarded(identity, wall_now)
        try:
            ack = self.client.request("handoff_forwarded", {"inference_request_id": identity.request_id})
        except Exception as exc:
            self.stop(str(exc), failed=True)
            return False
        if not ack.get("resumed"):
            self.stop("handoff_not_resumed", failed=True)
            return False
        return super().forwarded(identity, wall_now)

    def stop(self, reason, *, failed=False):
        if failed and self.pending is not None:
            try:
                self.client.request("handoff_fail", {"inference_request_id": self.pending.request_id, "reason": reason})
            except Exception:
                pass
        super().stop(reason, failed=failed)


class ScheduledPolicyWorker:
    """One session's request/response mailbox, without a model process."""

    def __init__(self, binding, scheduler, capabilities):
        self.binding, self.scheduler, self.capabilities = binding, scheduler, capabilities
        self.is_alive = False
        self._responses = deque()
        self._requests = {}

    def start(self):
        self.is_alive = True

    def submit_latest(self, request):
        if not self.is_alive:
            raise RuntimeError("logical policy worker is closed")
        identity = RequestIdentity(
            self.binding.env_index,
            self.binding.episode_id,
            self.binding.generation,
            f"{request.session_id}:{request.request_seq}",
        )
        prepared = deepcopy(request)
        self.scheduler.enqueue(EnvRequest(identity, prepared, time.monotonic()))
        self._requests[identity] = (prepared, time.monotonic_ns())

    def on_response(self, identity, action, finished_ns):
        from manimux.types import InferenceResponse

        context = self._requests.pop(identity, None)
        if context is None:
            return
        request, started_ns = context
        self._responses.append(
            InferenceResponse(
                session_id=request.session_id,
                request_seq=request.request_seq,
                finished_time_ns=finished_ns,
                inference_ms=max(0.0, (finished_ns - started_ns) / 1e6),
                raw_action=action,
                observation_time_ns=request.observation_time_ns,
                deadline_ns=request.deadline_ns,
            )
        )

    def poll(self):
        return self._responses.popleft() if self._responses else None

    def close(self):
        self.is_alive = False
        self._requests.clear()


class ScheduledManiMuxExecutor:
    def __init__(
        self,
        config,
        *,
        endpoint,
        connector_factory,
        max_batch_size=8,
        max_wait_s=0.002,
        handoff_timeout_s=10.0,
        request_timeout_s=900.0,
        ik_devices=None,
        expected_profile_sha256=None,
    ):
        if not config["run"].get("simulation_time_timeline"):
            raise ValueError("scheduled control requires simulation_time_timeline=true")
        self.config = deepcopy(config)
        self.endpoint, self.connector_factory = endpoint, connector_factory
        self.max_batch_size, self.max_wait_s = max_batch_size, max_wait_s
        self.handoff_timeout_s, self.request_timeout_s = handoff_timeout_s, request_timeout_s
        self.ik_devices = ik_devices
        self.expected_profile_sha256 = expected_profile_sha256

    def run_group(self, seeds, *, directories=None, timeout_s=3600.0, on_complete=None, active_envs=None):
        from manimux.embodiments.asyncsim import AsyncSimClient
        from manimux.runtime.asyncsim import AsyncSimRuntime

        seeds = tuple(seeds)
        if not seeds:
            raise ValueError("fixed trial group cannot be empty")
        coordinator = AsyncSimClient(self.endpoint, timeout_s=self.request_timeout_s)
        connector: BackendConnector = self.connector_factory()
        sessions, clients, workers, handles = {}, {}, {}, []
        results = {}
        try:
            connector.start(timeout_s=self.request_timeout_s)
            # Verify strategy/identity before paying for simulator preparation.
            preview = AsyncSimRuntime(deepcopy(self.config), client=SimpleNamespace())
            preview._check_capabilities(SimpleNamespace(capabilities=connector.capabilities))
            coordinator.connect()
            health = coordinator.health()
            if health.get("topology") != "multi_physics_scene" or health.get("num_envs") != len(seeds):
                raise ValueError("simulator topology/group size does not match the evaluation")
            if (
                self.expected_profile_sha256 is not None
                and health.get("profile_sha256") != self.expected_profile_sha256
            ):
                raise ValueError("simulator profile does not match the scheduled evaluation profile")
            if health.get("handoff_timeout_s") != self.handoff_timeout_s:
                raise ValueError("simulator handoff timeout does not match the evaluator")
            prepared = coordinator.request(
                "group_prepare",
                {"seeds": list(seeds), "recording_directories": directories, "active_envs": active_envs},
            )
            members = prepared["environments"]
            if len(members) != len(seeds):
                raise ValueError("fixed group size does not match prepared environments")
            for member in members:
                i = member["env_index"]
                if member.get("skipped_layout") is not None:
                    if member.get("active", True):
                        raise ValueError("a rejected layout cannot be active")
                    results[i] = {"skipped_layout": dict(member["skipped_layout"]),
                                  "layout_sha256": member["layout_sha256"], "env_index": i}
                if not member.get("active", True):
                    continue
                binding = EnvBinding(i, member["episode_id"], member["generation"], seeds[i])
                client = EnvBoundClient(AsyncSimClient(self.endpoint, timeout_s=self.request_timeout_s), binding)
                clients[i] = client
                handles.append(
                    SimpleNamespace(env_index=i, gate=RemoteHandoffGate(
                        client, timeout_s=self.handoff_timeout_s,
                        queue_timeout_s=float(self.config["policy"]["timeout_s"]),
                    ))
                )
            if not handles:
                return results
            scheduler = EnvRequestScheduler(handles, max_batch_size=self.max_batch_size, max_wait_s=self.max_wait_s)
            def handoff(batch, operation):
                members = [dict(env_index=m.identity.env_index, episode_id=m.identity.episode_id,
                                generation=m.identity.generation, request_id=m.identity.request_id)
                           for m in batch.members]
                reply = coordinator.request(operation, {"members": members})
                if reply.get("accepted") != [True] * len(members):
                    raise RuntimeError(f"{operation} rejected a batch member: {reply}")

            # Only this IO owner uses the coordinator connection during rollout.
            # ACK delivery must not wait for session.advance()/observation RPCs.
            connector.before_infer = lambda batch: handoff(batch, "group_handoff_dispatch")
            connector.on_forwarded = lambda batch: handoff(batch, "group_handoff_forwarded")
            for handle in handles:
                i = handle.env_index
                worker = ScheduledPolicyWorker(clients[i].binding, scheduler, connector.capabilities)
                workers[i] = worker
                config = deepcopy(self.config)
                config["robot"]["options"]["env_index"] = 0
                runtime = AsyncSimRuntime(config, client=clients[i], worker=worker)
                controller = runtime.command_controller
                if controller is not None and hasattr(controller, "bind_identity"):
                    if directories is None:
                        raise ValueError("scheduled motor IK requires per-env recording directories")
                    device = None if self.ik_devices is None else self.ik_devices[i]
                    controller.bind_identity(
                        i, clients[i].binding.episode_id, clients[i].binding.generation, cuda_visible_devices=device
                    )
                session = runtime.create_session(
                    seed=seeds[i],
                    recording_directory=None if directories is None else directories[i],
                    timeout_s=timeout_s,
                )
                sessions[i] = session
                session.advance()
            coordinator.request("group_start")
            started = time.monotonic()
            while any(not session.finished for session in sessions.values()):
                if time.monotonic() - started > timeout_s:
                    raise TimeoutError("scheduled group exceeded wall time limit")
                while (event := connector.poll()) is not None:
                    if event.kind == "forwarded":
                        scheduler.mark_forwarded(event.batch_id, event.wall_time)
                    elif event.kind == "result":
                        for identity, action in scheduler.resolve(event.batch_id, event.payload).items():
                            workers[identity.env_index].on_response(identity, action, round(event.wall_time * 1e9))
                    else:
                        scheduler.fail(event.batch_id, str(event.payload))
                scheduler.expire(time.monotonic())
                for handle in handles:
                    i = handle.env_index
                    session = sessions[i]
                    if session.finished:
                        continue
                    try:
                        if handle.gate.reason is not None:
                            raise RuntimeError(handle.gate.reason)
                        if not session.advance():
                            results[i] = session.result
                            if on_complete is not None:
                                on_complete(i, session.result)
                    except Exception as exc:
                        results[i] = {"error": f"{type(exc).__name__}: {exc}", "env_index": i}
                        session.close()
                        clients[i].close()
                batch = scheduler.take_batch(time.monotonic())
                if batch is not None:
                    try:
                        connector.submit(batch)
                    except Exception as exc:
                        scheduler.fail(batch.batch_id, str(exc))
                time.sleep(0.001)
            return results
        finally:
            _limit_cleanup_timeout(coordinator)
            for client in clients.values():
                _limit_cleanup_timeout(client.client)
            with ExitStack() as cleanup:
                cleanup.callback(coordinator.close)
                for client in clients.values():
                    cleanup.callback(client.close)
                for session in sessions.values():
                    cleanup.callback(session.close)
                cleanup.callback(connector.close, timeout_s=self.request_timeout_s)


def xpolicylab_connector_factory(policy_config, group_id, *, capacity=8):
    """Reuse existing codec/sampling validation; never load model weights here."""
    from manimux.policies.xpolicylab.client import XPolicyLabWsPolicyModel
    from manimux.runtime.batch_action_adapter import BatchActionAdapter, BatchRpcClient

    if policy_config["worker"] != "xpolicylab_ws":
        raise ValueError("scheduled batch connector currently requires the generic xpolicylab_ws worker")
    config = deepcopy(policy_config)

    def create_adapter():
        template = XPolicyLabWsPolicyModel(config)
        client = BatchRpcClient(
            url=template._url,
            evaluation_id=group_id,
            trial_id=group_id,
            connect_timeout_s=template._connect_timeout_s,
            request_timeout_s=template._request_timeout_s,
        )
        codecs = {}

        def codec_for(identity, request):
            key = (identity.env_index, identity.episode_id, identity.generation, request.session_id)
            if key not in codecs:
                codec = XPolicyLabWsPolicyModel(config)
                codec._client, codec._session_id = client, request.session_id
                codecs[key] = codec
            return codecs[key]

        def encode(identity, request):
            codec = codec_for(identity, request)
            sampling_request = getattr(request, "sampling_request", None) or request
            return codec._encode_observation(request), codec._sampling(sampling_request)

        def decode(identity, request, action):
            codec = codec_for(identity, request)
            return codec._decode_wire(action)

        return BatchActionAdapter(client, encode_request=encode, decode_action=decode)

    return lambda: BackendConnector(create_adapter, capacity=capacity)
