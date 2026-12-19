"""AsyncSim 请求分发和独立服务进程入口。"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, Sequence
import importlib
import math
from pathlib import Path
import signal
from typing import Any

from async_runtime.canonical_command import CanonicalCommand
from async_runtime.packet import PacketValidationError
from async_server.errors import UnstableLayoutError
from async_server.protocol import ProtocolError, Request, Response
from async_server.runtime import EpisodeMismatchError, SimulatorLoop, SimulatorLoopError
from async_server.session import ClientSession, DuplicateRequestError, SessionError, SessionManager


class AsyncSimServer:
    """校验协议并将仿真操作投递到唯一 simulator loop。"""

    def __init__(
        self, simulator: SimulatorLoop, *, request_cache_size: int = 256,
        recording_root: str | Path | None = None,
    ):
        self.simulator = simulator
        self.sessions = SessionManager(cache_size=request_cache_size)
        self.recording_root = None if recording_root is None else Path(recording_root).resolve()

    def open_session(self) -> ClientSession:
        return self.sessions.create()

    def disconnect(self, session_id: str) -> None:
        session = self.sessions.remove(session_id)
        if session is None or session.closed:
            return
        if session.episode_id is not None:
            try:
                self.simulator.call(
                    "safe_hold", expected_episode=session.episode_id, env_index=session.env_index,
                    release_owner=True, session_id=session.session_id,
                )
            except (EpisodeMismatchError, SimulatorLoopError, TimeoutError):
                pass
        session.close()

    def handle_raw(self, session_id: str, data: Mapping[str, Any]) -> Response:
        request_id = data.get("request_id", "invalid-request") if isinstance(data, Mapping) else "invalid-request"
        if not isinstance(request_id, str) or not request_id.strip():
            request_id = "invalid-request"
        try:
            request = Request.from_dict(data)
        except (ProtocolError, TypeError, ValueError) as exc:
            return self.error_response(request_id, "invalid_request", exc)
        return self.handle(session_id, request)

    def handle(self, session_id: str, request: Request) -> Response:
        try:
            session = self.sessions.get(session_id)
            cached = session.cached_response(request)
            if cached is not None:
                return cached
            payload = self._dispatch(session, request)
            response = Response(request.request_id, True, payload)
            session.remember(request, response)
            return response
        except DuplicateRequestError as exc:
            return self.error_response(request.request_id, "duplicate_request", exc)
        except EpisodeMismatchError as exc:
            return self.error_response(request.request_id, "episode_mismatch", exc)
        except KeyError as exc:
            return self.error_response(request.request_id, "unknown_stream", exc)
        except (ProtocolError, PacketValidationError, SessionError, TypeError, ValueError) as exc:
            return self.error_response(request.request_id, "invalid_request", exc)
        except TimeoutError as exc:
            return self.error_response(request.request_id, "simulator_timeout", exc)
        except SimulatorLoopError as exc:
            return self.error_response(request.request_id, "simulator_unavailable", exc)
        except UnstableLayoutError as exc:
            return self.error_response(request.request_id, "unstable_layout", exc)
        except RuntimeError as exc:
            return self.error_response(request.request_id, "runtime_error", exc)

    @staticmethod
    def error_response(request_id: str, code: str, error: Exception) -> Response:
        return Response(
            request_id,
            False,
            error={"code": code, "message": str(error), "type": type(error).__name__},
        )

    def _dispatch(self, session: ClientSession, request: Request) -> dict[str, Any]:
        payload = request.payload
        env_index = payload.get("env_index", session.env_index)
        if isinstance(env_index, bool) or not isinstance(env_index, int) or env_index < 0:
            raise ProtocolError("env_index must be a non-negative integer")
        if session.episode_id is not None and env_index != session.env_index:
            raise SessionError("a bound session cannot switch environments")

        def call(operation: str, **values: Any) -> Any:
            return self.simulator.call(operation, env_index=env_index, **values)

        if request.op == "health":
            result = call("health")
            result["session_id"] = session.session_id
            result["session_count"] = self.sessions.count()
            return result
        if request.op == "reset":
            result = call(
                "reset",
                session_id=session.session_id,
                seed=self._optional_seed(payload.get("seed")),
                episode_id=self._optional_string(payload.get("episode_id"), "episode_id"),
                recording_directory=self._recording_directory(payload.get("recording_directory")),
            )
            session.bind_episode(result["episode_id"], env_index)
            return result
        if request.op == "subscribe":
            episode_id = session.require_episode()
            streams = self._streams(payload.get("streams"))
            available = set(call("streams", expected_episode=episode_id))
            unknown = set(streams).difference(available)
            if unknown:
                raise KeyError(f"unknown streams: {sorted(unknown)}")
            return {"episode_id": episode_id, "streams": list(session.subscribe(streams))}
        if request.op == "poll":
            stream = self._string(payload.get("stream"), "stream")
            session.require_subscription(stream)
            packets = call(
                "poll",
                expected_episode=session.require_episode(),
                stream=stream,
                after_seq=self._optional_seq(payload.get("after_seq")),
                sim_ts=self._optional_timestamp(payload.get("sim_ts"), "sim_ts"),
            )
            return {"stream": stream, "packets": packets}
        if request.op == "get_latest":
            stream = self._string(payload.get("stream"), "stream")
            session.require_subscription(stream)
            packet = call(
                "get_latest",
                expected_episode=session.require_episode(),
                stream=stream,
                sim_ts=self._optional_timestamp(payload.get("sim_ts"), "sim_ts"),
            )
            return {"stream": stream, "packet": packet}
        if request.op == "read_snapshot":
            episode_id = session.require_episode()
            streams = self._streams(payload.get("streams"))
            for stream in streams:
                session.require_subscription(stream)
            anchor_stream = self._optional_string(payload.get("anchor_stream"), "anchor_stream")
            if anchor_stream is not None:
                session.require_subscription(anchor_stream)
            known = payload.get("known_payloads", {})
            if not isinstance(known, dict) or any(
                stream not in streams or type(seq) is not int or seq < 0
                for stream, seq in known.items()
            ):
                raise ProtocolError("known_payloads must map requested streams to sequence numbers")
            result = call(
                "read_snapshot",
                expected_episode=episode_id,
                streams=streams,
                sim_ts=self._optional_timestamp(payload.get("sim_ts"), "sim_ts"),
                anchor_stream=anchor_stream,
            )
            for stream, entry in result["packets"].items():
                packet = entry["packet"]
                if packet is not None and known.get(stream) == packet["seq"]:
                    packet.pop("payload")
                    packet["payload_unchanged"] = True
            return result
        if request.op == "advance":
            return call("advance", expected_episode=session.require_episode(), steps=payload.get("steps"))
        if request.op == "submit_command":
            episode_id = session.require_episode()
            command = CanonicalCommand.from_dict(payload.get("command"))
            if command.episode_id != episode_id:
                raise EpisodeMismatchError(
                    f"command episode {command.episode_id!r} does not match session episode {episode_id!r}"
                )
            return call("submit_command", expected_episode=episode_id, command=command)
        if request.op == "get_metrics":
            return call("get_metrics", expected_episode=session.require_episode())
        if request.op == "get_result":
            return call("get_result", expected_episode=session.require_episode())
        if request.op == "close":
            episode_id = session.episode_id
            result: dict[str, Any] = {"closed": True}
            if episode_id is not None:
                result["episode"] = call(
                    "safe_hold", expected_episode=episode_id, release_owner=True, session_id=session.session_id,
                )
            session.close()
            return result
        raise ProtocolError(f"unsupported operation {request.op!r}")

    @staticmethod
    def _string(value: Any, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ProtocolError(f"{name} must be a non-empty string")
        return value

    @classmethod
    def _optional_string(cls, value: Any, name: str) -> str | None:
        return None if value is None else cls._string(value, name)

    @staticmethod
    def _optional_seed(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ProtocolError("seed must be a non-negative integer or null")
        return value

    def _recording_directory(self, value: Any) -> str | None:
        if value is None:
            return None
        if self.recording_root is None:
            raise ProtocolError("server does not allow episode recording")
        directory = Path(self._string(value, "recording_directory"))
        if not directory.is_absolute():
            raise ProtocolError("recording_directory must be absolute")
        try:
            resolved = directory.resolve(strict=True)
        except OSError as exc:
            raise ProtocolError("recording_directory does not exist") from exc
        if not resolved.is_dir() or not resolved.is_relative_to(self.recording_root):
            raise ProtocolError("recording_directory must be a directory under recording_root")
        return str(resolved)

    @staticmethod
    def _optional_seq(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < -1:
            raise ProtocolError("after_seq must be an integer greater than or equal to -1")
        return value

    @staticmethod
    def _optional_timestamp(value: Any, name: str) -> float | None:
        if value is None:
            return None
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ProtocolError(f"{name} must be a finite non-negative number")
        return value

    @classmethod
    def _streams(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
            raise ProtocolError("streams must be a sequence of stream names")
        streams = tuple(cls._string(stream, "stream") for stream in value)
        if not streams:
            raise ProtocolError("streams must not be empty")
        if len(set(streams)) != len(streams):
            raise ProtocolError("streams must not contain duplicates")
        return streams


def _load_factory(spec: str) -> Any:
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("factory must use module.path:callable format")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError("factory target must be callable")
    return factory


async def _serve(factory_spec: str, host: str, port: int, tick_interval_s: float) -> None:
    from async_server.transport import WebSocketTransport

    simulator = SimulatorLoop(_load_factory(factory_spec), tick_interval_s=tick_interval_s)
    simulator.start()
    transport = WebSocketTransport(AsyncSimServer(simulator), host=host, port=port)
    await transport.start()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for name in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(name, stop.set)
        except NotImplementedError:
            pass
    try:
        await stop.wait()
    finally:
        await transport.close()
        simulator.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an AsyncSim WebSocket/msgpack server")
    parser.add_argument("--factory", required=True, help="runtime factory in module.path:callable format")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--tick-interval", type=float, default=0.001)
    args = parser.parse_args(argv)
    asyncio.run(_serve(args.factory, args.host, args.port, args.tick_interval))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
