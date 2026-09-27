"""WebSocket 二进制帧上的 msgpack 传输。"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from typing import Any

import msgpack
from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from async_server.server import AsyncSimServer


class TransportError(ValueError):
    """网络帧无法按 AsyncSim msgpack 协议解析时抛出。"""


class MsgpackCodec:
    """编码标准容器，并为数组类对象提供兼容转换。"""

    @classmethod
    def encode(cls, value: Mapping[str, Any]) -> bytes:
        if not isinstance(value, Mapping):
            raise TransportError("msgpack root value must be a mapping")
        try:
            return msgpack.packb(dict(value), use_bin_type=True, default=cls._default)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TransportError(f"failed to encode msgpack payload: {exc}") from exc

    @staticmethod
    def decode(message: str | bytes) -> dict[str, Any]:
        if not isinstance(message, bytes):
            raise TransportError("AsyncSim accepts binary msgpack WebSocket frames only")
        try:
            value = msgpack.unpackb(message, raw=False, strict_map_key=False)
        except (msgpack.UnpackException, ValueError) as exc:
            raise TransportError(f"failed to decode msgpack payload: {exc}") from exc
        if not isinstance(value, Mapping):
            raise TransportError("decoded msgpack root value must be a mapping")
        return dict(value)

    @staticmethod
    def _default(value: Any) -> Any:
        if is_dataclass(value) and not isinstance(value, type):
            return asdict(value)
        if isinstance(value, memoryview):
            return value.tobytes()
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            return tolist()
        raise TypeError(f"unsupported msgpack value {type(value).__name__}")


class WebSocketTransport:
    """每个 WebSocket 连接映射到一个 AsyncSim session。"""

    def __init__(
        self,
        application: AsyncSimServer,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        max_size: int = 64 * 1024 * 1024,
    ):
        self.application = application
        self.host = host
        self.port = port
        self.max_size = max_size
        self._server: Server | None = None

    @property
    def bound_port(self) -> int:
        if self._server is None or not self._server.sockets:
            raise RuntimeError("transport is not started")
        return int(self._server.sockets[0].getsockname()[1])

    @property
    def uri(self) -> str:
        return f"ws://{self.host}:{self.bound_port}"

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await serve(self._handle_connection, self.host, self.port, max_size=self.max_size)

    async def close(self) -> None:
        server = self._server
        if server is None:
            return
        server.close()
        await server.wait_closed()
        self._server = None

    async def _handle_connection(self, connection: ServerConnection) -> None:
        session = self.application.open_session()
        try:
            async for message in connection:
                close_after_response = False
                try:
                    data = MsgpackCodec.decode(message)
                    close_after_response = data.get("op") == "close"
                    response = await asyncio.to_thread(self.application.handle_raw, session.session_id, data)
                except TransportError as exc:
                    response = self.application.error_response("invalid-request", "invalid_transport", exc)
                await connection.send(MsgpackCodec.encode(response.to_dict()))
                if close_after_response:
                    break
        except ConnectionClosed:
            pass
        finally:
            await asyncio.to_thread(self.application.disconnect, session.session_id)
