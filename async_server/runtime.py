"""唯一拥有并推进 AsyncEpisodeRuntime 的 simulator loop。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Event, Thread, current_thread
import time
from typing import Any

from async_runtime.canonical_command import CanonicalCommand
from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState
from async_runtime.multi_environment import MultiEnvironmentRuntime
from async_server.health import HealthStatus


class SimulatorLoopError(RuntimeError):
    """simulator loop 无法执行命令时抛出。"""


class EpisodeMismatchError(SimulatorLoopError):
    """session 绑定 episode 与当前 runtime 不一致时抛出。"""


@dataclass(slots=True)
class _Command:
    operation: str
    payload: dict[str, Any]
    result: Queue[tuple[bool, Any]] = field(default_factory=lambda: Queue(maxsize=1))


class SimulatorLoop:
    """在单一 owner 线程中串行执行所有 runtime 和 simulator 调用。"""

    ACTIVE_STATES = frozenset({EpisodeState.READY, EpisodeState.RUNNING, EpisodeState.SAFE_HOLD})

    def __init__(
        self,
        runtime: (
            AsyncEpisodeRuntime | MultiEnvironmentRuntime
            | Callable[[], AsyncEpisodeRuntime | MultiEnvironmentRuntime]
        ),
        *,
        tick_interval_s: float = 0.001,
        command_timeout_s: float = 10.0,
        manual_step: bool = False,
    ):
        runtime_types = (AsyncEpisodeRuntime, MultiEnvironmentRuntime)
        if not isinstance(runtime, runtime_types) and not callable(runtime):
            raise TypeError("runtime must be an AsyncEpisodeRuntime, MultiEnvironmentRuntime or a runtime factory")
        if tick_interval_s < 0.0:
            raise ValueError("tick_interval_s must be non-negative")
        if command_timeout_s <= 0.0:
            raise ValueError("command_timeout_s must be greater than zero")
        self._runtime = runtime if isinstance(runtime, runtime_types) else None
        self._runtime_factory = None if isinstance(runtime, runtime_types) else runtime
        self.tick_interval_s = float(tick_interval_s)
        self.command_timeout_s = float(command_timeout_s)
        self._commands: Queue[_Command] = Queue()
        self._stop = Event()
        self._started = Event()
        self._thread: Thread | None = None
        self._startup_error: Exception | None = None
        self._last_error: str | None = None
        self._manual_step = manual_step
        self._auto_tick = not manual_step

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def runtime(self) -> AsyncEpisodeRuntime | MultiEnvironmentRuntime:
        if self._runtime is None:
            raise SimulatorLoopError("runtime is not initialized")
        return self._runtime

    def start(self) -> None:
        if self.running:
            return
        self._prepare_start()
        self._thread = Thread(target=self._run, name="asyncsim-simulator", daemon=True)
        self._thread.start()
        if not self._started.wait(self.command_timeout_s):
            raise SimulatorLoopError("simulator loop did not start in time")
        self._raise_startup_error()

    def run_forever(self, *, on_started: Callable[[], None] | None = None) -> None:
        """在调用线程中运行 loop，供要求主线程所有权的 simulator 使用。"""

        if self.running:
            raise SimulatorLoopError("simulator loop is already running")
        self._prepare_start()
        self._thread = current_thread()
        try:
            self._run(on_started=on_started)
            self._raise_startup_error()
        finally:
            self._thread = None

    def request_stop(self) -> None:
        """请求 owner loop 在当前命令或 tick 完成后退出。"""

        self._stop.set()

    def call(self, operation: str, *, timeout_s: float | None = None, **payload: Any) -> Any:
        if not self.running:
            raise SimulatorLoopError("simulator loop is not running")
        command = _Command(operation=operation, payload=payload)
        self._commands.put(command)
        timeout = self.command_timeout_s if timeout_s is None else timeout_s
        try:
            succeeded, value = command.result.get(timeout=timeout)
        except Empty as exc:
            raise TimeoutError(f"simulator command {operation!r} timed out") from exc
        if succeeded:
            return value
        raise value

    def close(self, timeout_s: float | None = None) -> None:
        self.request_stop()
        thread = self._thread
        if thread is None or thread is current_thread():
            return
        thread.join(self.command_timeout_s if timeout_s is None else timeout_s)
        if thread.is_alive():
            raise SimulatorLoopError("simulator loop did not stop in time")

    def _prepare_start(self) -> None:
        self._stop.clear()
        self._started.clear()
        self._startup_error = None

    def _raise_startup_error(self) -> None:
        if self._startup_error is not None:
            raise SimulatorLoopError(f"runtime factory failed: {self._startup_error}") from self._startup_error

    def _run(self, *, on_started: Callable[[], None] | None = None) -> None:
        try:
            if self._runtime is None:
                if self._runtime_factory is None:
                    raise SimulatorLoopError("runtime factory is unavailable")
                runtime = self._runtime_factory()
                if not isinstance(runtime, AsyncEpisodeRuntime | MultiEnvironmentRuntime):
                    raise TypeError("runtime factory must return AsyncEpisodeRuntime or MultiEnvironmentRuntime")
                self._runtime = runtime
        except Exception as exc:
            self._startup_error = exc
            self._started.set()
            return
        self._started.set()
        try:
            if on_started is not None:
                on_started()
            while not self._stop.is_set():
                processed = self._drain_commands()
                if self._stop.is_set():
                    break
                if self._should_tick():
                    self._tick_once()
                    if self.tick_interval_s:
                        time.sleep(self.tick_interval_s)
                elif not processed:
                    try:
                        command = self._commands.get(timeout=max(self.tick_interval_s, 0.001))
                    except Empty:
                        continue
                    self._execute(command)
        finally:
            try:
                self.runtime.close()
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"

    def _drain_commands(self, limit: int = 64) -> bool:
        processed = False
        for _ in range(limit):
            try:
                command = self._commands.get_nowait()
            except Empty:
                break
            self._execute(command)
            processed = True
        return processed

    def _execute(self, command: _Command) -> None:
        try:
            result = self._dispatch(command.operation, command.payload)
        except Exception as exc:
            command.result.put((False, exc))
        else:
            command.result.put((True, result))

    def _dispatch(self, operation: str, payload: dict[str, Any]) -> Any:
        env_index = payload.pop("env_index", 0)
        coordinator = self.runtime if isinstance(self.runtime, MultiEnvironmentRuntime) else None
        if coordinator is None:
            if isinstance(env_index, bool) or not isinstance(env_index, int) or env_index != 0:
                raise ValueError("single-environment runtime requires env_index=0")
            runtime = self.runtime
        else:
            runtime = coordinator.environment(env_index)
        last_error = self._last_error or (None if coordinator is None else coordinator.preparation_error)
        if operation == "health":
            episode = runtime.info().to_dict() if runtime.episode_id is not None else None
            result = HealthStatus(
                ready=last_error is None,
                loop_running=True,
                registered_streams=tuple(sorted(runtime.stream_scheduler.registrations())),
                episode=episode,
                last_error=last_error,
            ).to_dict()
            result["canonical_group_dims"] = runtime.command_group_dims
            result["num_envs"] = 1 if coordinator is None else coordinator.num_envs
            result["env_index"] = env_index
            if self._manual_step:
                result.update(manual_step=True, physics_dt_s=runtime.physics_dt)
            return result
        if operation == "reset":
            if coordinator is not None:
                result = coordinator.reset_environment(
                    env_index, session_id=payload["session_id"], seed=payload.get("seed"),
                    episode_id=payload.get("episode_id"), recording_directory=payload.get("recording_directory"),
                )
            else:
                result = runtime.reset(
                    seed=payload.get("seed"), episode_id=payload.get("episode_id"),
                    recording_directory=payload.get("recording_directory"),
                ).to_dict()
            self._last_error = None
            self._auto_tick = not self._manual_step
            return result

        expected_episode = payload.pop("expected_episode", None)
        if operation == "safe_hold" and coordinator is not None and payload.get("release_owner"):
            coordinator.release_environment(env_index, payload["session_id"])
        self._ensure_episode(expected_episode, runtime)
        if operation == "advance":
            steps = payload["steps"]
            if not self._manual_step or coordinator is not None:
                raise ValueError("explicit stepping requires a single manual-step runtime")
            if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 1000:
                raise ValueError("advance requires 1..1000 physical steps")
            for _ in range(steps):
                if runtime.state not in self.ACTIVE_STATES:
                    break
                self._tick_once()
            return runtime.info().to_dict()
        if coordinator is not None and coordinator.preparation_error is not None and operation != "safe_hold":
            if coordinator.preparation_exception is not None:
                raise coordinator.preparation_exception
            raise SimulatorLoopError(coordinator.preparation_error)
        if operation == "streams":
            return tuple(sorted(runtime.stream_scheduler.registrations()))
        if operation == "poll":
            return [
                packet.to_dict()
                for packet in runtime.poll(
                    payload["stream"],
                    after_seq=payload.get("after_seq"),
                    sim_ts=payload.get("sim_ts"),
                )
            ]
        if operation == "get_latest":
            packet = runtime.get_latest(payload["stream"], sim_ts=payload.get("sim_ts"))
            return None if packet is None else packet.to_dict()
        if operation == "read_snapshot":
            return runtime.read_snapshot(
                payload["streams"],
                sim_ts=payload.get("sim_ts"),
                anchor_stream=payload.get("anchor_stream"),
            )
        if operation == "submit_command":
            command = payload["command"]
            if not isinstance(command, CanonicalCommand):
                raise TypeError("command must be a CanonicalCommand")
            return runtime.submit_command(command)
        if operation == "get_metrics":
            return runtime.metrics()
        if operation == "get_result":
            return runtime.result()
        if operation == "safe_hold":
            return runtime.safe_hold().to_dict()
        raise SimulatorLoopError(f"unsupported simulator operation {operation!r}")

    def _ensure_episode(self, expected_episode: str | None, runtime: AsyncEpisodeRuntime) -> None:
        if runtime.episode_id is None:
            raise SimulatorLoopError("reset must create an episode first")
        if expected_episode is not None and expected_episode != runtime.episode_id:
            raise EpisodeMismatchError(
                f"session episode {expected_episode!r} does not match current episode {runtime.episode_id!r}"
            )

    def _should_tick(self) -> bool:
        if isinstance(self.runtime, MultiEnvironmentRuntime):
            return self._auto_tick and self.runtime.should_tick
        return self._auto_tick and self.runtime.episode_id is not None and self.runtime.state in self.ACTIVE_STATES

    def _tick_once(self) -> None:
        try:
            self.runtime.tick()
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._auto_tick = False
            try:
                self.runtime.safe_hold()
            except (RuntimeError, ValueError):
                pass
