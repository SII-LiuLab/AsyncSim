"""Single backend IO owner. No simulator state is accessed on this thread."""

from dataclasses import dataclass
from queue import Empty, Queue, SimpleQueue
from threading import BoundedSemaphore, Event, Thread
import time


@dataclass(frozen=True, slots=True)
class BackendEvent:
    batch_id: str
    kind: str
    wall_time: float
    payload: object = None


class BackendConnector:
    def __init__(self, adapter_factory, *, capacity=8):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("connector capacity must be a positive integer")
        self._factory = adapter_factory
        self._jobs = Queue()
        self._events = SimpleQueue()
        self._credits = BoundedSemaphore(capacity)
        self._ready, self._stop = Event(), Event()
        self._thread = None
        self._startup_error = None
        self.capabilities = None
        self._shutdown_error = None
        self.before_infer = None
        self.on_forwarded = None

    def start(self, timeout_s=30.0):
        if self._thread is not None:
            raise RuntimeError("backend connector already started")
        self._thread = Thread(target=self._run, name="asyncsim-batch-backend", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout_s):
            self.close(timeout_s=timeout_s)
            raise TimeoutError("backend connector startup timed out")
        if self._startup_error is not None:
            self.close(timeout_s=timeout_s)
            raise RuntimeError("backend connector startup failed") from self._startup_error

    def submit(self, batch):
        if self._thread is None or not self._thread.is_alive() or self._stop.is_set():
            raise RuntimeError("backend connector is not running")
        if not self._credits.acquire(blocking=False):
            raise BufferError("backend connector is full")
        self._jobs.put(batch)

    def poll(self):
        try:
            event = self._events.get_nowait()
        except Empty:
            return None
        if event.kind in {"result", "failed"}:
            self._credits.release()
        return event

    def _run(self):
        adapter = None
        try:
            adapter = self._factory()
            adapter.start()
            self.capabilities = adapter.capabilities
        except Exception as exc:
            self._startup_error = exc
            self._ready.set()
            if adapter is not None:
                adapter.close()
            return
        self._ready.set()
        try:
            while not self._stop.is_set():
                try:
                    batch = self._jobs.get(timeout=0.05)
                except Empty:
                    continue

                def forwarded():
                    sent_at = time.monotonic()
                    ack = None if self.on_forwarded is None else self.on_forwarded(batch)
                    self._events.put(BackendEvent(batch.batch_id, "forwarded", sent_at, ack))

                try:
                    if self.before_infer is not None:
                        self.before_infer(batch)
                    result = adapter.infer(tuple((m.identity, m.payload) for m in batch.members), forwarded)
                except Exception as exc:
                    self._events.put(
                        BackendEvent(batch.batch_id, "failed", time.monotonic(), f"{type(exc).__name__}: {exc}")
                    )
                    # Stateful backend side effects after a timeout are unknown.
                    # Do not automatically retry or process another batch.
                    self._stop.set()
                else:
                    self._events.put(BackendEvent(batch.batch_id, "result", time.monotonic(), result))
        finally:
            while True:
                try:
                    batch = self._jobs.get_nowait()
                except Empty:
                    break
                self._events.put(BackendEvent(batch.batch_id, "failed", time.monotonic(), "connector_stopped"))
            try:
                adapter.close()
            except Exception as exc:
                self._shutdown_error = exc

    def close(self, timeout_s=30.0):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout_s)
            if self._thread.is_alive():
                raise TimeoutError("backend IO has not finished; its stateful call was not retried")
        if self._shutdown_error is not None:
            raise RuntimeError("backend connection cleanup failed") from self._shutdown_error
