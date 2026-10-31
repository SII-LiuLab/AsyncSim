from threading import Event, get_ident
import time
import unittest

from async_benchmark.backend_connector import BackendConnector
from async_runtime.env_execution_gate import RequestIdentity
from async_runtime.env_request_scheduler import EnvRequest, RequestBatch


class ConnectorTests(unittest.TestCase):
    def batch(self, name="b"):
        return RequestBatch(name, (EnvRequest(RequestIdentity(0, "ep", 1, "r"), {"obs": 1}, 0.0),))

    def wait_event(self, connector):
        deadline = time.monotonic() + 2.0
        while (event := connector.poll()) is None:
            if time.monotonic() > deadline:
                self.fail("connector event timed out")
            time.sleep(0.001)
        return event

    def test_forwarded_event_does_not_wait_for_model_result(self):
        release = Event()
        owner_threads = []

        class Adapter:
            capabilities = {"default"}

            def start(self):
                owner_threads.append(get_ident())

            def infer(self, members, forwarded):
                owner_threads.append(get_ident())
                forwarded()
                if not release.wait(2):
                    raise TimeoutError("test wait")
                return [11]

            def close(self):
                owner_threads.append(get_ident())

        connector = BackendConnector(Adapter, capacity=1)
        connector.start()
        try:
            connector.submit(self.batch())
            event = self.wait_event(connector)
            self.assertEqual(event.kind, "forwarded")
            self.assertIsNone(connector.poll())
            with self.assertRaises(BufferError):
                connector.submit(self.batch("other"))
            release.set()
            self.assertEqual(self.wait_event(connector).payload, [11])
        finally:
            release.set()
            connector.close()
        self.assertEqual(len(set(owner_threads)), 1)
        self.assertNotEqual(owner_threads[0], get_ident())

    def test_failed_stateful_call_is_not_retried(self):
        calls = []

        class Adapter:
            capabilities = None

            def start(self):
                pass

            def infer(self, members, forwarded):
                calls.append(members)
                raise TimeoutError("unknown backend side effects")

            def close(self):
                pass

        connector = BackendConnector(Adapter)
        connector.start()
        try:
            connector.submit(self.batch())
            event = self.wait_event(connector)
            self.assertEqual(event.kind, "failed")
            self.assertIn("TimeoutError", event.payload)
            with self.assertRaises(RuntimeError):
                connector.submit(self.batch())
        finally:
            connector.close()
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
