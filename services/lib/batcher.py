"""Collect gRPC requests until max batch size or timeout, then run them together."""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future


class RequestBatcher:
    def __init__(self, handler, max_batch=4, timeout=0.05, metrics=None):
        self.handler = handler
        self.max_batch = max(1, int(max_batch))
        self.timeout = float(timeout)
        self.metrics = metrics
        self._queue = queue.Queue()
        self._worker = threading.Thread(target=self._run, name="batcher", daemon=True)
        self._worker.start()

    def submit(self, item):
        return self.submit_timed(item)[0]

    def submit_timed(self, item, expires_at=None):
        """Like submit(), but also return (queue_s, infer_s) for this request.

        queue_s: time from enqueue until its batch started running.
        infer_s: wall time of the batch handler that processed it.
        expires_at: perf_counter() time after which nobody waits for the answer
        (the client's gRPC deadline). Such requests are dropped before inference,
        so an overloaded replica spends its CPU only on frames still wanted.
        """
        future = Future()
        future.expires_at = expires_at
        self._queue.put((item, future, time.perf_counter()))
        if self.metrics:
            self.metrics.set_queue(self._queue.qsize())
        result = future.result()
        queue_s, infer_s = getattr(future, "timing", (0.0, 0.0))
        return result, queue_s, infer_s

    def _expired(self, entry):
        _, future, enqueued = entry
        expires_at = getattr(future, "expires_at", None)
        if expires_at is None or time.perf_counter() < expires_at:
            return False
        future.timing = (max(0.0, time.perf_counter() - enqueued), 0.0)
        future.set_exception(TimeoutError("client deadline passed before inference"))
        if self.metrics:
            self.metrics.shed()
        return True

    def _run(self):
        while True:
            first = self._queue.get()
            if self._expired(first):
                continue
            batch = [first]
            deadline = time.perf_counter() + self.timeout
            while len(batch) < self.max_batch:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    entry = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if not self._expired(entry):
                    batch.append(entry)
            if self.metrics:
                self.metrics.set_queue(self._queue.qsize())
                self.metrics.set_batch(len(batch))
            items = [entry[0] for entry in batch]
            futures = [entry[1] for entry in batch]
            started = time.perf_counter()
            try:
                results = self.handler(items)
                if results is None or len(results) != len(futures):
                    raise RuntimeError("batch handler must return one result per item")
                elapsed = time.perf_counter() - started
                for (_, future, enqueued), result in zip(batch, results):
                    future.timing = (max(0.0, started - enqueued), elapsed)
                    future.set_result(result)
            except Exception as error:
                elapsed = time.perf_counter() - started
                for _, future, enqueued in batch:
                    future.timing = (max(0.0, started - enqueued), elapsed)
                    future.set_exception(error)
