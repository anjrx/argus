"""Non-blocking async JSONL call-sequence logger for argus.

Design goals:
  - Writes one JSON line per proxied call to `logs/calls.jsonl` in both active
    and shadow modes.
  - Zero disk I/O on the request hot path: `log()` only enqueues a dict via
    `put_nowait()` (~1 microsecond), so logging does not add to p95 proxy latency.
  - A dedicated daemon writer thread drains queued records in batches and
    flushes them to disk asynchronously.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_STOP_SENTINEL = object()

# Defensive zero-custody redaction: never persist auth credentials or raw payloads
_REDACTED_KEYS = frozenset(
    {
        "authorization",
        "x-api-key",
        "api_key",
        "api-key",
        "cookie",
        "set-cookie",
        "payment-signature",
        "payment_signature",
        "headers",
        "request_headers",
        "body",
        "raw_body",
        "payload",
        "messages",
        "prompt",
        "content",
    }
)


def redact_record(record: dict[str, Any]) -> dict[str, Any]:
    """Recursively strip sensitive credential and payload body fields before persisting."""
    cleaned: dict[str, Any] = {}
    for k, v in record.items():
        if k.lower() in _REDACTED_KEYS:
            continue
        if isinstance(v, dict):
            cleaned[k] = redact_record(v)
        else:
            cleaned[k] = v
    return cleaned


class AsyncCallLogger:
    """Thread-safe, zero-hot-path-I/O JSONL logger backed by a background writer."""

    def __init__(
        self,
        log_path: str | Path = "logs/calls.jsonl",
        max_queue_size: int = 50_000,
        run_id: str | None = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.run_id: str = run_id or f"run-{uuid.uuid4().hex[:12]}"
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_queue_size)
        self._seq_lock = threading.Lock()
        self._seq = 0
        self._start_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self.dropped_count = 0
        self.written_count = 0

    def start(self) -> None:
        """Start the background writer thread (idempotent)."""
        if self._running:
            return
        with self._start_lock:
            if self._running:
                return
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._running = True
            self._thread = threading.Thread(
                target=self._writer_loop,
                name="argus-calllog-writer",
                daemon=True,
            )
            self._thread.start()

    def _next_seq(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    def log(self, record: dict[str, Any]) -> int:
        """Enqueue a call-sequence record without blocking the event loop.

        Returns the assigned sequence number.
        """
        if not self._running:
            self.start()

        seq = self._next_seq()
        now = time.time()
        entry = {
            "run_id": self.run_id,
            "seq": seq,
            "ts": round(now, 6),
            "ts_iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            **redact_record(record),
        }
        try:
            self._queue.put_nowait(entry)
        except queue.Full:
            self.dropped_count += 1
        return seq

    def _writer_loop(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8", buffering=65536) as fh:
            while True:
                item = self._queue.get()
                if item is _STOP_SENTINEL:
                    self._queue.task_done()
                    break

                batch = [item]
                # Drain any additional queued items into a single write batch
                while len(batch) < 256:
                    try:
                        nxt = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is _STOP_SENTINEL:
                        self._queue.task_done()
                        self._write_batch(fh, batch)
                        return
                    batch.append(nxt)

                self._write_batch(fh, batch)

    def _write_batch(self, fh: Any, batch: list[dict[str, Any]]) -> None:
        try:
            lines = [
                json.dumps(rec, separators=(",", ":"), default=str) + "\n"
                for rec in batch
            ]
            fh.write("".join(lines))
            fh.flush()
            self.written_count += len(batch)
        finally:
            for _ in batch:
                self._queue.task_done()

    def flush(self, timeout: float | None = None) -> None:
        """Wait until all currently queued records are written to disk."""
        if not self._running:
            return
        if timeout is None:
            self._queue.join()
            return
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.005)

    async def aflush(self, timeout: float | None = None) -> None:
        """Async wrapper around flush() for shutdown hooks and tests."""
        await asyncio.to_thread(self.flush, timeout)

    def close(self, timeout: float = 5.0) -> None:
        """Flush all pending records and stop the background writer thread."""
        with self._start_lock:
            if not self._running:
                return
            self._running = False
            thread = self._thread
            self._thread = None

        self._queue.put(_STOP_SENTINEL)
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    async def aclose(self, timeout: float = 5.0) -> None:
        """Async wrapper around close() for FastAPI lifespan shutdown."""
        await asyncio.to_thread(self.close, timeout)
