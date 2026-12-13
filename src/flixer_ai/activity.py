from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any


_POLLING_PATHS = frozenset({"/healthz", "/admin/status", "/admin/events", "/admin/gpu/status"})


class ActivityFeed(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self._events: deque[dict[str, Any]] = deque(maxlen=500)
        self._lock = threading.Lock()
        self._next_id = 1
        self._subscribers: dict[asyncio.Queue[dict[str, Any]], asyncio.AbstractEventLoop] = {}

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        with self._lock:
            self._subscribers[queue] = loop
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.pop(queue, None)

    @staticmethod
    def _enqueue(queue: asyncio.Queue[dict[str, Any]], entry: dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(entry)
        except asyncio.QueueFull:
            pass

    def emit(self, record: logging.LogRecord) -> None:
        if not record.name.startswith("flixer_ai"):
            return
        if record.name == "flixer_ai.request" and record.levelno < logging.WARNING:
            http_path = getattr(record, "http_path", None)
            status_code = getattr(record, "status_code", 200)
            if http_path in _POLLING_PATHS and isinstance(status_code, int) and status_code < 400:
                return
        try:
            message = record.getMessage()
        except Exception:
            self.handleError(record)
            return
        source = record.name.removeprefix("flixer_ai.").strip() or "core"
        with self._lock:
            entry = {
                "id": self._next_id,
                "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                "level": record.levelname.lower(),
                "source": source,
                "message": message,
            }
            self._events.append(entry)
            self._next_id += 1
            subscribers = list(self._subscribers.items())
        for queue, loop in subscribers:
            try:
                loop.call_soon_threadsafe(self._enqueue, queue, entry)
            except RuntimeError:
                pass

    def read(self) -> dict[str, Any]:
        with self._lock:
            return {"events": list(self._events), "nextId": self._next_id}


activity_feed = ActivityFeed()
ai_logger = logging.getLogger("flixer_ai")
ai_logger.setLevel(logging.INFO)
ai_logger.addHandler(activity_feed)
