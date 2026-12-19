"""Shared test helpers (including a true streaming ASGI transport for httpx)."""

from __future__ import annotations

import asyncio
import httpx


class StreamingASGITransport(httpx.AsyncBaseTransport):
    """True unbuffered ASGI transport for testing SSE streaming without sockets."""

    def __init__(self, app) -> None:
        self.app = app

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        q: asyncio.Queue[bytes | None] = asyncio.Queue()
        started = asyncio.Event()
        disconnected = asyncio.Event()
        meta: dict = {}
        body_bytes = await request.aread()
        sent_body = False

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            if msg["type"] == "http.response.start":
                meta["status"] = msg["status"]
                meta["headers"] = msg.get("headers", [])
                started.set()
            elif msg["type"] == "http.response.body":
                body = msg.get("body", b"")
                if body:
                    await q.put(body)
                if not msg.get("more_body", False):
                    await q.put(None)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": request.method,
            "scheme": request.url.scheme,
            "path": request.url.path,
            "raw_path": request.url.raw_path,
            "query_string": request.url.query,
            "headers": [
                (k.lower().encode(), v.encode()) for k, v in request.headers.items()
            ],
            "server": (request.url.host or "localhost", request.url.port or 80),
        }

        task = asyncio.create_task(self.app(scope, receive, send))
        await started.wait()

        class _Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                while True:
                    chunk = await q.get()
                    if chunk is None:
                        break
                    yield chunk
                disconnected.set()
                await task

            async def aclose(self):
                disconnected.set()
                if not task.done():
                    try:
                        await asyncio.wait_for(task, timeout=1.0)
                    except Exception:
                        task.cancel()

        return httpx.Response(
            status_code=meta["status"],
            headers=[(k.decode(), v.decode()) for k, v in meta["headers"]],
            stream=_Stream(),
        )
