"""Per-request NDJSON channel. Text deltas never enter activity logs."""
import asyncio
import json
from contextvars import ContextVar
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

sink = ContextVar("stream_sink", default=None)
stage = ContextVar("stream_stage", default=None)


def emit(kind, data):
    send = sink.get()
    if send:
        send(kind, data)


def stream(operation, *args):
    async def generate():
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        stopped = False

        def send(kind, data):
            if not stopped:
                loop.call_soon_threadsafe(queue.put_nowait, (kind, data))

        def produce():
            token = sink.set(send)
            try:
                send("result", operation(*args))
            except HTTPException as exc:
                send("error", exc.detail)
            except Exception:
                send("error", "Planning interrupted. Please retry.")
            finally:
                sink.reset(token)

        task = asyncio.create_task(asyncio.to_thread(produce))
        try:
            while True:
                try:
                    kind, data = await asyncio.wait_for(queue.get(), timeout=12)
                except asyncio.TimeoutError:
                    yield b"\n"
                    continue
                yield (json.dumps({"type": kind, "data": data}) + "\n").encode()
                if kind in {"result", "error"}:
                    break
        finally:
            stopped = True
            task.cancel()

    return StreamingResponse(generate(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
