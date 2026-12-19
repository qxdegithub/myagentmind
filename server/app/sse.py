from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict


SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


async def safe_stream(generator: AsyncIterator[str], trace_id: str = "") -> AsyncIterator[str]:
    try:
        async for chunk in generator:
            yield chunk
    except Exception as exc:  # keep stream errors inside the SSE protocol
        message = str(exc) or "服务暂时不可用，请稍后重试"
        yield sse(
            "error",
            {
                "message": message,
                "retryable": True,
                "traceId": trace_id,
            },
        )
