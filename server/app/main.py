from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import AsyncIterator, Deque, Dict

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from .auth import list_user_ids
from .config import settings
from .database import init_database
from .routes import (
    auth,
    chat,
    file_extract,
    knowledge_copilot,
    monitor,
    price_compare,
    traces,
)
from .services.personas import ensure_user_personas
from .services import milvus_store
from .services.monitor import backfill_qx_calls_from_traces


logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("workmind")
STARTED_AT = time.time()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings.resolved_data_dir.mkdir(parents=True, exist_ok=True)
    init_database()
    for user_id in list_user_ids():
        ensure_user_personas(user_id)
    milvus_store.sync_existing_chunks()
    backfill_qx_calls_from_traces()
    logger.info(
        "MyAgentMind backend started: model=%s, data=%s",
        "local-demo" if not settings.has_llm_key else settings.primary_model,
        settings.resolved_data_dir,
    )
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="MyAgentMind：多账号智能对话与用量看板",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)


@app.middleware("http")
async def observability_and_rate_limit(request: Request, call_next):
    trace_id = request.headers.get("x-trace-id") or str(uuid.uuid4())
    started = time.perf_counter()
    if request.url.path.startswith("/api/"):
        client = request.client.host if request.client else "local"
        now = time.time()
        bucket = rate_buckets[client]
        while bucket and now - bucket[0] > 60:
            bucket.popleft()
        if len(bucket) >= settings.rate_limit_per_minute:
            return JSONResponse(
                status_code=429,
                content={"error": {"code": "RATE_LIMIT", "message": "请求太频繁，请稍后重试"}},
                headers={"X-Trace-Id": trace_id},
            )
        bucket.append(now)

    response = await call_next(request)
    response.headers["X-Trace-Id"] = trace_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    elapsed = int((time.perf_counter() - started) * 1000)
    logger.info(
        "%s %s %s %sms [%s]",
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
        trace_id[:8],
    )
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "请求处理失败"
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"message": message, "code": f"HTTP_{exc.status_code}"}},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _: Request, exc: RequestValidationError
) -> JSONResponse:
    first = exc.errors()[0] if exc.errors() else {}
    location = ".".join(str(item) for item in first.get("loc", [])[-2:])
    message = first.get("msg", "输入参数不合法")
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "message": f"参数校验失败：{location} {message}".strip(),
                "code": "VALIDATION_ERROR",
            }
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": "服务暂时不可用，请稍后重试",
                "code": "INTERNAL_ERROR",
                "detail": str(exc) if settings.app_env != "production" else None,
            }
        },
    )


@app.get("/health", tags=["system"])
async def health() -> dict:
    return {
        "status": "healthy",
        "uptime": int(time.time() - STARTED_AT),
        "version": settings.version,
        "stack": ["React", "FastAPI", "LangChain"],
        "modules": [
            "qx",
            "price-compare",
            "knowledge",
            "file-extract",
            "monitor",
            "traces",
        ],
        "model": "local-demo" if not settings.has_llm_key else settings.primary_model,
        "rag": milvus_store.status(),
    }


@app.get("/health/live", tags=["system"])
async def live() -> dict:
    return {"status": "ok", "uptime": int(time.time() - STARTED_AT)}


app.include_router(chat.router)
app.include_router(auth.router)
app.include_router(monitor.router)
app.include_router(knowledge_copilot.router)
app.include_router(traces.router)
app.include_router(file_extract.router)
app.include_router(price_compare.router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)
