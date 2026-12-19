from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..auth import get_current_user, get_user_model_config
from ..services import price_compare as service
from ..services.price_chat_store import (
    delete_price_session,
    get_price_session,
    list_price_sessions,
    save_price_exchange,
)


router = APIRouter(prefix="/api/price-compare", tags=["price-compare"])
logger = logging.getLogger("myagentmind.price_compare")


class PriceChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(default="default", max_length=128)
    history: list[dict] = Field(default_factory=list, max_length=20)
    userMessageId: str = Field(default="", max_length=120)
    assistantMessageId: str = Field(default="", max_length=120)


class PriceCompareRequest(BaseModel):
    keyword: str = Field(min_length=1, max_length=120)
    top_k: int = Field(default=10, ge=1, le=50)


class PriceQueryRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class PriceReportRequest(BaseModel):
    session_key: str = Field(default="default", max_length=128)
    use_latest: bool = True


class AuditReviewRequest(BaseModel):
    decision: str = Field(pattern="^(approved|rejected)$")
    reason: str = Field(default="", max_length=512)


@router.post("/chat")
async def price_chat(
    body: PriceChatRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    response = await service.handle_chat(
        user["id"],
        body.message.strip(),
        session_key=body.session_id,
        model_config=get_user_model_config(user["id"]),
        history=body.history,
    )
    try:
        save_price_exchange(
            user_id=user["id"],
            session_id=body.session_id,
            user_message=body.message.strip(),
            response=response,
            user_message_id=body.userMessageId,
            assistant_message_id=body.assistantMessageId,
        )
    except Exception:
        logger.exception("Failed to persist price comparison chat exchange")
    return response


@router.get("/sessions")
async def price_chat_sessions(user: dict = Depends(get_current_user)) -> dict:
    return {"sessions": list_price_sessions(user["id"])}


@router.get("/sessions/{session_id}")
async def price_chat_session_detail(
    session_id: str,
    user: dict = Depends(get_current_user),
) -> dict:
    result = get_price_session(user["id"], session_id)
    if not result:
        raise HTTPException(status_code=404, detail="历史会话不存在")
    return result


@router.delete("/sessions/{session_id}")
async def remove_price_chat_session(
    session_id: str,
    user: dict = Depends(get_current_user),
) -> dict:
    if not delete_price_session(user["id"], session_id):
        raise HTTPException(status_code=404, detail="历史会话不存在")
    return {"success": True}


@router.post("/agent/compare")
async def price_compare(
    body: PriceCompareRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    return await service.direct_compare(
        user["id"],
        body.keyword.strip(),
        top_k=body.top_k,
    )


@router.post("/agent/query")
async def price_query(
    body: PriceQueryRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    return await service.direct_query(
        user["id"],
        body.text.strip(),
        model_config=get_user_model_config(user["id"]),
    )


@router.post("/agent/report")
async def price_report(
    body: PriceReportRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    return await service.direct_report(
        user["id"],
        body.session_key,
        model_config=get_user_model_config(user["id"]),
    )


@router.get("/trace/{trace_id}")
async def price_trace_detail(
    trace_id: str,
    user: dict = Depends(get_current_user),
) -> dict:
    result = service.get_trace(user["id"], trace_id)
    if not result:
        raise HTTPException(status_code=404, detail="Trace 不存在或不属于当前账号")
    return result


@router.get("/traces")
async def price_traces(
    user: dict = Depends(get_current_user),
) -> dict:
    return {"traces": service.list_recent_traces(user["id"])}


@router.get("/audit-tasks")
async def audit_tasks(user: dict = Depends(get_current_user)) -> dict:
    return {"tasks": service.list_audit_tasks(user["id"])}


@router.post("/audit-tasks/{task_id}/review")
async def review_audit_task(
    task_id: int,
    body: AuditReviewRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        task = service.review_audit_task(
            user["id"],
            task_id,
            decision=body.decision,
            reason=body.reason,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not task:
        raise HTTPException(status_code=404, detail="工单不存在")
    return {"task": task}
