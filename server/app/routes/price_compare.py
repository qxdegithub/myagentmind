from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..auth import get_current_user
from ..services import price_compare as service


router = APIRouter(prefix="/api/price-compare", tags=["price-compare"])


class PriceChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(default="default", max_length=128)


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
    return await service.handle_chat(
        user["id"],
        body.message.strip(),
        session_key=body.session_id,
    )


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
    return service.direct_query(user["id"], body.text.strip())


@router.post("/agent/report")
async def price_report(
    body: PriceReportRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    return service.direct_report(user["id"], body.session_key)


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
