from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from ..auth import get_current_user
from ..services.trace_query import get_any_trace, list_all_traces


router = APIRouter(prefix="/api/traces", tags=["traces"])


@router.get("")
async def trace_runs(
    query: str = Query(default="", max_length=200),
    limit: int = Query(default=50, ge=1, le=200),
    user: dict = Depends(get_current_user),
) -> dict:
    return {"traces": list_all_traces(user["id"], query, limit)}


@router.get("/{trace_id}")
async def trace_detail(
    trace_id: str,
    user: dict = Depends(get_current_user),
) -> dict:
    result = get_any_trace(user["id"], trace_id)
    if not result:
        raise HTTPException(status_code=404, detail="Trace 不存在或不属于当前账号")
    return result
