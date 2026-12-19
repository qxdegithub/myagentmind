from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from ..auth import get_current_user
from ..services.monitor import get_stats, update_budget


router = APIRouter(prefix="/api/monitor", tags=["monitor"])


class BudgetRequest(BaseModel):
    dailyBudget: float = Field(gt=0, le=1_000_000)


@router.get("/stats")
async def monitor_stats(user: dict = Depends(get_current_user)) -> dict:
    return get_stats(user["id"])


@router.put("/budget")
async def monitor_budget(
    body: BudgetRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    update_budget(user["id"], body.dailyBudget)
    return {"success": True, "dailyBudget": body.dailyBudget}
