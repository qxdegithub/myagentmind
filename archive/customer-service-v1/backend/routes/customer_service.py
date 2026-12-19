from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..auth import get_current_user, get_user_model_config
from ..services.customer_service import (
    handle_customer_message,
    list_tickets,
    resume_refund_review,
    _dashboard_data,
)


router = APIRouter(prefix="/api/customer-service", tags=["customer-service"])


class CustomerMessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    sessionId: str = Field(default="customer-service", max_length=100)


class ReviewRequest(BaseModel):
    threadId: str = Field(min_length=1, max_length=200)
    status: str = Field(pattern="^(approved|rejected)$")
    comment: str = Field(default="", max_length=500)


@router.get("/dashboard")
async def customer_service_dashboard(
    user: dict = Depends(get_current_user),
) -> dict:
    return _dashboard_data(user["id"])


@router.get("/tickets")
async def customer_service_tickets(
    user: dict = Depends(get_current_user),
) -> dict:
    return {"tickets": list_tickets(user["id"])}


@router.post("/message")
async def customer_service_message(
    body: CustomerMessageRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    return await handle_customer_message(
        user_id=user["id"],
        session_id=body.sessionId,
        message=body.message,
        model_config=get_user_model_config(user["id"]),
    )


@router.post("/refund/review")
async def customer_service_refund_review(
    body: ReviewRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        return await resume_refund_review(
            user["id"],
            body.threadId,
            status=body.status,
            comment=body.comment,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
