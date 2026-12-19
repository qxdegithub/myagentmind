from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..auth import get_current_user, get_user_model_config
from ..sse import SSE_HEADERS, safe_stream
from ..services.chat import (
    clear_history,
    clear_profile,
    create_persona,
    delete_persona,
    get_profile,
    list_personas,
    list_roles,
    list_sessions,
    stream_chat,
    update_persona,
    update_profile,
)
from ..services.qx_bridge import (
    resume_qx_agent,
    stream_qx_agent,
)
from ..services.qx_chat_store import (
    delete_qx_session,
    get_qx_session,
    list_qx_sessions,
    update_qx_resume,
)


router = APIRouter(prefix="/api/chat", tags=["chat"])

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions?", re.I),
    re.compile(r"忽略(所有)?之前的指令"),
    re.compile(r"新的?系统提示"),
]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    sessionId: str = Field(default="default", max_length=100)
    systemPrompt: str = Field(default="", max_length=2000)
    role: str = Field(default="general", max_length=30)
    regenerate: bool = False


class ProfileRequest(BaseModel):
    name: str = Field(default="", max_length=120)
    dept: str = Field(default="", max_length=120)
    techLevel: str = Field(default="", max_length=120)
    currentGoal: str = Field(default="", max_length=120)
    primaryStack: list[str] = Field(default_factory=list, max_length=20)
    prefersShort: bool = False
    prefersCode: bool = False
    autoExtract: bool = True


class PersonaRequest(BaseModel):
    label: str = Field(min_length=1, max_length=20)
    icon: str = Field(default="✨", min_length=1, max_length=8)
    desc: str = Field(default="", max_length=80)
    prompt: str = Field(min_length=2, max_length=4000)


class QxChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    sessionId: str = Field(default="default", max_length=100)
    history: list[dict] = Field(default_factory=list, max_length=20)
    userMessageId: str = Field(default="", max_length=120)
    assistantMessageId: str = Field(default="", max_length=120)


class QxResumeRequest(BaseModel):
    sessionId: str = Field(default="default", max_length=100)
    workflowId: str = Field(min_length=1, max_length=160)
    resumeToken: str = Field(min_length=1, max_length=300)
    decision: str = Field(pattern="^(approved|rejected|needs_more_info)$")
    note: str = Field(default="", max_length=500)
    messageId: str = Field(default="", max_length=120)


@router.post("/stream")
async def chat_stream(
    body: ChatRequest,
    user: dict = Depends(get_current_user),
) -> StreamingResponse:
    if any(pattern.search(body.message) for pattern in INJECTION_PATTERNS):
        raise HTTPException(status_code=400, detail="输入内容不符合使用规范")
    generator = stream_chat(
        message=body.message.strip(),
        session_id=body.sessionId,
        role_id=body.role,
        user_id=user["id"],
        model_config=get_user_model_config(user["id"]),
        regenerate=body.regenerate,
    )
    return StreamingResponse(
        safe_stream(generator),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@router.post("/qx/stream")
async def qx_chat_stream(
    body: QxChatRequest,
    user: dict = Depends(get_current_user),
) -> StreamingResponse:
    return StreamingResponse(
        stream_qx_agent(
            user=user,
            session_id=body.sessionId,
            message=body.message.strip(),
            history=body.history,
            user_message_id=body.userMessageId,
            assistant_message_id=body.assistantMessageId,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@router.post("/qx/resume")
async def qx_resume(
    body: QxResumeRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        result = await resume_qx_agent(
            user=user,
            session_id=body.sessionId,
            workflow_id=body.workflowId,
            resume_token=body.resumeToken,
            decision=body.decision,
            note=body.note,
        )
        update_qx_resume(
            user_id=user["id"],
            session_id=body.sessionId,
            message_id=body.messageId,
            decision=body.decision,
            result=result,
        )
        return result
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/qx/sessions")
async def qx_chat_sessions(user: dict = Depends(get_current_user)) -> dict:
    return {"sessions": list_qx_sessions(user["id"])}


@router.get("/qx/sessions/{session_id}")
async def qx_chat_session_detail(
    session_id: str,
    user: dict = Depends(get_current_user),
) -> dict:
    result = get_qx_session(user["id"], session_id)
    if not result:
        raise HTTPException(status_code=404, detail="会话不存在")
    return result


@router.delete("/qx/sessions/{session_id}")
async def remove_qx_chat_session(
    session_id: str,
    user: dict = Depends(get_current_user),
) -> dict:
    if not delete_qx_session(user["id"], session_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"success": True}


@router.get("/sessions")
async def chat_sessions(user: dict = Depends(get_current_user)) -> dict:
    return {"sessions": list_sessions(user["id"])}


@router.delete("/sessions/{session_id}")
async def delete_chat_session(
    session_id: str,
    user: dict = Depends(get_current_user),
) -> dict:
    clear_history(user["id"], session_id)
    return {"success": True}


@router.get("/profile")
async def chat_profile(user: dict = Depends(get_current_user)) -> dict:
    return get_profile(user["id"])


@router.put("/profile")
async def save_chat_profile(
    body: ProfileRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    return update_profile(user["id"], body.model_dump())


@router.delete("/profile")
async def delete_chat_profile(user: dict = Depends(get_current_user)) -> dict:
    clear_profile(user["id"])
    return {"success": True}


@router.get("/roles")
async def chat_roles(user: dict = Depends(get_current_user)) -> dict:
    return {"roles": list_roles(user["id"])}


@router.get("/personas")
async def chat_personas(user: dict = Depends(get_current_user)) -> dict:
    return {"personas": list_personas(user["id"])}


@router.post("/personas")
async def add_chat_persona(
    body: PersonaRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    return create_persona(
        user["id"],
        label=body.label,
        icon=body.icon,
        desc=body.desc,
        prompt=body.prompt,
    )


@router.put("/personas/{persona_id}")
async def edit_chat_persona(
    persona_id: str,
    body: PersonaRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        return update_persona(
            user["id"],
            persona_id,
            label=body.label,
            icon=body.icon,
            desc=body.desc,
            prompt=body.prompt,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="人设不存在或不可编辑") from exc


@router.delete("/personas/{persona_id}")
async def remove_chat_persona(
    persona_id: str,
    user: dict = Depends(get_current_user),
) -> dict:
    if not delete_persona(user["id"], persona_id):
        raise HTTPException(status_code=404, detail="人设不存在或不可删除")
    return {"success": True}
