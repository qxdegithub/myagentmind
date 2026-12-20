from __future__ import annotations

import json
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ..auth import get_current_user, get_user_model_config
from ..services.file_extract import (
    create_prompt,
    delete_prompt,
    get_contract_trace,
    get_prompt_detail,
    list_prompt_library,
    regenerate_prompt,
    run_contract_extract,
    update_prompt,
)


router = APIRouter(tags=["file-extract"])


class PromptCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    related_fields: list[dict] = Field(default_factory=list)
    remark: str = Field(default="", max_length=2000)
    prompt_content: str = Field(min_length=1, max_length=30000)
    source_type: Literal["manual", "copied"] = "manual"


class PromptUpdateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    related_fields: list[dict] = Field(default_factory=list)
    remark: str = Field(default="", max_length=2000)
    prompt_content: str = Field(min_length=1, max_length=30000)


class PromptRegenerateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    related_fields: list[dict] = Field(default_factory=list)
    remark: str = Field(default="", max_length=2000)


@router.post("/api/file-extract")
async def contract_extract(
    file: UploadFile = File(...),
    doc_type: Optional[str] = Form(default=None),
    fields: Optional[str] = Form(default=None),
    prompt_id: Optional[int] = Form(default=None),
    force_regenerate: bool = Form(default=False),
    user: dict = Depends(get_current_user),
) -> dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="上传文件不能为空")
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="文件不能超过 20MB")
    parsed_fields = None
    if fields:
        try:
            parsed_fields = json.loads(fields)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="字段清单不是合法 JSON") from exc
    try:
        return await run_contract_extract(
            user_id=user["id"],
            filename=file.filename or "file",
            raw_file=raw,
            doc_type=doc_type,
            fields=parsed_fields,
            prompt_id=prompt_id,
            force_regenerate=force_regenerate,
            model_config=get_user_model_config(user["id"]),
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/prompt-library/list")
async def prompt_library_list(user: dict = Depends(get_current_user)) -> dict:
    return {"prompts": list_prompt_library(user["id"])}


@router.get("/api/prompt-library/{prompt_id}")
async def prompt_library_detail(
    prompt_id: int,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        return get_prompt_detail(user["id"], prompt_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.post("/api/prompt-library")
async def prompt_library_create(
    body: PromptCreateRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        return create_prompt(
            user["id"],
            name=body.name,
            related_fields=body.related_fields,
            remark=body.remark,
            prompt_content=body.prompt_content,
            source_type=body.source_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/prompt-library/{prompt_id}/regenerate")
async def prompt_library_regenerate(
    prompt_id: int,
    body: PromptRegenerateRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        return await regenerate_prompt(
            user["id"],
            prompt_id,
            name=body.name,
            related_fields=body.related_fields,
            remark=body.remark,
            model_config=get_user_model_config(user["id"]),
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/api/prompt-library/{prompt_id}")
async def prompt_library_update(
    prompt_id: int,
    body: PromptUpdateRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        return update_prompt(
            user["id"],
            prompt_id,
            name=body.name,
            related_fields=body.related_fields,
            remark=body.remark,
            prompt_content=body.prompt_content,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/prompt-library/{prompt_id}")
async def prompt_library_delete(
    prompt_id: int,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        return {"success": delete_prompt(user["id"], prompt_id)}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.get("/api/trace-log/{trace_id}")
async def contract_trace_log(
    trace_id: str,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        return {"trace_id": trace_id, "steps": get_contract_trace(user["id"], trace_id)}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
