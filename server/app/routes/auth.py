from __future__ import annotations

import asyncio
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

from ..auth import (
    bearer,
    get_user_embedding_config,
    get_user_model_config,
    get_user_reranker_config,
    get_current_user,
    login_user,
    public_model_config,
    public_user,
    register_user,
    revoke_token,
    update_user_model_config,
)
from ..services.knowledge_copilot import reindex_user_documents
from ..services.model_discovery import ModelDiscoveryError, fetch_available_models


router = APIRouter(prefix="/api/auth", tags=["auth"])


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    name: str = Field(min_length=2, max_length=30)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class ModelConfigRequest(BaseModel):
    baseUrl: str = Field(min_length=8, max_length=500)
    model: str = Field(min_length=1, max_length=120)
    apiKey: Optional[str] = Field(default=None, max_length=500)
    clearApiKey: bool = False
    useDemoMode: Optional[bool] = None
    embedBaseUrl: Optional[str] = Field(default=None, max_length=500)
    embedModel: Optional[str] = Field(default=None, max_length=120)
    embedApiKey: Optional[str] = Field(default=None, max_length=500)
    clearEmbedApiKey: bool = False
    useLocalEmbedding: Optional[bool] = None
    rerankBaseUrl: Optional[str] = Field(default=None, max_length=500)
    rerankModel: Optional[str] = Field(default=None, max_length=120)
    rerankApiKey: Optional[str] = Field(default=None, max_length=500)
    clearRerankApiKey: bool = False
    useLocalReranker: Optional[bool] = None


class DiscoverModelsRequest(BaseModel):
    baseUrl: str = Field(min_length=8, max_length=500)
    apiKey: Optional[str] = Field(default=None, max_length=500)
    purpose: Literal["chat", "embedding", "reranker"] = "chat"


@router.post("/register")
async def register(body: RegisterRequest) -> dict:
    try:
        token, user = register_user(
            email=body.email,
            password=body.password,
            name=body.name,
        )
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"token": token, "user": user}


@router.post("/login")
async def login(body: LoginRequest) -> dict:
    try:
        token, user = login_user(email=body.email, password=body.password)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    return {"token": token, "user": user}


@router.get("/me")
async def me(user: dict = Depends(get_current_user)) -> dict:
    return {"user": public_user(user)}


@router.post("/logout")
async def logout(
    _: dict = Depends(get_current_user),
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
) -> dict:
    revoke_token(credentials.credentials)
    return {"success": True}


@router.get("/model-config")
async def model_config(user: dict = Depends(get_current_user)) -> dict:
    return public_model_config(user["id"])


@router.put("/model-config")
async def save_model_config(
    body: ModelConfigRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        before_embedding = get_user_embedding_config(user["id"])
        updated = update_user_model_config(
            user["id"],
            base_url=body.baseUrl,
            model=body.model,
            api_key=body.apiKey,
            clear_api_key=body.clearApiKey,
            use_demo_mode=body.useDemoMode,
            embed_base_url=body.embedBaseUrl,
            embed_model=body.embedModel,
            embed_api_key=body.embedApiKey,
            clear_embed_api_key=body.clearEmbedApiKey,
            use_local_embedding=body.useLocalEmbedding,
            rerank_base_url=body.rerankBaseUrl,
            rerank_model=body.rerankModel,
            rerank_api_key=body.rerankApiKey,
            clear_rerank_api_key=body.clearRerankApiKey,
            use_local_reranker=body.useLocalReranker,
        )
        after_embedding = get_user_embedding_config(user["id"])
        if (
            before_embedding["profile"] != after_embedding["profile"]
            or before_embedding["apiKey"] != after_embedding["apiKey"]
        ):
            await asyncio.to_thread(reindex_user_documents, user["id"])
        return updated
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/model-config/models")
async def discover_models(
    body: DiscoverModelsRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    if body.purpose == "embedding":
        stored = get_user_embedding_config(user["id"])
        api_key = (body.apiKey or "").strip() or stored["apiKey"]
    elif body.purpose == "reranker":
        stored = get_user_reranker_config(user["id"])
        api_key = (body.apiKey or "").strip() or stored["apiKey"]
    else:
        stored = get_user_model_config(user["id"])
        api_key = (body.apiKey or "").strip() or stored["apiKey"]
    if not api_key:
        label = {
            "embedding": "Embedding API Key",
            "reranker": "Reranker API Key",
        }.get(body.purpose, "聊天模型 API Key")
        raise HTTPException(status_code=400, detail=f"请先填写或保存 {label}")
    try:
        models = await fetch_available_models(body.baseUrl, api_key)
    except ModelDiscoveryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"models": models}
