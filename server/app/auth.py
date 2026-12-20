from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import settings
from .database import connect, transaction
from .services.embeddings import (
    LOCAL_EMBEDDING_MODEL,
    LOCAL_EMBEDDING_PROFILE,
    embedding_profile,
)
from .services.personas import ensure_user_personas


PASSWORD_ITERATIONS = 390_000
DEFAULT_EMBED_MODEL = "BAAI/bge-m3"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
bearer = HTTPBearer(auto_error=False)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_email(value: str) -> str:
    return value.strip().lower()


def _hash_password(
    password: str,
    salt: bytes,
    iterations: int = PASSWORD_ITERATIONS,
) -> str:
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return digest.hex()


def _verify_password(password: str, credential: dict) -> bool:
    salt = bytes.fromhex(credential["salt"])
    expected = credential["hash"]
    actual = _hash_password(
        password,
        salt,
        int(credential.get("iterations") or PASSWORD_ITERATIONS),
    )
    return hmac.compare_digest(expected, actual)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def public_user(user: dict) -> dict:
    return {
        "id": user["id"],
        "email": user["email"],
        "name": user["name"],
        "createdAt": user["createdAt"],
    }


def _user_from_row(row: Any) -> Optional[dict]:
    if not row:
        return None
    try:
        model_config = json.loads(row["model_config"])
    except (TypeError, json.JSONDecodeError):
        model_config = {}
    return {
        "id": row["user_id"],
        "email": row["email"],
        "name": row["name"],
        "password": {
            "salt": row["password_salt"],
            "hash": row["password_hash"],
            "iterations": row["password_iterations"],
        },
        "modelConfig": model_config if isinstance(model_config, dict) else {},
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def _user_by_email(email: str) -> Optional[dict]:
    target = _normalize_email(email)
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM app_users WHERE email = ?",
            (target,),
        ).fetchone()
    return _user_from_row(row)


def register_user(*, email: str, password: str, name: str) -> tuple[str, dict]:
    normalized_email = _normalize_email(email)
    if not EMAIL_PATTERN.fullmatch(normalized_email):
        raise ValueError("请输入有效的邮箱地址")
    if len(password) < 8 or len(password) > 128:
        raise ValueError("密码长度需要在 8 到 128 个字符之间")
    clean_name = name.strip()
    if len(clean_name) < 2 or len(clean_name) > 30:
        raise ValueError("昵称长度需要在 2 到 30 个字符之间")
    if _user_by_email(normalized_email):
        raise FileExistsError("该邮箱已经注册")

    salt = secrets.token_bytes(24)
    user_id = f"usr_{secrets.token_hex(12)}"
    timestamp = _now_iso()
    model_config = {
        "apiKey": "",
        "baseUrl": settings.llm_base_url,
        "model": settings.primary_model,
        "useDemoMode": False,
        "embedApiKey": "",
        "embedBaseUrl": "",
        "embedModel": DEFAULT_EMBED_MODEL,
        "useLocalEmbedding": False,
        "rerankApiKey": "",
        "rerankBaseUrl": "",
        "rerankModel": DEFAULT_RERANK_MODEL,
        "useLocalReranker": False,
    }
    user = {
        "id": user_id,
        "email": normalized_email,
        "name": clean_name,
        "password": {
            "salt": salt.hex(),
            "hash": _hash_password(password, salt),
            "iterations": PASSWORD_ITERATIONS,
        },
        "modelConfig": model_config,
        "createdAt": timestamp,
        "updatedAt": timestamp,
    }
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO app_users (
                user_id, email, name, password_salt, password_hash,
                password_iterations, model_config, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                normalized_email,
                clean_name,
                salt.hex(),
                user["password"]["hash"],
                PASSWORD_ITERATIONS,
                json.dumps(model_config, ensure_ascii=False),
                timestamp,
                timestamp,
            ),
        )
    ensure_user_personas(user_id)
    return issue_token(user_id), public_user(user)


def login_user(*, email: str, password: str) -> tuple[str, dict]:
    user = _user_by_email(email)
    if not user or not _verify_password(password, user.get("password", {})):
        raise PermissionError("邮箱或密码不正确")
    return issue_token(user["id"]), public_user(user)


def issue_token(user_id: str) -> str:
    token = secrets.token_urlsafe(36)
    created = time.time()
    expires = created + settings.auth_token_days * 24 * 60 * 60
    with transaction() as connection:
        connection.execute(
            "DELETE FROM auth_tokens WHERE expires_at <= ?",
            (created,),
        )
        connection.execute(
            """
            INSERT INTO auth_tokens (
                token_hash, user_id, created_at, expires_at
            ) VALUES (?, ?, ?, ?)
            """,
            (_token_hash(token), user_id, created, expires),
        )
    return token


def revoke_token(token: str) -> None:
    with transaction() as connection:
        connection.execute(
            "DELETE FROM auth_tokens WHERE token_hash = ?",
            (_token_hash(token),),
        )


def user_from_token(token: str) -> Optional[dict]:
    token_key = _token_hash(token)
    with connect() as connection:
        session = connection.execute(
            """
            SELECT user_id, expires_at
            FROM auth_tokens
            WHERE token_hash = ?
            """,
            (token_key,),
        ).fetchone()
    if not session:
        return None
    if float(session["expires_at"]) <= time.time():
        revoke_token(token)
        return None
    return get_user_by_id(session["user_id"])


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
) -> dict:
    if not credentials or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="请先登录")
    user = user_from_token(credentials.credentials)
    if not user:
        raise HTTPException(status_code=401, detail="登录状态已失效，请重新登录")
    return user


def get_user_by_id(user_id: str) -> Optional[dict]:
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM app_users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    return _user_from_row(row)


def list_user_ids() -> list[str]:
    with connect() as connection:
        rows = connection.execute(
            "SELECT user_id FROM app_users ORDER BY created_at ASC"
        ).fetchall()
    return [str(row["user_id"]) for row in rows]


def get_user_model_config(user_id: str) -> dict:
    user = get_user_by_id(user_id) or {}
    config = user.get("modelConfig") or {}
    return {
        "apiKey": str(config.get("apiKey", "")),
        "baseUrl": str(config.get("baseUrl", settings.llm_base_url)),
        "model": str(config.get("model", settings.primary_model)),
        "useDemoMode": bool(config.get("useDemoMode", False)),
    }


def get_user_embedding_config(user_id: str) -> dict:
    user = get_user_by_id(user_id) or {}
    config = user.get("modelConfig") or {}
    api_key = str(config.get("embedApiKey", "")).strip()
    base_url = str(config.get("embedBaseUrl", "")).strip().rstrip("/")
    model = str(config.get("embedModel", DEFAULT_EMBED_MODEL)).strip()
    use_local = bool(config.get("useLocalEmbedding", False))
    remote = bool(not use_local and base_url and api_key and model)
    return {
        "apiKey": api_key,
        "baseUrl": base_url,
        "model": model,
        "useLocalEmbedding": use_local,
        "mode": "remote" if remote else "local",
        "effectiveModel": model if remote else LOCAL_EMBEDDING_MODEL,
        "profile": embedding_profile(base_url, model)
        if remote
        else LOCAL_EMBEDDING_PROFILE,
    }


def get_user_reranker_config(user_id: str) -> dict:
    user = get_user_by_id(user_id) or {}
    config = user.get("modelConfig") or {}
    api_key = str(config.get("rerankApiKey", "")).strip()
    base_url = str(config.get("rerankBaseUrl", "")).strip().rstrip("/")
    model = str(config.get("rerankModel", DEFAULT_RERANK_MODEL)).strip()
    use_local = bool(config.get("useLocalReranker", False))
    remote = bool(not use_local and base_url and api_key and model)
    return {
        "apiKey": api_key,
        "baseUrl": base_url,
        "model": model,
        "useLocalReranker": use_local,
        "mode": "remote" if remote else "local",
        "effectiveModel": model if remote else "local-rules",
    }


def _api_key_hint(api_key: str) -> str:
    if not api_key:
        return ""
    if "-" in api_key[:12]:
        prefix = api_key.split("-", 1)[0] + "-"
    else:
        prefix = api_key[:3]
    return f"{prefix}••••••••"


def public_model_config(user_id: str) -> dict:
    config = get_user_model_config(user_id)
    embedding = get_user_embedding_config(user_id)
    reranker = get_user_reranker_config(user_id)
    if config["useDemoMode"]:
        mode = "local-demo"
        effective_model = "local-demo"
    elif config["apiKey"]:
        mode = "user"
        effective_model = config["model"]
    elif settings.has_llm_key:
        mode = "server"
        effective_model = settings.primary_model
    else:
        mode = "local-demo"
        effective_model = "local-demo"
    return {
        "baseUrl": config["baseUrl"],
        "model": config["model"],
        "hasApiKey": bool(config["apiKey"]),
        "apiKeyHint": _api_key_hint(config["apiKey"]),
        "useDemoMode": config["useDemoMode"],
        "mode": mode,
        "effectiveModel": effective_model,
        "embedBaseUrl": embedding["baseUrl"],
        "embedModel": embedding["model"],
        "hasEmbedApiKey": bool(embedding["apiKey"]),
        "embedApiKeyHint": _api_key_hint(embedding["apiKey"]),
        "embeddingMode": embedding["mode"],
        "effectiveEmbeddingModel": embedding["effectiveModel"],
        "useLocalEmbedding": embedding["useLocalEmbedding"],
        "rerankBaseUrl": reranker["baseUrl"],
        "rerankModel": reranker["model"],
        "hasRerankApiKey": bool(reranker["apiKey"]),
        "rerankApiKeyHint": _api_key_hint(reranker["apiKey"]),
        "rerankerMode": reranker["mode"],
        "effectiveRerankerModel": reranker["effectiveModel"],
        "useLocalReranker": reranker["useLocalReranker"],
    }


def update_user_model_config(
    user_id: str,
    *,
    base_url: str,
    model: str,
    api_key: Optional[str] = None,
    clear_api_key: bool = False,
    use_demo_mode: Optional[bool] = None,
    embed_base_url: Optional[str] = None,
    embed_model: Optional[str] = None,
    embed_api_key: Optional[str] = None,
    clear_embed_api_key: bool = False,
    use_local_embedding: Optional[bool] = None,
    rerank_base_url: Optional[str] = None,
    rerank_model: Optional[str] = None,
    rerank_api_key: Optional[str] = None,
    clear_rerank_api_key: bool = False,
    use_local_reranker: Optional[bool] = None,
) -> dict:
    clean_base_url = base_url.strip().rstrip("/")
    clean_model = model.strip()
    if not re.match(r"^https?://", clean_base_url):
        raise ValueError("Base URL 必须以 http:// 或 https:// 开头")
    if len(clean_base_url) > 500:
        raise ValueError("Base URL 长度不能超过 500 个字符")
    if not re.match(r"^[A-Za-z0-9._:/-]{1,120}$", clean_model):
        raise ValueError("模型名称格式不正确")

    clean_embed_base_url: Optional[str] = None
    clean_embed_model: Optional[str] = None
    if embed_base_url is not None:
        clean_embed_base_url = embed_base_url.strip().rstrip("/")
        if clean_embed_base_url:
            if not re.match(r"^https?://", clean_embed_base_url):
                raise ValueError("Embedding Base URL 必须以 http:// 或 https:// 开头")
            if len(clean_embed_base_url) > 500:
                raise ValueError("Embedding Base URL 长度不能超过 500 个字符")
    if embed_model is not None:
        clean_embed_model = embed_model.strip()
        if clean_embed_model and not re.match(
            r"^[A-Za-z0-9._:/-]{1,120}$",
            clean_embed_model,
        ):
            raise ValueError("Embedding 模型名称格式不正确")

    clean_rerank_base_url: Optional[str] = None
    clean_rerank_model: Optional[str] = None
    if rerank_base_url is not None:
        clean_rerank_base_url = rerank_base_url.strip().rstrip("/")
        if clean_rerank_base_url:
            if not re.match(r"^https?://", clean_rerank_base_url):
                raise ValueError("Reranker Base URL 必须以 http:// 或 https:// 开头")
            if len(clean_rerank_base_url) > 500:
                raise ValueError("Reranker Base URL 长度不能超过 500 个字符")
    if rerank_model is not None:
        clean_rerank_model = rerank_model.strip()
        if clean_rerank_model and not re.match(
            r"^[A-Za-z0-9._:/-]{1,120}$",
            clean_rerank_model,
        ):
            raise ValueError("Reranker 模型名称格式不正确")

    timestamp = _now_iso()

    with transaction() as connection:
        user = _user_from_row(
            connection.execute(
                "SELECT * FROM app_users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        )
        if not user:
            raise ValueError("账号不存在")
        config = user.setdefault("modelConfig", {})
        config["baseUrl"] = clean_base_url
        config["model"] = clean_model
        if clear_api_key:
            config["apiKey"] = ""
        elif api_key is not None and api_key.strip():
            if len(api_key.strip()) > 500:
                raise ValueError("API Key 长度不能超过 500 个字符")
            config["apiKey"] = api_key.strip()
        if use_demo_mode is not None:
            config["useDemoMode"] = use_demo_mode
        if clean_embed_base_url is not None:
            config["embedBaseUrl"] = clean_embed_base_url
        if clean_embed_model is not None:
            config["embedModel"] = clean_embed_model
        if clear_embed_api_key:
            config["embedApiKey"] = ""
        elif embed_api_key is not None and embed_api_key.strip():
            if len(embed_api_key.strip()) > 500:
                raise ValueError("Embedding API Key 长度不能超过 500 个字符")
            config["embedApiKey"] = embed_api_key.strip()
        if use_local_embedding is not None:
            config["useLocalEmbedding"] = use_local_embedding
        if clean_rerank_base_url is not None:
            config["rerankBaseUrl"] = clean_rerank_base_url
        if clean_rerank_model is not None:
            config["rerankModel"] = clean_rerank_model
        if clear_rerank_api_key:
            config["rerankApiKey"] = ""
        elif rerank_api_key is not None and rerank_api_key.strip():
            if len(rerank_api_key.strip()) > 500:
                raise ValueError("Reranker API Key 长度不能超过 500 个字符")
            config["rerankApiKey"] = rerank_api_key.strip()
        if use_local_reranker is not None:
            config["useLocalReranker"] = use_local_reranker
        connection.execute(
            """
            UPDATE app_users
            SET model_config = ?, updated_at = ?
            WHERE user_id = ?
            """,
            (
                json.dumps(config, ensure_ascii=False),
                timestamp,
                user_id,
            ),
        )
    return public_model_config(user_id)
