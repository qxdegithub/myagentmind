"""课程快照配置层，集中处理能力清单、cases 路径和共享 course.env。"""

from __future__ import annotations

import json
import os
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Any

CAPABILITIES_PATH = Path(__file__).resolve().parents[1] / "agent_capabilities.json"
CASES_PATH = Path(__file__).resolve().parents[1] / "cases.yml"
# 提炼后的项目根目录为 course.env 所在位置（agent/ 的上一级）
DEFAULT_COURSE_ENV_PATH = Path(__file__).resolve().parents[2] / "course.env"
DEFAULT_ECOMMERCE_BASE_URL = "http://127.0.0.1:8081"
TRACE_SCHEMA_VERSION = "trace_event_v1"
RUNTIME_MODEL_CONFIG: ContextVar[dict[str, Any]] = ContextVar(
    "qx_runtime_model_config",
    default={},
)
RUNTIME_EMBEDDING_CONFIG: ContextVar[dict[str, Any]] = ContextVar(
    "qx_runtime_embedding_config",
    default={},
)
RUNTIME_RERANKER_CONFIG: ContextVar[dict[str, Any]] = ContextVar(
    "qx_runtime_reranker_config",
    default={},
)


def set_runtime_model_config(config: dict[str, Any] | None) -> Token:
    return RUNTIME_MODEL_CONFIG.set(config or {})


def reset_runtime_model_config(token: Token) -> None:
    RUNTIME_MODEL_CONFIG.reset(token)


def set_runtime_embedding_config(config: dict[str, Any] | None) -> Token:
    return RUNTIME_EMBEDDING_CONFIG.set(config or {})


def reset_runtime_embedding_config(token: Token) -> None:
    RUNTIME_EMBEDDING_CONFIG.reset(token)


def set_runtime_reranker_config(config: dict[str, Any] | None) -> Token:
    return RUNTIME_RERANKER_CONFIG.set(config or {})


def reset_runtime_reranker_config(token: Token) -> None:
    RUNTIME_RERANKER_CONFIG.reset(token)


def runtime_embedding_connection() -> dict[str, Any]:
    """Return the current account's embedding connection, never the chat key."""
    config = RUNTIME_EMBEDDING_CONFIG.get()
    if not config:
        return {
            "mode": "local",
            "base_url": "",
            "api_key": "",
            "model": "local-hash-128",
            "profile": "local:hash-md5-128-v1",
            "account_id": "anonymous",
        }
    base_url = str(config.get("base_url", "")).strip().rstrip("/")
    api_key = str(config.get("api_key", "")).strip()
    model = str(config.get("model", "")).strip()
    remote = bool(
        not config.get("force_local")
        and base_url
        and api_key
        and model
    )
    return {
        "mode": "remote" if remote else "local",
        "base_url": base_url if remote else "",
        "api_key": api_key if remote else "",
        "model": model if remote else "local-hash-128",
        "profile": (
            str(config.get("profile") or f"remote:{base_url}|{model}")
            if remote
            else "local:hash-md5-128-v1"
        ),
        "account_id": str(config.get("account_id") or "anonymous"),
    }


def runtime_reranker_connection() -> dict[str, Any]:
    """Return the current account's reranker connection, separate from all other keys."""
    config = RUNTIME_RERANKER_CONFIG.get()
    if not config:
        return {
            "mode": "local",
            "base_url": "",
            "api_key": "",
            "model": "local-rules",
            "account_id": "anonymous",
        }
    base_url = str(config.get("base_url", "")).strip().rstrip("/")
    api_key = str(config.get("api_key", "")).strip()
    model = str(config.get("model", "")).strip()
    remote = bool(
        not config.get("force_local")
        and base_url
        and api_key
        and model
    )
    return {
        "mode": "remote" if remote else "local",
        "base_url": base_url if remote else "",
        "api_key": api_key if remote else "",
        "model": model if remote else "local-rules",
        "account_id": str(config.get("account_id") or "anonymous"),
    }


def openai_api_key() -> str:
    config = RUNTIME_MODEL_CONFIG.get()
    if config:
        return "" if config.get("force_offline") else str(config.get("api_key", ""))
    return os.getenv("AGENT_OPENAI_API_KEY", "")


def api_key_is_missing(api_key: str | None) -> bool:
    """判断课程环境里的模型 Key 是否仍是空值或占位值。"""
    if not api_key:
        return True
    normalized = api_key.strip()
    return normalized in {
        "",
        "你的模型平台 Key",
        "your-api-key",
        "your_api_key",
        "YOUR_API_KEY",
        "sk-your-api-key",
        "sk-xxx",
        "替换成你的真实Key",
    }

def load_agent_capabilities() -> dict[str, Any]:
    """读取当前课程能力清单，让前端和文档知道第 41 课是综合演练版。"""
    with CAPABILITIES_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def load_course_env() -> Path | None:
    """加载发布包根目录的 course.env，使总演习后端能复用共享运行配置。"""
    env_path = Path(os.getenv("AGENT_COURSE_ENV", str(DEFAULT_COURSE_ENV_PATH))).expanduser()
    if not env_path.exists():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
    return env_path


def ecommerce_base_url() -> str:
    """返回QX业务后端地址，避免工具层直接读取环境变量。"""
    return os.getenv("ECOMMERCE_BASE_URL", os.getenv("AGENT_ECOMMERCE_BASE_URL", DEFAULT_ECOMMERCE_BASE_URL)).rstrip("/")


def openai_base_url() -> str:
    """返回 OpenAI 兼容模型服务地址，课程最终版通过真实大模型生成客服话术。"""
    config = RUNTIME_MODEL_CONFIG.get()
    if config and config.get("base_url"):
        return str(config["base_url"]).rstrip("/")
    return os.getenv("AGENT_OPENAI_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")


def openai_model_name() -> str:
    """返回客服 Agent 默认使用的聊天模型名称。"""
    config = RUNTIME_MODEL_CONFIG.get()
    if config and config.get("model"):
        return str(config["model"])
    return os.getenv("AGENT_OPENAI_MODEL", "Qwen/Qwen3-8B")


def embedding_model_name() -> str:
    """返回知识检索使用的真实 Embedding 模型名称。"""
    return str(runtime_embedding_connection()["model"])
