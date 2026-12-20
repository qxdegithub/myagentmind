from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "MyAgentMind")
    app_env: str = os.getenv("APP_ENV", "development")
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    version: str = "0.1.0"
    allowed_origins: tuple[str, ...] = tuple(
        item.strip()
        for item in os.getenv(
            "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if item.strip()
    )
    data_dir: Path = Path(os.getenv("DATA_DIR", "./data"))
    workmind_db_path: str = os.getenv("WORKMIND_DB_PATH", "").strip()

    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "").strip()
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").strip()
    primary_model: str = os.getenv("PRIMARY_MODEL", "deepseek-chat").strip()
    ai_demo_mode: bool = _bool_env("AI_DEMO_MODE", False)

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    embed_base_url: str = os.getenv(
        "EMBED_BASE_URL", "https://api.openai.com/v1"
    ).strip()
    embed_model: str = os.getenv("EMBED_MODEL", "text-embedding-3-small").strip()

    cache_ttl_seconds: int = int(os.getenv("CACHE_TTL_SECONDS", "1800"))
    milvus_uri: str = os.getenv("MILVUS_URI", "").strip()
    milvus_collection: str = os.getenv(
        "MILVUS_COLLECTION", "myagentmind_chunks"
    ).strip()
    qx_agent_url: str = os.getenv(
        "QX_AGENT_URL", "http://127.0.0.1:18080"
    ).rstrip("/")
    qx_timeout_seconds: int = int(
        os.getenv("QX_TIMEOUT_SECONDS", "120")
    )
    auth_token_days: int = int(os.getenv("AUTH_TOKEN_DAYS", "7"))
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    @property
    def resolved_data_dir(self) -> Path:
        path = self.data_dir
        if not path.is_absolute():
            path = BASE_DIR / path
        return path.resolve()

    @property
    def resolved_database_path(self) -> Path:
        if not self.workmind_db_path:
            return self.resolved_data_dir / "workmind.db"
        path = Path(self.workmind_db_path)
        if not path.is_absolute():
            path = BASE_DIR / path
        return path.resolve()

    @property
    def has_llm_key(self) -> bool:
        return bool(self.deepseek_api_key) and not self.ai_demo_mode


settings = Settings()
