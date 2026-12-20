from __future__ import annotations

import json
import io
import uuid
import zipfile
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.ai import Completion, model_connection
from app.auth import (
    get_user_embedding_config,
    get_user_model_config,
    get_user_reranker_config,
)
from app.config import settings
from app import database as database_module
from app.database import connect, init_database, transaction
from app.main import app
from app.routes import auth as auth_routes
from app.services import embeddings as embedding_service
from app.services import file_extract as file_extract_service
from app.services import knowledge_copilot as knowledge_service
from app.services import price_compare as price_service
from app.services import qx_bridge as qx_bridge_service
from app.services import reranker as reranker_service
from app.services.price_compare import ModelQueryPlan, SQLQuerySpec
from app.services.qx_chat_store import update_qx_resume
from app.services.trace_sanitizer import HIDDEN_SYSTEM_PROMPT
from app.services.model_discovery import extract_model_ids
from app.services.qx_bridge import _record_qx_usage, _request_body


def register(client: TestClient) -> dict:
    suffix = uuid.uuid4().hex[:10]
    response = client.post(
        "/api/auth/register",
        json={
            "email": f"user-{suffix}@example.com",
            "password": "secure-pass-123",
            "name": f"测试用户{suffix[:4]}",
        },
    )
    assert response.status_code == 200
    return response.json()


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def response_done(response) -> dict:
    events = response.text.split("\n\n")
    done_event = next(block for block in events if block.startswith("event: done"))
    data_line = next(
        line for line in done_event.splitlines() if line.startswith("data:")
    )
    return json.loads(data_line.removeprefix("data:").strip())


def send_chat(
    client: TestClient,
    token: str,
    *,
    message: str,
    session_id: str,
) -> dict:
    response = client.post(
        "/api/chat/stream",
        headers=auth(token),
        json={
            "message": message,
            "sessionId": session_id,
            "role": "general",
        },
    )
    assert response.status_code == 200
    return response_done(response)


def test_protected_routes_require_login(client: TestClient) -> None:
    assert client.get("/api/chat/roles").status_code == 401
    assert client.get("/api/chat/profile").status_code == 401
    assert client.get("/api/monitor/stats").status_code == 401
    assert client.get("/api/auth/me").status_code == 401


def test_register_login_logout_and_model_config(client: TestClient) -> None:
    registered = register(client)
    token = registered["token"]
    user = registered["user"]

    assert client.get("/api/auth/me", headers=auth(token)).json()["user"] == user
    assert client.post(
        "/api/auth/login",
        json={"email": user["email"], "password": "wrong-password"},
    ).status_code == 401

    config_response = client.put(
        "/api/auth/model-config",
        headers=auth(token),
        json={
            "baseUrl": "https://models.example.com/v1",
            "model": "my-private-model",
            "apiKey": "sk-private-secret-123456",
        },
    )
    assert config_response.status_code == 200
    config = config_response.json()
    assert config["mode"] == "user"
    assert config["effectiveModel"] == "my-private-model"
    assert config["hasApiKey"] is True
    assert config["apiKeyHint"].startswith("sk-")
    assert "3456" not in config["apiKeyHint"]
    assert config["useDemoMode"] is False
    assert "sk-private-secret" not in config_response.text

    connection = model_connection(
        {
            "apiKey": "sk-private-secret-123456",
            "baseUrl": "https://models.example.com/v1",
            "model": "my-private-model",
        }
    )
    assert connection is not None
    assert connection.api_key == "sk-private-secret-123456"
    assert connection.model == "my-private-model"
    assert model_connection(
        {
            "apiKey": "sk-private-secret-123456",
            "baseUrl": "https://models.example.com/v1",
            "model": "my-private-model",
            "useDemoMode": True,
        }
    ) is None

    demo_config = client.put(
        "/api/auth/model-config",
        headers=auth(token),
        json={
            "baseUrl": config["baseUrl"],
            "model": config["model"],
            "useDemoMode": True,
        },
    ).json()
    assert demo_config["useDemoMode"] is True
    assert demo_config["mode"] == "local-demo"
    assert demo_config["effectiveModel"] == "local-demo"
    assert demo_config["hasApiKey"] is True

    restored_config = client.put(
        "/api/auth/model-config",
        headers=auth(token),
        json={
            "baseUrl": config["baseUrl"],
            "model": config["model"],
            "useDemoMode": False,
        },
    ).json()
    assert restored_config["useDemoMode"] is False
    assert restored_config["mode"] == "user"
    assert restored_config["effectiveModel"] == "my-private-model"

    logout = client.post("/api/auth/logout", headers=auth(token))
    assert logout.status_code == 200
    assert client.get("/api/auth/me", headers=auth(token)).status_code == 401

    logged_in = client.post(
        "/api/auth/login",
        json={"email": user["email"], "password": "secure-pass-123"},
    )
    assert logged_in.status_code == 200


def test_embedding_config_uses_a_separate_key_from_chat(client: TestClient) -> None:
    registered = register(client)
    headers = auth(registered["token"])
    user_id = registered["user"]["id"]

    chat_config = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": "https://chat.example.com/v1",
            "model": "chat-model",
            "apiKey": "chat-key-111111",
        },
    )
    assert chat_config.status_code == 200
    assert chat_config.json()["embeddingMode"] == "local"
    assert chat_config.json()["hasEmbedApiKey"] is False

    embedding_config = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": "https://chat.example.com/v1",
            "model": "chat-model",
            "embedBaseUrl": "https://embed.example.com/v1",
            "embedModel": "BAAI/bge-m3",
            "embedApiKey": "embed-key-222222",
            "rerankBaseUrl": "https://rerank.example.com/v1",
            "rerankModel": "BAAI/bge-reranker-v2-m3",
            "rerankApiKey": "rerank-key-333333",
        },
    )
    assert embedding_config.status_code == 200
    payload = embedding_config.json()
    assert payload["embeddingMode"] == "remote"
    assert payload["effectiveEmbeddingModel"] == "BAAI/bge-m3"
    assert payload["hasEmbedApiKey"] is True
    assert payload["embedApiKeyHint"].startswith("embed-")
    assert "222222" not in payload["embedApiKeyHint"]
    assert "embed-key-222222" not in embedding_config.text
    assert payload["hasApiKey"] is True
    assert payload["mode"] == "user"
    assert payload["rerankerMode"] == "remote"
    assert payload["effectiveRerankerModel"] == "BAAI/bge-reranker-v2-m3"
    assert payload["hasRerankApiKey"] is True
    assert payload["rerankApiKeyHint"].startswith("rerank-")
    assert "333333" not in payload["rerankApiKeyHint"]
    assert "rerank-key-333333" not in embedding_config.text

    chat = get_user_model_config(user_id)
    embedding = get_user_embedding_config(user_id)
    reranker = get_user_reranker_config(user_id)
    assert chat["apiKey"] == "chat-key-111111"
    assert embedding["apiKey"] == "embed-key-222222"
    assert embedding["baseUrl"] == "https://embed.example.com/v1"
    assert embedding["mode"] == "remote"
    assert reranker["apiKey"] == "rerank-key-333333"
    assert reranker["baseUrl"] == "https://rerank.example.com/v1"
    assert reranker["mode"] == "remote"

    body = _request_body(
        user=registered["user"],
        session_id="embedding-key-test",
        message="查询退款规则",
        history=[],
    )
    assert body["runtime_model"]["api_key"] == "chat-key-111111"
    assert body["runtime_embedding"]["api_key"] == "embed-key-222222"
    assert body["runtime_embedding"]["force_local"] is False
    assert body["runtime_reranker"]["api_key"] == "rerank-key-333333"
    assert body["runtime_reranker"]["model"] == "BAAI/bge-reranker-v2-m3"
    assert body["runtime_reranker"]["force_local"] is False

    forced_local = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": payload["baseUrl"],
            "model": payload["model"],
            "useLocalEmbedding": True,
        },
    )
    assert forced_local.status_code == 200
    assert forced_local.json()["useLocalEmbedding"] is True
    assert forced_local.json()["embeddingMode"] == "local"
    assert forced_local.json()["hasEmbedApiKey"] is True
    assert get_user_embedding_config(user_id)["mode"] == "local"
    local_body = _request_body(
        user=registered["user"],
        session_id="embedding-local-switch-test",
        message="查询退款规则",
        history=[],
    )
    assert local_body["runtime_embedding"]["force_local"] is True
    assert local_body["runtime_embedding"]["api_key"] == ""
    assert local_body["runtime_reranker"]["api_key"] == "rerank-key-333333"

    forced_local_reranker = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": payload["baseUrl"],
            "model": payload["model"],
            "useLocalReranker": True,
        },
    )
    assert forced_local_reranker.status_code == 200
    assert forced_local_reranker.json()["useLocalReranker"] is True
    assert forced_local_reranker.json()["rerankerMode"] == "local"
    assert forced_local_reranker.json()["hasRerankApiKey"] is True
    local_rerank_body = _request_body(
        user=registered["user"],
        session_id="reranker-local-switch-test",
        message="查询退款规则",
        history=[],
    )
    assert local_rerank_body["runtime_reranker"]["force_local"] is True
    assert local_rerank_body["runtime_reranker"]["api_key"] == ""

    restored_remote = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": payload["baseUrl"],
            "model": payload["model"],
            "useLocalEmbedding": False,
        },
    )
    assert restored_remote.status_code == 200
    assert restored_remote.json()["useLocalEmbedding"] is False
    assert restored_remote.json()["embeddingMode"] == "remote"

    cleared = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": payload["baseUrl"],
            "model": payload["model"],
            "clearEmbedApiKey": True,
        },
    )
    assert cleared.status_code == 200
    assert cleared.json()["useLocalEmbedding"] is False
    assert cleared.json()["embeddingMode"] == "local"
    assert cleared.json()["hasApiKey"] is True
    assert get_user_model_config(user_id)["apiKey"] == "chat-key-111111"


def test_account_embedding_client_uses_remote_and_falls_back_locally(
    client: TestClient,
    monkeypatch,
) -> None:
    registered = register(client)
    headers = auth(registered["token"])
    client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": "https://chat.example.com/v1",
            "model": "chat-model",
            "apiKey": "chat-key-111111",
            "embedBaseUrl": "https://embed.example.com/v1",
            "embedModel": "BAAI/bge-m3",
            "embedApiKey": "embed-key-222222",
        },
    )
    config = get_user_embedding_config(registered["user"]["id"])
    called = {}

    def fake_remote(texts, *, base_url, api_key, model):
        called.update(
            {
                "count": len(texts),
                "base_url": base_url,
                "api_key": api_key,
                "model": model,
            }
        )
        return [[0.1, 0.2, 0.3] for _ in texts], f"remote:{model}"

    monkeypatch.setattr(embedding_service, "_remote_embed_texts", fake_remote)
    remote = embedding_service.embed_texts_with_fallback(["你好"], config)
    assert remote.mode == "remote"
    assert remote.dimension == 3
    assert remote.profile.startswith("remote:")
    assert called == {
        "count": 1,
        "base_url": "https://embed.example.com/v1",
        "api_key": "embed-key-222222",
        "model": "BAAI/bge-m3",
    }

    def unavailable(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(
        embedding_service,
        "_remote_embed_texts",
        unavailable,
    )
    local = embedding_service.embed_texts_with_fallback(["你好"], config)
    assert local.mode == "local"
    assert local.dimension == 128
    assert local.model == "local-hash-128"
    assert local.fallback_reason == "offline"


def test_account_reranker_uses_remote_and_falls_back_locally(
    client: TestClient,
    monkeypatch,
) -> None:
    registered = register(client)
    headers = auth(registered["token"])
    client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": "https://chat.example.com/v1",
            "model": "chat-model",
            "apiKey": "chat-key-111111",
            "rerankBaseUrl": "https://rerank.example.com/v1",
            "rerankModel": "BAAI/bge-reranker-v2-m3",
            "rerankApiKey": "rerank-key-333333",
        },
    )
    config = get_user_reranker_config(registered["user"]["id"])
    called = {}

    class FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            return {
                "results": [
                    {"index": 1, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.22},
                ]
            }

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            called.update({"url": url, **kwargs})
            return FakeResponse()

    monkeypatch.setattr(reranker_service.httpx, "Client", FakeClient)
    remote = reranker_service.rerank_texts("测试重排", ["片段一", "片段二"], config)
    assert remote.mode == "remote"
    assert remote.model == "BAAI/bge-reranker-v2-m3"
    assert remote.scores == [0.22, 0.91]
    assert called["url"] == "https://rerank.example.com/v1/rerank"
    assert called["json"]["model"] == "BAAI/bge-reranker-v2-m3"
    assert called["json"]["documents"] == ["片段一", "片段二"]
    assert called["headers"]["Authorization"] == "Bearer rerank-key-333333"

    class FailingClient(FakeClient):
        def post(self, url, **kwargs):
            raise RuntimeError("rerank offline")

    monkeypatch.setattr(reranker_service.httpx, "Client", FailingClient)
    local = reranker_service.rerank_texts("测试重排", ["片段一", "片段二"], config)
    assert local.mode == "local"
    assert local.scores is None
    assert local.fallback_reason == "rerank offline"


def test_chat_profile_cache_and_monitor_are_account_scoped(
    client: TestClient,
) -> None:
    alice = register(client)
    bob = register(client)
    shared_session_id = "same-session-id"

    alice_done = send_chat(
        client,
        alice["token"],
        message="我叫林知夏，我在产品团队",
        session_id=shared_session_id,
    )
    bob_done = send_chat(
        client,
        bob["token"],
        message="我叫林知夏，我在产品团队",
        session_id=shared_session_id,
    )

    assert alice_done["fromCache"] is False
    assert bob_done["fromCache"] is False

    alice_headers = auth(alice["token"])
    bob_headers = auth(bob["token"])
    assert client.get("/api/chat/profile", headers=alice_headers).json()["name"] == "林知夏"
    assert client.get("/api/chat/profile", headers=bob_headers).json()["name"] == "林知夏"

    assert client.delete("/api/chat/profile", headers=alice_headers).status_code == 200
    assert client.get("/api/chat/profile", headers=alice_headers).json() == {}
    assert client.get("/api/chat/profile", headers=bob_headers).json()["name"] == "林知夏"

    alice_sessions = client.get("/api/chat/sessions", headers=alice_headers).json()
    assert alice_sessions["sessions"] == [{"id": shared_session_id, "messageCount": 2}]
    assert client.delete(
        f"/api/chat/sessions/{shared_session_id}",
        headers=alice_headers,
    ).status_code == 200
    assert client.get("/api/chat/sessions", headers=alice_headers).json()["sessions"] == []
    assert client.get("/api/chat/sessions", headers=bob_headers).json()["sessions"] == [
        {"id": shared_session_id, "messageCount": 2}
    ]

    alice_stats = client.get("/api/monitor/stats", headers=alice_headers).json()
    bob_stats = client.get("/api/monitor/stats", headers=bob_headers).json()
    assert alice_stats["overview"]["totalCallsToday"] == 1
    assert bob_stats["overview"]["totalCallsToday"] == 1
    assert "cacheStats" not in alice_stats
    assert "cacheHitRate" not in alice_stats["overview"]

    assert client.put(
        "/api/monitor/budget",
        headers=alice_headers,
        json={"dailyBudget": 88},
    ).status_code == 200
    assert client.get(
        "/api/monitor/stats",
        headers=alice_headers,
    ).json()["overview"]["dailyBudget"] == 88
    assert client.get(
        "/api/monitor/stats",
        headers=bob_headers,
    ).json()["overview"]["dailyBudget"] == 50


def test_unified_sqlite_persists_accounts_usage_prompts_and_legacy_chat(
    client: TestClient,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    user_id = account["user"]["id"]
    session_id = f"sqlite-{uuid.uuid4().hex[:10]}"

    done = send_chat(
        client,
        account["token"],
        message="我叫统一存储，我在平台组",
        session_id=session_id,
    )
    assert done["fromCache"] is False

    prompt = client.post(
        "/api/prompt-library",
        headers=headers,
        json={
            "name": "SQLite 提示词",
            "related_fields": [{"name": "姓名"}],
            "remark": "验证正文入库",
            "prompt_content": "只输出 JSON 对象。",
            "source_type": "manual",
        },
    )
    assert prompt.status_code == 200

    with connect() as connection:
        user_row = connection.execute(
            "SELECT email, model_config FROM app_users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        assert user_row["email"] == account["user"]["email"]
        assert isinstance(json.loads(user_row["model_config"]), dict)
        assert connection.execute(
            "SELECT COUNT(*) AS count FROM auth_tokens WHERE user_id = ?",
            (user_id,),
        ).fetchone()["count"] == 1
        assert connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM model_usage_calls
            WHERE user_id = ? AND feature = 'chat'
            """,
            (user_id,),
        ).fetchone()["count"] == 1
        assert connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM legacy_chat_sessions
            WHERE user_id = ? AND session_id = ?
            """,
            (user_id, session_id),
        ).fetchone()["count"] == 1
        assert connection.execute(
            "SELECT COUNT(*) AS count FROM user_profiles WHERE user_id = ?",
            (user_id,),
        ).fetchone()["count"] == 1
        assert connection.execute(
            "SELECT COUNT(*) AS count FROM response_cache WHERE user_id = ?",
            (user_id,),
        ).fetchone()["count"] >= 1
        prompt_row = connection.execute(
            """
            SELECT prompt_content
            FROM user_prompt_library
            WHERE id = ? AND user_id = ?
            """,
            (prompt.json()["id"], user_id),
        ).fetchone()
        assert prompt_row["prompt_content"] == "只输出 JSON 对象。"

    for legacy_file in (
        "users.json",
        "auth_tokens.json",
        "monitor.json",
        "sessions.json",
        "profiles.json",
        "cache.json",
        "personas.json",
    ):
        assert not (settings.resolved_data_dir / legacy_file).exists()
    assert not (settings.resolved_data_dir / "prompt-library").exists()


def test_legacy_json_and_prompt_files_migrate_to_sqlite_once(
    tmp_path,
    monkeypatch,
) -> None:
    fake_settings = SimpleNamespace(
        resolved_data_dir=tmp_path,
        resolved_database_path=tmp_path / "workmind.db",
    )
    monkeypatch.setattr(database_module, "settings", fake_settings)
    init_database()

    created_at = "2026-12-19T10:00:00+08:00"
    (tmp_path / "users.json").write_text(
        json.dumps(
            {
                "usr_legacy": {
                    "id": "usr_legacy",
                    "email": "legacy@example.com",
                    "name": "旧账号",
                    "password": {
                        "salt": "00",
                        "hash": "01",
                        "iterations": 390000,
                    },
                    "modelConfig": {"baseUrl": "https://example.com/v1"},
                    "createdAt": created_at,
                    "updatedAt": created_at,
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "auth_tokens.json").write_text(
        json.dumps(
            {
                "tokens": {
                    "token-hash": {
                        "userId": "usr_legacy",
                        "createdAt": 1,
                        "expiresAt": 9_999_999_999,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "monitor.json").write_text(
        json.dumps(
            {
                "users": {
                    "usr_legacy": {
                        "dailyBudget": 88,
                        "calls": [
                            {
                                "time": created_at,
                                "feature": "chat",
                                "inputT": 10,
                                "outputT": 5,
                                "costUSD": 0.01,
                                "costCNY": 0.072,
                                "latencyMs": 120,
                                "fromCache": False,
                                "traceId": "legacy-trace",
                            }
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "sessions.json").write_text(
        json.dumps(
            {
                "usr_legacy": {
                    "legacy-session": [
                        {"role": "human", "content": "你好"},
                        {"role": "ai", "content": "你好"},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "profiles.json").write_text(
        json.dumps({"usr_legacy": {"name": "旧画像"}}, ensure_ascii=False),
        encoding="utf-8",
    )
    (tmp_path / "cache.json").write_text(
        json.dumps(
            {
                "entries": {
                    "legacy-cache": {
                        "userId": "usr_legacy",
                        "content": "缓存内容",
                        "tokens": 12,
                        "ts": 1,
                        "metadata": {},
                    }
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "personas.json").write_text(
        json.dumps(
            {
                "usr_legacy": {
                    "legacy-persona": {
                        "label": "旧人设",
                        "icon": "✨",
                        "desc": "迁移测试",
                        "prompt": "测试提示词",
                        "sortOrder": 3,
                    }
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    prompt_root = tmp_path / "prompt-library" / "usr_legacy"
    prompt_root.mkdir(parents=True)
    (prompt_root / "prompt-1.txt").write_text("旧提示词正文", encoding="utf-8")
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO user_prompt_library (
                id, user_id, prompt_name, related_fields, remark,
                source_type, prompt_content, created_at, updated_at, is_deleted
            ) VALUES (
                1, 'usr_legacy', '旧提示词', '[]', '',
                'manual', '', ?, ?, 0
            )
            """,
            (created_at, created_at),
        )
    with connect() as connection:
        connection.execute("DELETE FROM storage_migrations")

    init_database()
    with connect() as connection:
        assert connection.execute(
            "SELECT email FROM app_users WHERE user_id = 'usr_legacy'"
        ).fetchone()["email"] == "legacy@example.com"
        assert connection.execute(
            "SELECT daily_budget FROM user_budgets WHERE user_id = 'usr_legacy'"
        ).fetchone()["daily_budget"] == 88
        assert connection.execute(
            "SELECT history FROM legacy_chat_sessions"
        ).fetchone()["history"].startswith("[")
        assert json.loads(
            connection.execute(
                "SELECT profile FROM user_profiles WHERE user_id = 'usr_legacy'"
            ).fetchone()["profile"]
        )["name"] == "旧画像"
        assert connection.execute(
            "SELECT COUNT(*) AS count FROM personas WHERE user_id = 'usr_legacy'"
        ).fetchone()["count"] == 1
        assert connection.execute(
            "SELECT prompt_content FROM user_prompt_library WHERE id = 1"
        ).fetchone()["prompt_content"] == "旧提示词正文"
        first_counts = tuple(
            connection.execute(
                f"SELECT COUNT(*) AS count FROM {table}"
            ).fetchone()["count"]
            for table in (
                "app_users",
                "model_usage_calls",
                "legacy_chat_sessions",
                "response_cache",
            )
        )

    init_database()
    with connect() as connection:
        second_counts = tuple(
            connection.execute(
                f"SELECT COUNT(*) AS count FROM {table}"
            ).fetchone()["count"]
            for table in (
                "app_users",
                "model_usage_calls",
                "legacy_chat_sessions",
                "response_cache",
            )
        )
    assert second_counts == first_counts


def test_current_modules_are_mounted() -> None:
    paths = set(app.openapi().get("paths", {}))

    assert "/api/chat/stream" in paths
    assert "/api/monitor/stats" in paths
    assert "/api/auth/register" in paths
    assert "/api/auth/model-config" in paths
    assert "/api/auth/model-config/models" in paths
    assert "/api/chat/qx/stream" in paths
    assert "/api/chat/qx/resume" in paths
    assert "/api/customer-service/message" not in paths
    assert "/api/knowledge/documents" in paths
    assert "/api/knowledge/query" in paths
    assert "/api/price-compare/chat" in paths
    assert "/api/price-compare/agent/compare" in paths
    assert "/api/price-compare/agent/query" in paths
    assert "/api/price-compare/agent/report" in paths
    assert "/api/price-compare/trace/{trace_id}" in paths
    assert "/api/agent/run" not in paths
    assert "/api/workflow/templates" not in paths
    assert "/api/erp/parse" not in paths
    assert "/api/prompt/templates" not in paths


def test_discover_models_from_base_url(
    client: TestClient,
    monkeypatch,
) -> None:
    registered = register(client)
    headers = auth(registered["token"])
    assert client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": "https://models.example.com/v1",
            "model": "model-a",
            "apiKey": "sk-saved-discovery-key",
        },
    ).status_code == 200

    called = {}

    async def fake_fetch(base_url: str, api_key: str) -> list[str]:
        called.update({"base_url": base_url, "api_key": api_key})
        return ["model-a", "model-b"]

    monkeypatch.setattr(
        auth_routes,
        "fetch_available_models",
        fake_fetch,
    )
    response = client.post(
        "/api/auth/model-config/models",
        headers=headers,
        json={"baseUrl": "https://models.example.com/v1"},
    )

    assert response.status_code == 200
    assert response.json() == {"models": ["model-a", "model-b"]}
    assert called == {
        "base_url": "https://models.example.com/v1",
        "api_key": "sk-saved-discovery-key",
    }
    assert "sk-saved-discovery-key" not in response.text


def test_extract_model_ids_supports_common_response_shapes() -> None:
    assert extract_model_ids(
        {"data": [{"id": "model-b"}, {"id": "model-a"}]}
    ) == ["model-a", "model-b"]
    assert extract_model_ids({"models": ["deepseek-chat", "deepseek-reasoner"]}) == [
        "deepseek-chat",
        "deepseek-reasoner",
    ]


def test_manual_profile_is_preserved_and_account_scoped(
    client: TestClient,
) -> None:
    alice = register(client)
    bob = register(client)
    alice_headers = auth(alice["token"])
    bob_headers = auth(bob["token"])

    defaults = client.get(
        "/api/chat/personas",
        headers=alice_headers,
    ).json()["personas"]
    assert [item["id"] for item in defaults] == ["general", "tech"]
    assert [item["label"] for item in defaults] == ["通用助手", "技术顾问"]
    assert all(item["isDefault"] for item in defaults)

    saved = client.put(
        "/api/chat/profile",
        headers=alice_headers,
        json={
            "name": "手动姓名",
            "dept": "安全团队",
            "techLevel": "高级",
            "currentGoal": "研究知识库隔离",
            "primaryStack": ["Python", "FastAPI"],
            "prefersShort": True,
            "prefersCode": True,
            "autoExtract": True,
        },
    )
    assert saved.status_code == 200
    assert saved.json()["manualFields"] == [
        "currentGoal",
        "dept",
        "name",
        "prefersCode",
        "prefersShort",
        "primaryStack",
        "techLevel",
    ]

    send_chat(
        client,
        alice["token"],
        message="我叫自动姓名，我在产品团队，我的目标是学习 React，回答简短，带代码示例",
        session_id="manual-profile-chat",
    )
    alice_profile = client.get(
        "/api/chat/profile",
        headers=alice_headers,
    ).json()
    assert alice_profile["name"] == "手动姓名"
    assert alice_profile["dept"] == "安全团队"
    assert alice_profile["currentGoal"] == "研究知识库隔离"
    assert alice_profile["primaryStack"] == ["Python", "FastAPI"]
    assert client.get("/api/chat/profile", headers=bob_headers).json() == {}


def test_custom_personas_can_be_managed_per_account(client: TestClient) -> None:
    alice = register(client)
    bob = register(client)
    alice_headers = auth(alice["token"])
    bob_headers = auth(bob["token"])

    created = client.post(
        "/api/chat/personas",
        headers=alice_headers,
        json={
            "label": "项目顾问",
            "icon": "🧭",
            "desc": "只讨论项目规划",
            "prompt": "你是严谨的项目管理顾问，回答时优先给出里程碑和风险。",
        },
    )
    assert created.status_code == 200
    persona = created.json()
    assert persona["custom"] is True

    alice_roles = client.get("/api/chat/roles", headers=alice_headers).json()["roles"]
    bob_roles = client.get("/api/chat/roles", headers=bob_headers).json()["roles"]
    assert persona["id"] in {item["id"] for item in alice_roles}
    assert persona["id"] not in {item["id"] for item in bob_roles}

    updated = client.put(
        f"/api/chat/personas/{persona['id']}",
        headers=alice_headers,
        json={
            "label": "项目规划顾问",
            "icon": "🧭",
            "desc": "项目排期与风险",
            "prompt": "你是项目规划顾问，重点输出排期、负责人和风险。",
        },
    )
    assert updated.status_code == 200
    assert updated.json()["label"] == "项目规划顾问"

    assert client.delete(
        f"/api/chat/personas/{persona['id']}",
        headers=bob_headers,
    ).status_code == 404
    assert client.delete(
        f"/api/chat/personas/{persona['id']}",
        headers=alice_headers,
    ).status_code == 200

    assert client.delete(
        "/api/chat/personas/general",
        headers=alice_headers,
    ).status_code == 200
    assert client.delete(
        "/api/chat/personas/tech",
        headers=alice_headers,
    ).status_code == 200
    assert client.get(
        "/api/chat/personas",
        headers=alice_headers,
    ).json()["personas"] == []
    assert client.get(
        "/api/chat/personas",
        headers=alice_headers,
    ).json()["personas"] == []
    assert len(client.get(
        "/api/chat/personas",
        headers=bob_headers,
    ).json()["personas"]) == 2

    assert client.delete(
        "/api/chat/personas/default",
        headers=alice_headers,
    ).status_code == 404


def test_knowledge_copilot_ingests_filters_and_cites_documents(
    client: TestClient,
) -> None:
    alice = register(client)
    bob = register(client)
    alice_headers = auth(alice["token"])
    bob_headers = auth(bob["token"])

    inactive = client.post(
        "/api/knowledge/documents",
        headers=alice_headers,
        json={
            "title": "差旅制度 V1",
            "content": "## 4.2 住宿标准\nP6 在上海住宿标准为 500 元。",
            "category": "travel",
            "version": "1.0",
            "status": "inactive",
        },
    )
    assert inactive.status_code == 200
    active = client.post(
        "/api/knowledge/documents",
        headers=alice_headers,
        json={
            "title": "差旅制度 V3",
            "content": (
                "## 4.2 住宿标准\n"
                "P6 员工在上海出差，住宿标准为 600 元/晚。"
                "超过标准需要部门负责人审批。"
            ),
            "category": "travel",
            "version": "3.0",
            "status": "active",
        },
    )
    assert active.status_code == 200
    assert active.json()["chunkCount"] >= 1

    answer = client.post(
        "/api/knowledge/query",
        headers=alice_headers,
        json={"question": "P6 在上海住宿标准是多少？", "history": []},
    )
    assert answer.status_code == 200
    payload = answer.json()
    assert "600" in payload["answer"]
    assert payload["insufficientEvidence"] is False
    assert payload["citations"][0]["documentId"] == active.json()["documentId"]
    assert "4.2" in payload["citations"][0]["section"]
    assert {item["node"] for item in payload["stages"]} >= {
        "rewrite",
        "retrieve",
        "rerank",
        "generate",
    }

    assert client.get(
        "/api/knowledge/documents",
        headers=bob_headers,
    ).json()["documents"] == []
    bob_answer = client.post(
        "/api/knowledge/query",
        headers=bob_headers,
        json={"question": "P6 在上海住宿标准是多少？"},
    ).json()
    assert bob_answer["insufficientEvidence"] is True
    assert bob_answer["citations"] == []


def test_knowledge_ingest_uses_account_embedding_api(client: TestClient, monkeypatch) -> None:
    account = register(client)
    headers = auth(account["token"])
    saved = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": "https://chat.example.com/v1",
            "model": "chat-model",
            "apiKey": "chat-key-111111",
            "embedBaseUrl": "https://embed.example.com/v1",
            "embedModel": "BAAI/bge-m3",
            "embedApiKey": "embed-key-222222",
        },
    )
    assert saved.status_code == 200

    def fake_remote(texts, *, base_url, api_key, model):
        assert base_url == "https://embed.example.com/v1"
        assert api_key == "embed-key-222222"
        assert model == "BAAI/bge-m3"
        return [[0.25, 0.5, 0.75] for _ in texts], f"remote:{model}"

    monkeypatch.setattr(embedding_service, "_remote_embed_texts", fake_remote)
    created = client.post(
        "/api/knowledge/documents",
        headers=headers,
        json={
            "title": "远程向量测试",
            "content": "## 规则\n远程 Embedding 已用于这份资料。",
            "category": "general",
            "version": "1.0",
        },
    )
    assert created.status_code == 200
    assert created.json()["embeddingMode"] == "remote"
    assert created.json()["embeddingModel"] == "BAAI/bge-m3"

    with transaction() as connection:
        rows = connection.execute(
            """
            SELECT embedding_dimension, embedding_profile
            FROM knowledge_chunks
            WHERE user_id = ?
            """,
            (account["user"]["id"],),
        ).fetchall()
    assert rows
    assert {row["embedding_dimension"] for row in rows} == {3}
    assert all(str(row["embedding_profile"]).startswith("remote:") for row in rows)

    answer = client.post(
        "/api/knowledge/query",
        headers=headers,
        json={"question": "远程 Embedding 已用在哪里？", "history": []},
    )
    assert answer.status_code == 200
    assert answer.json()["citations"][0]["title"] == "远程向量测试"

    forced_local = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": "https://chat.example.com/v1",
            "model": "chat-model",
            "useLocalEmbedding": True,
        },
    )
    assert forced_local.status_code == 200
    assert forced_local.json()["embeddingMode"] == "local"
    assert forced_local.json()["hasEmbedApiKey"] is True
    with transaction() as connection:
        rows = connection.execute(
            """
            SELECT embedding_dimension, embedding_profile
            FROM knowledge_chunks
            WHERE user_id = ?
            """,
            (account["user"]["id"],),
        ).fetchall()
    assert {row["embedding_dimension"] for row in rows} == {128}
    assert all(
        str(row["embedding_profile"]).startswith("local:")
        for row in rows
    )


def test_knowledge_rerank_uses_account_reranker(
    client: TestClient,
    monkeypatch,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    saved = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": "https://chat.example.com/v1",
            "model": "chat-model",
            "apiKey": "chat-key-111111",
            "rerankBaseUrl": "https://rerank.example.com/v1",
            "rerankModel": "BAAI/bge-reranker-v2-m3",
            "rerankApiKey": "rerank-key-333333",
        },
    )
    assert saved.status_code == 200
    created = client.post(
        "/api/knowledge/documents",
        headers=headers,
        json={
            "title": "重排测试文档",
            "content": "## 规则\n报销申请需要部门负责人审批。",
            "category": "general",
            "version": "1.0",
        },
    )
    assert created.status_code == 200
    called = {}

    def fake_rerank(query, texts, config):
        called.update({"query": query, "texts": texts, "config": config})
        return reranker_service.RerankResult(
            scores=[0.96 for _ in texts],
            mode="remote",
            model=str(config["model"]),
        )

    monkeypatch.setattr(knowledge_service, "rerank_texts", fake_rerank)
    answer = client.post(
        "/api/knowledge/query",
        headers=headers,
        json={"question": "报销需要谁审批？", "history": []},
    )
    assert answer.status_code == 200
    payload = answer.json()
    assert payload["citations"][0]["title"] == "重排测试文档"
    rerank_stage = next(
        stage for stage in payload["stages"] if stage["node"] == "rerank"
    )
    assert rerank_stage["rerankMode"] == "remote"
    assert rerank_stage["rerankModel"] == "BAAI/bge-reranker-v2-m3"
    assert called["config"]["apiKey"] == "rerank-key-333333"


def test_knowledge_trace_is_unified_and_account_scoped(
    client: TestClient,
) -> None:
    alice = register(client)
    bob = register(client)
    alice_headers = auth(alice["token"])
    created = client.post(
        "/api/knowledge/documents",
        headers=alice_headers,
        json={
            "title": "个人知识库测试",
            "content": "## 规定\n个人知识库的每个查询都需要记录 Trace。",
            "category": "general",
            "version": "1.0",
        },
    )
    assert created.status_code == 200
    answer = client.post(
        "/api/knowledge/query",
        headers=alice_headers,
        json={"question": "个人知识库查询需要记录什么？", "history": []},
    )
    assert answer.status_code == 200
    trace_id = answer.json()["traceId"]
    assert trace_id.startswith("rag_")

    detail = client.get(
        f"/api/traces/{trace_id}",
        headers=alice_headers,
    )
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["trace"]["traceType"] == "knowledge"
    event_types = {event["event_type"] for event in payload["events"]}
    assert {
        "knowledge.rewrite",
        "knowledge.retrieve",
        "knowledge.rerank",
        "knowledge.generate",
    }.issubset(event_types)

    listed = client.get(
        f"/api/traces?query={trace_id}",
        headers=alice_headers,
    ).json()["traces"]
    assert listed[0]["traceId"] == trace_id
    assert listed[0]["traceType"] == "knowledge"
    assert listed[0]["query"] == "个人知识库查询需要记录什么？"
    assert client.get(
        f"/api/traces/{trace_id}",
        headers=auth(bob["token"]),
    ).status_code == 404


def test_price_compare_agents_and_blackboard_report_without_refetch(
    client: TestClient,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    session_id = f"price-session-{uuid.uuid4().hex[:8]}"

    compared = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={"message": "我要买袜子，给我份报告", "session_id": session_id},
    )
    assert compared.status_code == 200
    payload = compared.json()
    assert payload["status"] == "ok"
    assert payload["which_agent"] == "compare+report"
    assert payload["data"]["kind"] == "compare"
    assert set(payload["data"]["groups"]) == {"taobao", "pdd", "jd"}
    assert all(
        len(payload["data"]["groups"][platform]) == 10
        for platform in ("taobao", "pdd", "jd")
    )
    assert len(payload["data"]["rows"]) == 30
    assert "| 平台 | 商品名 | 价格 |" in payload["data_text"]
    assert "## 结论" in payload["report_text"]
    assert "## 对比" in payload["report_text"]
    assert "## 建议" in payload["report_text"]
    assert "## 风险" in payload["report_text"]
    assert payload["trace_id"].startswith("price-")

    report_only = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={"message": "把这些分析一下", "session_id": session_id},
    )
    assert report_only.status_code == 200
    report_payload = report_only.json()
    assert report_payload["which_agent"] == "report"
    assert report_payload["report_text"]
    trace = client.get(
        f"/api/price-compare/trace/{report_payload['trace_id']}",
        headers=headers,
    )
    assert trace.status_code == 200
    stages = {event["stage"] for event in trace.json()["events"]}
    assert "main_agent.decision" in stages
    assert "report_agent.run" in stages
    assert not any(stage.startswith(("compare.", "query.", "nl2sql.")) for stage in stages)

    follow_up = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": "比较一下那个更划算",
            "session_id": session_id,
            "history": [
                {"role": "user", "content": "我要买袜子，给我份报告"},
                {"role": "assistant", "content": "袜子三平台比价结果和报告"},
            ],
        },
    )
    assert follow_up.status_code == 200
    follow_payload = follow_up.json()
    assert follow_payload["which_agent"] == "report"
    assert follow_payload["report_text"]
    follow_trace = client.get(
        f"/api/price-compare/trace/{follow_payload['trace_id']}",
        headers=headers,
    ).json()
    follow_stages = [event["stage"] for event in follow_trace["events"]]
    assert "compare_agent.run" not in follow_stages
    assert "query_agent.run" not in follow_stages
    assert "report_agent.run" in follow_stages

    other = register(client)
    assert client.get(
        f"/api/price-compare/trace/{report_payload['trace_id']}",
        headers=auth(other["token"]),
    ).status_code == 404


def test_price_query_then_report_is_multi_hop_without_new_compare(
    client: TestClient,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    response = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": "查淘宝低于 100、评分大于 4.5 的袜子 20 条，给份报告",
            "session_id": f"price-query-{uuid.uuid4().hex[:8]}",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["which_agent"] == "query+report"
    rows = payload["data"]["rows"]
    assert rows
    assert all(row["platform"] == "taobao" for row in rows)
    assert all(row["price"] <= 100 for row in rows)
    assert all(row["score"] > 4.5 for row in rows)
    assert len(rows) <= 20
    assert "只有淘宝有数据" in payload["report_text"]

    trace = client.get(
        f"/api/price-compare/trace/{payload['trace_id']}",
        headers=headers,
    ).json()
    stages = {event["stage"] for event in trace["events"]}
    assert "query_agent.run" in stages
    assert "report_agent.run" in stages
    assert not any(stage.startswith("compare.") for stage in stages)


def test_price_count_question_uses_count_sql_without_fake_keyword(
    client: TestClient,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    expected = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": "京东有30条数据吗？",
            "session_id": "price-count-yes",
        },
    )
    assert expected.status_code == 200
    payload = expected.json()
    assert payload["status"] == "ok"
    assert payload["which_agent"] == "query"
    data = payload["data"]
    assert data["rowType"] == "count"
    assert data["queryMode"] == "count"
    assert data["count"] == 30
    assert data["expectedCount"] == 30
    assert "是的" in data["answerText"]
    assert "30" in data["answerText"]
    assert data["sql"] == (
        "SELECT COUNT(*) AS count FROM jd_goods WHERE user_id = ?"
    )
    assert "数据" not in data["sql"]

    trace = client.get(
        f"/api/traces/{payload['trace_id']}",
        headers=headers,
    ).json()
    query_event = next(
        event
        for event in trace["events"]
        if event["event_type"] == "query_agent.run"
    )
    assert query_event["payload"]["detail"]["queryMode"] == "count"
    assert query_event["payload"]["detail"]["count"] == 30
    assert "统计到 30 条" in query_event["payload"]["message"]
    event_types = [event["event_type"] for event in trace["events"]]
    assert event_types == [
        "http.request",
        "main_agent.decision",
        "query_agent.run",
        "main_agent.decision",
        "output.response",
    ]

    open_count = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": "当前京东库里有多少商品数据",
            "session_id": "price-count-open",
        },
    ).json()
    assert open_count["status"] == "ok"
    assert open_count["data"]["count"] == 30
    assert open_count["data"]["expectedCount"] is None
    assert "当前共有 30 条商品数据" in open_count["data"]["answerText"]


def test_price_general_question_routes_to_chat_agent(client: TestClient) -> None:
    account = register(client)
    headers = auth(account["token"])
    response = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={"message": "你好，你能做什么？", "session_id": "price-chat-agent"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["which_agent"] == "chat"
    assert payload["data"] is None
    assert "比较" in payload["message"]
    assert "查询" in payload["message"]
    assert "报告" in payload["message"]
    trace = client.get(
        f"/api/price-compare/trace/{payload['trace_id']}",
        headers=headers,
    ).json()
    event_types = [event["stage"] for event in trace["events"]]
    assert event_types == [
        "http.request",
        "main_agent.decision",
        "chat_agent.run",
        "main_agent.decision",
        "output.response",
    ]


def test_price_chat_history_is_persisted_and_account_scoped(
    client: TestClient,
) -> None:
    alice = register(client)
    bob = register(client)
    alice_headers = auth(alice["token"])
    bob_headers = auth(bob["token"])
    session_id = f"price_history_{uuid.uuid4().hex[:10]}"
    user_message_id = "price-user-history-1"
    assistant_message_id = "price-ai-history-1"
    response = client.post(
        "/api/price-compare/chat",
        headers=alice_headers,
        json={
            "message": "当前淘宝有多少商品",
            "session_id": session_id,
            "userMessageId": user_message_id,
            "assistantMessageId": assistant_message_id,
        },
    )
    assert response.status_code == 200
    assert response.json()["which_agent"] == "query"

    sessions = client.get(
        "/api/price-compare/sessions",
        headers=alice_headers,
    ).json()["sessions"]
    assert len(sessions) == 1
    assert sessions[0]["id"] == session_id
    assert sessions[0]["title"] == "当前淘宝有多少商品"
    assert sessions[0]["messageCount"] == 2
    assert client.get(
        "/api/price-compare/sessions",
        headers=bob_headers,
    ).json()["sessions"] == []

    detail = client.get(
        f"/api/price-compare/sessions/{session_id}",
        headers=alice_headers,
    )
    assert detail.status_code == 200
    messages = detail.json()["messages"]
    assert [item["id"] for item in messages] == [
        user_message_id,
        assistant_message_id,
    ]
    assert messages[0]["content"] == "当前淘宝有多少商品"
    assert messages[1]["response"]["which_agent"] == "query"
    assert messages[1]["response"]["data"]["rowType"] == "count"
    assert messages[1]["response"]["data"]["count"] == 30
    assert client.get(
        f"/api/price-compare/sessions/{session_id}",
        headers=bob_headers,
    ).status_code == 404

    assert client.delete(
        f"/api/price-compare/sessions/{session_id}",
        headers=bob_headers,
    ).status_code == 404
    assert client.delete(
        f"/api/price-compare/sessions/{session_id}",
        headers=alice_headers,
    ).status_code == 200
    assert client.get(
        f"/api/price-compare/sessions/{session_id}",
        headers=alice_headers,
    ).status_code == 404


def test_price_write_generates_audit_task_and_approved_change_is_audited(
    client: TestClient,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    queried = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": "拉淘宝 10 条袜子",
            "session_id": f"price-audit-{uuid.uuid4().hex[:8]}",
        },
    ).json()
    record = queried["data"]["rows"][0]
    assert record["platform"] == "taobao"

    task_response = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": f"把淘宝 id {record['id']} 的价格改成 18.88",
            "session_id": "price-audit-session",
        },
    )
    assert task_response.status_code == 200
    pending = task_response.json()
    assert pending["status"] == "awaiting_human_approval"
    assert pending["which_agent"] == "human_approval"
    task_id = pending["data"]["id"]
    assert pending["data"]["status"] == "pending"
    assert pending["data"]["traceId"] == pending["trace_id"]

    tasks = client.get(
        "/api/price-compare/audit-tasks",
        headers=headers,
    ).json()["tasks"]
    assert tasks[0]["id"] == task_id
    assert tasks[0]["previewSql"].startswith("UPDATE taobao_goods SET price = ?")

    other = register(client)
    assert client.post(
        f"/api/price-compare/audit-tasks/{task_id}/review",
        headers=auth(other["token"]),
        json={"decision": "approved"},
    ).status_code == 404

    approved = client.post(
        f"/api/price-compare/audit-tasks/{task_id}/review",
        headers=headers,
        json={"decision": "approved"},
    )
    assert approved.status_code == 200
    assert approved.json()["task"]["status"] == "approved"
    assert approved.json()["task"]["resultRows"] == 1

    changes = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={"message": "袜子降了多少", "session_id": "price-audit-session"},
    )
    assert changes.status_code == 200
    change_payload = changes.json()
    assert change_payload["which_agent"] == "query"
    assert change_payload["data"]["rowType"] == "price_change"
    assert change_payload["data"]["rows"][0]["price"] == 18.88
    assert change_payload["data"]["rows"][0]["oldPrice"] == record["price"]

    original_trace = client.get(
        f"/api/price-compare/trace/{pending['trace_id']}",
        headers=headers,
    ).json()
    original_stages = {event["stage"] for event in original_trace["events"]}
    assert {
        "human_approval_agent.run",
        "human_approval.approved",
        "human_approval.executed",
    }.issubset(original_stages)


def test_price_nl2sql_uses_pydantic_validation() -> None:
    valid = ModelQueryPlan.model_validate(
        {
            "platform": "taobao",
            "keyword": "袜子",
            "priceMin": 20,
            "priceMax": 100,
            "scoreMin": 4.5,
            "scoreExclusive": True,
            "sort": "score_desc",
            "limit": 20,
            "hours": 24,
            "needClarify": False,
        }
    )
    assert valid.limit == 20
    assert valid.platform == "taobao"
    count_valid = ModelQueryPlan.model_validate(
        {
            "platform": "jd",
            "queryMode": "count",
            "expectedCount": 30,
            "keyword": None,
        }
    )
    assert count_valid.queryMode == "count"
    assert count_valid.expectedCount == 30

    with pytest.raises(ValidationError):
        ModelQueryPlan.model_validate(
            {
                "platform": "taobao",
                "keyword": "袜子",
                "priceMin": 200,
                "priceMax": 100,
            }
        )
    with pytest.raises(ValidationError):
        ModelQueryPlan.model_validate(
            {"platform": "sqlite_master", "keyword": "袜子"}
        )
    with pytest.raises(ValidationError):
        ModelQueryPlan.model_validate(
            {
                "platform": "taobao",
                "keyword": "袜子",
                "limit": 201,
                "unexpected": True,
            }
        )
    with pytest.raises(ValidationError):
        SQLQuerySpec.model_validate(
            {
                "platform": "taobao",
                "user_id": "usr_1",
                "keyword": "袜子'; DROP TABLE taobao_goods;--",
                "limit": 10,
            }
        )
    spec = SQLQuerySpec.model_validate(
        {
            "platform": "jd",
            "user_id": "usr_1",
            "keyword": "袜子",
            "priceMax": 100,
            "scoreMin": 4.5,
            "sort": "price_asc",
            "limit": 10,
        }
    )
    assert spec.platform == "jd"
    assert spec.limit == 10
    count_spec = SQLQuerySpec.model_validate(
        {
            "platform": "jd",
            "user_id": "usr_1",
            "queryMode": "count",
            "limit": 10,
        }
    )
    assert count_spec.queryMode == "count"


def test_price_insert_and_delete_need_explicit_human_approval(
    client: TestClient,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    insert_pending = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": "在淘宝新增商品，名称机械键盘，价格 199，销量 500，评分 4.8",
            "session_id": "price-hitl-insert",
        },
    ).json()
    assert insert_pending["status"] == "awaiting_human_approval"
    assert insert_pending["which_agent"] == "human_approval"
    insert_task = insert_pending["data"]
    assert insert_task["action"] == "insert"
    assert insert_task["status"] == "pending"
    assert insert_task["previewSql"].startswith("INSERT INTO taobao_goods")

    before_approval = client.post(
        "/api/price-compare/agent/query",
        headers=headers,
        json={"text": "拉淘宝 10 条机械键盘"},
    ).json()
    assert before_approval["data"]["rows"] == []

    approved_insert = client.post(
        f"/api/price-compare/audit-tasks/{insert_task['id']}/review",
        headers=headers,
        json={"decision": "approved"},
    )
    assert approved_insert.status_code == 200
    assert approved_insert.json()["task"]["resultRows"] == 1
    inserted = client.post(
        "/api/price-compare/agent/query",
        headers=headers,
        json={"text": "拉淘宝 10 条机械键盘"},
    ).json()["data"]["rows"]
    assert len(inserted) == 1
    assert inserted[0]["name"] == "机械键盘"
    record_id = inserted[0]["id"]

    delete_pending = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": f"删除淘宝 id {record_id}",
            "session_id": "price-hitl-delete",
        },
    ).json()
    assert delete_pending["status"] == "awaiting_human_approval"
    assert delete_pending["data"]["action"] == "delete"
    still_there = client.post(
        "/api/price-compare/agent/query",
        headers=headers,
        json={"text": "拉淘宝 10 条机械键盘"},
    ).json()["data"]["rows"]
    assert len(still_there) == 1

    rejected_delete = client.post(
        f"/api/price-compare/audit-tasks/{delete_pending['data']['id']}/review",
        headers=headers,
        json={"decision": "rejected", "reason": "人工拒绝删除"},
    )
    assert rejected_delete.status_code == 200
    assert rejected_delete.json()["task"]["status"] == "rejected"
    after_reject = client.post(
        "/api/price-compare/agent/query",
        headers=headers,
        json={"text": "拉淘宝 10 条机械键盘"},
    ).json()["data"]["rows"]
    assert len(after_reject) == 1

    delete_again = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": f"删除淘宝 id {record_id}",
            "session_id": "price-hitl-delete-2",
        },
    ).json()
    approved_delete = client.post(
        f"/api/price-compare/audit-tasks/{delete_again['data']['id']}/review",
        headers=headers,
        json={"decision": "approved"},
    )
    assert approved_delete.status_code == 200
    assert approved_delete.json()["task"]["resultRows"] == 1
    after_delete = client.post(
        "/api/price-compare/agent/query",
        headers=headers,
        json={"text": "拉淘宝 10 条机械键盘"},
    ).json()["data"]["rows"]
    assert after_delete == []


def test_price_read_by_id_and_bulk_update_delete_with_human_approval(
    client: TestClient,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    user_id = account["user"]["id"]
    listed = client.post(
        "/api/price-compare/agent/query",
        headers=headers,
        json={"text": "拉淘宝 10 条袜子"},
    ).json()["data"]["rows"]
    assert listed
    record = listed[0]

    by_id = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={"message": f"查看淘宝 id {record['id']}", "session_id": "price-read-id"},
    ).json()
    assert by_id["status"] == "ok"
    assert by_id["which_agent"] == "query"
    assert len(by_id["data"]["rows"]) == 1
    assert by_id["data"]["rows"][0]["id"] == record["id"]
    assert by_id["data"]["rows"][0]["name"] == record["name"]

    bulk_update = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": "把淘宝低于50的袜子评分改成4.9",
            "session_id": "price-bulk-update",
        },
    ).json()
    assert bulk_update["status"] == "awaiting_human_approval"
    assert bulk_update["which_agent"] == "human_approval"
    update_task = bulk_update["data"]
    assert update_task["action"] == "update"
    assert update_task["operation"]["recordId"] is None
    assert update_task["operation"]["newScore"] == 4.9
    assert update_task["operation"]["filterPriceMax"] == 50
    assert update_task["operation"]["filterPriceMaxExclusive"] is True

    updated = client.post(
        f"/api/price-compare/audit-tasks/{update_task['id']}/review",
        headers=headers,
        json={"decision": "approved"},
    )
    assert updated.status_code == 200
    assert updated.json()["task"]["resultRows"] > 0
    filtered = client.post(
        "/api/price-compare/agent/query",
        headers=headers,
        json={"text": "淘宝低于50的袜子 20 条"},
    ).json()["data"]["rows"]
    assert filtered
    assert all(row["score"] == 4.9 for row in filtered)

    with transaction() as connection:
        before_count = sum(
            connection.execute(
                f"""
                SELECT COUNT(*) AS count FROM {table}
                WHERE user_id = ?
                  AND (name LIKE '%袜%' OR keyword = '袜子')
                  AND price > 40
                """,
                (user_id,),
            ).fetchone()["count"]
            for table in ("taobao_goods", "pdd_goods", "jd_goods")
        )
    assert before_count > 0
    bulk_delete = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": "将数据库中价格高于40的袜子都删掉",
            "session_id": "price-bulk-delete",
        },
    ).json()
    assert bulk_delete["status"] == "awaiting_human_approval"
    delete_task = bulk_delete["data"]
    assert delete_task["action"] == "delete"
    assert delete_task["operation"]["recordId"] is None
    assert delete_task["operation"]["priceMin"] == 40
    assert delete_task["operation"]["priceMinExclusive"] is True
    assert "确认后将删除" in bulk_delete["message"]

    with transaction() as connection:
        still_there = sum(
            connection.execute(
                f"""
                SELECT COUNT(*) AS count FROM {table}
                WHERE user_id = ?
                  AND (name LIKE '%袜%' OR keyword = '袜子')
                  AND price > 40
                """,
                (user_id,),
            ).fetchone()["count"]
            for table in ("taobao_goods", "pdd_goods", "jd_goods")
        )
    assert still_there == before_count

    deleted = client.post(
        f"/api/price-compare/audit-tasks/{delete_task['id']}/review",
        headers=headers,
        json={"decision": "approved"},
    )
    assert deleted.status_code == 200
    assert deleted.json()["task"]["resultRows"] == before_count
    with transaction() as connection:
        after_count = sum(
            connection.execute(
                f"""
                SELECT COUNT(*) AS count FROM {table}
                WHERE user_id = ?
                  AND (name LIKE '%袜%' OR keyword = '袜子')
                  AND price > 40
                """,
                (user_id,),
            ).fetchone()["count"]
            for table in ("taobao_goods", "pdd_goods", "jd_goods")
        )
    assert after_count == 0


def test_price_compare_langgraph_uses_account_model_and_unified_trace(
    client: TestClient,
    monkeypatch,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    saved = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": "https://chat.example.com/v1",
            "model": "chat-model",
            "apiKey": "chat-key-111111",
        },
    )
    assert saved.status_code == 200
    calls: list[str] = []

    async def fake_complete(messages, **kwargs):
        system = messages[0].content
        human = messages[1].content
        if "主 Agent（Supervisor）" in system:
            if "执行历史：[]" in human:
                calls.append("main_query")
                next_agent = "query_agent"
            elif '"agent": "query_agent"' in human and '"agent": "report_agent"' not in human:
                calls.append("main_report")
                next_agent = "report_agent"
            else:
                calls.append("main_finalize")
                next_agent = "finalize"
            content = json.dumps(
                {
                    "next": next_agent,
                    "keyword": "袜子",
                    "filters": {
                        "priceMin": None,
                        "priceMax": 100,
                        "scoreMin": None,
                        "salesMin": None,
                    },
                    "reason": "先查库再生成报告",
                },
                ensure_ascii=False,
            )
        elif "条件解析器" in system:
            calls.append("query")
            content = json.dumps(
                {
                    "platform": "taobao",
                    "keyword": "袜子",
                    "priceMin": None,
                    "priceMax": 100,
                    "scoreMin": None,
                    "scoreExclusive": False,
                    "salesMin": None,
                    "sort": "score_desc",
                    "limit": 7,
                    "hours": None,
                    "needClarify": False,
                    "clarifyQuestion": None,
                },
                ensure_ascii=False,
            )
        elif "表达润色器" in system:
            calls.append("report")
            template = human.split("待润色报告：\n", 1)[1]
            content = template.replace("综合最优为", "综合推荐")
        else:
            raise AssertionError(f"unexpected prompt: {system[:80]}")
        return Completion(
            content=content,
            input_tokens=120,
            output_tokens=45,
            latency_ms=18,
            fallback=False,
        )

    monkeypatch.setattr(
        price_service,
        "model_connection",
        lambda _config=None: object(),
    )
    monkeypatch.setattr(price_service, "complete_llm", fake_complete)
    response = client.post(
        "/api/price-compare/chat",
        headers=headers,
        json={
            "message": "查淘宝低于 100 的袜子，给份报告",
            "session_id": "price-llm-session",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["which_agent"] == "query+report"
    assert len(payload["data"]["rows"]) == 7
    assert "综合推荐" in payload["report_text"]
    assert calls == [
        "main_query",
        "query",
        "main_report",
        "report",
        "main_finalize",
    ]

    unified = client.get(
        f"/api/traces/{payload['trace_id']}",
        headers=headers,
    )
    assert unified.status_code == 200
    trace_payload = unified.json()
    assert trace_payload["trace"]["traceType"] == "price"
    event_types = {item["event_type"] for item in trace_payload["events"]}
    assert {
        "main_agent.decision",
        "query_agent.run",
        "report_agent.run",
        "output.response",
    }.issubset(event_types)
    assert len(trace_payload["events"]) <= 8
    main_events = [
        item
        for item in trace_payload["events"]
        if item["event_type"] == "main_agent.decision"
    ]
    assert len(main_events) == 3
    first_main_detail = main_events[0]["payload"]["detail"]
    assert first_main_detail["selectedAgent"] == "query_agent"
    assert first_main_detail["modelCall"]["agent"] == "main_agent"
    assert "查淘宝低于 100 的袜子" in first_main_detail["modelCall"]["input"]["user"]
    assert "system" not in first_main_detail["modelCall"]["input"]
    assert first_main_detail["modelCall"]["input"]["systemPromptExposed"] is False
    assert "query_agent" in first_main_detail["modelCall"]["output"]
    assert main_events[1]["payload"]["detail"]["selectedAgent"] == "report_agent"
    assert main_events[2]["payload"]["detail"]["selectedAgent"] == "finalize"
    query_event = next(
        item
        for item in trace_payload["events"]
        if item["event_type"] == "query_agent.run"
    )
    query_detail = query_event["payload"]["detail"]
    assert query_detail["modelCall"]["agent"] == "query_agent"
    assert query_detail["modelCall"]["validation"] == "pydantic_passed"
    assert query_detail["modelCall"]["input"]["user"]
    assert "taobao" in query_detail["modelCall"]["output"]
    report_event = next(
        item
        for item in trace_payload["events"]
        if item["event_type"] == "report_agent.run"
    )
    report_detail = report_event["payload"]["detail"]
    assert report_detail["modelCall"]["agent"] == "report_agent"
    assert report_detail["modelCall"]["validation"] == "numbers_passed"
    assert "待润色报告" in report_detail["modelCall"]["input"]["user"]
    assert "综合推荐" in report_detail["modelCall"]["output"]
    assert "综合推荐" in report_detail["report"]
    request_event = trace_payload["events"][0]
    assert request_event["event_type"] == "http.request"
    assert request_event["payload"]["detail"]["framework"] == "langgraph"

    listed = client.get(
        f"/api/traces?query={payload['trace_id']}",
        headers=headers,
    ).json()["traces"]
    assert listed[0]["traceType"] == "price"
    assert listed[0]["traceId"] == payload["trace_id"]

    monitor = client.get("/api/monitor/stats", headers=headers).json()
    features = {item["feature"]: item for item in monitor["byFeature"]}
    for feature, label in (
        ("price-main", "比价主 Agent"),
        ("price-query", "比价查库 Agent"),
        ("price-report", "比价报告 Agent"),
    ):
        assert features[feature]["label"] == label
    assert features["price-main"]["calls"] == 3
    assert features["price-main"]["tokens"] == 3 * (120 + 45)
    assert features["price-query"]["calls"] == 1
    assert features["price-query"]["tokens"] == 120 + 45
    assert features["price-report"]["calls"] == 1
    assert features["price-report"]["tokens"] == 120 + 45


def test_unified_trace_hides_system_prompts_from_existing_records(
    client: TestClient,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    trace_id = f"price-legacy-{uuid.uuid4().hex[:10]}"
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO trace_log (
                trace_id, user_id, stage, level, message,
                detail, duration_ms, created_at
            ) VALUES (?, ?, ?, 'info', ?, ?, 10, ?)
            """,
            (
                trace_id,
                account["user"]["id"],
                "main_agent.decision",
                "历史模型记录",
                json.dumps(
                    {
                        "modelCall": {
                            "agent": "main_agent",
                            "input": {
                                "system": "TOP SECRET SYSTEM PROMPT",
                                "user": "公开输入",
                            },
                            "output": "公开输出",
                        }
                    },
                    ensure_ascii=False,
                ),
                "2026-12-19T12:00:00+00:00",
            ),
        )
    response = client.get(
        f"/api/traces/{trace_id}",
        headers=headers,
    )
    assert response.status_code == 200
    assert "TOP SECRET SYSTEM PROMPT" not in response.text
    assert HIDDEN_SYSTEM_PROMPT in response.text
    detail = response.json()["events"][0]["payload"]["detail"]
    assert detail["modelCall"]["input"]["system"] == HIDDEN_SYSTEM_PROMPT
    assert detail["modelCall"]["input"]["user"] == "公开输入"


def test_account_model_config_is_reused_by_qx_chat(client: TestClient) -> None:
    account = register(client)
    headers = auth(account["token"])
    user = account["user"]
    response = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": "https://model.example.com/v1",
            "model": "account-model",
            "apiKey": "sk-account-qx-key",
        },
    )
    assert response.status_code == 200

    body = _request_body(
        user=user,
        session_id="account-model-test",
        message="查询订单",
        history=[],
    )
    assert body["runtime_model"] == {
        "api_key": "sk-account-qx-key",
        "base_url": "https://model.example.com/v1",
        "model": "account-model",
        "force_offline": False,
    }
    assert body["runtime_user_id"] == user["id"]

    demo = client.put(
        "/api/auth/model-config",
        headers=headers,
        json={
            "baseUrl": "https://model.example.com/v1",
            "model": "account-model",
            "useDemoMode": True,
        },
    )
    assert demo.status_code == 200
    demo_body = _request_body(
        user=user,
        session_id="account-model-test",
        message="查询订单",
        history=[],
    )
    assert demo_body["runtime_model"]["force_offline"] is True
    assert demo_body["runtime_model"]["api_key"] == ""

    _record_qx_usage(
        user["id"],
        {
            "session_state": {
                "trace_id": "qtrace-monitor-test",
                "cost_summary": {
                    "model_calls": {"route_planner": 1, "final_answer": 1},
                    "tokens": {
                        "context_estimated": 20,
                        "prompt_estimated": 30,
                        "answer_estimated": 15,
                    },
                },
            }
        },
        123,
    )
    stats = client.get("/api/monitor/stats", headers=headers).json()
    assert stats["overview"]["totalCallsToday"] == 1
    assert stats["byFeature"][0]["feature"] == "qx"


def test_qx_chat_history_is_persisted_and_account_scoped(
    client: TestClient,
    monkeypatch,
) -> None:
    alice = register(client)
    bob = register(client)
    alice_headers = auth(alice["token"])
    bob_headers = auth(bob["token"])
    session_id = f"qx_history_{uuid.uuid4().hex[:10]}"
    user_message_id = "xz-user-history-1"
    assistant_message_id = "xz-ai-history-1"

    async def fake_run_qx_agent(**kwargs):
        return {
            "answer": "已保存的 QX 客服回答",
            "tool_calls": [
                {
                    "tool_name": "get_order_detail",
                    "arguments": {"order_id": "SO-1"},
                    "output_summary": "订单查询完成",
                    "status": "success",
                }
            ],
            "session_state": {
                "trace_id": "qtrace-history-test",
                "intent": "return_request",
                "risk_level": "low",
                "next_action": "answer_user",
                "needs_human_approval": False,
                "workflow": {
                    "workflow_id": "wf-history-1",
                    "workflow_type": "after_sale",
                    "status": "paused",
                    "pending_action": "approve_refund",
                    "resume_token": "resume-history-1",
                    "order_id": "SO-1",
                    "current_node": "human_approval",
                    "node_history": ["load_order", "human_approval"],
                },
            },
        }

    monkeypatch.setattr(qx_bridge_service, "run_qx_agent", fake_run_qx_agent)
    streamed = client.post(
        "/api/chat/qx/stream",
        headers=alice_headers,
        json={
            "message": "我要退订单 SO-1 的货",
            "sessionId": session_id,
            "history": [],
            "userMessageId": user_message_id,
            "assistantMessageId": assistant_message_id,
        },
    )
    assert streamed.status_code == 200

    alice_sessions = client.get(
        "/api/chat/qx/sessions",
        headers=alice_headers,
    ).json()["sessions"]
    assert len(alice_sessions) == 1
    assert alice_sessions[0]["id"] == session_id
    assert alice_sessions[0]["title"] == "我要退订单 SO-1 的货"
    assert alice_sessions[0]["messageCount"] == 2
    assert client.get(
        "/api/chat/qx/sessions",
        headers=bob_headers,
    ).json()["sessions"] == []

    detail = client.get(
        f"/api/chat/qx/sessions/{session_id}",
        headers=alice_headers,
    )
    assert detail.status_code == 200
    messages = detail.json()["messages"]
    assert [item["id"] for item in messages] == [
        user_message_id,
        assistant_message_id,
    ]
    assert [item["role"] for item in messages] == ["user", "assistant"]
    assert messages[1]["content"] == "已保存的 QX 客服回答"
    assert messages[1]["agentResult"]["toolCalls"][0]["name"] == "get_order_detail"
    assert messages[1]["agentSteps"][0]["name"] == "get_order_detail"
    assert client.get(
        f"/api/chat/qx/sessions/{session_id}",
        headers=bob_headers,
    ).status_code == 404

    assert update_qx_resume(
        user_id=alice["user"]["id"],
        session_id=session_id,
        message_id=assistant_message_id,
        decision="approved",
        result={
            "answer": "审批通过，退款流程已完成。",
            "status": "completed",
            "workflow": {"status": "completed", "current_node": "completed"},
        },
    )
    resumed = client.get(
        f"/api/chat/qx/sessions/{session_id}",
        headers=alice_headers,
    ).json()["messages"][1]
    assert resumed["content"] == "审批通过，退款流程已完成。"
    assert resumed["agentResult"]["needsHumanApproval"] is False
    assert resumed["agentResult"]["workflow"].get("resumeToken") is None

    assert client.delete(
        f"/api/chat/qx/sessions/{session_id}",
        headers=bob_headers,
    ).status_code == 404
    assert client.delete(
        f"/api/chat/qx/sessions/{session_id}",
        headers=alice_headers,
    ).status_code == 200
    assert client.get(
        f"/api/chat/qx/sessions/{session_id}",
        headers=alice_headers,
    ).status_code == 404


def test_qx_trace_is_persisted_and_queryable_by_account(client: TestClient) -> None:
    alice = register(client)
    bob = register(client)
    trace_id = f"qtrace-{uuid.uuid4().hex[:16]}"
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO qx_trace_runs (
                trace_id, session_id, user_id, query,
                trace_type, created_at, updated_at
            ) VALUES (?, 'session-a', ?, '查询订单物流', 'chat', ?, ?)
            """,
            (
                trace_id,
                alice["user"]["id"],
                "2026-12-19T12:00:00+00:00",
                "2026-12-19T12:00:01+00:00",
            ),
        )
        connection.execute(
            """
            INSERT INTO qx_trace_events (
                trace_id, step, timestamp, event_type, category,
                stage, name, status, event_json
            ) VALUES (?, 1, ?, 'tool_started', 'tool', 'start', 'tool_started', 'started', ?)
            """,
            (
                trace_id,
                "2026-12-19T12:00:00+00:00",
                json.dumps(
                    {
                        "event_type": "tool_started",
                        "step": 1,
                        "ids": {"trace_id": trace_id},
                        "payload": {"tool_name": "get_order_logistics"},
                    },
                    ensure_ascii=False,
                ),
            ),
        )

    listed = client.get(
        f"/api/traces?query={trace_id}",
        headers=auth(alice["token"]),
    ).json()["traces"]
    assert listed[0]["traceId"] == trace_id
    assert listed[0]["eventCount"] == 1

    detail = client.get(
        f"/api/traces/{trace_id}",
        headers=auth(alice["token"]),
    )
    assert detail.status_code == 200
    assert detail.json()["events"][0]["payload"]["tool_name"] == "get_order_logistics"

    assert client.get(
        f"/api/traces/{trace_id}",
        headers=auth(bob["token"]),
    ).status_code == 404


def make_contract_docx() -> bytes:
    buffer = io.BytesIO()
    paragraphs = [
        "甲方：星海科技有限公司",
        "乙方：明月贸易有限公司",
        "合同金额：1200000元",
        "签约时间：2026年12月19日",
    ]
    body = "".join(f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" for text in paragraphs)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", xml)
    return buffer.getvalue()


def test_contract_extract_tracks_files_prompts_and_trace_permissions(
    client: TestClient,
) -> None:
    alice = register(client)
    bob = register(client)
    alice_headers = auth(alice["token"])
    bob_headers = auth(bob["token"])
    fields = [
        {"name": "甲方名称", "requirement": "必须完整全称，不能简写"},
        {"name": "乙方名称"},
        {"name": "交易金额", "requirement": "转为中文大写汉字金额"},
        {"name": "签约时间", "requirement": "格式 yyyy-MM-dd"},
    ]

    response = client.post(
        "/api/file-extract",
        headers=alice_headers,
        data={
            "doc_type": "法律合同",
            "fields": json.dumps(fields, ensure_ascii=False),
        },
        files={
            "file": (
                "contract.docx",
                make_contract_docx(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["prompt_source"] == "auto_generated"
    assert data["extract_result"]["甲方名称"] == "星海科技有限公司"
    assert data["extract_result"]["乙方名称"] == "明月贸易有限公司"
    assert data["extract_result"]["交易金额"] == "人民币壹佰贰拾万元整"
    assert data["extract_result"]["签约时间"] == "2026-12-19"
    assert "乙方名称" in data["used_prompt_content"]
    assert "只输出标准 JSON" in data["used_prompt_content"]

    prompts = client.get(
        "/api/prompt-library/list",
        headers=alice_headers,
    ).json()["prompts"]
    assert len(prompts) == 1
    assert prompts[0]["source_type"] == "auto_generated"
    assert "prompt_content" not in prompts[0]
    prompt_id = prompts[0]["id"]

    detail = client.get(
        f"/api/prompt-library/{prompt_id}",
        headers=alice_headers,
    )
    assert detail.status_code == 200
    assert detail.json()["prompt_content"] == data["used_prompt_content"]
    assert client.get(
        f"/api/prompt-library/{prompt_id}",
        headers=bob_headers,
    ).status_code == 403

    trace = client.get(
        f"/api/trace-log/{data['trace_id']}",
        headers=alice_headers,
    )
    assert trace.status_code == 200
    steps = trace.json()["steps"]
    assert [step["step_name"] for step in steps] == [
        "parse_mineru",
        "generate_extract_prompt",
        "field_extract",
    ]
    assert steps[1]["input"]["doc_type"] == "法律合同"
    assert "requirement" not in steps[1]["input"]["field_list"][1]
    assert "model_call" not in steps[1]["input"]
    assert steps[2]["input"]["prompt_content"] == data["used_prompt_content"]
    assert client.get(
        f"/api/trace-log/{data['trace_id']}",
        headers=bob_headers,
    ).status_code == 403
    unified = client.get(
        f"/api/traces?query={data['trace_id']}",
        headers=alice_headers,
    ).json()["traces"]
    assert unified[0]["traceId"] == data["trace_id"]
    assert unified[0]["traceType"] == "file"
    unified_detail = client.get(
        f"/api/traces/{data['trace_id']}",
        headers=alice_headers,
    ).json()
    assert unified_detail["trace"]["traceType"] == "file"
    assert [event["event_type"] for event in unified_detail["events"]] == [
        "parse_mineru",
        "generate_extract_prompt",
        "field_extract",
    ]

    manual = client.post(
        "/api/prompt-library",
        headers=alice_headers,
        json={
            "name": "手动合同提取",
            "related_fields": fields,
            "remark": "手工配置",
            "prompt_content": "只输出 JSON。提取甲方名称、乙方名称、交易金额、签约时间。",
            "source_type": "manual",
        },
    )
    assert manual.status_code == 200
    manual_id = manual.json()["id"]
    reused = client.post(
        "/api/file-extract",
        headers=alice_headers,
        data={"prompt_id": str(manual_id)},
        files={"file": ("contract.docx", make_contract_docx())},
    )
    assert reused.status_code == 200
    assert reused.json()["prompt_source"] == "user_selected"
    reused_steps = client.get(
        f"/api/trace-log/{reused.json()['trace_id']}",
        headers=alice_headers,
    ).json()["steps"]
    assert [step["step_name"] for step in reused_steps] == [
        "parse_mineru",
        "field_extract",
    ]

    copied = client.post(
        "/api/prompt-library",
        headers=alice_headers,
        json={
            "name": "手动合同提取-副本",
            "related_fields": fields,
            "remark": "",
            "prompt_content": manual.json()["prompt_content"],
            "source_type": "copied",
        },
    )
    assert copied.status_code == 200
    assert copied.json()["source_type"] == "copied"
    assert client.delete(
        f"/api/prompt-library/{manual_id}",
        headers=alice_headers,
    ).json()["success"] is True
    remaining_ids = {
        item["id"]
        for item in client.get(
            "/api/prompt-library/list",
            headers=alice_headers,
        ).json()["prompts"]
    }
    assert manual_id not in remaining_ids


def test_file_extract_records_model_calls_in_monitor(
    client: TestClient,
    monkeypatch,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    completions = [
        Completion(
            content="只输出 JSON，提取姓名。",
            input_tokens=100,
            output_tokens=20,
            latency_ms=120,
        ),
        Completion(
            content='{"姓名":"星海科技有限公司"}',
            input_tokens=80,
            output_tokens=12,
            latency_ms=95,
        ),
    ]

    async def fake_complete(*_args, **_kwargs):
        return completions.pop(0)

    monkeypatch.setattr(
        file_extract_service,
        "model_connection",
        lambda _config: object(),
    )
    monkeypatch.setattr(file_extract_service, "complete", fake_complete)

    response = client.post(
        "/api/file-extract",
        headers=headers,
        data={
            "doc_type": "个人信息",
            "fields": json.dumps([{"name": "姓名"}], ensure_ascii=False),
        },
        files={"file": ("profile.docx", make_contract_docx())},
    )
    assert response.status_code == 200
    trace_id = response.json()["trace_id"]

    stats = client.get("/api/monitor/stats", headers=headers).json()
    file_feature = next(
        item for item in stats["byFeature"] if item["feature"] == "file-extract"
    )
    assert file_feature["label"] == "文件提取"
    assert file_feature["calls"] == 2
    assert file_feature["tokens"] == 212

    recent = [
        item for item in stats["recentCalls"] if item["feature"] == "file-extract"
    ]
    assert len(recent) == 2
    assert [item["inputT"] for item in reversed(recent)] == [100, 80]
    assert [item["outputT"] for item in reversed(recent)] == [20, 12]
    assert [item["latencyMs"] for item in reversed(recent)] == [120, 95]

    with connect() as connection:
        rows = connection.execute(
            """
            SELECT trace_id, input_tokens, output_tokens, latency_ms
            FROM model_usage_calls
            WHERE user_id = ? AND feature = 'file-extract'
            ORDER BY id ASC
            """,
            (account["user"]["id"],),
        ).fetchall()
    assert [row["trace_id"] for row in rows] == [
        f"{trace_id}:prompt",
        f"{trace_id}:extract",
    ]
    assert [row["input_tokens"] for row in rows] == [100, 80]
    assert [row["output_tokens"] for row in rows] == [20, 12]
    assert [row["latency_ms"] for row in rows] == [120, 95]


def test_file_extract_repairs_non_json_model_output_and_accepts_fences(
    client: TestClient,
    monkeypatch,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    prompt = client.post(
        "/api/prompt-library",
        headers=headers,
        json={
            "name": "简历姓名提取",
            "related_fields": [{"name": "姓名"}],
            "remark": "使用原始提示词",
            "prompt_content": "请从简历中准确提取姓名。",
            "source_type": "manual",
        },
    ).json()
    completions = [
        Completion(
            content="姓名是星海科技有限公司",
            input_tokens=70,
            output_tokens=10,
            latency_ms=80,
        ),
        Completion(
            content='```json\n{"姓名":"星海科技有限公司"}\n```',
            input_tokens=50,
            output_tokens=8,
            latency_ms=65,
        ),
    ]
    captured_messages: list[list] = []

    async def fake_complete(messages, **_kwargs):
        captured_messages.append(messages)
        return completions.pop(0)

    monkeypatch.setattr(
        file_extract_service,
        "model_connection",
        lambda _config: object(),
    )
    monkeypatch.setattr(file_extract_service, "complete", fake_complete)

    response = client.post(
        "/api/file-extract",
        headers=headers,
        data={"prompt_id": str(prompt["id"])},
        files={"file": ("resume.docx", make_contract_docx())},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["prompt_source"] == "user_selected"
    assert payload["used_prompt_content"] == "请从简历中准确提取姓名。"
    assert payload["extract_result"] == {"姓名": "星海科技有限公司"}
    assert len(captured_messages) == 2
    first_system_prompt = captured_messages[0][0].content
    assert "请从简历中准确提取姓名。" in first_system_prompt
    assert "只输出一个标准 JSON 对象" in first_system_prompt

    stats = client.get("/api/monitor/stats", headers=headers).json()
    file_feature = next(
        item for item in stats["byFeature"] if item["feature"] == "file-extract"
    )
    assert file_feature["calls"] == 2


def test_file_extract_generation_uses_local_prompt_when_demo_model_fallback(
    client: TestClient,
    monkeypatch,
) -> None:
    account = register(client)
    headers = auth(account["token"])
    completions = [
        Completion(
            content=(
                "这是对“简历”的本地演示回复。\n\n"
                "当前对话模块已经接通前端、SSE 流式输出、会话持久化和用量统计。"
            ),
            input_tokens=60,
            output_tokens=30,
            latency_ms=45,
            fallback=True,
        ),
        Completion(
            content='{"名字":"张三","技能栈":"Python","项目名称":"Agent"}',
            input_tokens=80,
            output_tokens=20,
            latency_ms=90,
        ),
    ]

    async def fake_complete(*_args, **_kwargs):
        return completions.pop(0)

    monkeypatch.setattr(
        file_extract_service,
        "model_connection",
        lambda _config: object(),
    )
    monkeypatch.setattr(file_extract_service, "complete", fake_complete)

    response = client.post(
        "/api/file-extract",
        headers=headers,
        data={
            "doc_type": "简历",
            "fields": json.dumps(
                [
                    {"name": "名字"},
                    {"name": "技能栈"},
                    {"name": "项目名称"},
                ],
                ensure_ascii=False,
            ),
        },
        files={"file": ("resume.docx", make_contract_docx())},
    )
    assert response.status_code == 200
    payload = response.json()
    assert "本地演示回复" not in payload["used_prompt_content"]
    assert "当前对话模块已经接通前端" not in payload["used_prompt_content"]
    assert "名字" in payload["used_prompt_content"]
    assert "技能栈" in payload["used_prompt_content"]
    assert "项目名称" in payload["used_prompt_content"]
    assert "只输出标准 JSON" in payload["used_prompt_content"]
    assert payload["extract_result"] == {
        "名字": "张三",
        "技能栈": "Python",
        "项目名称": "Agent",
    }


def test_saved_demo_fallback_auto_prompt_is_repaired(client: TestClient) -> None:
    account = register(client)
    headers = auth(account["token"])
    fields = [{"name": "名字"}, {"name": "技能栈"}]
    bad_content = (
        "这是对“简历”的本地演示回复。\n\n"
        "当前对话模块已经接通前端、SSE 流式输出、会话持久化和用量统计。"
    )
    with transaction() as connection:
        cursor = connection.execute(
            """
            INSERT INTO user_prompt_library (
                user_id, prompt_name, related_fields, remark,
                source_type, prompt_content, created_at, updated_at, is_deleted
            ) VALUES (?, '简历-提取提示词', ?, '', 'auto_generated', ?, ?, ?, 0)
            """,
            (
                account["user"]["id"],
                json.dumps(fields, ensure_ascii=False),
                bad_content,
                "2026-12-20T00:00:00+00:00",
                "2026-12-20T00:00:00+00:00",
            ),
        )
        prompt_id = int(cursor.lastrowid)

    detail = client.get(
        f"/api/prompt-library/{prompt_id}",
        headers=headers,
    )
    assert detail.status_code == 200
    content = detail.json()["prompt_content"]
    assert "本地演示回复" not in content
    assert "名字" in content
    assert "技能栈" in content

    with connect() as connection:
        row = connection.execute(
            "SELECT prompt_content FROM user_prompt_library WHERE id = ?",
            (prompt_id,),
        ).fetchone()
    assert row["prompt_content"] == content


def test_prompt_library_regenerates_in_place(client: TestClient) -> None:
    account = register(client)
    headers = auth(account["token"])
    prompt = client.post(
        "/api/prompt-library",
        headers=headers,
        json={
            "name": "简历-提取提示词",
            "related_fields": [{"name": "名字"}, {"name": "技能栈"}],
            "remark": "旧备注",
            "prompt_content": "旧提示词正文",
            "source_type": "manual",
        },
    )
    assert prompt.status_code == 200
    prompt_id = prompt.json()["id"]

    regenerated = client.post(
        f"/api/prompt-library/{prompt_id}/regenerate",
        headers=headers,
        json={
            "name": "简历-提取提示词",
            "related_fields": [
                {"name": "名字", "requirement": "提取真实姓名"},
                {"name": "技能栈"},
            ],
            "remark": "重新生成",
        },
    )
    assert regenerated.status_code == 200
    payload = regenerated.json()
    assert payload["id"] == prompt_id
    assert payload["name"] == "简历-提取提示词"
    assert payload["remark"] == "重新生成"
    assert "旧提示词正文" != payload["prompt_content"]
    assert "名字" in payload["prompt_content"]
    assert "技能栈" in payload["prompt_content"]
    assert "只输出标准 JSON" in payload["prompt_content"]
    assert payload["related_fields"][0]["requirement"] == "提取真实姓名"

    prompts = client.get(
        "/api/prompt-library/list",
        headers=headers,
    ).json()["prompts"]
    assert [item["id"] for item in prompts] == [prompt_id]

    detail = client.get(
        f"/api/prompt-library/{prompt_id}",
        headers=headers,
    ).json()
    assert detail["prompt_content"] == payload["prompt_content"]

    with connect() as connection:
        usage = connection.execute(
            """
            SELECT trace_id, input_tokens, output_tokens
            FROM model_usage_calls
            WHERE user_id = ? AND feature = 'file-extract'
            ORDER BY id DESC LIMIT 1
            """,
            (account["user"]["id"],),
        ).fetchone()
        trace = connection.execute(
            """
            SELECT step_name FROM file_extract_log
            WHERE user_id = ? AND step_name = 'generate_extract_prompt'
            ORDER BY id DESC LIMIT 1
            """,
            (account["user"]["id"],),
        ).fetchone()
    assert usage["trace_id"].endswith(":prompt")
    assert trace["step_name"] == "generate_extract_prompt"

