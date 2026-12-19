from __future__ import annotations

import json
import io
import uuid
import zipfile

from fastapi.testclient import TestClient

from app.ai import model_connection
from app.auth import (
    get_user_embedding_config,
    get_user_model_config,
    get_user_reranker_config,
)
from app.database import transaction
from app.main import app
from app.routes import auth as auth_routes
from app.services import embeddings as embedding_service
from app.services import knowledge_copilot as knowledge_service
from app.services import qx_bridge as qx_bridge_service
from app.services import reranker as reranker_service
from app.services.qx_chat_store import update_qx_resume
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
    assert "report.start" in stages
    assert "report.done" in stages
    assert not any(stage.startswith(("compare.", "query.", "nl2sql.")) for stage in stages)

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
    assert "nl2sql.parse" in stages
    assert "report.done" in stages
    assert not any(stage.startswith("compare.") for stage in stages)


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
    assert pending["status"] == "pending_approval"
    assert pending["which_agent"] == "audit"
    task_id = pending["data"]["id"]
    assert pending["data"]["status"] == "pending"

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


