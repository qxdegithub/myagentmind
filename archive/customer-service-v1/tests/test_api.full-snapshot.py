from __future__ import annotations

import json
import uuid

from fastapi.testclient import TestClient

from app.ai import model_connection
from app.main import app
from app.routes import auth as auth_routes
from app.services.model_discovery import extract_model_ids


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
    paths = {route.path for route in app.routes}

    assert "/api/chat/stream" in paths
    assert "/api/monitor/stats" in paths
    assert "/api/auth/register" in paths
    assert "/api/auth/model-config" in paths
    assert "/api/auth/model-config/models" in paths
    assert "/api/knowledge/documents" in paths
    assert "/api/knowledge/query" in paths
    assert "/api/customer-service/message" in paths
    assert "/api/customer-service/refund/review" in paths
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


def test_customer_service_routes_tools_tickets_and_refunds(
    client: TestClient,
) -> None:
    account = register(client)
    headers = auth(account["token"])

    dashboard = client.get(
        "/api/customer-service/dashboard",
        headers=headers,
    ).json()
    assert len(dashboard["orders"]) == 5

    logistics = client.post(
        "/api/customer-service/message",
        headers=headers,
        json={
            "message": "订单 O10001 的物流为什么两天没更新？",
            "sessionId": "cs-test-1",
        },
    )
    assert logistics.status_code == 200
    logistics_data = logistics.json()
    assert logistics_data["intent"] == "logistics_query"
    assert logistics_data["ticket"]["category"] == "logistics_abnormal"
    assert logistics_data["ticket"]["priority"] == "P2"
    assert logistics_data["ticket"]["assignedGroup"] == "logistics_support"
    assert logistics_data["workingContext"]["currentOrderId"] == "O10001"

    normal_refund = client.post(
        "/api/customer-service/message",
        headers=headers,
        json={"message": "订单 O10002 我要退款", "sessionId": "cs-test-2"},
    ).json()
    assert normal_refund["intent"] == "refund"
    assert normal_refund["requiresHumanReview"] is False
    assert normal_refund["refund"]["status"] == "completed"

    high_refund = client.post(
        "/api/customer-service/message",
        headers=headers,
        json={"message": "订单 O10003 我要退款", "sessionId": "cs-test-3"},
    ).json()
    assert high_refund["requiresHumanReview"] is True
    assert high_refund["threadId"].startswith("refund:")

    reviewed = client.post(
        "/api/customer-service/refund/review",
        headers=headers,
        json={
            "threadId": high_refund["threadId"],
            "status": "approved",
            "comment": "审核通过",
        },
    )
    assert reviewed.status_code == 200
    assert reviewed.json()["approved"] is True
    assert reviewed.json()["refund"]["status"] == "completed"

    duplicate = client.post(
        "/api/customer-service/message",
        headers=headers,
        json={"message": "订单 O10004 我要退款", "sessionId": "cs-test-4"},
    ).json()
    assert duplicate["refund"]["status"] == "rejected"
    assert "重复" in duplicate["answer"]
