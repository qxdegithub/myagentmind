from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from typing import Any, AsyncIterator

import httpx

from ..auth import (
    get_user_embedding_config,
    get_user_model_config,
    get_user_reranker_config,
)
from ..config import settings
from ..sse import sse
from .monitor import record_call
from .qx_chat_store import save_qx_exchange


logger = logging.getLogger("myagentmind.qx_bridge")


class QxAgentError(Exception):
    pass


def _session_key(user_id: str, session_id: str) -> str:
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:12]
    return f"mm-{digest}-{session_id}"[:100]


def _effective_model(user_id: str) -> dict:
    config = get_user_model_config(user_id)
    if config.get("useDemoMode"):
        return {
            "api_key": "",
            "base_url": config.get("baseUrl", settings.llm_base_url),
            "model": config.get("model", settings.primary_model),
            "force_offline": True,
        }
    if config.get("apiKey"):
        return {
            "api_key": config["apiKey"],
            "base_url": config["baseUrl"],
            "model": config["model"],
            "force_offline": False,
        }
    if settings.has_llm_key:
        return {
            "api_key": settings.deepseek_api_key,
            "base_url": settings.llm_base_url,
            "model": settings.primary_model,
            "force_offline": False,
        }
    return {
        "api_key": "",
        "base_url": config.get("baseUrl", settings.llm_base_url),
        "model": config.get("model", settings.primary_model),
        "force_offline": True,
    }


def _effective_embedding(user_id: str) -> dict:
    config = get_user_embedding_config(user_id)
    remote = config.get("mode") == "remote"
    return {
        "api_key": config["apiKey"] if remote else "",
        "base_url": config["baseUrl"] if remote else "",
        "model": config["model"] if remote else config["effectiveModel"],
        "force_local": not remote,
        "profile": config["profile"],
        "account_id": user_id,
    }


def _effective_reranker(user_id: str) -> dict:
    config = get_user_reranker_config(user_id)
    remote = config.get("mode") == "remote"
    return {
        "api_key": config["apiKey"] if remote else "",
        "base_url": config["baseUrl"] if remote else "",
        "model": config["model"] if remote else "local-rules",
        "force_local": not remote,
        "account_id": user_id,
    }


def _request_body(
    *,
    user: dict,
    session_id: str,
    message: str,
    history: list[dict],
) -> dict:
    return {
        "session_id": _session_key(user["id"], session_id),
        "runtime_user_id": user["id"],
        "runtime_nickname": user.get("name", ""),
        "runtime_member_level": "normal",
        "runtime_risk_level": "low",
        "runtime_context": {
            "source": "myagentmind",
            "account_id": user["id"],
        },
        "user_message": message,
        "reasoning_view": "off",
        "debug": False,
        "history_messages": history[-12:],
        "runtime_model": _effective_model(user["id"]),
        "runtime_embedding": _effective_embedding(user["id"]),
        "runtime_reranker": _effective_reranker(user["id"]),
    }


async def _post(path: str, body: dict) -> dict:
    url = f"{settings.qx_agent_url}{path}"
    try:
        async with httpx.AsyncClient(
            timeout=settings.qx_timeout_seconds,
            trust_env=False,
        ) as client:
            response = await client.post(url, json=body)
            response.raise_for_status()
            return response.json()
    except httpx.TimeoutException as exc:
        raise QxAgentError("QX客服响应超时，请稍后重试") from exc
    except httpx.RequestError as exc:
        raise QxAgentError("无法连接QX客服服务") from exc
    except httpx.HTTPStatusError as exc:
        detail = ""
        try:
            detail = exc.response.json().get("detail", "")
        except Exception:
            pass
        raise QxAgentError(detail or "QX客服处理失败") from exc


async def run_qx_agent(
    *,
    user: dict,
    session_id: str,
    message: str,
    history: list[dict],
) -> dict:
    return await _post(
        "/chat",
        _request_body(
            user=user,
            session_id=session_id,
            message=message,
            history=history,
        ),
    )


async def resume_qx_agent(
    *,
    user: dict,
    session_id: str,
    workflow_id: str,
    resume_token: str,
    decision: str,
    note: str = "",
) -> dict:
    return await _post(
        "/chat/resume",
        {
            "session_id": _session_key(user["id"], session_id),
            "workflow_id": workflow_id,
            "resume_token": resume_token,
            "reviewer_id": user["id"],
            "reviewer_role": "account_owner",
            "decision": decision,
            "reviewer_note": note,
        },
    )


def public_agent_result(raw: dict) -> dict:
    state = raw.get("session_state") or {}
    workflow = state.get("workflow") or {}
    tool_calls = [
        {
            "name": item.get("tool_name", ""),
            "arguments": item.get("arguments") or {},
            "summary": item.get("output_summary", ""),
            "status": item.get("status", "success"),
            "riskLevel": item.get("risk_level"),
            "nextAction": item.get("next_action"),
        }
        for item in raw.get("tool_calls", [])
    ]
    return {
        "answer": raw.get("answer", ""),
        "traceId": state.get("trace_id") or (state.get("trace") or {}).get("trace_id"),
        "citations": raw.get("citations", []),
        "toolCalls": tool_calls,
        "clarification": raw.get("clarification"),
        "reasoningSummary": raw.get("reasoning_summary", []),
        "intent": state.get("intent"),
        "riskLevel": state.get("risk_level"),
        "nextAction": state.get("next_action"),
        "needsHumanApproval": bool(state.get("needs_human_approval")),
        "workflow": {
            "workflowId": workflow.get("workflow_id"),
            "workflowType": workflow.get("workflow_type"),
            "status": workflow.get("status"),
            "pendingAction": workflow.get("pending_action"),
            "orderId": workflow.get("order_id"),
            "resumeToken": workflow.get("resume_token"),
            "currentNode": workflow.get("current_node"),
            "nodeHistory": workflow.get("node_history", []),
        }
        if workflow
        else None,
        "routePlan": state.get("route_plan"),
        "frameworks": state.get("frameworks"),
        "trace": state.get("trace"),
    }


def _record_qx_usage(user_id: str, raw: dict, latency_ms: int) -> None:
    state = raw.get("session_state") or {}
    cost = state.get("cost_summary") or {}
    model_calls = cost.get("model_calls") or {}
    used_model = sum(int(value or 0) for value in model_calls.values()) > 0
    tokens = cost.get("tokens") or {}
    input_tokens = (
        int(tokens.get("context_estimated", 0))
        + int(tokens.get("prompt_estimated", 0))
        if used_model
        else 0
    )
    output_tokens = int(tokens.get("answer_estimated", 0)) if used_model else 0
    record_call(
        user_id=user_id,
        feature="qx",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        trace_id=state.get("trace_id"),
    )


async def stream_qx_agent(
    *,
    user: dict,
    session_id: str,
    message: str,
    history: list[dict],
    user_message_id: str = "",
    assistant_message_id: str = "",
) -> AsyncIterator[str]:
    yield sse("start", {"sessionId": session_id, "agent": "qx"})
    started = time.perf_counter()
    try:
        raw = await run_qx_agent(
            user=user,
            session_id=session_id,
            message=message,
            history=history,
        )
        _record_qx_usage(
            user["id"],
            raw,
            int((time.perf_counter() - started) * 1000),
        )
        result = public_agent_result(raw)
        try:
            save_qx_exchange(
                user_id=user["id"],
                session_id=session_id,
                user_message=message,
                result=result,
                user_message_id=user_message_id,
                assistant_message_id=assistant_message_id,
            )
        except Exception:
            logger.exception("Failed to persist QX chat exchange")
        for tool in result["toolCalls"]:
            yield sse(
                "agent_step",
                {
                    "name": tool["name"],
                    "status": "success" if tool["status"] == "success" else "error",
                    "summary": tool["summary"],
                    "riskLevel": tool["riskLevel"],
                },
            )
        if result["citations"]:
            yield sse(
                "agent_step",
                {
                    "name": "知识检索",
                    "status": "success",
                    "summary": f"命中 {len(result['citations'])} 条政策证据",
                },
            )
        if result["workflow"] and result["workflow"].get("nodeHistory"):
            yield sse(
                "agent_step",
                {
                    "name": "LangGraph 售后流程",
                    "status": "success",
                    "summary": " → ".join(result["workflow"]["nodeHistory"]),
                },
            )
        yield sse("result", result)
        answer = result["answer"]
        for index in range(0, len(answer), 24):
            yield sse("token", {"token": answer[index : index + 24]})
            await asyncio.sleep(0.003)
        yield sse("done", {"agent": "qx", "fromCache": False})
    except QxAgentError as exc:
        yield sse("error", {"message": str(exc)})
    except Exception:
        yield sse("error", {"message": "QX客服返回了无法解析的结果"})
