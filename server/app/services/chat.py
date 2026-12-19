from __future__ import annotations

import asyncio
import hashlib
import re
import time
from typing import Any, AsyncIterator, Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..ai import stream_text
from ..cache import cache
from ..sse import sse
from ..storage import profiles_file, sessions_file
from .personas import (
    create_persona as create_persona_record,
    delete_persona as delete_persona_record,
    get_persona,
    list_personas as list_persona_records,
    update_persona as update_persona_record,
)
from .monitor import record_call


FALLBACK_ROLE = {
    "id": "",
    "label": "未选择人设",
    "icon": "💬",
    "desc": "请先创建或保留一个人设",
    "prompt": "你是一个专业、严谨的智能助手，请根据上下文准确回答用户问题。",
}


def _role_for_user(user_id: str, role_id: str) -> dict:
    persona = get_persona(user_id, role_id) if role_id else None
    if not persona:
        return FALLBACK_ROLE
    return {
        "id": persona["id"],
        "label": persona["label"],
        "icon": persona["icon"],
        "desc": persona["desc"],
        "prompt": persona["prompt"],
    }


def list_roles(user_id: str) -> list[dict]:
    return [
        {
            "id": persona["id"],
            "label": persona["label"],
            "icon": persona["icon"],
            "desc": persona["desc"],
        }
        for persona in list_persona_records(user_id)
    ]


def list_personas(user_id: str) -> list[dict]:
    return list_persona_records(user_id)


def create_persona(
    user_id: str,
    *,
    label: str,
    icon: str,
    desc: str,
    prompt: str,
) -> dict:
    return create_persona_record(
        user_id,
        label=label,
        icon=icon,
        desc=desc,
        prompt=prompt,
    )


def update_persona(
    user_id: str,
    persona_id: str,
    *,
    label: str,
    icon: str,
    desc: str,
    prompt: str,
) -> dict:
    return update_persona_record(
        user_id,
        persona_id,
        label=label,
        icon=icon,
        desc=desc,
        prompt=prompt,
    )


def delete_persona(user_id: str, persona_id: str) -> bool:
    return delete_persona_record(user_id, persona_id)


def _history(user_id: str, session_id: str) -> List[dict]:
    user_sessions = sessions_file.read().get(user_id, {})
    return list(user_sessions.get(session_id, []))


def _save_history(user_id: str, session_id: str, history: List[dict]) -> None:
    def mutate(data: dict) -> None:
        user_sessions = data.setdefault(user_id, {})
        if history:
            user_sessions[session_id] = history[-20:]
        else:
            user_sessions.pop(session_id, None)

    sessions_file.update(mutate)


def clear_history(user_id: str, session_id: str) -> None:
    def mutate(data: dict) -> None:
        data.setdefault(user_id, {}).pop(session_id, None)

    sessions_file.update(mutate)


def list_sessions(user_id: str) -> list[dict]:
    user_sessions = sessions_file.read().get(user_id, {})
    return [
        {"id": key, "messageCount": len(value)}
        for key, value in user_sessions.items()
    ]


def get_profile(user_id: str) -> dict:
    return dict(profiles_file.read().get(user_id, {}))


def clear_profile(user_id: str) -> None:
    def mutate(data: dict) -> None:
        data.pop(user_id, None)

    profiles_file.update(mutate)


def update_profile(user_id: str, values: dict) -> dict:
    current = get_profile(user_id)
    updated = dict(current)
    manual_fields = set(current.get("manualFields", []))

    for key in ("name", "dept", "techLevel", "currentGoal"):
        value = str(values.get(key, "")).strip()
        if value:
            updated[key] = value[:120]
            manual_fields.add(key)
        else:
            updated.pop(key, None)
            manual_fields.discard(key)

    stacks = values.get("primaryStack") or []
    clean_stacks = list(
        dict.fromkeys(
            str(item).strip()[:40]
            for item in stacks
            if str(item).strip()
        )
    )[:20]
    if clean_stacks:
        updated["primaryStack"] = clean_stacks
        manual_fields.add("primaryStack")
    else:
        updated.pop("primaryStack", None)
        manual_fields.discard("primaryStack")

    for key in ("prefersShort", "prefersCode"):
        if bool(values.get(key)):
            updated[key] = True
            manual_fields.add(key)
        else:
            updated.pop(key, None)
            manual_fields.discard(key)

    updated["autoExtract"] = bool(values.get("autoExtract", True))
    updated["manualFields"] = sorted(manual_fields)
    updated["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def mutate(data: dict) -> None:
        data[user_id] = updated

    profiles_file.update(mutate)
    return updated


def _profile_context(profile: dict) -> str:
    parts = []
    mapping = {
        "name": "用户姓名",
        "dept": "部门",
        "techLevel": "技术水平",
        "currentGoal": "当前目标",
    }
    for key, label in mapping.items():
        if profile.get(key):
            parts.append(f"{label}：{profile[key]}")
    if profile.get("primaryStack"):
        parts.append("技术栈：" + ", ".join(profile["primaryStack"]))
    if profile.get("prefersShort"):
        parts.append("偏好简短回答")
    if profile.get("prefersCode"):
        parts.append("偏好带代码示例的回答")
    if not parts:
        return ""
    return "\n\n用户背景：\n" + "\n".join(f"- {item}" for item in parts)


def _extract_profile(user_id: str, message: str) -> None:
    current = get_profile(user_id)
    if current.get("autoExtract", True) is False:
        return
    updated = dict(current)
    manual_fields = set(current.get("manualFields", []))
    patterns = {
        "name": r"(?:我叫|我是)([\u4e00-\u9fffA-Za-z]{1,12})(?:[，。,\s]|$)",
        "dept": r"(?:我在|我来自)([\u4e00-\u9fffA-Za-z0-9]{1,12})(?:部门|团队|组)",
        "currentGoal": r"(?:我的目标是|我想学|我正在学)([^。！？\n]{2,40})",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, message)
        if match and key not in manual_fields:
            updated[key] = match.group(1).strip()

    stacks = re.findall(
        r"\b(React|Vue3?|TypeScript|JavaScript|Python|FastAPI|LangChain|Node\.js)\b",
        message,
        flags=re.IGNORECASE,
    )
    if stacks and "primaryStack" not in manual_fields:
        normalized = [
            "React" if item.lower() == "react" else
            "Vue3" if item.lower() in {"vue", "vue3"} else
            "TypeScript" if item.lower() == "typescript" else
            "JavaScript" if item.lower() == "javascript" else
            "Python" if item.lower() == "python" else
            "FastAPI" if item.lower() == "fastapi" else
            "LangChain" if item.lower() == "langchain" else
            "Node.js"
            for item in stacks
        ]
        updated["primaryStack"] = list(
            dict.fromkeys([*current.get("primaryStack", []), *normalized])
        )
    if (
        ("简短回答" in message or "回答简短" in message)
        and "prefersShort" not in manual_fields
    ):
        updated["prefersShort"] = True
    if (
        ("代码示例" in message or "带代码" in message)
        and "prefersCode" not in manual_fields
    ):
        updated["prefersCode"] = True
    if updated != current:
        profiles_file.update(lambda data: data.update({user_id: updated}))


async def stream_chat(
    *,
    message: str,
    session_id: str,
    role_id: str,
    user_id: str,
    model_config: Dict[str, Any],
    regenerate: bool = False,
) -> AsyncIterator[str]:
    role = _role_for_user(user_id, role_id)
    profile = get_profile(user_id)
    system_prompt = role["prompt"] + _profile_context(profile)
    history = _history(user_id, session_id)
    if regenerate and len(history) >= 2 and history[-2].get("role") == "human":
        history = history[:-2]

    trimmed = history[-12:]
    # 精确缓存沿用原项目的语义：相同角色、画像上下文和问题直接复用结果。
    api_key = str(model_config.get("apiKey", ""))
    api_key_fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    cache_parts = [
        role_id,
        str(model_config.get("baseUrl", "")),
        str(model_config.get("model", "")),
        api_key_fingerprint,
        str(bool(model_config.get("useDemoMode", False))),
        system_prompt,
        message,
    ]
    # “重新生成”必须绕过缓存，否则用户看到的仍然是上一次结果。
    cached = None if regenerate else cache.get(user_id, cache_parts)
    if cached:
        record_call(user_id=user_id, feature="chat", from_cache=True)
        yield sse("cache_hit", {"tokens": cached.get("tokens", 0)})
        content = cached["content"]
        for index in range(0, len(content), 12):
            yield sse("token", {"token": content[index : index + 12]})
            await asyncio.sleep(0.002)
        yield sse("done", {"fromCache": True})
        return

    messages = [SystemMessage(content=system_prompt)]
    for item in trimmed:
        if item["role"] == "human":
            messages.append(HumanMessage(content=item["content"]))
        else:
            messages.append(AIMessage(content=item["content"]))
    messages.append(HumanMessage(content=message))

    yield sse("start", {"sessionId": session_id})
    stream = stream_text(
        messages,
        temperature=0.7,
        model_config=model_config,
    )
    reply = ""
    async for token in stream:
        reply += token
        yield sse("token", {"token": token})

    history.extend(
        [
            {"role": "human", "content": message},
            {"role": "ai", "content": reply},
        ]
    )
    _save_history(user_id, session_id, history)
    total_tokens = stream.input_tokens + stream.output_tokens
    cache.set(user_id, cache_parts, reply, total_tokens)
    _extract_profile(user_id, message)
    record_call(
        user_id=user_id,
        feature="chat",
        input_tokens=stream.input_tokens,
        output_tokens=stream.output_tokens,
        latency_ms=stream.latency_ms,
    )
    yield sse(
        "done",
        {
            "fromCache": False,
            "inputTokens": stream.input_tokens,
            "outputTokens": stream.output_tokens,
            "latencyMs": stream.latency_ms,
            "fallback": stream.fallback,
        },
    )
