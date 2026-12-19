from __future__ import annotations

from typing import Any

import httpx


class ModelDiscoveryError(Exception):
    pass


def extract_model_ids(payload: Any) -> list[str]:
    if isinstance(payload, dict):
        items = payload.get("data")
        if items is None:
            items = payload.get("models")
    else:
        items = payload
    if not isinstance(items, list):
        return []

    models: set[str] = set()
    for item in items:
        value: Any = item
        if isinstance(item, dict):
            value = item.get("id") or item.get("name") or item.get("model")
        if isinstance(value, str) and value.strip():
            models.add(value.strip())
    return sorted(models, key=str.lower)[:500]


async def fetch_available_models(base_url: str, api_key: str) -> list[str]:
    clean_url = base_url.strip().rstrip("/")
    if not clean_url.startswith(("http://", "https://")):
        raise ModelDiscoveryError("Base URL 必须以 http:// 或 https:// 开头")
    endpoint = clean_url if clean_url.endswith("/models") else f"{clean_url}/models"
    try:
        async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
            response = await client.get(
                endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Accept": "application/json",
                },
            )
    except httpx.TimeoutException as exc:
        raise ModelDiscoveryError("获取模型列表超时，请检查 Base URL 或网络连接") from exc
    except httpx.RequestError as exc:
        raise ModelDiscoveryError("无法连接到 Base URL，请检查地址或网络连接") from exc

    if response.status_code in {401, 403}:
        raise ModelDiscoveryError("API Key 无效或没有读取模型列表的权限")
    if response.status_code == 404:
        raise ModelDiscoveryError("该服务没有提供 /models 接口，请手动填写模型名称")
    if response.status_code >= 400:
        raise ModelDiscoveryError(f"模型服务返回错误（HTTP {response.status_code}）")

    try:
        payload = response.json()
    except ValueError as exc:
        raise ModelDiscoveryError("模型服务返回的不是有效 JSON") from exc
    models = extract_model_ids(payload)
    if not models:
        raise ModelDiscoveryError("服务商没有返回可用的模型")
    return models
