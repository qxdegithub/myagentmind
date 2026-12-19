from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import httpx


logger = logging.getLogger("myagentmind.reranker")


@dataclass
class RerankResult:
    scores: list[float] | None
    mode: str
    model: str
    fallback_reason: str = ""


def _endpoint(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/rerank"):
        return clean
    return f"{clean}/rerank"


def _parse_scores(payload: Any, expected: int) -> list[float] | None:
    if not isinstance(payload, dict):
        return None
    items = payload.get("results")
    if items is None:
        items = payload.get("data")
    if not isinstance(items, list) or not items:
        return None
    scores: list[float | None] = [None] * expected
    for position, item in enumerate(items):
        if not isinstance(item, dict):
            return None
        index = item.get("index", position)
        if not isinstance(index, int) or index < 0 or index >= expected:
            return None
        raw_score = item.get("relevance_score", item.get("score"))
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(score):
            return None
        scores[index] = score
    if any(score is None for score in scores):
        return None
    return [float(score) for score in scores if score is not None]


def rerank_texts(
    query: str,
    texts: list[str],
    config: dict[str, Any] | None,
) -> RerankResult:
    if not texts:
        return RerankResult(None, "local", "local-rules")
    current = config or {}
    base_url = str(current.get("baseUrl", "")).strip().rstrip("/")
    api_key = str(current.get("apiKey", "")).strip()
    model = str(current.get("model", "")).strip()
    if current.get("mode") != "remote" or not base_url or not api_key or not model:
        return RerankResult(None, "local", "local-rules")

    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            response = client.post(
                _endpoint(base_url),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "query": query,
                    "documents": texts,
                    "top_n": len(texts),
                },
            )
            if response.status_code >= 400:
                detail = ""
                try:
                    payload = response.json()
                    error = payload.get("error") if isinstance(payload, dict) else None
                    if isinstance(error, dict):
                        detail = str(error.get("message") or "")[:180]
                    elif isinstance(error, str):
                        detail = error[:180]
                except ValueError:
                    detail = ""
                raise RuntimeError(
                    f"HTTP {response.status_code}"
                    + (f": {detail}" if detail else "")
                )
            scores = _parse_scores(response.json(), len(texts))
            if scores is None:
                raise RuntimeError("rerank response format is invalid")
        return RerankResult(scores, "remote", model)
    except Exception as exc:
        logger.warning(
            "Remote reranker unavailable; falling back to local rules: %s",
            exc,
        )
        return RerankResult(
            None,
            "local",
            model,
            fallback_reason=str(exc)[:240],
        )
