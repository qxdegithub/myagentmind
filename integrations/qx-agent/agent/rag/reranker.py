"""Account-scoped reranker with deterministic local fallback."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import httpx

from config.settings import runtime_reranker_connection


logger = logging.getLogger("qx.rag.reranker")


@dataclass
class RerankOutcome:
    scores: list[float] | None
    mode: str
    model: str
    fallback_reason: str = ""


def _endpoint(base_url: str) -> str:
    clean = base_url.rstrip("/")
    return clean if clean.endswith("/rerank") else f"{clean}/rerank"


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


def rerank_texts(query: str, texts: list[str]) -> RerankOutcome:
    if not texts:
        return RerankOutcome(None, "local", "local-rules")
    connection = runtime_reranker_connection()
    if connection["mode"] != "remote":
        return RerankOutcome(None, "local", "local-rules")
    try:
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            response = client.post(
                _endpoint(str(connection["base_url"])),
                headers={
                    "Authorization": f"Bearer {connection['api_key']}",
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
                json={
                    "model": connection["model"],
                    "query": query,
                    "documents": texts,
                    "top_n": len(texts),
                },
            )
            if response.status_code >= 400:
                raise RuntimeError(
                    f"rerank endpoint returned HTTP {response.status_code}"
                )
            scores = _parse_scores(response.json(), len(texts))
            if scores is None:
                raise RuntimeError("rerank response format is invalid")
        return RerankOutcome(
            scores,
            "remote",
            str(connection["model"]),
        )
    except Exception as exc:
        logger.warning(
            "QX remote reranker unavailable; falling back to local rules: %s",
            exc,
        )
        return RerankOutcome(
            None,
            "local",
            str(connection["model"]),
            fallback_reason=str(exc)[:240],
        )
