from __future__ import annotations

import hashlib
import logging
import math
import re
from dataclasses import dataclass
from typing import Any

import httpx


logger = logging.getLogger("myagentmind.embeddings")

LOCAL_EMBEDDING_DIMENSION = 128
LOCAL_EMBEDDING_MODEL = "local-hash-128"
LOCAL_EMBEDDING_PROFILE = "local:hash-md5-128-v1"
REMOTE_BATCH_SIZE = 32


@dataclass
class EmbeddingResult:
    vectors: list[list[float]]
    mode: str
    model: str
    dimension: int
    profile: str
    fallback_reason: str = ""


def embedding_profile(base_url: str, model: str) -> str:
    identity = f"{base_url.strip().rstrip('/')}|{model.strip()}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return f"remote:{digest}"


def _terms(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9_./:-]+", text.lower())
    chinese = "".join(re.findall(r"[\u4e00-\u9fff]", text))
    bigrams = [chinese[index : index + 2] for index in range(len(chinese) - 1)]
    return [*words, *bigrams]


def local_embed_text(text: str) -> list[float]:
    vector = [0.0] * LOCAL_EMBEDDING_DIMENSION
    for term in _terms(text):
        digest = hashlib.md5(term.encode("utf-8")).digest()
        index = int.from_bytes(digest[:2], "big") % LOCAL_EMBEDDING_DIMENSION
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [round(value / norm, 6) for value in vector]


def local_embed_texts(texts: list[str]) -> list[list[float]]:
    return [local_embed_text(text) for text in texts]


def _local_result(
    texts: list[str],
    *,
    fallback_reason: str = "",
) -> EmbeddingResult:
    return EmbeddingResult(
        vectors=local_embed_texts(texts),
        mode="local",
        model=LOCAL_EMBEDDING_MODEL,
        dimension=LOCAL_EMBEDDING_DIMENSION,
        profile=LOCAL_EMBEDDING_PROFILE,
        fallback_reason=fallback_reason,
    )


def _embeddings_endpoint(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/embeddings"):
        return clean
    return f"{clean}/embeddings"


def _parse_embeddings(payload: Any, expected: int) -> list[list[float]] | None:
    if not isinstance(payload, dict):
        return None
    items = payload.get("data")
    if not isinstance(items, list) or len(items) != expected:
        return None
    indexed: list[tuple[int, list[float]]] = []
    for position, item in enumerate(items):
        if not isinstance(item, dict):
            return None
        vector = item.get("embedding")
        if not isinstance(vector, list) or not vector:
            return None
        try:
            cleaned = [float(value) for value in vector]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(value) for value in cleaned):
            return None
        index = item.get("index", position)
        indexed.append((int(index) if isinstance(index, int) else position, cleaned))
    indexed.sort(key=lambda pair: pair[0])
    vectors = [vector for _, vector in indexed]
    dimension = len(vectors[0])
    if dimension <= 0 or any(len(vector) != dimension for vector in vectors):
        return None
    return vectors


def _remote_embed_texts(
    texts: list[str],
    *,
    base_url: str,
    api_key: str,
    model: str,
) -> tuple[list[list[float]], str]:
    endpoint = _embeddings_endpoint(base_url)
    vectors: list[list[float]] = []
    with httpx.Client(
        timeout=30.0,
        follow_redirects=True,
    ) as client:
        for start in range(0, len(texts), REMOTE_BATCH_SIZE):
            batch = texts[start : start + REMOTE_BATCH_SIZE]
            response = client.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                },
                json={"model": model, "input": batch},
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
            parsed = _parse_embeddings(response.json(), len(batch))
            if parsed is None:
                raise RuntimeError("embedding response format is invalid")
            vectors.extend(parsed)
    return vectors, f"remote:{model}"


def embed_texts_with_fallback(
    texts: list[str],
    config: dict[str, Any] | None,
) -> EmbeddingResult:
    """Embed with the account configuration, falling back to local hash vectors."""
    if not texts:
        return _local_result([])

    current = config or {}
    base_url = str(current.get("baseUrl", "")).strip().rstrip("/")
    api_key = str(current.get("apiKey", "")).strip()
    model = str(current.get("model", "")).strip()
    if current.get("mode") != "remote" or not base_url or not api_key or not model:
        return _local_result(texts)

    try:
        vectors, provider_model = _remote_embed_texts(
            texts,
            base_url=base_url,
            api_key=api_key,
            model=model,
        )
    except Exception as exc:
        logger.warning(
            "Remote embedding unavailable; falling back to local hash: %s",
            exc,
        )
        return _local_result(texts, fallback_reason=str(exc)[:240])

    dimension = len(vectors[0])
    return EmbeddingResult(
        vectors=vectors,
        mode="remote",
        model=provider_model.removeprefix("remote:"),
        dimension=dimension,
        profile=embedding_profile(base_url, model),
    )


def embed_text_with_fallback(
    text: str,
    config: dict[str, Any] | None,
) -> EmbeddingResult:
    return embed_texts_with_fallback([text], config)
