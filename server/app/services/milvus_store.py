from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from typing import Any

from ..config import settings
from ..database import connect


logger = logging.getLogger("myagentmind.milvus")
_client = None
_lock = threading.Lock()
_ready_collections: set[str] = set()


def enabled() -> bool:
    return bool(settings.milvus_uri)


def _safe(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _get_client():
    global _client
    if not enabled():
        return None
    if _client is not None:
        return _client
    with _lock:
        if _client is not None:
            return _client
        from pymilvus import MilvusClient

        _client = MilvusClient(uri=settings.milvus_uri, timeout=15)
        logger.info("Milvus connected: uri=%s", settings.milvus_uri)
        return _client


def _collection_prefix() -> str:
    prefix = re.sub(r"[^A-Za-z0-9_]", "_", settings.milvus_collection)
    if not prefix or not prefix[0].isalpha():
        prefix = f"rag_{prefix}"
    return prefix[:120]


def collection_name(profile: str, dimension: int) -> str:
    digest = hashlib.sha256(
        f"{profile}:{dimension}".encode("utf-8")
    ).hexdigest()[:12]
    return f"{_collection_prefix()}_{digest}_{dimension}"[:255]


def _ensure_collection(client: Any, name: str, dimension: int) -> None:
    if name in _ready_collections and client.has_collection(name):
        return
    with _lock:
        if name in _ready_collections and client.has_collection(name):
            return
        from pymilvus import DataType

        if not client.has_collection(name):
            schema = client.create_schema(
                auto_id=False,
                enable_dynamic_field=False,
            )
            schema.add_field(
                field_name="pk",
                datatype=DataType.VARCHAR,
                is_primary=True,
                max_length=64,
            )
            schema.add_field(
                field_name="user_id",
                datatype=DataType.VARCHAR,
                max_length=128,
            )
            schema.add_field(
                field_name="document_id",
                datatype=DataType.VARCHAR,
                max_length=128,
            )
            schema.add_field(
                field_name="chunk_id",
                datatype=DataType.VARCHAR,
                max_length=256,
            )
            schema.add_field(
                field_name="embedding",
                datatype=DataType.FLOAT_VECTOR,
                dim=dimension,
            )
            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="embedding",
                index_type="AUTOINDEX",
                metric_type="COSINE",
            )
            client.create_collection(
                collection_name=name,
                schema=schema,
                index_params=index_params,
            )
        client.load_collection(collection_name=name)
        _ready_collections.add(name)


def _primary_key(user_id: str, chunk_id: str) -> str:
    return hashlib.sha256(f"{user_id}:{chunk_id}".encode("utf-8")).hexdigest()


def _matching_collections(client: Any) -> list[str]:
    prefix = _collection_prefix()
    names = client.list_collections()
    return [
        name
        for name in names
        if name == prefix or str(name).startswith(f"{prefix}_")
    ]


def upsert_chunks(records: list[dict]) -> int:
    if not enabled() or not records:
        return 0
    try:
        client = _get_client()
        grouped: dict[tuple[str, int], list[dict]] = {}
        for item in records:
            embedding = item.get("embedding") or []
            dimension = int(item.get("embedding_dimension") or len(embedding))
            if dimension <= 0 or len(embedding) != dimension:
                continue
            profile = str(item.get("embedding_profile") or "local:hash-md5-128-v1")
            grouped.setdefault((profile, dimension), []).append(item)

        written = 0
        for (profile, dimension), group in grouped.items():
            name = collection_name(profile, dimension)
            _ensure_collection(client, name, dimension)
            data = [
                {
                    "pk": _primary_key(item["user_id"], item["chunk_id"]),
                    "user_id": item["user_id"],
                    "document_id": item["document_id"],
                    "chunk_id": item["chunk_id"],
                    "embedding": item["embedding"],
                }
                for item in group
            ]
            for start in range(0, len(data), 200):
                client.upsert(
                    collection_name=name,
                    data=data[start : start + 200],
                )
            client.flush(collection_name=name)
            written += len(data)
        return written
    except Exception:
        logger.exception("Milvus upsert failed; SQLite vector fallback remains available")
        return 0


def search(
    user_id: str,
    query_embedding: list[float],
    *,
    profile: str,
    limit: int = 100,
) -> list[dict] | None:
    if not enabled():
        return None
    try:
        client = _get_client()
        dimension = len(query_embedding)
        if dimension <= 0:
            return []
        name = collection_name(profile, dimension)
        if not client.has_collection(name):
            return []
        _ensure_collection(client, name, dimension)
        results = client.search(
            collection_name=name,
            data=[query_embedding],
            anns_field="embedding",
            filter=f'user_id == "{_safe(user_id)}"',
            limit=limit,
            output_fields=["document_id", "chunk_id"],
            consistency_level="Strong",
            search_params={
                "metric_type": "COSINE",
                "params": {"nprobe": 16},
            },
        )
        hits = results[0] if results else []
        output: list[dict] = []
        for hit in hits:
            entity = hit.get("entity", {}) if isinstance(hit, dict) else {}
            output.append(
                {
                    "chunk_id": entity.get("chunk_id"),
                    "document_id": entity.get("document_id"),
                    "score": float(hit.get("distance", 0.0)),
                }
            )
        return output
    except Exception:
        logger.exception("Milvus search failed; using SQLite vector fallback")
        return None


def _delete_from_matching_collections(
    user_id: str,
    document_id: str | None = None,
) -> None:
    if not enabled():
        return
    client = _get_client()
    condition = f'user_id == "{_safe(user_id)}"'
    if document_id:
        condition += f' and document_id == "{_safe(document_id)}"'
    for name in _matching_collections(client):
        try:
            client.delete(collection_name=name, filter=condition)
        except Exception:
            logger.exception("Milvus delete failed for collection %s", name)


def delete_document(user_id: str, document_id: str) -> None:
    try:
        _delete_from_matching_collections(user_id, document_id)
    except Exception:
        logger.exception("Milvus delete failed for document %s", document_id)


def delete_user_chunks(user_id: str) -> None:
    try:
        _delete_from_matching_collections(user_id)
    except Exception:
        logger.exception("Milvus delete failed for user %s", user_id)


def sync_existing_chunks() -> int:
    """Backfill all current SQLite child chunks into profile-specific collections."""
    if not enabled():
        return 0
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT user_id, document_id, chunk_id, embedding,
                   embedding_profile, embedding_model, embedding_dimension
            FROM knowledge_chunks
            WHERE json_extract(metadata, '$.role') = 'child'
            """
        ).fetchall()
    records: list[dict] = []
    for row in rows:
        try:
            embedding = json.loads(row["embedding"])
        except (TypeError, ValueError):
            continue
        if not isinstance(embedding, list) or not embedding:
            continue
        records.append(
            {
                "user_id": row["user_id"],
                "document_id": row["document_id"],
                "chunk_id": row["chunk_id"],
                "embedding": embedding,
                "embedding_profile": row["embedding_profile"],
                "embedding_model": row["embedding_model"],
                "embedding_dimension": row["embedding_dimension"] or len(embedding),
            }
        )
    return upsert_chunks(records)


def status() -> dict[str, Any]:
    if not enabled():
        return {"enabled": False, "backend": "sqlite-fallback"}
    try:
        client = _get_client()
        names = _matching_collections(client)
        return {
            "enabled": True,
            "backend": "milvus",
            "uri": settings.milvus_uri,
            "collectionPrefix": _collection_prefix(),
            "collections": len(names),
            "ready": bool(names),
        }
    except Exception as exc:
        return {
            "enabled": True,
            "backend": "milvus",
            "uri": settings.milvus_uri,
            "collectionPrefix": _collection_prefix(),
            "collections": 0,
            "ready": False,
            "error": str(exc),
        }
