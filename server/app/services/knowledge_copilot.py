from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from ..ai import complete, model_connection
from ..database import connect, transaction
from . import milvus_store
from .embeddings import (
    LOCAL_EMBEDDING_MODEL,
    embed_text_with_fallback,
    embed_texts_with_fallback,
    local_embed_text,
)
from .reranker import RerankResult, rerank_texts


class KnowledgeState(TypedDict, total=False):
    user_id: str
    session_id: str
    question: str
    history: list[dict]
    model_config: dict
    embedding_config: dict
    reranker_config: dict
    trace_id: str
    query_type: str
    rewritten_query: str
    keywords: list[str]
    filters: dict
    current_query: str
    next_query: str
    round: int
    evidence: list[dict]
    answer: str
    citations: list[dict]
    confidence: float
    insufficient_evidence: bool
    stages: list[dict]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    chinese = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    return max(1, int(chinese * 0.7 + max(0, len(text) - chinese) * 0.25))


def _terms(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9_./:-]+", text.lower())
    chinese = "".join(re.findall(r"[\u4e00-\u9fff]", text))
    bigrams = [chinese[index : index + 2] for index in range(len(chinese) - 1)]
    return [*words, *bigrams]


def embed_text(text: str) -> list[float]:
    return local_embed_text(text)


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _split_text(text: str, max_chars: int, overlap: int = 80) -> list[str]:
    clean = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + max_chars)
        if end < len(clean):
            boundary = max(
                clean.rfind("\n", start, end),
                clean.rfind("。", start, end),
                clean.rfind("；", start, end),
            )
            if boundary > start + max_chars // 2:
                end = boundary + 1
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return [chunk for chunk in chunks if chunk]


def _sections(content: str) -> list[tuple[str, str]]:
    matches = list(
        re.finditer(r"(?m)^#{1,4}\s+(.+?)\s*$", content)
    )
    if not matches:
        return [("正文", content)]
    sections: list[tuple[str, str]] = []
    preamble = content[: matches[0].start()].strip()
    if preamble:
        sections.append(("概述", preamble))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        body = content[match.end() : end].strip()
        if body:
            sections.append((match.group(1).strip(), body))
    return sections or [("正文", content)]


def ingest_document(
    user_id: str,
    *,
    title: str,
    content: str,
    source_type: str = "manual",
    source_uri: str = "",
    category: str = "general",
    department: str = "",
    version: str = "1.0",
    status: str = "active",
    effective_from: str | None = None,
    effective_to: str | None = None,
    acl_groups: list[str] | None = None,
    embedding_config: dict | None = None,
) -> dict:
    clean_content = content.strip()
    if not clean_content:
        raise ValueError("文档内容不能为空")
    clean_title = title.strip()[:200]
    clean_category = category.strip()[:80] or "general"
    clean_version = version.strip()[:50] or "1.0"
    document_id = f"doc_{uuid.uuid4().hex[:16]}"
    digest = content_hash(clean_content)
    now = _now_iso()
    groups = acl_groups or ["owner"]
    chunk_plans: list[dict] = []
    chunk_index = 0

    for section_name, section_body in _sections(clean_content):
        for parent_index, parent_text in enumerate(
            _split_text(section_body, 1200, 120)
        ):
            parent_id = f"{document_id}_p{chunk_index}_{parent_index}"
            parent_metadata = {
                "role": "parent",
                "sourceType": source_type,
                "category": clean_category,
                "version": clean_version,
                "department": department,
                "aclGroups": groups,
            }
            chunk_plans.append(
                {
                    "chunk_id": parent_id,
                    "parent_chunk_id": None,
                    "title": clean_title,
                    "section": section_name,
                    "content": parent_text,
                    "chunk_index": chunk_index,
                    "metadata": parent_metadata,
                    "role": "parent",
                }
            )
            for child_text in _split_text(parent_text, 420, 60):
                child_id = f"{document_id}_c{chunk_index}"
                child_metadata = {
                    **parent_metadata,
                    "role": "child",
                    "parentChunkId": parent_id,
                    "department": department,
                }
                chunk_plans.append(
                    {
                        "chunk_id": child_id,
                        "parent_chunk_id": parent_id,
                        "title": clean_title,
                        "section": section_name,
                        "content": child_text,
                        "chunk_index": chunk_index,
                        "metadata": child_metadata,
                        "role": "child",
                    }
                )
                chunk_index += 1

    embedding_result = embed_texts_with_fallback(
        [
            f"{item['title']} {item['section']} {item['content']}"
            for item in chunk_plans
        ],
        embedding_config,
    )
    vector_records: list[dict] = []
    chunk_count = 0

    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO knowledge_documents (
                user_id, document_id, title, source_type, source_uri,
                category, department, version, status, effective_from,
                effective_to, acl_groups, content_hash, content, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                document_id,
                clean_title,
                source_type.strip()[:50] or "manual",
                source_uri.strip()[:1000],
                clean_category,
                department.strip()[:80],
                clean_version,
                status.strip()[:30] or "active",
                effective_from,
                effective_to,
                json.dumps(groups, ensure_ascii=False),
                digest,
                clean_content,
                now,
                now,
            ),
        )

        for item, embedding in zip(chunk_plans, embedding_result.vectors):
            connection.execute(
                """
                INSERT INTO knowledge_chunks (
                    user_id, chunk_id, document_id, parent_chunk_id, title,
                    section, content, chunk_index, token_count, embedding,
                    embedding_profile, embedding_model, embedding_dimension,
                    metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    item["chunk_id"],
                    document_id,
                    item["parent_chunk_id"],
                    item["title"],
                    item["section"],
                    item["content"],
                    item["chunk_index"],
                    estimate_tokens(item["content"]),
                    json.dumps(embedding),
                    embedding_result.profile,
                    embedding_result.model,
                    embedding_result.dimension,
                    json.dumps(item["metadata"], ensure_ascii=False),
                ),
            )
            if item["role"] == "child":
                chunk_count += 1
                vector_records.append(
                    {
                        "user_id": user_id,
                        "document_id": document_id,
                        "chunk_id": item["chunk_id"],
                        "embedding": embedding,
                        "embedding_profile": embedding_result.profile,
                        "embedding_model": embedding_result.model,
                        "embedding_dimension": embedding_result.dimension,
                    }
                )

    milvus_store.upsert_chunks(vector_records)

    return {
        "documentId": document_id,
        "title": clean_title,
        "category": clean_category,
        "version": clean_version,
        "status": status,
        "chunkCount": chunk_count,
        "contentHash": digest,
        "embeddingMode": embedding_result.mode,
        "embeddingModel": embedding_result.model,
    }


def reindex_user_documents(
    user_id: str,
    embedding_config: dict | None = None,
) -> dict:
    """Re-embed all account chunks after the embedding configuration changes."""
    if embedding_config is None:
        from ..auth import get_user_embedding_config

        embedding_config = get_user_embedding_config(user_id)
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT chunk_id, document_id, title, section, content, metadata
            FROM knowledge_chunks
            WHERE user_id = ?
            ORDER BY document_id, chunk_index
            """,
            (user_id,),
        ).fetchall()
    if not rows:
        return {"chunks": 0, "mode": "local", "model": LOCAL_EMBEDDING_MODEL}

    embedding_result = embed_texts_with_fallback(
        [
            f"{row['title']} {row['section']} {row['content']}"
            for row in rows
        ],
        embedding_config,
    )
    with transaction() as connection:
        for row, embedding in zip(rows, embedding_result.vectors):
            connection.execute(
                """
                UPDATE knowledge_chunks
                SET embedding = ?,
                    embedding_profile = ?,
                    embedding_model = ?,
                    embedding_dimension = ?
                WHERE user_id = ? AND chunk_id = ?
                """,
                (
                    json.dumps(embedding),
                    embedding_result.profile,
                    embedding_result.model,
                    embedding_result.dimension,
                    user_id,
                    row["chunk_id"],
                ),
            )

    milvus_store.delete_user_chunks(user_id)
    child_records: list[dict] = []
    for row, embedding in zip(rows, embedding_result.vectors):
        try:
            metadata = json.loads(row["metadata"])
        except (TypeError, ValueError):
            metadata = {}
        if metadata.get("role") != "child":
            continue
        child_records.append(
            {
                "user_id": user_id,
                "document_id": row["document_id"],
                "chunk_id": row["chunk_id"],
                "embedding": embedding,
                "embedding_profile": embedding_result.profile,
                "embedding_model": embedding_result.model,
                "embedding_dimension": embedding_result.dimension,
            }
        )
    milvus_store.upsert_chunks(child_records)
    return {
        "chunks": len(rows),
        "mode": embedding_result.mode,
        "model": embedding_result.model,
    }


def list_documents(user_id: str) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT d.*,
                   (SELECT COUNT(*) FROM knowledge_chunks c
                    WHERE c.user_id = d.user_id AND c.document_id = d.document_id
                      AND json_extract(c.metadata, '$.role') = 'child') AS chunk_count
            FROM knowledge_documents d
            WHERE d.user_id = ?
            ORDER BY d.updated_at DESC
            """,
            (user_id,),
        ).fetchall()
    return [
        {
            "id": row["document_id"],
            "title": row["title"],
            "sourceType": row["source_type"],
            "sourceUri": row["source_uri"],
            "category": row["category"],
            "version": row["version"],
            "status": row["status"],
            "aclGroups": json.loads(row["acl_groups"]),
            "chunkCount": row["chunk_count"],
            "updatedAt": row["updated_at"],
        }
        for row in rows
    ]


def delete_document(user_id: str, document_id: str) -> bool:
    with transaction() as connection:
        connection.execute(
            "DELETE FROM knowledge_chunks WHERE user_id = ? AND document_id = ?",
            (user_id, document_id),
        )
        cursor = connection.execute(
            "DELETE FROM knowledge_documents WHERE user_id = ? AND document_id = ?",
            (user_id, document_id),
        )
    if cursor.rowcount:
        milvus_store.delete_document(user_id, document_id)
    return cursor.rowcount > 0


def _eligible_documents(user_id: str, now: datetime) -> set[str]:
    with connect() as connection:
        rows = connection.execute(
            "SELECT * FROM knowledge_documents WHERE user_id = ? AND status = 'active'",
            (user_id,),
        ).fetchall()
    eligible: set[str] = set()
    for row in rows:
        try:
            if row["effective_from"]:
                start = datetime.fromisoformat(row["effective_from"].replace("Z", "+00:00"))
                if start.tzinfo is None:
                    start = start.replace(tzinfo=timezone.utc)
                if start > now:
                    continue
            if row["effective_to"]:
                end = datetime.fromisoformat(row["effective_to"].replace("Z", "+00:00"))
                if end.tzinfo is None:
                    end = end.replace(tzinfo=timezone.utc)
                if end <= now:
                    continue
            eligible.add(row["document_id"])
        except ValueError:
            continue
    return eligible


def _load_chunks(user_id: str, filters: dict) -> list[dict]:
    eligible = _eligible_documents(user_id, datetime.now(timezone.utc))
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT c.*, d.version, d.category, d.status, d.department, d.source_type
            FROM knowledge_chunks c
            JOIN knowledge_documents d
              ON d.user_id = c.user_id AND d.document_id = c.document_id
            WHERE c.user_id = ?
            """,
            (user_id,),
        ).fetchall()
    chunks: list[dict] = []
    for row in rows:
        metadata = json.loads(row["metadata"])
        if metadata.get("role") != "child":
            continue
        if row["document_id"] not in eligible:
            continue
        if filters.get("category") and row["category"] != filters["category"]:
            continue
        if filters.get("version") and row["version"] != filters["version"]:
            continue
        chunks.append(
            {
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "parent_chunk_id": row["parent_chunk_id"],
                "title": row["title"],
                "section": row["section"],
                "content": row["content"],
                "version": row["version"],
                "category": row["category"],
                "source_type": row["source_type"],
                "metadata": metadata,
                "embedding": json.loads(row["embedding"]),
                "embedding_profile": row["embedding_profile"],
                "embedding_model": row["embedding_model"],
                "embedding_dimension": int(row["embedding_dimension"] or 0),
            }
        )
    return chunks


def _bm25(query: str, chunks: list[dict]) -> list[dict]:
    query_terms = set(_terms(query))
    if not query_terms:
        return []
    token_lists = [_terms(f"{item['title']} {item['section']} {item['content']}") for item in chunks]
    avg_length = sum(len(tokens) for tokens in token_lists) / max(1, len(token_lists))
    document_frequency = {
        term: sum(1 for tokens in token_lists if term in tokens)
        for term in query_terms
    }
    ranked: list[dict] = []
    for chunk, tokens in zip(chunks, token_lists):
        frequencies = {term: tokens.count(term) for term in query_terms}
        score = 0.0
        for term, frequency in frequencies.items():
            if not frequency:
                continue
            idf = math.log(
                1 + (len(chunks) - document_frequency[term] + 0.5)
                / (document_frequency[term] + 0.5)
            )
            denominator = frequency + 1.2 * (
                1 - 0.75 + 0.75 * len(tokens) / max(1, avg_length)
            )
            score += idf * frequency * 2.2 / denominator
        if score > 0:
            ranked.append({**chunk, "score": round(score, 6)})
    return sorted(ranked, key=lambda item: item["score"], reverse=True)[:30]


def _vector_search(
    query: str,
    chunks: list[dict],
    user_id: str | None = None,
    embedding_config: dict | None = None,
) -> list[dict]:
    if not chunks:
        return []
    embedding_result = embed_text_with_fallback(query, embedding_config)
    query_vector = embedding_result.vectors[0]
    profile = embedding_result.profile
    dimension = embedding_result.dimension
    local_query_vector = local_embed_text(query)

    scores: dict[str, float] = {}
    if user_id and milvus_store.enabled():
        hits = milvus_store.search(
            user_id,
            query_vector,
            profile=profile,
            limit=min(500, max(100, len(chunks) * 2)),
        )
        by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        for item in hits or []:
            chunk = by_id.get(item.get("chunk_id"))
            if (
                chunk
                and chunk["embedding_profile"] == profile
                and len(chunk["embedding"]) == dimension
            ):
                scores[chunk["chunk_id"]] = max(0.0, float(item.get("score", 0.0)))

    ranked: list[dict] = []
    for chunk in chunks:
        if chunk["chunk_id"] in scores:
            score = scores[chunk["chunk_id"]]
        elif (
            chunk["embedding_profile"] == profile
            and len(chunk["embedding"]) == dimension
        ):
            score = max(0.0, _cosine(query_vector, chunk["embedding"]))
        else:
            local_chunk_vector = local_embed_text(
                f"{chunk['title']} {chunk['section']} {chunk['content']}"
            )
            score = max(0.0, _cosine(local_query_vector, local_chunk_vector))
        ranked.append({**chunk, "score": score})
    return sorted(ranked, key=lambda item: item["score"], reverse=True)[:30]


def _rrf(*rankings: list[dict], k: int = 60) -> list[dict]:
    scores: dict[str, float] = {}
    records: dict[str, dict] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            chunk_id = item["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
            records[chunk_id] = item
    return [
        {**records[chunk_id], "rrfScore": round(scores[chunk_id], 6)}
        for chunk_id in sorted(scores, key=scores.get, reverse=True)
    ]


def _rerank(query: str, candidates: list[dict], top_n: int = 6) -> list[dict]:
    query_terms = set(_terms(query))
    reranked: list[dict] = []
    for item in candidates:
        terms = set(_terms(f"{item['title']} {item['section']} {item['content']}"))
        overlap = len(query_terms & terms) / max(1, len(query_terms))
        boost = 0.15 if item.get("source_type") == "official_policy" else 0.0
        score = item["rrfScore"] * 100 + overlap + boost
        reranked.append({**item, "score": round(score, 6)})
    return sorted(reranked, key=lambda item: item["score"], reverse=True)[:top_n]


def _rerank_with_config(
    query: str,
    candidates: list[dict],
    reranker_config: dict | None,
    *,
    top_n: int = 6,
) -> tuple[list[dict], RerankResult]:
    if candidates and (reranker_config or {}).get("mode") == "remote":
        texts = [
            f"{item['title']}\n{item['section']}\n{item['content']}"
            for item in candidates
        ]
        result = rerank_texts(query, texts, reranker_config)
        if result.scores is not None:
            reranked = [
                {
                    **item,
                    "score": round(max(0.0, score) * 100, 6),
                    "rerankScore": round(score, 6),
                    "rerankMode": "remote",
                }
                for item, score in zip(candidates, result.scores)
            ]
            reranked.sort(
                key=lambda item: item.get("rerankScore", 0.0),
                reverse=True,
            )
            return reranked[:top_n], result
        local = _rerank(query, candidates, top_n=top_n)
        return local, result
    return _rerank(query, candidates, top_n=top_n), RerankResult(
        None,
        "local",
        "local-rules",
    )


def _parent_content(user_id: str, parent_id: str | None) -> str | None:
    if not parent_id:
        return None
    with connect() as connection:
        row = connection.execute(
            "SELECT content FROM knowledge_chunks WHERE user_id = ? AND chunk_id = ?",
            (user_id, parent_id),
        ).fetchone()
    return row["content"] if row else None


def hybrid_retrieve(
    user_id: str,
    query: str,
    filters: dict | None = None,
    embedding_config: dict | None = None,
    reranker_config: dict | None = None,
) -> list[dict]:
    chunks = _load_chunks(user_id, filters or {})
    vector = _vector_search(query, chunks, user_id, embedding_config)
    lexical = _bm25(query, chunks)
    fused = _rrf(vector, lexical)
    candidate_limit = (
        12 if (reranker_config or {}).get("mode") == "remote" else 6
    )
    reranked = _rerank(query, fused, top_n=candidate_limit)
    for item in reranked:
        parent = _parent_content(user_id, item.get("parent_chunk_id"))
        item["parentContent"] = parent or item["content"]
        item["quote"] = item["content"][:280]
    return reranked


def _keywords(query: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9_.-]+|[\u4e00-\u9fff]{2,8}", query)
    stopwords = {"什么", "怎么", "如何", "一下", "这个", "那个", "是否", "可以"}
    return list(dict.fromkeys(word for word in words if word not in stopwords))[:12]


def _query_filters(query: str) -> dict:
    category_terms = {
        "travel": ["出差", "住宿", "差旅", "交通"],
        "refund": ["退款", "退货", "签收"],
        "hr": ["年假", "请假", "绩效", "薪酬"],
        "security": ["权限", "账号", "安全"],
        "it": ["接口", "服务", "数据库", "超时"],
    }
    for category, terms in category_terms.items():
        if any(term in query for term in terms):
            return {"category": category}
    return {}


def _is_chat(question: str) -> bool:
    clean = question.strip().lower()
    return clean in {"你好", "hello", "hi", "嗨", "在吗"} or (
        len(clean) < 10 and any(word in clean for word in ["谢谢", "你是谁"])
    )


def _record_trace(
    trace_id: str,
    user_id: str,
    node: str,
    *,
    input_count: int,
    output_count: int,
    latency_ms: int,
    detail: dict,
    status: str = "success",
) -> None:
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO rag_traces (
                trace_id, user_id, node, input_count, output_count,
                latency_ms, status, detail, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                user_id,
                node,
                input_count,
                output_count,
                latency_ms,
                status,
                json.dumps(detail, ensure_ascii=False),
                _now_iso(),
            ),
        )


def _build_context(evidence: list[dict]) -> str:
    blocks: list[str] = []
    used = 0
    seen: set[tuple[str, str]] = set()
    for index, item in enumerate(evidence, start=1):
        key = (item["document_id"], item["section"])
        if key in seen:
            continue
        text = (
            f"[{index}] 文档：{item['title']}\n"
            f"章节：{item['section']}\n"
            f"版本：{item['version']}\n\n"
            f"{item['parentContent']}"
        )
        if used + len(text) > 14000:
            break
        seen.add(key)
        blocks.append(text)
        used += len(text)
    return "\n\n---\n\n".join(blocks)


def _extract_followup(question: str, evidence: list[dict]) -> str:
    if not any(term in question for term in ["上级的上级", "两级上级", "间接上级"]):
        return ""
    joined = "\n".join(item["content"] for item in evidence)
    match = re.search(r"([\u4e00-\u9fff]{2,4})(?:归|的上级是|由)([\u4e00-\u9fff]{2,4})(?:负责)?", joined)
    if not match:
        return ""
    subject, manager = match.group(1), match.group(2)
    if subject == manager:
        return ""
    return f"{manager}的上级是谁"


async def _rewrite_node(state: KnowledgeState) -> dict:
    started = time.perf_counter()
    question = state["question"].strip()
    history = state.get("history") or []
    context = " ".join(
        str(item.get("content", "")) for item in history[-4:] if item.get("content")
    )
    if re.search(r"^(它|他|她|这个|那个|上面|上述|那)", question) and context:
        rewritten = f"{context[-120:]} {question}".strip()
    else:
        rewritten = question
    query_type = "chat" if _is_chat(question) else "knowledge"
    filters = _query_filters(rewritten)
    keywords = _keywords(rewritten)
    stage = {
        "node": "rewrite",
        "queryType": query_type,
        "query": rewritten,
        "keywords": keywords,
        "filters": filters,
        "latencyMs": int((time.perf_counter() - started) * 1000),
    }
    _record_trace(
        state["trace_id"],
        state["user_id"],
        "rewrite",
        input_count=len(history),
        output_count=1,
        latency_ms=stage["latencyMs"],
        detail={"query": rewritten, "filters": filters},
    )
    return {
        "query_type": query_type,
        "rewritten_query": rewritten,
        "current_query": rewritten,
        "keywords": keywords,
        "filters": filters,
        "round": 0,
        "evidence": [],
        "stages": [*state.get("stages", []), stage],
    }


async def _retrieve_node(state: KnowledgeState) -> dict:
    started = time.perf_counter()
    query = state.get("current_query") or state["rewritten_query"]
    embedding_config = state.get("embedding_config") or {}
    evidence = hybrid_retrieve(
        state["user_id"],
        query,
        state.get("filters") or {},
        embedding_config,
        state.get("reranker_config"),
    )
    latency = int((time.perf_counter() - started) * 1000)
    existing = {
        item["chunk_id"]: item for item in state.get("evidence", [])
    }
    for item in evidence:
        existing[item["chunk_id"]] = item
    stage = {
        "node": "retrieve",
        "query": query,
        "count": len(evidence),
        "latencyMs": latency,
        "embeddingMode": embedding_config.get("mode", "local"),
        "embeddingModel": embedding_config.get(
            "effectiveModel",
            LOCAL_EMBEDDING_MODEL,
        ),
    }
    _record_trace(
        state["trace_id"],
        state["user_id"],
        "retrieve",
        input_count=1,
        output_count=len(evidence),
        latency_ms=latency,
        detail={"query": query},
    )
    return {
        "evidence": list(existing.values()),
        "stages": [*state.get("stages", []), stage],
    }


async def _rerank_node(state: KnowledgeState) -> dict:
    started = time.perf_counter()
    query = state.get("current_query") or state["rewritten_query"]
    evidence, rerank_result = _rerank_with_config(
        query,
        state.get("evidence", []),
        state.get("reranker_config"),
        top_n=6,
    )
    latency = int((time.perf_counter() - started) * 1000)
    stage = {
        "node": "rerank",
        "count": len(evidence),
        "latencyMs": latency,
        "rerankMode": rerank_result.mode,
        "rerankModel": rerank_result.model,
    }
    _record_trace(
        state["trace_id"],
        state["user_id"],
        "rerank",
        input_count=len(state.get("evidence", [])),
        output_count=len(evidence),
        latency_ms=latency,
        detail={
            "chunkIds": [item["chunk_id"] for item in evidence],
            "mode": rerank_result.mode,
            "model": rerank_result.model,
            "fallbackReason": rerank_result.fallback_reason,
        },
    )
    return {
        "evidence": evidence,
        "stages": [*state.get("stages", []), stage],
    }


async def _followup_node(state: KnowledgeState) -> dict:
    started = time.perf_counter()
    followup = (
        _extract_followup(state["question"], state.get("evidence", []))
        if state.get("round", 0) == 0
        else ""
    )
    stage = {
        "node": "multi_hop_decide",
        "followup": followup or None,
        "latencyMs": int((time.perf_counter() - started) * 1000),
    }
    _record_trace(
        state["trace_id"],
        state["user_id"],
        "multi_hop",
        input_count=len(state.get("evidence", [])),
        output_count=1 if followup else 0,
        latency_ms=stage["latencyMs"],
        detail={"followup": followup},
    )
    return {
        "next_query": followup,
        "current_query": followup or state.get("current_query", ""),
        "round": state.get("round", 0) + (1 if followup else 0),
        "stages": [*state.get("stages", []), stage],
    }


async def _generate_node(state: KnowledgeState) -> dict:
    started = time.perf_counter()
    question = state["question"]
    evidence = state.get("evidence", [])
    stages = list(state.get("stages", []))

    if state.get("query_type") == "chat":
        answer = "你好，我是 MyAgentMind 企业知识助手。你可以直接询问已经入库的制度、规范和业务文档。"
        citations: list[dict] = []
        confidence = 1.0
        insufficient = False
    elif not evidence:
        answer = "当前账号的知识库中没有足够依据回答这个问题。请先上传相关文档，或换一种更具体的问法。"
        citations = []
        confidence = 0.0
        insufficient = True
    else:
        citations = [
            {
                "index": index,
                "chunkId": item["chunk_id"],
                "documentId": item["document_id"],
                "title": item["title"],
                "section": item["section"],
                "version": item["version"],
                "quote": item["quote"],
                "score": item["score"],
            }
            for index, item in enumerate(evidence, start=1)
        ]
        if model_connection(state.get("model_config")):
            context = _build_context(evidence)
            prompt = [
                SystemMessage(
                    content=(
                        "你是企业知识助手。只能依据经过账号隔离和版本过滤后的证据回答。"
                        "必须用 [编号] 标注引用；证据不足时明确说明，不得补充不存在的制度。"
                    )
                ),
                HumanMessage(
                    content=f"问题：{question}\n\n证据：\n{context}"
                ),
            ]
            result = await complete(
                prompt,
                temperature=0.1,
                model_config=state.get("model_config"),
            )
            answer = result.content
        else:
            top = evidence[0]
            answer = (
                f"根据《{top['title']}》{top['section']}（版本 {top['version']}），"
                f"检索到相关依据：{top['quote']} [1]\n\n"
                "以上是本地检索结果；开启个人模型后可生成更完整的归纳回答。"
            )
        confidence = round(
            min(1.0, sum(max(0.0, item["score"]) for item in evidence[:3]) / 3 / 2),
            2,
        )
        insufficient = False

    latency = int((time.perf_counter() - started) * 1000)
    stage = {
        "node": "generate",
        "citationCount": len(citations),
        "latencyMs": latency,
    }
    _record_trace(
        state["trace_id"],
        state["user_id"],
        "generate",
        input_count=len(evidence),
        output_count=len(answer),
        latency_ms=latency,
        detail={"citationCount": len(citations), "insufficient": insufficient},
    )
    return {
        "answer": answer,
        "citations": citations,
        "confidence": confidence,
        "insufficient_evidence": insufficient,
        "stages": [*stages, stage],
    }


def _after_rewrite(state: KnowledgeState) -> str:
    return "generate" if state.get("query_type") == "chat" else "retrieve"


def _after_followup(state: KnowledgeState) -> str:
    return "retrieve" if state.get("next_query") else "generate"


def _build_graph():
    graph = StateGraph(KnowledgeState)
    graph.add_node("rewrite", _rewrite_node)
    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("rerank", _rerank_node)
    graph.add_node("followup", _followup_node)
    graph.add_node("generate", _generate_node)
    graph.add_edge(START, "rewrite")
    graph.add_conditional_edges(
        "rewrite",
        _after_rewrite,
        {"generate": "generate", "retrieve": "retrieve"},
    )
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "followup")
    graph.add_conditional_edges(
        "followup",
        _after_followup,
        {"retrieve": "retrieve", "generate": "generate"},
    )
    graph.add_edge("generate", END)
    return graph.compile()


knowledge_graph = _build_graph()


async def answer_knowledge_question(
    *,
    user_id: str,
    session_id: str,
    question: str,
    history: list[dict],
    model_config: dict,
    embedding_config: dict | None = None,
    reranker_config: dict | None = None,
) -> dict:
    trace_id = f"rag_{uuid.uuid4().hex[:16]}"
    result = await knowledge_graph.ainvoke(
        {
            "user_id": user_id,
            "session_id": session_id,
            "question": question,
            "history": history[-8:],
            "model_config": model_config,
            "embedding_config": embedding_config or {},
            "reranker_config": reranker_config or {},
            "trace_id": trace_id,
            "stages": [],
            "evidence": [],
        }
    )
    return {
        "traceId": trace_id,
        "answer": result.get("answer", ""),
        "citations": result.get("citations", []),
        "confidence": result.get("confidence", 0),
        "insufficientEvidence": result.get("insufficient_evidence", False),
        "rewrittenQuery": result.get("rewritten_query", question),
        "stages": result.get("stages", []),
    }
