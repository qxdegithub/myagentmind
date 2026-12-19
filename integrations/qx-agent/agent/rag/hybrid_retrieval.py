"""第 41 课可离线运行的 LangChain Hybrid RAG、Query Rewrite 与索引缓存。"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from api.schemas import Citation, Intent
from config.settings import (
    runtime_embedding_connection,
    runtime_reranker_connection,
)
from rag.documents import load_knowledge_citation
from rag.reranker import rerank_texts


logger = logging.getLogger("qx.rag.embeddings")
KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge"
KNOWLEDGE_FILES = (
    "after_sale_policy.md",
    "payment_invoice_policy.md",
    "promotion_policy.md",
    "member_coupon_policy.md",
)
RAG_RETRIEVAL_CACHE: dict[str, "HybridRetrievalResult"] = {}
_KNOWLEDGE_INDEXES: dict[str, "KnowledgeIndex"] = {}


@dataclass
class KnowledgeIndex:
    version: str
    vector_store: InMemoryVectorStore
    documents: list[Document]
    embedding_mode: str


@dataclass
class HybridRetrievalResult:
    citations: list[Citation]
    debug: dict[str, Any]


class LocalTokenEmbeddings(Embeddings):
    """与 MyAgentMind 知识助手一致的 128 维本地哈希回退向量。"""

    dimensions = 128

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        normalized = normalize_query(text)
        words = re.findall(r"[A-Za-z0-9_./:-]+", normalized)
        chinese = "".join(re.findall(r"[\u4e00-\u9fff]", normalized))
        bigrams = [
            chinese[index : index + 2]
            for index in range(max(0, len(chinese) - 1))
        ]
        tokens = [*words, *bigrams]
        vector = [0.0] * self.dimensions
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:2], "big") % self.dimensions
            vector[index] += 1.0 if digest[2] % 2 == 0 else -1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [round(value / norm, 6) for value in vector]


class OpenAICompatibleEmbeddings(Embeddings):
    """Account-scoped OpenAI-compatible /embeddings client."""

    batch_size = 32

    def __init__(self, *, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/embeddings"):
            return self.base_url
        return f"{self.base_url}/embeddings"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                response = client.post(
                    self.endpoint,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                    json={"model": self.model, "input": batch},
                )
                if response.status_code >= 400:
                    raise RuntimeError(
                        f"embedding endpoint returned HTTP {response.status_code}"
                    )
                items = response.json().get("data")
                if not isinstance(items, list) or len(items) != len(batch):
                    raise RuntimeError("embedding response format is invalid")
                ordered = sorted(
                    items,
                    key=lambda item: int(item.get("index", 0))
                    if isinstance(item, dict)
                    else 0,
                )
                for item in ordered:
                    vector = item.get("embedding") if isinstance(item, dict) else None
                    if not isinstance(vector, list) or not vector:
                        raise RuntimeError("embedding vector is missing")
                    cleaned = [float(value) for value in vector]
                    if not all(math.isfinite(value) for value in cleaned):
                        raise RuntimeError("embedding vector contains invalid values")
                    vectors.append(cleaned)
        if vectors and any(len(vector) != len(vectors[0]) for vector in vectors):
            raise RuntimeError("embedding dimensions are inconsistent")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_course_embeddings() -> tuple[Embeddings, str, str]:
    """Use the account embedding config when present; otherwise use local hash."""
    connection = runtime_embedding_connection()
    if connection["mode"] == "remote":
        model_name = str(connection["model"])
        return (
            OpenAICompatibleEmbeddings(
                base_url=str(connection["base_url"]),
                api_key=str(connection["api_key"]),
                model=model_name,
            ),
            f"openai_compatible_embedding:{model_name}",
            str(connection["profile"]),
        )
    return (
        LocalTokenEmbeddings(),
        "local_hash_md5_128",
        "local:hash-md5-128-v1",
    )


def normalize_query(text: str) -> str:
    """把常见口语别名改写成知识文件里的稳定业务词。"""
    return (
        re.sub(r"\s+", "", text.lower())
        .replace("叠券", "叠加会员券")
        .replace("优惠卷", "优惠券")
        .replace("开票", "电子发票")
        .replace("退钱", "退款")
        .replace("那个", "")
        .replace("这个", "")
    )


def build_retrieval_plan(query: str, intent: Intent) -> dict[str, Any]:
    rewritten = normalize_query(query)
    domains = {
        "promotion_query": ["promotion", "member_coupon"],
        "faq_query": ["invoice"],
        "refund_request": ["after_sale"],
    }.get(intent, [])
    return {
        "original_query": query,
        "rewritten_query": rewritten,
        "intent": intent,
        "knowledge_domains": domains,
        "reason": "口语归一后按 RoutePlan 知识域执行向量与关键词双路召回。",
    }


def _load_policy_chunks() -> tuple[list[Document], list[str]]:
    source_documents: list[Document] = []
    fingerprint_parts: list[str] = []
    for filename in KNOWLEDGE_FILES:
        path = KNOWLEDGE_DIR / filename
        text = path.read_text(encoding="utf-8")
        citation = load_knowledge_citation(filename)
        fingerprint_parts.append(f"{filename}:{text}")
        source_documents.append(
            Document(
                page_content=text.split("---", 2)[-1].strip(),
                metadata={
                    "filename": filename,
                    "source": citation.source,
                    "title": citation.title,
                    "policy_id": (citation.metadata or {}).get("policy_id"),
                    "scene_key": (citation.metadata or {}).get("scene_key"),
                    "base_score": citation.score,
                },
            )
        )
    splitter = RecursiveCharacterTextSplitter(chunk_size=220, chunk_overlap=30)
    chunks = splitter.split_documents(source_documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{chunk.metadata['policy_id']}-chunk-{index + 1}"
    return chunks, fingerprint_parts


def _index_cache_key(force_local: bool = False) -> str:
    connection = runtime_embedding_connection()
    account = connection.get("account_id") or "anonymous"
    if force_local or connection["mode"] == "local":
        return f"{account}|local|hash-md5-128"
    return (
        f"{account}|remote|{connection['profile']}|{connection['model']}"
    )


def _build_knowledge_index(force_local: bool = False) -> tuple[KnowledgeIndex, bool]:
    key = _index_cache_key(force_local)
    cached = _KNOWLEDGE_INDEXES.get(key)
    if cached is not None:
        return cached, True
    chunks, fingerprint_parts = _load_policy_chunks()
    if force_local:
        embeddings: Embeddings = LocalTokenEmbeddings()
        embedding_mode = "local_hash_md5_128"
    else:
        embeddings, embedding_mode, _profile = build_course_embeddings()
    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_documents(chunks)
    fingerprint_parts.append(f"embedding:{embedding_mode}:{key}")
    fingerprint = hashlib.sha256("\n".join(fingerprint_parts).encode("utf-8")).hexdigest()[:12]
    index = KnowledgeIndex(
        version=f"lesson41-idx-{fingerprint}",
        vector_store=vector_store,
        documents=chunks,
        embedding_mode=embedding_mode,
    )
    _KNOWLEDGE_INDEXES[key] = index
    return index, False


def get_knowledge_index(*, force_local: bool = False) -> tuple[KnowledgeIndex, bool]:
    """Build and cache an index in the current account's embedding space."""
    connection = runtime_embedding_connection()
    if not force_local and connection["mode"] == "remote":
        try:
            return _build_knowledge_index(force_local=False)
        except Exception as exc:
            logger.warning(
                "QX remote embedding unavailable; falling back to local hash: %s",
                exc,
            )
            return _build_knowledge_index(force_local=True)
    return _build_knowledge_index(force_local=True)


def retrieve_knowledge(query: str, intent: Intent, *, top_k: int = 4) -> HybridRetrievalResult:
    """执行 Query Rewrite、向量召回、关键词召回、合并重排和检索缓存。"""
    plan = build_retrieval_plan(query, intent)
    index, index_cache_hit = get_knowledge_index()
    try:
        vector_pairs = index.vector_store.similarity_search_with_score(
            plan["rewritten_query"],
            k=top_k,
        )
    except Exception as exc:
        logger.warning(
            "QX query embedding unavailable; falling back to local hash: %s",
            exc,
        )
        index, index_cache_hit = get_knowledge_index(force_local=True)
        vector_pairs = index.vector_store.similarity_search_with_score(
            plan["rewritten_query"],
            k=top_k,
        )
    reranker_connection = runtime_reranker_connection()
    reranker_scope = hashlib.sha256(
        (
            f"{reranker_connection['mode']}|{reranker_connection['base_url']}|"
            f"{reranker_connection['model']}|{reranker_connection['account_id']}"
        ).encode("utf-8")
    ).hexdigest()[:12]
    cache_key = hashlib.sha256(
        f"{index.version}|{intent}|{plan['rewritten_query']}|{reranker_scope}".encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    if cache_key in RAG_RETRIEVAL_CACHE:
        cached = RAG_RETRIEVAL_CACHE[cache_key]
        return HybridRetrievalResult(
            citations=list(cached.citations),
            debug={**cached.debug, "retrieval_cache_hit": True, "index_cache_hit": True},
        )

    domains = set(plan["knowledge_domains"])
    vector_scores: dict[str, float] = {}
    for document, score in vector_pairs:
        if not _domain_allowed(str(document.metadata.get("scene_key")), domains):
            continue
        policy_id = str(document.metadata["policy_id"])
        vector_scores[policy_id] = max(
            vector_scores.get(policy_id, 0.0),
            float(score),
        )
    keyword_scores: dict[str, float] = {}
    for document in index.documents:
        if not _domain_allowed(str(document.metadata.get("scene_key")), domains):
            continue
        score = _keyword_score(plan["rewritten_query"], document.page_content)
        if score > 0:
            policy_id = str(document.metadata["policy_id"])
            keyword_scores[policy_id] = max(keyword_scores.get(policy_id, 0.0), score)

    merged_ids = set(vector_scores) | set(keyword_scores)
    ranked: list[tuple[str, float, list[str]]] = []
    for policy_id in merged_ids:
        vector_score = vector_scores.get(policy_id, 0.0)
        keyword_score = keyword_scores.get(policy_id, 0.0)
        score = max(vector_score, keyword_score) + (0.08 if vector_score and keyword_score else 0.0)
        reasons = []
        if vector_score:
            reasons.append("vector召回")
        if keyword_score:
            reasons.append("keyword召回")
        ranked.append((policy_id, round(min(1.0, score), 3), reasons))
    ranked.sort(key=lambda item: item[1], reverse=True)

    document_text_by_policy = {
        str(document.metadata["policy_id"]): document.page_content
        for document in index.documents
    }
    reranker_debug: dict[str, Any] = {
        "mode": "local",
        "model": "local-rules",
        "fallbackReason": "",
    }
    if reranker_connection["mode"] == "remote" and ranked:
        candidate_limit = max(top_k * 2, 6)
        candidates = ranked[:candidate_limit]
        outcome = rerank_texts(
            plan["rewritten_query"],
            [
                document_text_by_policy.get(policy_id, "")
                for policy_id, _score, _reasons in candidates
            ],
        )
        reranker_debug = {
            "mode": outcome.mode,
            "model": outcome.model,
            "fallbackReason": outcome.fallback_reason,
        }
        if outcome.scores is not None:
            reranked_candidates = [
                (
                    policy_id,
                    round(max(0.0, min(1.0, outcome.scores[index])), 3),
                    [*reasons, "rerank模型"],
                )
                for index, (policy_id, _score, reasons) in enumerate(candidates)
            ]
            reranked_candidates.sort(key=lambda item: item[1], reverse=True)
            ranked = reranked_candidates + ranked[candidate_limit:]

    filename_by_policy = {
        str(document.metadata["policy_id"]): str(document.metadata["filename"])
        for document in index.documents
    }
    citations: list[Citation] = []
    source_scores: dict[str, Any] = {}
    for policy_id, score, reasons in ranked[:top_k]:
        citation = load_knowledge_citation(filename_by_policy[policy_id])
        citations.append(citation.model_copy(update={"score": score}))
        source_scores[policy_id] = {
            "vector": round(vector_scores.get(policy_id, 0.0), 3),
            "keyword": round(keyword_scores.get(policy_id, 0.0), 3),
            "final": score,
            "sources": reasons,
        }
    result = HybridRetrievalResult(
        citations=citations,
        debug={
            "mode": "langchain_inmemory_hybrid",
            "embedding": index.embedding_mode,
            "plan": plan,
            "index_version": index.version,
            "index_chunk_count": len(index.documents),
            "index_cache_hit": index_cache_hit,
            "retrieval_cache_hit": False,
            "cache_key": cache_key,
            "vector_policy_ids": list(vector_scores),
            "keyword_policy_ids": list(keyword_scores),
            "source_scores": source_scores,
            "rerank": reranker_debug,
        },
    )
    RAG_RETRIEVAL_CACHE[cache_key] = result
    return result


def reset_hybrid_index_and_cache() -> None:
    _KNOWLEDGE_INDEXES.clear()
    RAG_RETRIEVAL_CACHE.clear()


def _domain_allowed(scene_key: str, domains: set[str]) -> bool:
    if not domains:
        return True
    mapping = {
        "promotion": "promotion",
        "member_coupon": "member_coupon",
        "invoice": "invoice",
        "payment_invoice": "invoice",
        "after_sale": "after_sale",
    }
    return mapping.get(scene_key, scene_key) in domains


def _keyword_score(query: str, text: str) -> float:
    normalized_text = normalize_query(text)
    business_terms = {
        term
        for term in (
            "618",
            "大促",
            "满减",
            "300减40",
            "会员券",
            "金卡",
            "叠加",
            "电子发票",
            "发票",
            "24小时",
            "退款",
            "未发货",
        )
        if term in query
    }
    chinese_bigrams = {
        query[index : index + 2]
        for index in range(max(0, len(query) - 1))
        if re.fullmatch(r"[\u4e00-\u9fff]{2}", query[index : index + 2])
    }
    terms = business_terms | chinese_bigrams | set(re.findall(r"[a-z0-9]+", query))
    matched = [term for term in terms if term in normalized_text]
    return round(min(1.0, len(matched) / max(1, len(terms)) + (0.15 if matched else 0.0)), 3)
