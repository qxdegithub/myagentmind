from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, Optional

from .config import settings
from .database import connect, transaction


class ExactResponseCache:
    """Exact response cache with account-scoped keys."""

    def __init__(self) -> None:
        self.max_entries_per_user = 200

    @staticmethod
    def _key(user_id: str, parts: list[str]) -> str:
        raw = "\n--WORKMIND--\n".join([user_id, *parts])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, user_id: str, parts: list[str]) -> Optional[Dict[str, Any]]:
        key = self._key(user_id, parts)
        now = time.time()
        with connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM response_cache
                WHERE cache_key = ? AND user_id = ?
                """,
                (key, user_id),
            ).fetchone()
        if not row:
            return None
        if now - float(row["created_at"]) > settings.cache_ttl_seconds:
            with transaction() as connection:
                connection.execute(
                    """
                    DELETE FROM response_cache
                    WHERE cache_key = ? AND user_id = ?
                    """,
                    (key, user_id),
                )
            return None
        try:
            metadata = json.loads(row["metadata"])
        except (TypeError, json.JSONDecodeError):
            metadata = {}
        return {
            "userId": user_id,
            "content": row["content"],
            "tokens": int(row["tokens"]),
            "ts": float(row["created_at"]),
            "metadata": metadata if isinstance(metadata, dict) else {},
        }

    def set(
        self,
        user_id: str,
        parts: list[str],
        content: str,
        tokens: int = 0,
        metadata: Optional[dict] = None,
    ) -> None:
        key = self._key(user_id, parts)
        now = time.time()
        with transaction() as connection:
            connection.execute(
                """
                INSERT INTO response_cache (
                    cache_key, user_id, content, tokens, metadata, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    user_id = excluded.user_id,
                    content = excluded.content,
                    tokens = excluded.tokens,
                    metadata = excluded.metadata,
                    created_at = excluded.created_at
                """,
                (
                    key,
                    user_id,
                    content,
                    int(tokens),
                    json.dumps(metadata or {}, ensure_ascii=False),
                    now,
                ),
            )
            connection.execute(
                """
                DELETE FROM response_cache
                WHERE user_id = ?
                  AND cache_key NOT IN (
                      SELECT cache_key
                      FROM response_cache
                      WHERE user_id = ?
                      ORDER BY created_at DESC
                      LIMIT ?
                  )
                """,
                (user_id, user_id, self.max_entries_per_user),
            )

cache = ExactResponseCache()
