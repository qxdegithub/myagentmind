from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, Optional

from .config import settings
from .storage import cache_file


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
        result: dict[str, Any] = {}

        def mutate(data: dict) -> None:
            entry = data.setdefault("entries", {}).get(key)
            owned_by_user = entry and entry.get("userId") == user_id
            if (
                owned_by_user
                and now - entry.get("ts", 0) <= settings.cache_ttl_seconds
            ):
                result.update(entry)
            else:
                if entry:
                    data["entries"].pop(key, None)

        cache_file.update(mutate)
        return result or None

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

        def mutate(data: dict) -> None:
            entries = data.setdefault("entries", {})
            entries[key] = {
                "userId": user_id,
                "content": content,
                "tokens": tokens,
                "ts": now,
                "metadata": metadata or {},
            }
            owned = [
                (entry_key, entry)
                for entry_key, entry in entries.items()
                if entry.get("userId") == user_id
            ]
            if len(owned) > self.max_entries_per_user:
                overflow = len(owned) - self.max_entries_per_user
                oldest = sorted(
                    owned,
                    key=lambda item: item[1].get("ts", 0),
                )[:overflow]
                for old_key, _ in oldest:
                    entries.pop(old_key, None)

        cache_file.update(mutate)

cache = ExactResponseCache()
