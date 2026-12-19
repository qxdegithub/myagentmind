from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, TypeVar

from .config import settings


T = TypeVar("T")


class JsonFile:
    """Small JSON persistence helper with atomic replacement and a process lock."""

    def __init__(self, name: str, factory: Callable[[], T]) -> None:
        self.path = settings.resolved_data_dir / name
        self.factory = factory
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

    def read(self) -> T:
        with self._lock:
            if not self.path.exists():
                return self.factory()
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return self.factory()

    def write(self, value: T) -> T:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(value, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.chmod(tmp, 0o600)
            tmp.replace(self.path)
            return value

    def update(self, mutator: Callable[[T], T | None]) -> T:
        with self._lock:
            current: Any = self.read()
            updated = mutator(current)
            if updated is not None:
                current = updated
            self.write(current)
            return current

    def snapshot(self) -> T:
        return copy.deepcopy(self.read())


sessions_file = JsonFile("sessions.json", dict)
profiles_file = JsonFile("profiles.json", dict)
personas_file = JsonFile("personas.json", dict)
users_file = JsonFile("users.json", dict)
auth_tokens_file = JsonFile("auth_tokens.json", lambda: {"tokens": {}})
monitor_file = JsonFile(
    "monitor.json", lambda: {"users": {}}
)
cache_file = JsonFile(
    "cache.json", lambda: {"entries": {}}
)


def data_path(*parts: str) -> Path:
    target = settings.resolved_data_dir.joinpath(*parts)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return target


def user_data_dir(user_id: str) -> Path:
    """Return the private storage namespace reserved for one account."""
    target = settings.resolved_data_dir / "users" / user_id
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(target, 0o700)
    return target
