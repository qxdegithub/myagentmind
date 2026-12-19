from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone

from ..database import init_database, transaction
from ..storage import personas_file


DEFAULT_PERSONAS = (
    {
        "persona_id": "general",
        "name": "通用助手",
        "icon": "🤖",
        "description": "日常问答、通用任务",
        "system_prompt": "你是 MyAgentMind，一个智能办公助手，回答简洁专业。",
        "sort_order": 0,
        "is_default": 1,
    },
    {
        "persona_id": "tech",
        "name": "技术顾问",
        "icon": "💻",
        "description": "代码、架构、技术方案",
        "system_prompt": (
            "你是资深技术顾问，精通 React、Vue、Python、Node.js 等前后端技术栈。"
            "回答要有代码示例，说明清楚原理。"
        ),
        "sort_order": 1,
        "is_default": 1,
    },
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_persona(row: sqlite3.Row) -> dict:
    is_default = bool(row["is_default"])
    return {
        "id": row["persona_id"],
        "label": row["name"],
        "icon": row["icon"],
        "desc": row["description"],
        "prompt": row["system_prompt"],
        "isDefault": is_default,
        "custom": not is_default,
    }


def ensure_user_personas(user_id: str) -> None:
    """Initialize an account once and preserve intentional deletions."""
    init_database()
    legacy = personas_file.read().get(user_id, {})
    with transaction() as connection:
        initialized = connection.execute(
            "SELECT 1 FROM persona_accounts WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if initialized:
            return

        now = _now_iso()
        for item in DEFAULT_PERSONAS:
            connection.execute(
                """
                INSERT INTO personas (
                    user_id, persona_id, name, icon, description, system_prompt,
                    is_default, sort_order, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    item["persona_id"],
                    item["name"],
                    item["icon"],
                    item["description"],
                    item["system_prompt"],
                    item["is_default"],
                    item["sort_order"],
                    now,
                    now,
                ),
            )

        for persona_id, item in legacy.items():
            if persona_id in {"general", "tech"}:
                continue
            connection.execute(
                """
                INSERT OR IGNORE INTO personas (
                    user_id, persona_id, name, icon, description, system_prompt,
                    is_default, sort_order, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    user_id,
                    persona_id,
                    str(item.get("label", "自定义人设"))[:20],
                    str(item.get("icon", "✨"))[:8],
                    str(item.get("desc", ""))[:80],
                    str(item.get("prompt", ""))[:4000],
                    int(item.get("sortOrder", 2)),
                    now,
                    now,
                ),
            )

        connection.execute(
            "INSERT INTO persona_accounts (user_id, initialized_at) VALUES (?, ?)",
            (user_id, now),
        )


def list_personas(user_id: str) -> list[dict]:
    ensure_user_personas(user_id)
    with transaction() as connection:
        rows = connection.execute(
            """
            SELECT * FROM personas
            WHERE user_id = ?
            ORDER BY sort_order ASC, created_at ASC
            """,
            (user_id,),
        ).fetchall()
    return [_to_persona(row) for row in rows]


def get_persona(user_id: str, persona_id: str) -> dict | None:
    ensure_user_personas(user_id)
    with transaction() as connection:
        row = connection.execute(
            "SELECT * FROM personas WHERE user_id = ? AND persona_id = ?",
            (user_id, persona_id),
        ).fetchone()
    return _to_persona(row) if row else None


def create_persona(
    user_id: str,
    *,
    label: str,
    icon: str,
    desc: str,
    prompt: str,
) -> dict:
    ensure_user_personas(user_id)
    persona_id = f"custom_{uuid.uuid4().hex[:12]}"
    now = _now_iso()
    with transaction() as connection:
        row = connection.execute(
            "SELECT COALESCE(MAX(sort_order), -1) + 1 AS next_order FROM personas WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        connection.execute(
            """
            INSERT INTO personas (
                user_id, persona_id, name, icon, description, system_prompt,
                is_default, sort_order, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
            """,
            (
                user_id,
                persona_id,
                label.strip(),
                icon.strip() or "✨",
                desc.strip(),
                prompt.strip(),
                int(row["next_order"]),
                now,
                now,
            ),
        )
        created = connection.execute(
            "SELECT * FROM personas WHERE user_id = ? AND persona_id = ?",
            (user_id, persona_id),
        ).fetchone()
    return _to_persona(created)


def update_persona(
    user_id: str,
    persona_id: str,
    *,
    label: str,
    icon: str,
    desc: str,
    prompt: str,
) -> dict:
    ensure_user_personas(user_id)
    now = _now_iso()
    with transaction() as connection:
        cursor = connection.execute(
            """
            UPDATE personas
            SET name = ?, icon = ?, description = ?, system_prompt = ?, updated_at = ?
            WHERE user_id = ? AND persona_id = ?
            """,
            (
                label.strip(),
                icon.strip() or "✨",
                desc.strip(),
                prompt.strip(),
                now,
                user_id,
                persona_id,
            ),
        )
        if cursor.rowcount == 0:
            raise KeyError(persona_id)
        updated = connection.execute(
            "SELECT * FROM personas WHERE user_id = ? AND persona_id = ?",
            (user_id, persona_id),
        ).fetchone()
    return _to_persona(updated)


def delete_persona(user_id: str, persona_id: str) -> bool:
    ensure_user_personas(user_id)
    with transaction() as connection:
        cursor = connection.execute(
            "DELETE FROM personas WHERE user_id = ? AND persona_id = ?",
            (user_id, persona_id),
        )
    return cursor.rowcount > 0
