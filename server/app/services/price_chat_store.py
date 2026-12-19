from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from ..database import connect, transaction


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _message_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _session_title(message: str) -> str:
    clean = " ".join(message.split()).strip()
    if len(clean) <= 42:
        return clean or "新对话"
    return f"{clean[:42]}…"


def _assistant_content(response: dict[str, Any]) -> str:
    return str(
        response.get("report_text")
        or response.get("data_text")
        or response.get("message")
        or "处理完成"
    )


def save_price_exchange(
    *,
    user_id: str,
    session_id: str,
    user_message: str,
    response: dict[str, Any],
    user_message_id: str = "",
    assistant_message_id: str = "",
) -> str:
    clean_session_id = session_id.strip()[:128] or _message_id("price")
    user_id_value = user_message_id.strip()[:120] or _message_id("price-user")
    assistant_id = assistant_message_id.strip()[:120] or _message_id("price-ai")
    now = _now_iso()
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO price_chat_sessions (
                user_id, session_id, title, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, session_id) DO UPDATE SET
                title = CASE
                    WHEN price_chat_sessions.title = '' THEN excluded.title
                    ELSE price_chat_sessions.title
                END,
                updated_at = excluded.updated_at
            """,
            (
                user_id,
                clean_session_id,
                _session_title(user_message),
                now,
                now,
            ),
        )
        connection.execute(
            """
            INSERT OR REPLACE INTO price_chat_messages (
                id, user_id, session_id, role, content, response_json, created_at
            ) VALUES (?, ?, ?, 'user', ?, '{}', ?)
            """,
            (
                user_id_value,
                user_id,
                clean_session_id,
                user_message,
                now,
            ),
        )
        connection.execute(
            """
            INSERT OR REPLACE INTO price_chat_messages (
                id, user_id, session_id, role, content, response_json, created_at
            ) VALUES (?, ?, ?, 'assistant', ?, ?, ?)
            """,
            (
                assistant_id,
                user_id,
                clean_session_id,
                _assistant_content(response),
                json.dumps(response, ensure_ascii=False, default=str),
                now,
            ),
        )
    return clean_session_id


def list_price_sessions(user_id: str, limit: int = 100) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT s.session_id, s.title, s.created_at, s.updated_at,
                   (SELECT COUNT(*) FROM price_chat_messages m
                    WHERE m.user_id = s.user_id AND m.session_id = s.session_id
                   ) AS message_count,
                   (SELECT m.content FROM price_chat_messages m
                    WHERE m.user_id = s.user_id AND m.session_id = s.session_id
                    ORDER BY m.created_at DESC, m.rowid DESC LIMIT 1
                   ) AS preview
            FROM price_chat_sessions s
            WHERE s.user_id = ?
            ORDER BY s.updated_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    return [
        {
            "id": row["session_id"],
            "title": row["title"] or "新对话",
            "preview": row["preview"] or "",
            "messageCount": row["message_count"],
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }
        for row in rows
    ]


def get_price_session(user_id: str, session_id: str) -> dict | None:
    with connect() as connection:
        session = connection.execute(
            """
            SELECT * FROM price_chat_sessions
            WHERE user_id = ? AND session_id = ?
            """,
            (user_id, session_id),
        ).fetchone()
        if not session:
            return None
        rows = connection.execute(
            """
            SELECT * FROM price_chat_messages
            WHERE user_id = ? AND session_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (user_id, session_id),
        ).fetchall()
    return {
        "session": {
            "id": session["session_id"],
            "title": session["title"] or "新对话",
            "createdAt": session["created_at"],
            "updatedAt": session["updated_at"],
        },
        "messages": [
            {
                "id": row["id"],
                "role": row["role"],
                "content": row["content"],
                "response": json.loads(row["response_json"] or "{}"),
                "createdAt": row["created_at"],
            }
            for row in rows
        ],
    }


def delete_price_session(user_id: str, session_id: str) -> bool:
    with transaction() as connection:
        connection.execute(
            """
            DELETE FROM price_chat_messages
            WHERE user_id = ? AND session_id = ?
            """,
            (user_id, session_id),
        )
        connection.execute(
            """
            DELETE FROM agent_context
            WHERE user_id = ? AND session_key = ?
            """,
            (user_id, session_id),
        )
        cursor = connection.execute(
            """
            DELETE FROM price_chat_sessions
            WHERE user_id = ? AND session_id = ?
            """,
            (user_id, session_id),
        )
    return cursor.rowcount > 0
