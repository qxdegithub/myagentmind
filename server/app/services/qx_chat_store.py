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


def _agent_steps(result: dict[str, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for tool in result.get("toolCalls") or []:
        steps.append(
            {
                "name": tool.get("name", ""),
                "status": (
                    "success"
                    if tool.get("status") == "success"
                    else "error"
                ),
                "summary": tool.get("summary", ""),
                "riskLevel": tool.get("riskLevel"),
            }
        )
    citations = result.get("citations") or []
    if citations:
        steps.append(
            {
                "name": "知识检索",
                "status": "success",
                "summary": f"命中 {len(citations)} 条政策证据",
            }
        )
    workflow = result.get("workflow") or {}
    node_history = workflow.get("nodeHistory") or []
    if node_history:
        steps.append(
            {
                "name": "LangGraph 售后流程",
                "status": "success",
                "summary": " → ".join(str(node) for node in node_history),
            }
        )
    return steps


def _stored_agent_result(result: dict[str, Any]) -> dict[str, Any]:
    # The public result already excludes hidden reasoning; omit only the
    # duplicated trace summary object to keep history rows compact.
    return {key: value for key, value in result.items() if key != "trace"}


def save_qx_exchange(
    *,
    user_id: str,
    session_id: str,
    user_message: str,
    result: dict[str, Any],
    user_message_id: str = "",
    assistant_message_id: str = "",
) -> str:
    clean_session_id = session_id.strip()[:100] or _message_id("qx")
    user_id_value = user_message_id.strip()[:120] or _message_id("xz-user")
    assistant_id = assistant_message_id.strip()[:120] or _message_id("xz-ai")
    now = _now_iso()
    title = _session_title(user_message)
    answer = str(result.get("answer", ""))
    trace_id = str(result.get("traceId") or "") or None
    agent_result_json = json.dumps(
        _stored_agent_result(result),
        ensure_ascii=False,
        default=str,
    )
    steps_json = json.dumps(
        _agent_steps(result),
        ensure_ascii=False,
        default=str,
    )
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO qx_chat_sessions (
                user_id, session_id, title, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, session_id) DO UPDATE SET
                title = CASE
                    WHEN qx_chat_sessions.title = '' THEN excluded.title
                    ELSE qx_chat_sessions.title
                END,
                updated_at = excluded.updated_at
            """,
            (user_id, clean_session_id, title, now, now),
        )
        connection.execute(
            """
            INSERT OR REPLACE INTO qx_chat_messages (
                id, user_id, session_id, role, content, trace_id,
                agent_result, agent_steps, created_at
            ) VALUES (?, ?, ?, 'user', ?, NULL, '{}', '[]', ?)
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
            INSERT OR REPLACE INTO qx_chat_messages (
                id, user_id, session_id, role, content, trace_id,
                agent_result, agent_steps, created_at
            ) VALUES (?, ?, ?, 'assistant', ?, ?, ?, ?, ?)
            """,
            (
                assistant_id,
                user_id,
                clean_session_id,
                answer,
                trace_id,
                agent_result_json,
                steps_json,
                now,
            ),
        )
    return clean_session_id


def list_qx_sessions(user_id: str, limit: int = 100) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT s.session_id, s.title, s.created_at, s.updated_at,
                   (SELECT COUNT(*) FROM qx_chat_messages m
                    WHERE m.user_id = s.user_id AND m.session_id = s.session_id
                   ) AS message_count,
                   (SELECT m.content FROM qx_chat_messages m
                    WHERE m.user_id = s.user_id AND m.session_id = s.session_id
                    ORDER BY m.created_at DESC, m.rowid DESC LIMIT 1
                   ) AS preview
            FROM qx_chat_sessions s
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


def get_qx_session(user_id: str, session_id: str) -> dict | None:
    with connect() as connection:
        session = connection.execute(
            """
            SELECT * FROM qx_chat_sessions
            WHERE user_id = ? AND session_id = ?
            """,
            (user_id, session_id),
        ).fetchone()
        if not session:
            return None
        rows = connection.execute(
            """
            SELECT * FROM qx_chat_messages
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
                "traceId": row["trace_id"],
                "agentResult": json.loads(row["agent_result"] or "{}"),
                "agentSteps": json.loads(row["agent_steps"] or "[]"),
                "createdAt": row["created_at"],
            }
            for row in rows
        ],
    }


def delete_qx_session(user_id: str, session_id: str) -> bool:
    with transaction() as connection:
        connection.execute(
            """
            DELETE FROM qx_chat_messages
            WHERE user_id = ? AND session_id = ?
            """,
            (user_id, session_id),
        )
        cursor = connection.execute(
            """
            DELETE FROM qx_chat_sessions
            WHERE user_id = ? AND session_id = ?
            """,
            (user_id, session_id),
        )
    return cursor.rowcount > 0


def update_qx_resume(
    *,
    user_id: str,
    session_id: str,
    message_id: str,
    decision: str,
    result: dict[str, Any],
) -> bool:
    with transaction() as connection:
        if message_id:
            row = connection.execute(
                """
                SELECT * FROM qx_chat_messages
                WHERE user_id = ? AND session_id = ? AND id = ?
                  AND role = 'assistant'
                """,
                (user_id, session_id, message_id),
            ).fetchone()
        else:
            row = connection.execute(
                """
                SELECT * FROM qx_chat_messages
                WHERE user_id = ? AND session_id = ? AND role = 'assistant'
                ORDER BY created_at DESC, rowid DESC LIMIT 1
                """,
                (user_id, session_id),
            ).fetchone()
        if not row:
            return False
        try:
            agent_result = json.loads(row["agent_result"] or "{}")
        except (TypeError, ValueError):
            agent_result = {}
        try:
            agent_steps = json.loads(row["agent_steps"] or "[]")
        except (TypeError, ValueError):
            agent_steps = []

        answer = str(result.get("answer") or row["content"])
        workflow = result.get("workflow") or {}
        next_action = "completed" if decision == "approved" else "rejected"
        existing_workflow = agent_result.get("workflow") or {}
        merged_status = result.get("status") or existing_workflow.get("status")
        merged_workflow = {**existing_workflow, **workflow}
        if merged_status:
            merged_workflow["status"] = merged_status
        merged_workflow.pop("pendingAction", None)
        merged_workflow.pop("resumeToken", None)
        agent_result.update(
            {
                "answer": answer,
                "needsHumanApproval": False,
                "nextAction": next_action,
                "workflow": merged_workflow,
            }
        )
        agent_steps.append(
            {
                "name": "人工审批",
                "status": "success",
                "summary": (
                    "当前账号用户已批准"
                    if decision == "approved"
                    else "当前账号用户已拒绝"
                ),
            }
        )
        now = _now_iso()
        trace_id = (
            (result.get("session_state") or {}).get("trace_id")
            or row["trace_id"]
        )
        connection.execute(
            """
            UPDATE qx_chat_messages
            SET content = ?, trace_id = ?, agent_result = ?, agent_steps = ?
            WHERE user_id = ? AND session_id = ? AND id = ?
            """,
            (
                answer,
                trace_id,
                json.dumps(agent_result, ensure_ascii=False, default=str),
                json.dumps(agent_steps, ensure_ascii=False, default=str),
                user_id,
                session_id,
                row["id"],
            ),
        )
        connection.execute(
            """
            UPDATE qx_chat_sessions
            SET updated_at = ?
            WHERE user_id = ? AND session_id = ?
            """,
            (now, user_id, session_id),
        )
    return True
