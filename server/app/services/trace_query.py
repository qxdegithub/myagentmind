from __future__ import annotations

import json

from ..database import connect
from .trace_sanitizer import sanitize_trace_value


def _qx_runs(user_id: str, pattern: str, limit: int) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT r.*, COUNT(e.step) AS event_count
            FROM qx_trace_runs r
            LEFT JOIN qx_trace_events e ON e.trace_id = r.trace_id
            WHERE r.user_id = ?
              AND (? = '%%' OR r.trace_id LIKE ? OR r.session_id LIKE ? OR r.query LIKE ?)
            GROUP BY r.trace_id
            ORDER BY r.created_at DESC
            LIMIT ?
            """,
            (user_id, pattern, pattern, pattern, pattern, limit),
        ).fetchall()
    return [
        {
            "traceId": row["trace_id"],
            "sessionId": row["session_id"],
            "query": row["query"],
            "traceType": "qx",
            "eventCount": row["event_count"],
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }
        for row in rows
    ]


def _contract_runs(user_id: str, pattern: str, limit: int) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM file_extract_log
            WHERE user_id = ?
              AND (
                ? = '%%'
                OR trace_id LIKE ?
                OR step_name LIKE ?
                OR input_payload LIKE ?
                OR output_payload LIKE ?
              )
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (
                user_id,
                pattern,
                pattern,
                pattern,
                pattern,
                pattern,
                max(limit * 8, 200),
            ),
        ).fetchall()
    grouped: dict[str, list] = {}
    for row in rows:
        grouped.setdefault(row["trace_id"], []).append(row)
    result: list[dict] = []
    for trace_id, events in grouped.items():
        ordered = sorted(events, key=lambda row: (row["created_at"], row["id"]))
        filename = ""
        for row in ordered:
            if row["step_name"] != "parse_mineru":
                continue
            try:
                payload = json.loads(row["input_payload"])
                filename = str(payload.get("filename", ""))
            except json.JSONDecodeError:
                pass
            break
        result.append(
            {
                "traceId": trace_id,
                "sessionId": trace_id,
                "query": f"文件：{filename}" if filename else "文件字段提取",
                "traceType": "file",
                "eventCount": len(ordered),
                "createdAt": ordered[0]["created_at"],
                "updatedAt": ordered[-1]["created_at"],
            }
        )
    return result


def _price_runs(user_id: str, pattern: str, limit: int) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT t.trace_id, MIN(t.created_at) AS created_at,
                   MAX(t.created_at) AS updated_at, COUNT(*) AS event_count,
                   (SELECT first.message FROM trace_log first
                    WHERE first.trace_id = t.trace_id AND first.user_id = ?
                    ORDER BY first.id ASC LIMIT 1) AS title
            FROM trace_log t
            WHERE t.user_id = ?
              AND (
                ? = '%%'
                OR t.trace_id LIKE ?
                OR t.message LIKE ?
                OR t.stage LIKE ?
              )
            GROUP BY t.trace_id
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (user_id, user_id, pattern, pattern, pattern, pattern, limit),
        ).fetchall()
    return [
        {
            "traceId": row["trace_id"],
            "sessionId": row["trace_id"],
            "query": row["title"] or "比价多 Agent 请求",
            "traceType": "price",
            "eventCount": row["event_count"],
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }
        for row in rows
    ]


def _knowledge_runs(user_id: str, pattern: str, limit: int) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM rag_traces
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT 5000
            """,
            (user_id,),
        ).fetchall()
    grouped: dict[str, list] = {}
    for row in rows:
        grouped.setdefault(row["trace_id"], []).append(row)
    clean_query = pattern.strip("%").strip().lower()
    output: list[dict] = []
    for trace_id, events in grouped.items():
        ordered = sorted(events, key=lambda row: row["created_at"])
        title = "个人知识库问答"
        for event in ordered:
            if event["node"] not in {"rewrite", "retrieve"}:
                continue
            try:
                detail = json.loads(event["detail"] or "{}")
                query = str(detail.get("query") or "").strip()
                if query:
                    title = query
                    break
            except (TypeError, ValueError):
                continue
        if clean_query and clean_query not in trace_id.lower() and clean_query not in title.lower():
            continue
        output.append(
            {
                "traceId": trace_id,
                "sessionId": trace_id,
                "query": title,
                "traceType": "knowledge",
                "eventCount": len(ordered),
                "createdAt": ordered[0]["created_at"],
                "updatedAt": ordered[-1]["created_at"],
            }
        )
    output.sort(key=lambda item: item["createdAt"], reverse=True)
    return output[:limit]


def list_all_traces(user_id: str, query: str = "", limit: int = 50) -> list[dict]:
    pattern = f"%{query.strip()}%"
    runs = [
        *_qx_runs(user_id, pattern, limit),
        *_contract_runs(user_id, pattern, limit),
        *_price_runs(user_id, pattern, limit),
        *_knowledge_runs(user_id, pattern, limit),
    ]
    runs.sort(key=lambda item: item["createdAt"], reverse=True)
    return runs[:limit]


def _qx_detail(user_id: str, trace_id: str) -> dict | None:
    with connect() as connection:
        run = connection.execute(
            """
            SELECT * FROM qx_trace_runs
            WHERE trace_id = ? AND user_id = ?
            """,
            (trace_id, user_id),
        ).fetchone()
        if not run:
            return None
        rows = connection.execute(
            """
            SELECT event_json FROM qx_trace_events
            WHERE trace_id = ?
            ORDER BY step ASC
            """,
            (trace_id,),
        ).fetchall()
    return {
        "trace": {
            "traceId": run["trace_id"],
            "sessionId": run["session_id"],
            "query": run["query"],
            "traceType": "qx",
            "eventCount": len(rows),
            "createdAt": run["created_at"],
            "updatedAt": run["updated_at"],
        },
        "events": [json.loads(row["event_json"]) for row in rows],
    }


def _contract_detail(user_id: str, trace_id: str) -> dict | None:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM file_extract_log
            WHERE trace_id = ? AND user_id = ?
            ORDER BY created_at ASC, id ASC
            """,
            (trace_id, user_id),
        ).fetchall()
    if not rows:
        return None
    events: list[dict] = []
    filename = ""
    for index, row in enumerate(rows, start=1):
        input_payload = json.loads(row["input_payload"])
        output_payload = json.loads(row["output_payload"])
        input_payload.pop("model_call", None)
        if row["step_name"] == "parse_mineru":
            filename = str(input_payload.get("filename", ""))
        events.append(
            {
                "event_type": row["step_name"],
                "timestamp": row["created_at"],
                "step": index,
                "schema_version": "file_log_v1",
                "category": "file",
                "stage": row["step_name"],
                "name": row["step_name"],
                "status": row["status"],
                "ids": {"trace_id": trace_id},
                "summary": {
                    "event_type": row["step_name"],
                    "step_desc": row["step_desc"],
                },
                "signals": [row["step_name"], row["status"]],
                "safety": {"public_trace": True},
                "payload": {
                    "step_desc": row["step_desc"],
                    "input": input_payload,
                    "output": output_payload,
                    "error_msg": row["error_msg"],
                },
            }
        )
    return {
        "trace": {
            "traceId": trace_id,
            "sessionId": trace_id,
            "query": f"文件：{filename}" if filename else "文件字段提取",
            "traceType": "file",
            "eventCount": len(events),
            "createdAt": rows[0]["created_at"],
            "updatedAt": rows[-1]["created_at"],
        },
        "events": events,
    }


def _price_detail(user_id: str, trace_id: str) -> dict | None:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM trace_log
            WHERE trace_id = ? AND user_id = ?
            ORDER BY id ASC
            """,
            (trace_id, user_id),
        ).fetchall()
    if not rows:
        return None
    events: list[dict] = []
    for index, row in enumerate(rows, start=1):
        full_stage = str(row["stage"])
        parts = full_stage.split(".", 1)
        module = parts[0]
        action = parts[1] if len(parts) > 1 else "event"
        level = str(row["level"] or "info")
        status = {
            "error": "error",
            "warn": "warning",
            "warning": "warning",
        }.get(level, "success")
        try:
            detail = json.loads(row["detail"] or "{}")
        except (TypeError, ValueError):
            detail = {}
        summary = {
            "event_type": full_stage,
            "message": row["message"],
        }
        if row["duration_ms"] is not None:
            summary["durationMs"] = row["duration_ms"]
        events.append(
            {
                "event_type": full_stage,
                "timestamp": row["created_at"],
                "step": index,
                "schema_version": "price_trace_v1",
                "category": module,
                "stage": action,
                "name": full_stage,
                "status": status,
                "ids": {"trace_id": trace_id},
                "summary": summary,
                "signals": [full_stage, level],
                "safety": {
                    "public_trace": True,
                    "payload_sanitized": True,
                },
                "payload": {
                    "stage": full_stage,
                    "level": level,
                    "message": row["message"],
                    "detail": detail,
                    "durationMs": row["duration_ms"],
                },
            }
        )
    return {
        "trace": {
            "traceId": trace_id,
            "sessionId": trace_id,
            "query": rows[0]["message"] or "比价多 Agent 请求",
            "traceType": "price",
            "eventCount": len(events),
            "createdAt": rows[0]["created_at"],
            "updatedAt": rows[-1]["created_at"],
        },
        "events": events,
    }


def _knowledge_detail(user_id: str, trace_id: str) -> dict | None:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM rag_traces
            WHERE trace_id = ? AND user_id = ?
            ORDER BY created_at ASC
            """,
            (trace_id, user_id),
        ).fetchall()
    if not rows:
        return None
    events: list[dict] = []
    query = "个人知识库问答"
    for index, row in enumerate(rows, start=1):
        node = str(row["node"])
        try:
            detail = json.loads(row["detail"] or "{}")
        except (TypeError, ValueError):
            detail = {}
        if query == "个人知识库问答" and node in {"rewrite", "retrieve"}:
            query = str(detail.get("query") or query)
        full_stage = f"knowledge.{node}"
        events.append(
            {
                "event_type": full_stage,
                "timestamp": row["created_at"],
                "step": index,
                "schema_version": "knowledge_trace_v1",
                "category": "knowledge",
                "stage": node,
                "name": full_stage,
                "status": row["status"] or "success",
                "ids": {"trace_id": trace_id},
                "summary": {
                    "event_type": full_stage,
                    "inputCount": row["input_count"],
                    "outputCount": row["output_count"],
                    "latencyMs": row["latency_ms"],
                },
                "signals": [full_stage, row["status"] or "success"],
                "safety": {
                    "public_trace": True,
                    "payload_sanitized": True,
                },
                "payload": {
                    "node": node,
                    "input_count": row["input_count"],
                    "output_count": row["output_count"],
                    "latency_ms": row["latency_ms"],
                    "status": row["status"],
                    "detail": detail,
                },
            }
        )
    return {
        "trace": {
            "traceId": trace_id,
            "sessionId": trace_id,
            "query": query,
            "traceType": "knowledge",
            "eventCount": len(events),
            "createdAt": rows[0]["created_at"],
            "updatedAt": rows[-1]["created_at"],
        },
        "events": events,
    }


def get_any_trace(user_id: str, trace_id: str) -> dict | None:
    result = (
        _qx_detail(user_id, trace_id)
        or _contract_detail(user_id, trace_id)
        or _price_detail(user_id, trace_id)
        or _knowledge_detail(user_id, trace_id)
    )
    return sanitize_trace_value(result) if result else None
