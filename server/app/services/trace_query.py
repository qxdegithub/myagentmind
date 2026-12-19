from __future__ import annotations

import json

from ..database import connect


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


def list_all_traces(user_id: str, query: str = "", limit: int = 50) -> list[dict]:
    pattern = f"%{query.strip()}%"
    runs = [
        *_qx_runs(user_id, pattern, limit),
        *_contract_runs(user_id, pattern, limit),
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


def get_any_trace(user_id: str, trace_id: str) -> dict | None:
    return _qx_detail(user_id, trace_id) or _contract_detail(user_id, trace_id)
