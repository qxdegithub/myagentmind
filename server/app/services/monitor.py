from __future__ import annotations

import math
import json
from datetime import datetime, timedelta
from typing import Any, Dict, List

from ..storage import monitor_file
from ..database import connect


FEATURE_NAMES = {
    "chat": "对话助手",
    "knowledge": "个人知识库",
    "qx": "QX客服",
    "price-compare": "比价助手",
    "price-main": "比价主 Agent",
    "price-chat": "比价聊天 Agent",
    "price-route": "比价路由 Agent",
    "price-query": "比价查库 Agent",
    "price-report": "比价报告 Agent",
}


def record_call(
    *,
    user_id: str,
    feature: str = "chat",
    input_tokens: int = 0,
    output_tokens: int = 0,
    latency_ms: int = 0,
    from_cache: bool = False,
    trace_id: str | None = None,
) -> None:
    cost_usd = (input_tokens / 1_000_000 * 0.27) + (
        output_tokens / 1_000_000 * 1.10
    )
    entry = {
        "time": datetime.now().astimezone().isoformat(),
        "feature": feature,
        "inputT": int(input_tokens),
        "outputT": int(output_tokens),
        "costUSD": cost_usd,
        "costCNY": cost_usd * 7.2,
        "latencyMs": int(latency_ms),
        "fromCache": bool(from_cache),
        "traceId": trace_id,
    }

    def mutate(data: dict) -> None:
        users = data.setdefault("users", {})
        record = users.setdefault(
            user_id,
            {"calls": [], "dailyBudget": 50},
        )
        record.setdefault("calls", []).append(entry)
        record["calls"] = record["calls"][-500:]

    monitor_file.update(mutate)


def _percentile(values: List[int], percentile: int) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = math.ceil(len(ordered) * percentile / 100) - 1
    return int(ordered[max(0, index)])


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def get_stats(user_id: str) -> Dict[str, Any]:
    data = monitor_file.snapshot()
    record = data.get("users", {}).get(
        user_id,
        {"calls": [], "dailyBudget": 50},
    )
    calls = record.get("calls", [])
    now = datetime.now().astimezone()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    today_calls = [
        call
        for call in calls
        if _parse_time(call["time"]).astimezone(today_start.tzinfo) >= today_start
    ]
    total_calls = len(today_calls)
    total_cny = sum(
        0 if call.get("fromCache") else call.get("costCNY", 0)
        for call in today_calls
    )
    latencies = [
        int(call.get("latencyMs", 0))
        for call in today_calls
        if not call.get("fromCache") and call.get("latencyMs", 0) > 0
    ]

    features: dict[str, dict] = {}
    for call in today_calls:
        key = call["feature"]
        item = features.setdefault(
            key, {"calls": 0, "costCNY": 0.0, "tokens": 0}
        )
        item["calls"] += 1
        item["tokens"] += int(call.get("inputT", 0)) + int(call.get("outputT", 0))
        if not call.get("fromCache"):
            item["costCNY"] += call.get("costCNY", 0)

    by_feature = [
        {
            "feature": key,
            "label": FEATURE_NAMES.get(key, key),
            "calls": value["calls"],
            "costCNY": round(value["costCNY"], 4),
            "tokens": value["tokens"],
        }
        for key, value in features.items()
    ]
    by_feature.sort(key=lambda item: item["calls"], reverse=True)

    last_seven_days = []
    for offset in range(6, -1, -1):
        day = (now - timedelta(days=offset)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        next_day = day + timedelta(days=1)
        day_calls = [
            call
            for call in calls
            if day <= _parse_time(call["time"]).astimezone(day.tzinfo) < next_day
        ]
        last_seven_days.append(
            {
                "date": day.strftime("%Y-%m-%d"),
                "label": f"{day.month}/{day.day}",
                "totalCalls": len(day_calls),
                "inputT": sum(int(call.get("inputT", 0)) for call in day_calls),
                "outputT": sum(int(call.get("outputT", 0)) for call in day_calls),
                "costCNY": round(
                    sum(
                        0 if call.get("fromCache") else call.get("costCNY", 0)
                        for call in day_calls
                    ),
                    4,
                ),
            }
        )

    daily_budget = float(record.get("dailyBudget", 50))
    return {
        "overview": {
            "totalCallsToday": total_calls,
            "tokenInputToday": sum(
                int(call.get("inputT", 0)) for call in today_calls
            ),
            "tokenOutputToday": sum(
                int(call.get("outputT", 0)) for call in today_calls
            ),
            "costCNYToday": round(total_cny, 4),
            "dailyBudget": daily_budget,
            "budgetUsedPct": round(min(100, total_cny / daily_budget * 100), 1),
        },
        "latency": {
            "p50": _percentile(latencies, 50),
            "p90": _percentile(latencies, 90),
            "p99": _percentile(latencies, 99),
            "avg": round(sum(latencies) / len(latencies)) if latencies else 0,
        },
        "byFeature": by_feature,
        "last7Days": last_seven_days,
        "recentCalls": [
            {
                "time": call["time"],
                "feature": call["feature"],
                "inputT": call.get("inputT", 0),
                "outputT": call.get("outputT", 0),
                "costCNY": round(call.get("costCNY", 0), 5),
                "latencyMs": call.get("latencyMs", 0),
                "fromCache": call.get("fromCache", False),
            }
            for call in reversed(calls[-50:])
        ],
    }


def update_budget(user_id: str, daily_budget: float) -> None:
    def mutate(data: dict) -> None:
        users = data.setdefault("users", {})
        record = users.setdefault(
            user_id,
            {"calls": [], "dailyBudget": 50},
        )
        record["dailyBudget"] = daily_budget

    monitor_file.update(mutate)


def backfill_qx_calls_from_traces() -> int:
    """把数据库中已有 QX 成本事件补写到用量看板，按 trace_id 保证幂等。"""
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT r.trace_id, r.user_id, r.created_at, e.timestamp, e.event_json
            FROM qx_trace_runs r
            JOIN qx_trace_events e ON e.trace_id = r.trace_id
            WHERE e.event_type = 'cost_recorded'
            ORDER BY r.created_at ASC
            """
        ).fetchall()
    snapshot = monitor_file.read()
    existing = {
        call.get("traceId")
        for record in snapshot.get("users", {}).values()
        for call in record.get("calls", [])
        if call.get("traceId")
    }
    inserted = 0
    for row in rows:
        trace_id = row["trace_id"]
        if trace_id in existing:
            continue
        try:
            event = json.loads(row["event_json"])
            payload = event.get("payload") or {}
            model_calls = payload.get("model_calls") or {}
            used_model = sum(int(value or 0) for value in model_calls.values()) > 0
            tokens = payload.get("tokens") or {}
            input_tokens = (
                int(tokens.get("context_estimated", 0))
                + int(tokens.get("prompt_estimated", 0))
                if used_model
                else 0
            )
            output_tokens = int(tokens.get("answer_estimated", 0)) if used_model else 0
            started = datetime.fromisoformat(row["created_at"])
            finished = datetime.fromisoformat(row["timestamp"])
            latency_ms = max(0, int((finished - started).total_seconds() * 1000))
        except (ValueError, TypeError, json.JSONDecodeError):
            continue
        record_call(
            user_id=row["user_id"],
            feature="qx",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            trace_id=trace_id,
        )
        existing.add(trace_id)
        inserted += 1
    return inserted
