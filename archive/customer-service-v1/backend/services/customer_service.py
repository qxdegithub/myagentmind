from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from ..ai import complete, model_connection
from ..database import connect, transaction
from .monitor import record_call


SLA_MINUTES = {"P0": 15, "P1": 30, "P2": 120, "P3": 480}
ROUTING = {
    "logistics_abnormal": "logistics_support",
    "refund_failed": "after_sales",
    "payment_issue": "after_sales",
    "account_security": "security_support",
    "complaint": "complaint_specialist",
    "product_consultation": "customer_service",
}
REFUND_POLICY = (
    "退款规则：未发货订单且已支付，确认无重复退款后可自动退款；"
    "金额超过 5000 元、账户风险异常或政策不明确时需要人工审核。"
    "已签收商品按签收时间、商品类型和售后规则处理。"
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None = None) -> str:
    return (value or _now()).isoformat()


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def ensure_customer_data(user_id: str) -> None:
    """Create deterministic local business fixtures once for this account."""
    now = _now()
    with transaction() as connection:
        exists = connection.execute(
            "SELECT 1 FROM cs_customers WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if exists:
            return
        connection.execute(
            "INSERT INTO cs_customers (user_id, vip_level, account_age_days, created_at) VALUES (?, 'normal', 420, ?)",
            (user_id, _iso(now)),
        )
        orders = [
            (
                "O10001",
                "智能手表",
                699.0,
                "paid",
                "shipped",
                "SF100010001",
                _iso(now - timedelta(days=2)),
                None,
                _iso(now - timedelta(days=3)),
            ),
            (
                "O10002",
                "无线耳机",
                399.0,
                "paid",
                "unshipped",
                None,
                None,
                None,
                _iso(now - timedelta(days=1)),
            ),
            (
                "O10003",
                "专业影像套装",
                12999.0,
                "paid",
                "unshipped",
                None,
                None,
                None,
                _iso(now - timedelta(hours=8)),
            ),
            (
                "O10004",
                "移动电源",
                199.0,
                "paid",
                "unshipped",
                None,
                None,
                None,
                _iso(now - timedelta(days=2)),
            ),
            (
                "O10005",
                "机械键盘",
                529.0,
                "paid",
                "delivered",
                "SF100010005",
                _iso(now - timedelta(days=5)),
                _iso(now - timedelta(days=2)),
                _iso(now - timedelta(days=6)),
            ),
        ]
        for order in orders:
            connection.execute(
                """
                INSERT INTO cs_orders (
                    user_id, order_id, product, amount, payment_status,
                    order_status, tracking_no, shipped_at, delivered_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, *order),
            )
        connection.execute(
            """
            INSERT INTO cs_logistics (
                user_id, order_id, status, last_event, last_update_at
            ) VALUES (?, 'O10001', 'in_transit', '包裹已到达上海分拨中心', ?)
            """,
            (user_id, _iso(now - timedelta(hours=38))),
        )
        connection.execute(
            """
            INSERT INTO cs_logistics (
                user_id, order_id, status, last_event, last_update_at
            ) VALUES (?, 'O10005', 'delivered', '包裹已由本人签收', ?)
            """,
            (user_id, _iso(now - timedelta(days=2))),
        )
        connection.execute(
            """
            INSERT INTO cs_refund_requests (
                refund_id, user_id, order_id, idempotency_key, amount,
                status, external_refund_id, created_at, updated_at
            ) VALUES (?, ?, 'O10004', ?, 199, 'processing', 'RF-EXISTING-10004', ?, ?)
            """,
            (
                f"refund_{uuid.uuid4().hex[:12]}",
                user_id,
                f"refund:{user_id}:O10004",
                _iso(now - timedelta(hours=2)),
                _iso(now - timedelta(hours=2)),
            ),
        )


def _order(user_id: str, order_id: str) -> dict | None:
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM cs_orders WHERE user_id = ? AND order_id = ?",
            (user_id, order_id),
        ).fetchone()
    return dict(row) if row else None


def _logistics(user_id: str, order_id: str) -> dict | None:
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM cs_logistics WHERE user_id = ? AND order_id = ?",
            (user_id, order_id),
        ).fetchone()
    return dict(row) if row else None


def _context(user_id: str, session_id: str) -> dict:
    ensure_customer_data(user_id)
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM cs_contexts WHERE user_id = ? AND session_id = ?",
            (user_id, session_id),
        ).fetchone()
    return (
        dict(row)
        if row
        else {
            "current_order_id": None,
            "current_ticket_id": None,
            "current_topic": "",
        }
    )


def _save_context(
    user_id: str,
    session_id: str,
    *,
    order_id: str | None = None,
    ticket_id: str | None = None,
    topic: str | None = None,
) -> dict:
    current = _context(user_id, session_id)
    next_order = order_id if order_id is not None else current.get("current_order_id")
    next_ticket = ticket_id if ticket_id is not None else current.get("current_ticket_id")
    next_topic = topic if topic is not None else current.get("current_topic", "")
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO cs_contexts (
                user_id, session_id, current_order_id, current_ticket_id,
                current_topic, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, session_id) DO UPDATE SET
                current_order_id = excluded.current_order_id,
                current_ticket_id = excluded.current_ticket_id,
                current_topic = excluded.current_topic,
                updated_at = excluded.updated_at
            """,
            (user_id, session_id, next_order, next_ticket, next_topic, _iso()),
        )
    return {
        "currentOrderId": next_order,
        "currentTicketId": next_ticket,
        "currentTopic": next_topic,
    }


def _trace(
    trace_id: str,
    user_id: str,
    node: str,
    payload: dict,
    *,
    status: str = "success",
    latency_ms: int = 0,
) -> None:
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO cs_traces (
                trace_id, user_id, node, status, payload, latency_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                user_id,
                node,
                status,
                json.dumps(payload, ensure_ascii=False),
                latency_ms,
                _iso(),
            ),
        )


def _stage(node: str, status: str = "success", **detail: Any) -> dict:
    return {"node": node, "status": status, **detail}


def _priority(
    category: str,
    *,
    vip_level: str = "normal",
    complaint: bool = False,
    impact_scope: str = "single",
) -> str:
    if impact_scope == "large_scale":
        return "P0"
    if complaint and vip_level.lower() == "vip":
        return "P1"
    if complaint or category in {
        "refund_failed",
        "payment_issue",
        "logistics_abnormal",
    }:
        return "P2"
    return "P3"


def _create_ticket(
    user_id: str,
    *,
    order_id: str | None,
    category: str,
    description: str,
    priority: str | None = None,
) -> dict:
    ensure_customer_data(user_id)
    with connect() as connection:
        customer = connection.execute(
            "SELECT vip_level FROM cs_customers WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    vip_level = customer["vip_level"] if customer else "normal"
    complaint = category == "complaint"
    ticket_priority = priority or _priority(
        category,
        vip_level=vip_level,
        complaint=complaint,
    )
    ticket_id = f"T{uuid.uuid4().hex[:8].upper()}"
    now = _now()
    due = now + timedelta(minutes=SLA_MINUTES[ticket_priority])
    assigned = ROUTING.get(category, "customer_service")
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO cs_tickets (
                ticket_id, user_id, order_id, category, priority, status,
                description, assigned_group, sla_due_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                user_id,
                order_id,
                category,
                ticket_priority,
                description[:1000],
                assigned,
                _iso(due),
                _iso(now),
                _iso(now),
            ),
        )
    return {
        "ticketId": ticket_id,
        "userId": user_id,
        "orderId": order_id,
        "category": category,
        "priority": ticket_priority,
        "status": "open",
        "description": description,
        "assignedGroup": assigned,
        "slaDueAt": _iso(due),
    }


class RefundState(TypedDict, total=False):
    user_id: str
    order_id: str
    trace_id: str
    order: dict
    logistics: dict
    existing_refund: dict
    eligible: bool
    reason: str
    amount: float
    risk_level: str
    approval_status: str
    refund: dict
    stages: list[dict]


def _refund_load_order(state: RefundState) -> dict:
    ensure_customer_data(state["user_id"])
    order = _order(state["user_id"], state["order_id"])
    stages = [*state.get("stages", []), _stage("load_order", found=bool(order))]
    _trace(
        state["trace_id"],
        state["user_id"],
        "refund_load_order",
        {"orderId": state["order_id"], "found": bool(order)},
    )
    if not order:
        return {
            "order": {},
            "eligible": False,
            "reason": "订单不存在或不属于当前账号",
            "amount": 0,
            "stages": stages,
        }
    logistics = _logistics(state["user_id"], state["order_id"])
    return {
        "order": order,
        "logistics": logistics or {},
        "amount": float(order["amount"]),
        "stages": stages,
    }


def _refund_check_duplicate(state: RefundState) -> dict:
    with connect() as connection:
        row = connection.execute(
            """
            SELECT * FROM cs_refund_requests
            WHERE user_id = ? AND order_id = ?
            ORDER BY created_at DESC LIMIT 1
            """,
            (state["user_id"], state["order_id"]),
        ).fetchone()
    existing = dict(row) if row else {}
    _trace(
        state["trace_id"],
        state["user_id"],
        "refund_duplicate_check",
        {"duplicate": bool(existing)},
    )
    return {
        "existing_refund": existing,
        "stages": [*state.get("stages", []), _stage("duplicate_check", duplicate=bool(existing))],
    }


def _refund_eligibility(state: RefundState) -> dict:
    order = state.get("order") or {}
    reason = state.get("reason", "")
    eligible = bool(order)
    if state.get("existing_refund"):
        eligible = False
        reason = "该订单已有退款申请，不能重复退款"
    elif order.get("payment_status") != "paid":
        eligible = False
        reason = "订单没有可退款的已支付金额"
    elif order.get("order_status") == "canceled":
        eligible = False
        reason = "订单已取消"
    elif order.get("order_status") == "delivered":
        delivered = _parse(order.get("delivered_at"))
        if not delivered or _now() - delivered > timedelta(days=7):
            eligible = False
            reason = "订单签收已超过 7 天，需要人工售后评估"
        else:
            reason = "签收 7 天内且商品符合售后规则，可进入退款流程"
    else:
        reason = "已支付且未完成发货，符合自动退款规则"
    _trace(
        state["trace_id"],
        state["user_id"],
        "refund_rule_engine",
        {"eligible": eligible, "reason": reason},
    )
    return {
        "eligible": eligible,
        "reason": reason,
        "stages": [*state.get("stages", []), _stage("eligibility", eligible=eligible, reason=reason)],
    }


def _refund_risk(state: RefundState) -> dict:
    amount = float(state.get("amount", 0))
    risk = "high" if (amount > 5000 or state.get("existing_refund")) else "low"
    _trace(
        state["trace_id"],
        state["user_id"],
        "refund_risk",
        {"risk": risk, "amount": amount},
    )
    return {
        "risk_level": risk,
        "stages": [*state.get("stages", []), _stage("risk_check", risk=risk, amount=amount)],
    }


def _refund_human_review(state: RefundState) -> dict:
    result = interrupt(
        {
            "orderId": state["order_id"],
            "amount": state.get("amount", 0),
            "riskLevel": state.get("risk_level"),
            "reason": state.get("reason"),
        }
    )
    status = str(result.get("status", "rejected"))
    _trace(
        state["trace_id"],
        state["user_id"],
        "refund_human_review",
        {"status": status},
    )
    return {
        "approval_status": status,
        "stages": [*state.get("stages", []), _stage("human_review", status=status)],
    }


def _refund_execute(state: RefundState) -> dict:
    order_id = state["order_id"]
    user_id = state["user_id"]
    idempotency_key = f"refund:{user_id}:{order_id}"
    with transaction() as connection:
        existing = connection.execute(
            "SELECT * FROM cs_refund_requests WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing:
            refund = dict(existing)
        else:
            refund_id = f"refund_{uuid.uuid4().hex[:12]}"
            external_id = f"RF-{uuid.uuid4().hex[:8].upper()}"
            now = _iso()
            connection.execute(
                """
                INSERT INTO cs_refund_requests (
                    refund_id, user_id, order_id, idempotency_key, amount,
                    status, external_refund_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'completed', ?, ?, ?)
                """,
                (
                    refund_id,
                    user_id,
                    order_id,
                    idempotency_key,
                    float(state.get("amount", 0)),
                    external_id,
                    now,
                    now,
                ),
            )
            refund = {
                "refund_id": refund_id,
                "user_id": user_id,
                "order_id": order_id,
                "amount": float(state.get("amount", 0)),
                "status": "completed",
                "external_refund_id": external_id,
            }
    _trace(
        state["trace_id"],
        user_id,
        "refund_execute",
        {"refundId": refund.get("refund_id"), "status": refund.get("status")},
    )
    return {
        "refund": {
            "refundId": refund.get("refund_id"),
            "orderId": order_id,
            "amount": refund.get("amount"),
            "status": refund.get("status"),
            "externalRefundId": refund.get("external_refund_id"),
        },
        "approval_status": state.get("approval_status", "auto_approved"),
        "stages": [*state.get("stages", []), _stage("execute_refund", status=refund.get("status"))],
    }


def _refund_reject(state: RefundState) -> dict:
    refund = {
        "orderId": state["order_id"],
        "amount": state.get("amount", 0),
        "status": "rejected",
        "reason": state.get("reason") or "人工审核未通过",
    }
    return {
        "refund": refund,
        "stages": [*state.get("stages", []), _stage("refund_rejected")],
    }


def _after_eligibility(state: RefundState) -> str:
    return "risk" if state.get("eligible") else "reject"


def _after_risk(state: RefundState) -> str:
    return "human_review" if state.get("risk_level") == "high" else "execute"


def _after_human(state: RefundState) -> str:
    return "execute" if state.get("approval_status") == "approved" else "reject"


def _build_refund_graph():
    graph = StateGraph(RefundState)
    graph.add_node("load_order", _refund_load_order)
    graph.add_node("duplicate", _refund_check_duplicate)
    graph.add_node("eligibility", _refund_eligibility)
    graph.add_node("risk", _refund_risk)
    graph.add_node("human_review", _refund_human_review)
    graph.add_node("execute", _refund_execute)
    graph.add_node("reject", _refund_reject)
    graph.add_edge(START, "load_order")
    graph.add_edge("load_order", "duplicate")
    graph.add_edge("duplicate", "eligibility")
    graph.add_conditional_edges(
        "eligibility",
        _after_eligibility,
        {"risk": "risk", "reject": "reject"},
    )
    graph.add_conditional_edges(
        "risk",
        _after_risk,
        {"human_review": "human_review", "execute": "execute"},
    )
    graph.add_conditional_edges(
        "human_review",
        _after_human,
        {"execute": "execute", "reject": "reject"},
    )
    graph.add_edge("execute", END)
    graph.add_edge("reject", END)
    return graph.compile(checkpointer=MemorySaver())


refund_graph = _build_refund_graph()


def _run_graph_with_fallback(graph, state: dict, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    # invoke() is needed because interrupt-based graphs resume synchronously.
    return graph.invoke(state, config=config)


async def _run_refund(user_id: str, order_id: str, trace_id: str) -> dict:
    import asyncio

    thread_id = f"refund:{user_id}:{order_id}"
    result = await asyncio.to_thread(
        _run_graph_with_fallback,
        refund_graph,
        {
            "user_id": user_id,
            "order_id": order_id,
            "trace_id": trace_id,
            "stages": [],
        },
        thread_id,
    )
    snapshot = refund_graph.get_state(
        {"configurable": {"thread_id": thread_id}}
    )
    pending_interrupts = [
        item
        for task in snapshot.tasks
        for item in getattr(task, "interrupts", ())
    ]
    interrupted = bool(pending_interrupts)
    return {
        "requiresHumanReview": interrupted,
        "threadId": thread_id if interrupted else None,
        "reviewRequest": (
            pending_interrupts[0].value
            if interrupted
            else None
        ),
        "refund": result.get("refund"),
        "eligible": result.get("eligible"),
        "reason": result.get("reason"),
        "riskLevel": result.get("risk_level"),
        "stages": result.get("stages", []),
    }


async def resume_refund_review(
    user_id: str,
    thread_id: str,
    *,
    status: str,
    comment: str = "",
) -> dict:
    if not thread_id.startswith(f"refund:{user_id}:"):
        raise PermissionError("不能处理其他账号的退款任务")
    if status not in {"approved", "rejected"}:
        raise ValueError("审核结果必须是 approved 或 rejected")
    import asyncio

    result = await asyncio.to_thread(
        refund_graph.invoke,
        Command(resume={"status": status, "comment": comment}),
        config={"configurable": {"thread_id": thread_id}},
    )
    return {
        "approved": status == "approved",
        "refund": result.get("refund"),
        "stages": result.get("stages", []),
    }


def _extract_order_id(text: str) -> str | None:
    match = re.search(r"\b(O\d{4,})\b", text, re.IGNORECASE)
    return match.group(1).upper() if match else None


def _route_intent(message: str) -> tuple[str, float]:
    text = message.lower()
    if any(word in text for word in ["投诉", "太差了", "差评", "消协", "曝光"]):
        return "complaint", 0.96
    if any(word in text for word in ["退款", "退钱", "退货"]):
        return "refund", 0.96
    if any(word in text for word in ["物流", "快递", "到哪", "没更新", "没收到"]):
        return "logistics_query", 0.94
    if any(word in text for word in ["退款政策", "退货规则", "售后规则", "怎么退"]):
        return "faq", 0.92
    if _extract_order_id(message) or any(word in text for word in ["订单", "买了什么"]):
        return "order_query", 0.93
    if any(word in text for word in ["工单", "人工", "客服处理"]):
        return "ticket", 0.9
    if any(word in text for word in ["你好", "谢谢", "在吗"]):
        return "chat", 0.98
    return "faq", 0.62


def _dashboard_data(user_id: str) -> dict:
    ensure_customer_data(user_id)
    with connect() as connection:
        customer = dict(
            connection.execute(
                "SELECT * FROM cs_customers WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        )
        orders = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM cs_orders WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        ]
        tickets = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM cs_tickets WHERE user_id = ? ORDER BY created_at DESC LIMIT 20",
                (user_id,),
            ).fetchall()
        ]
        refunds = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM cs_refund_requests WHERE user_id = ? ORDER BY created_at DESC LIMIT 20",
                (user_id,),
            ).fetchall()
        ]
    return {
        "customer": {
            "vipLevel": customer["vip_level"],
            "accountAgeDays": customer["account_age_days"],
        },
        "orders": [
            {
                "orderId": item["order_id"],
                "product": item["product"],
                "amount": item["amount"],
                "paymentStatus": item["payment_status"],
                "orderStatus": item["order_status"],
                "trackingNo": item["tracking_no"],
            }
            for item in orders
        ],
        "tickets": [
            {
                "ticketId": item["ticket_id"],
                "orderId": item["order_id"],
                "category": item["category"],
                "priority": item["priority"],
                "status": item["status"],
                "assignedGroup": item["assigned_group"],
                "slaDueAt": item["sla_due_at"],
            }
            for item in tickets
        ],
        "refunds": [
            {
                "refundId": item["refund_id"],
                "orderId": item["order_id"],
                "amount": item["amount"],
                "status": item["status"],
                "externalRefundId": item["external_refund_id"],
            }
            for item in refunds
        ],
    }


async def _faq_answer(message: str, model_config: dict) -> str:
    if model_connection(model_config):
        result = await complete(
            [
                SystemMessage(
                    content=f"你是企业客服。只能基于以下规则回答：{REFUND_POLICY}"
                ),
                HumanMessage(content=message),
            ],
            temperature=0.1,
            model_config=model_config,
        )
        return result.content
    if "退款" in message or "退货" in message:
        return REFUND_POLICY
    return "目前可以咨询订单、物流、退款、投诉和工单进度。你会把订单号或问题描述发给我吗？"


async def handle_customer_message(
    *,
    user_id: str,
    session_id: str,
    message: str,
    model_config: dict,
) -> dict:
    ensure_customer_data(user_id)
    trace_id = f"cs_{uuid.uuid4().hex[:16]}"
    started = time.perf_counter()
    intent, confidence = _route_intent(message)
    entities = {"orderId": _extract_order_id(message)}
    context = _context(user_id, session_id)
    order_id = entities["orderId"] or (
        context.get("current_order_id")
        if any(word in message for word in ["它", "这个", "那", "刚才", "物流", "退款"])
        else None
    )
    tools: list[str] = []
    stages = [_stage("intent_router", intent=intent, confidence=confidence)]
    ticket = None
    refund = None
    requires_review = False
    thread_id = None
    review_request = None

    if intent == "order_query":
        if not order_id:
            answer = "请提供要查询的订单号，例如 O10001。"
        else:
            tools.append("order_tool")
            order = _order(user_id, order_id)
            if not order:
                answer = f"当前账号下没有订单 {order_id}。"
            else:
                answer = (
                    f"订单 {order_id} 购买的是{order['product']}，金额 ¥{order['amount']:.2f}，"
                    f"支付状态为 {order['payment_status']}，订单状态为 {order['order_status']}。"
                )
    elif intent == "logistics_query":
        if not order_id:
            answer = "请告诉我需要查询哪个订单的物流，我可以根据订单号查询。"
        else:
            tools.extend(["order_tool", "logistics_tool"])
            order = _order(user_id, order_id)
            logistics = _logistics(user_id, order_id)
            if not order:
                answer = f"当前账号下没有订单 {order_id}。"
            elif not logistics:
                answer = f"订单 {order_id} 暂时没有可查询的物流记录。"
            else:
                updated = _parse(logistics["last_update_at"])
                stale_hours = int((_now() - updated).total_seconds() // 3600) if updated else 0
                if stale_hours >= 24:
                    tools.append("ticket_tool")
                    ticket = _create_ticket(
                        user_id,
                        order_id=order_id,
                        category="logistics_abnormal",
                        description=f"物流 {stale_hours} 小时未更新：{logistics['last_event']}",
                    )
                    answer = (
                        f"订单 {order_id} 的物流已经 {stale_hours} 小时没有更新，"
                        f"我已创建物流异常工单 {ticket['ticketId']}（{ticket['priority']}），"
                        f"已分派给 {ticket['assignedGroup']}。"
                    )
                    context_ticket = ticket["ticketId"]
                else:
                    context_ticket = None
                    answer = (
                        f"订单 {order_id} 当前物流状态为 {logistics['status']}，"
                        f"最近更新：{logistics['last_event']}。"
                    )
    elif intent == "refund":
        if not order_id:
            answer = "请提供需要申请退款的订单号，我会先检查订单、支付、重复退款和风险。"
        else:
            tools.extend(["order_tool", "refund_rule", "risk_engine", "refund_workflow"])
            refund = await _run_refund(user_id, order_id, trace_id)
            stages.extend(refund.get("stages", []))
            requires_review = refund["requiresHumanReview"]
            thread_id = refund["threadId"]
            review_request = refund.get("reviewRequest")
            if requires_review:
                answer = (
                    f"订单 {order_id} 的退款金额为 ¥{refund.get('amount', refund.get('reviewRequest', {}).get('amount', 0)):.2f}，"
                    "风险等级为高，需要人工审核。审核前不会提交退款。"
                )
            elif refund.get("refund"):
                item = refund["refund"]
                answer = (
                    f"订单 {order_id} 已完成退款判断：{item['status']}，"
                    f"退款金额 ¥{item['amount']:.2f}"
                    + (
                        f"，退款流水号 {item['externalRefundId']}。"
                        if item.get("externalRefundId")
                        else f"，原因：{item.get('reason', refund.get('reason', ''))}。"
                    )
                )
            else:
                answer = refund.get("reason") or "当前订单不满足自动退款条件。"
    elif intent == "complaint":
        tools.extend(["customer_context", "ticket_tool", "assignment_engine"])
        priority = "P1"
        ticket = _create_ticket(
            user_id,
            order_id=order_id,
            category="complaint",
            description=message,
            priority=priority,
        )
        answer = (
            f"已识别为投诉并升级为 {ticket['priority']} 工单 {ticket['ticketId']}，"
            f"已分派给 {ticket['assignedGroup']} 并转人工客服跟进。"
        )
    elif intent == "ticket":
        tools.append("ticket_tool")
        ticket = _create_ticket(
            user_id,
            order_id=order_id,
            category="product_consultation",
            description=message,
        )
        answer = f"已创建人工客服工单 {ticket['ticketId']}，优先级 {ticket['priority']}。"
    elif intent == "faq":
        tools.append("policy_knowledge")
        answer = await _faq_answer(message, model_config)
    else:
        answer = "你好，我是企业智能客服。可以帮你查询订单、物流、退款规则、创建工单或升级投诉。"

    if order_id:
        context = _save_context(user_id, session_id, order_id=order_id, topic=intent)
    else:
        context = _save_context(
            user_id,
            session_id,
            ticket_id=ticket["ticketId"] if ticket else None,
            topic=intent,
        )
    stages.append(_stage("final_answer", intent=intent))
    _trace(
        trace_id,
        user_id,
        "request",
        {
            "intent": intent,
            "tools": tools,
            "orderId": order_id,
            "requiresHumanReview": requires_review,
        },
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    record_call(
        user_id=user_id,
        feature="customer_service",
        input_tokens=0,
        output_tokens=0,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    return {
        "traceId": trace_id,
        "intent": intent,
        "confidence": confidence,
        "entities": {**entities, "orderId": order_id},
        "answer": answer,
        "tools": tools,
        "workingContext": context,
        "ticket": ticket,
        "refund": refund.get("refund") if refund else None,
        "requiresHumanReview": requires_review,
        "threadId": thread_id,
        "reviewRequest": review_request,
        "stages": stages,
    }


def list_tickets(user_id: str) -> list[dict]:
    return _dashboard_data(user_id)["tickets"]
