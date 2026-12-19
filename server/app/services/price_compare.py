from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import statistics
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, TypedDict
from urllib.parse import quote

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from ..ai import complete as complete_llm
from ..ai import model_connection
from ..database import connect, transaction
from .monitor import record_call
from .trace_sanitizer import sanitize_trace_value


PLATFORMS = ("taobao", "pdd", "jd")
PLATFORM_LABELS = {"taobao": "淘宝", "pdd": "拼多多", "jd": "京东"}
TABLE_BY_PLATFORM = {
    "taobao": "taobao_goods",
    "pdd": "pdd_goods",
    "jd": "jd_goods",
}
PLATFORM_BY_TABLE = {value: key for key, value in TABLE_BY_PLATFORM.items()}
GOODS_COLUMNS = {
    "id",
    "user_id",
    "name",
    "price",
    "shop_name",
    "sales",
    "score",
    "url",
    "keyword",
    "fetched_at",
    "updated_at",
}
PLATFORM_ALIASES = {
    "taobao": ("淘宝", "天猫", "taobao"),
    "pdd": ("拼多多", "pdd"),
    "jd": ("京东", "jd"),
}
KNOWN_KEYWORDS = ("袜子", "蓝牙耳机", "保温杯", "运动鞋", "键盘", "背包", "手机壳")
BLACKBOARD_LIMIT = 8
BLACKBOARD_TTL_MINUTES = 60
_BLACKBOARD_CACHE: dict[str, dict[str, Any]] = {}
_MODEL_CALL_BUFFER: dict[str, dict[str, dict[str, Any]]] = {}
_MODEL_CALL_LOCK = threading.Lock()

_HIDDEN_TRACE_STAGES = {
    "route_agent.llm_start",
    "main_agent.llm_start",
    "query_agent.llm_start",
    "report_agent.llm_start",
    "compare.start",
    "compare.platform.start",
    "compare.platform",
    "compare.persist",
    "compare.done",
    "blackboard.write",
    "nl2sql.parse",
    "nl2sql.clarify",
    "nl2sql.rejected",
    "nl2sql.plan_ready",
    "nl2sql.sql",
    "nl2sql.execute",
    "query.done",
    "query.price_history.start",
    "query.price_history.done",
    "query.memory.start",
    "query.memory.done",
    "report.start",
    "report.done",
}
_AGENT_NODE_BY_KEY = {
    "main_agent": "main_agent.decision",
    "chat_agent": "chat_agent.run",
    "query_agent": "query_agent.run",
    "report_agent": "report_agent.run",
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now().isoformat()


def _parse_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _trace_id() -> str:
    return f"price-{uuid.uuid4().hex[:16]}"


class PriceGraphState(TypedDict, total=False):
    user_id: str
    session_key: str
    message: str
    history: list[dict[str, str]]
    model_config: dict[str, Any]
    trace_id: str
    latest: dict[str, Any] | None
    active_task: dict[str, Any]
    next_agent: str
    main_iteration: int
    execution_history: list[dict[str, Any]]
    data: dict[str, Any] | None
    data_text: str
    report_text: str
    which_agent: str
    status: str
    message_text: str
    response: dict[str, Any]


class MainAgentFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    priceMin: float | None = Field(default=None, ge=0, le=10_000_000)
    priceMax: float | None = Field(default=None, ge=0, le=10_000_000)
    scoreMin: float | None = Field(default=None, ge=0, le=5)
    salesMin: int | None = Field(default=None, ge=0, le=100_000_000)

    @model_validator(mode="after")
    def validate_bounds(self) -> "MainAgentFilters":
        if (
            self.priceMin is not None
            and self.priceMax is not None
            and self.priceMin > self.priceMax
        ):
            raise ValueError("价格下限不能高于上限")
        return self


class MainAgentDecision(BaseModel):
    """Pydantic contract for the supervisor's next-agent decision."""

    model_config = ConfigDict(extra="forbid")

    next: Literal[
        "compare_agent",
        "query_agent",
        "price_history_agent",
        "history_memory_agent",
        "report_agent",
        "chat_agent",
        "human_approval_agent",
        "clarify",
        "finalize",
    ]
    keyword: str | None = Field(default=None, max_length=40)
    filters: MainAgentFilters = Field(default_factory=MainAgentFilters)
    reason: str = Field(default="", max_length=300)

    @field_validator("keyword")
    @classmethod
    def clean_keyword(cls, value: str | None) -> str | None:
        if value is None:
            return None
        clean = " ".join(value.split()).strip()
        if not clean:
            return None
        if not re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9 _.-]+", clean):
            raise ValueError("关键词包含不允许的字符")
        return clean


class ModelQueryPlan(BaseModel):
    """Pydantic contract for LLM-produced NL-to-SQL conditions."""

    model_config = ConfigDict(extra="forbid")

    platform: Literal["taobao", "pdd", "jd"] | None = None
    recordId: int | None = Field(default=None, ge=1)
    keyword: str | None = Field(default=None, max_length=40)
    queryMode: Literal["list", "count"] = "list"
    expectedCount: int | None = Field(default=None, ge=0, le=100_000_000)
    priceMin: float | None = Field(default=None, ge=0, le=10_000_000)
    priceMax: float | None = Field(default=None, ge=0, le=10_000_000)
    priceMinExclusive: bool = False
    priceMaxExclusive: bool = False
    scoreMin: float | None = Field(default=None, ge=0, le=5)
    scoreExclusive: bool = False
    salesMin: int | None = Field(default=None, ge=0, le=100_000_000)
    sort: Literal[
        "price_asc",
        "price_desc",
        "score_desc",
        "sales_desc",
        "latest",
    ] | None = None
    limit: int | None = Field(default=None, ge=1, le=200)
    hours: int | None = Field(default=None, ge=1, le=24 * 30)
    needClarify: bool = False
    clarifyQuestion: str | None = Field(default=None, max_length=200)

    @field_validator("keyword")
    @classmethod
    def clean_keyword(cls, value: str | None) -> str | None:
        if value is None:
            return None
        clean = " ".join(value.split()).strip()
        if not clean:
            return None
        if not re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9 _.-]+", clean):
            raise ValueError("关键词包含不允许的字符")
        return clean

    @model_validator(mode="after")
    def validate_constraints(self) -> "ModelQueryPlan":
        if (
            self.priceMin is not None
            and self.priceMax is not None
            and self.priceMin > self.priceMax
        ):
            raise ValueError("价格下限不能高于上限")
        return self


class SQLQuerySpec(BaseModel):
    """Pydantic contract used immediately before SQL template compilation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    platform: Literal["taobao", "pdd", "jd"]
    user_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    recordId: int | None = Field(default=None, ge=1)
    keyword: str | None = Field(default=None, max_length=40)
    queryMode: Literal["list", "count"] = "list"
    priceMin: float | None = Field(default=None, ge=0)
    priceMax: float | None = Field(default=None, ge=0)
    priceMinExclusive: bool = False
    priceMaxExclusive: bool = False
    scoreMin: float | None = Field(default=None, ge=0, le=5)
    scoreExclusive: bool = False
    salesMin: int | None = Field(default=None, ge=0)
    sort: Literal[
        "price_asc",
        "price_desc",
        "score_desc",
        "sales_desc",
        "latest",
    ] | None = None
    limit: int = Field(default=10, ge=1, le=200)
    hours: int | None = Field(default=None, ge=1, le=24 * 30)

    @field_validator("keyword")
    @classmethod
    def validate_keyword(cls, value: str | None) -> str | None:
        if value is None:
            return None
        clean = value.strip()
        if any(token in clean for token in ("'", '"', ";", "--", "/*", "*/")):
            raise ValueError("关键词包含 SQL 危险字符")
        return clean

    @model_validator(mode="after")
    def validate_bounds(self) -> "SQLQuerySpec":
        if (
            self.priceMin is not None
            and self.priceMax is not None
            and self.priceMin > self.priceMax
        ):
            raise ValueError("价格下限不能高于上限")
        return self


class UpdateGoodsOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["update"]
    platform: Literal["taobao", "pdd", "jd"] | None = None
    recordId: int | None = Field(default=None, ge=1)
    filterKeyword: str | None = Field(default=None, max_length=40)
    filterPriceMin: float | None = Field(default=None, ge=0)
    filterPriceMax: float | None = Field(default=None, ge=0)
    filterPriceMinExclusive: bool = False
    filterPriceMaxExclusive: bool = False
    filterScoreMin: float | None = Field(default=None, ge=0, le=5)
    filterSalesMin: int | None = Field(default=None, ge=0)
    newName: str | None = Field(default=None, max_length=255)
    newPrice: float | None = Field(default=None, ge=0, le=10_000_000)
    newShopName: str | None = Field(default=None, max_length=255)
    newSales: int | None = Field(default=None, ge=0, le=100_000_000)
    newScore: float | None = Field(default=None, ge=0, le=5)
    newUrl: str | None = Field(default=None, max_length=512)
    newKeyword: str | None = Field(default=None, max_length=128)
    rawText: str = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def validate_update_target_and_values(self) -> "UpdateGoodsOperation":
        if not any(
            value is not None
            for value in (
                self.newName,
                self.newPrice,
                self.newShopName,
                self.newSales,
                self.newScore,
                self.newUrl,
                self.newKeyword,
            )
        ):
            raise ValueError("修改操作至少需要一个新字段值")
        if self.recordId is not None:
            if self.platform is None:
                raise ValueError("按记录 ID 修改时必须指定平台")
            return self
        if not any(
            value is not None
            for value in (
                self.platform,
                self.filterKeyword,
                self.filterPriceMin,
                self.filterPriceMax,
                self.filterScoreMin,
                self.filterSalesMin,
            )
        ):
            raise ValueError("批量修改至少需要一个平台或筛选条件")
        if (
            self.filterPriceMin is not None
            and self.filterPriceMax is not None
            and self.filterPriceMin > self.filterPriceMax
        ):
            raise ValueError("筛选价格下限不能高于上限")
        return self


class InsertGoodsOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["insert"]
    platform: Literal["taobao", "pdd", "jd"]
    name: str = Field(min_length=2, max_length=255)
    price: float = Field(ge=0, le=10_000_000)
    shopName: str = Field(default="", max_length=255)
    sales: int = Field(default=0, ge=0, le=100_000_000)
    score: float = Field(default=4.5, ge=0, le=5)
    url: str = Field(default="", max_length=512)
    rawText: str = Field(min_length=1, max_length=2000)


class DeleteGoodsOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["delete"]
    platform: Literal["taobao", "pdd", "jd"] | None = None
    recordId: int | None = Field(default=None, ge=1)
    keyword: str | None = Field(default=None, max_length=40)
    priceMin: float | None = Field(default=None, ge=0)
    priceMax: float | None = Field(default=None, ge=0)
    priceMinExclusive: bool = False
    priceMaxExclusive: bool = False
    scoreMin: float | None = Field(default=None, ge=0, le=5)
    salesMin: int | None = Field(default=None, ge=0)
    rawText: str = Field(min_length=1, max_length=2000)

    @field_validator("keyword")
    @classmethod
    def clean_delete_keyword(cls, value: str | None) -> str | None:
        if value is None:
            return None
        clean = value.strip()
        if any(token in clean for token in ("'", '"', ";", "--", "/*", "*/")):
            raise ValueError("关键词包含 SQL 危险字符")
        return clean or None

    @model_validator(mode="after")
    def validate_delete_target(self) -> "DeleteGoodsOperation":
        if self.recordId is not None:
            if self.platform is None:
                raise ValueError("按记录 ID 删除时必须指定平台")
            return self
        if not any(
            value is not None
            for value in (
                self.platform,
                self.keyword,
                self.priceMin,
                self.priceMax,
                self.scoreMin,
                self.salesMin,
            )
        ):
            raise ValueError("批量删除至少需要一个平台或筛选条件")
        if (
            self.priceMin is not None
            and self.priceMax is not None
            and self.priceMin > self.priceMax
        ):
            raise ValueError("价格下限不能高于上限")
        return self


GoodsWriteOperation = UpdateGoodsOperation | InsertGoodsOperation | DeleteGoodsOperation
_GOODS_OPERATION_ADAPTER = TypeAdapter(GoodsWriteOperation)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    clean = text.strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean, flags=re.I)
        clean = re.sub(r"\s*```$", "", clean)
    start = clean.find("{")
    end = clean.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(clean[start : end + 1])
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _record_price_model_call(
    user_id: str,
    trace_id: str,
    stage: str,
    completion: Any,
) -> None:
    if completion.fallback:
        return
    feature = {
        "main": "price-main",
        "chat": "price-chat",
        "route": "price-route",
        "query-plan": "price-query",
        "report-polish": "price-report",
    }.get(stage, "price-compare")
    record_call(
        user_id=user_id,
        feature=feature,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        latency_ms=completion.latency_ms,
        trace_id=f"{trace_id}:{stage}",
    )


def _llm_trace_detail(
    *,
    agent: str,
    messages: list[Any],
    completion: Any,
    model_config: dict[str, Any] | None,
    validation: str,
    parsed: Any = None,
) -> dict[str, Any]:
    conversation: list[dict[str, str]] = []
    for message in messages:
        message_type = str(getattr(message, "type", "") or "")
        if message_type == "system":
            continue
        conversation.append(
            {
                "role": "assistant" if message_type == "ai" else "user",
                "content": str(getattr(message, "content", "")),
            }
        )
    input_payload = {
        "user": conversation[-1]["content"] if conversation else "",
        "messages": conversation,
        "systemPromptExposed": False,
    }
    detail: dict[str, Any] = {
        "agent": agent,
        "model": str((model_config or {}).get("model") or ""),
        "input": input_payload,
        "output": completion.content,
        "fallback": completion.fallback,
        "validation": validation,
        "tokens": {
            "input": completion.input_tokens,
            "output": completion.output_tokens,
        },
        "latencyMs": completion.latency_ms,
    }
    if parsed is not None:
        detail["parsed"] = parsed
    return detail


def _clean_model_text(value: Any, max_length: int = 80) -> str:
    if not isinstance(value, str):
        return ""
    clean = " ".join(value.split()).strip()
    if not re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9 _./:-]+", clean):
        return ""
    return clean[:max_length]


def _optional_number(value: Any, *, minimum: float = 0.0) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed >= minimum else None


class PriceTrace:
    def __init__(self, user_id: str, trace_id: str | None = None) -> None:
        self.user_id = user_id
        self.trace_id = trace_id or _trace_id()

    def add(
        self,
        stage: str,
        message: str,
        *,
        detail: dict[str, Any] | None = None,
        level: str = "info",
        duration_ms: int | None = None,
    ) -> None:
        if stage in _HIDDEN_TRACE_STAGES:
            return
        if stage.endswith((".llm_call", ".llm_fallback")):
            agent_key = stage.split(".", 1)[0]
            with _MODEL_CALL_LOCK:
                _MODEL_CALL_BUFFER.setdefault(self.trace_id, {})[agent_key] = {
                    "event": stage,
                    "message": message,
                    **(detail or {}),
                    "durationMs": duration_ms,
                }
            return
        current_detail = dict(detail or {})
        agent_key = next(
            (
                key
                for key, node_stage in _AGENT_NODE_BY_KEY.items()
                if node_stage == stage
            ),
            None,
        )
        if agent_key:
            with _MODEL_CALL_LOCK:
                model_call = _MODEL_CALL_BUFFER.get(self.trace_id, {}).pop(
                    agent_key,
                    None,
                )
                if not _MODEL_CALL_BUFFER.get(self.trace_id):
                    _MODEL_CALL_BUFFER.pop(self.trace_id, None)
            if model_call:
                current_detail["modelCall"] = model_call
        with transaction() as connection:
            connection.execute(
                """
                INSERT INTO trace_log (
                    trace_id, user_id, stage, level, message,
                    detail, duration_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.trace_id,
                    self.user_id,
                    stage,
                    level,
                    message[:512],
                    json.dumps(
                        sanitize_trace_value(current_detail),
                        ensure_ascii=False,
                        default=str,
                    ),
                    duration_ms,
                    _now_iso(),
                ),
            )


def _seed_int(*parts: object) -> int:
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _category_base_price(keyword: str) -> float:
    if "耳" in keyword:
        return 149.0
    if "杯" in keyword or "壶" in keyword:
        return 69.0
    if "鞋" in keyword:
        return 189.0
    if "键盘" in keyword:
        return 239.0
    if "包" in keyword:
        return 119.0
    if "袜" in keyword:
        return 39.0
    return 89.0


def _product_names(keyword: str) -> list[str]:
    names = {
        "袜子": [
            "纯棉中筒袜",
            "透气网眼运动短袜",
            "加厚毛圈保暖袜",
            "抗菌船袜",
            "商务黑色长筒袜",
            "夏季薄款短袜",
            "跑步减震运动袜",
            "粗线针织袜",
            "隐形船袜",
            "儿童纯棉袜",
        ],
        "蓝牙耳机": [
            "主动降噪蓝牙耳机",
            "入耳式长续航耳机",
            "开放式运动蓝牙耳机",
            "半入耳通话耳机",
            "头戴式无线耳机",
            "游戏低延迟耳机",
            "迷你睡眠耳机",
            "高清通话商务耳机",
            "双设备连接耳机",
            "轻量跑步蓝牙耳机",
        ],
        "保温杯": [
            "316不锈钢保温杯",
            "便携弹盖保温杯",
            "大容量商务保温杯",
            "儿童吸管保温杯",
            "轻量随行咖啡杯",
            "运动防漏保温杯",
            "茶水分离保温杯",
            "迷你口袋保温杯",
            "车载便携保温杯",
            "户外大容量保温壶",
        ],
    }
    if keyword in names:
        return names[keyword]
    return [f"{keyword} 热销款 {index + 1}" for index in range(10)]


def _demo_platform_products(keyword: str, platform: str, count: int = 10) -> list[dict]:
    platform_factor = {"taobao": 1.0, "pdd": 0.72, "jd": 1.14}[platform]
    base = _category_base_price(keyword)
    names = _product_names(keyword)
    rows: list[dict] = []
    platform_label = PLATFORM_LABELS[platform]
    for index in range(count):
        seed = _seed_int("product", platform, keyword, index)
        price_variation = 0.72 + (seed % 71) / 100
        price = round(max(5.9, base * platform_factor * price_variation), 2)
        sales = 80 + (seed // 17) % 49_900
        score = round(4.0 + ((seed // 29) % 96) / 100, 2)
        base_name = names[index % len(names)]
        suffix = ("经典款", "升级款", "旗舰款", "情侣款", "家庭装")[index % 5]
        rows.append(
            {
                "platform": platform,
                "platformLabel": platform_label,
                "name": f"{base_name} {suffix}",
                "price": price,
                "shopName": f"{platform_label}演示店 {index % 4 + 1}",
                "sales": sales,
                "score": min(5.0, score),
                "url": f"https://demo.{platform}.example/{quote(keyword)}/{index + 1}",
                "keyword": keyword,
                "fetchedAt": _now_iso(),
                "isDemo": True,
            }
        )
    return rows


def _platform_catalog_table(platform: str) -> str:
    if platform not in TABLE_BY_PLATFORM:
        raise ValueError("不支持的平台")
    return TABLE_BY_PLATFORM[platform]


def _goods_row(
    platform: str,
    record_id: int,
    row: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": record_id,
        "platform": platform,
        "platformLabel": PLATFORM_LABELS[platform],
        "name": row["name"],
        "price": round(float(row["price"]), 2),
        "shopName": row.get("shopName", row.get("shop_name", "")),
        "sales": int(row["sales"]),
        "score": round(float(row["score"]), 2),
        "url": row["url"],
        "keyword": row.get("keyword", ""),
        "fetchedAt": row.get("fetchedAt", row.get("fetched_at", _now_iso())),
        "isDemo": True,
    }


def _persist_goods_rows(user_id: str, products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stored: list[dict[str, Any]] = []
    now = _now_iso()
    with transaction() as connection:
        for product in products:
            platform = str(product["platform"])
            table = _platform_catalog_table(platform)
            if table not in {f"{item}_goods" for item in PLATFORMS}:
                raise ValueError("表不在白名单内")
            fetched_at = str(product.get("fetchedAt") or now)
            existing = connection.execute(
                f"""
                SELECT id, price FROM {table}
                WHERE user_id = ? AND url = ?
                """,
                (user_id, product["url"]),
            ).fetchone()
            if existing:
                record_id = int(existing["id"])
                old_price = round(float(existing["price"]), 2)
                new_price = round(float(product["price"]), 2)
                if abs(old_price - new_price) >= 0.005:
                    connection.execute(
                        """
                        INSERT INTO goods_price_history (
                            user_id, platform, url, name,
                            old_price, new_price, fetched_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            user_id,
                            platform,
                            product["url"],
                            product["name"],
                            old_price,
                            new_price,
                            fetched_at,
                        ),
                    )
                connection.execute(
                    f"""
                    UPDATE {table}
                    SET name = ?, price = ?, shop_name = ?, sales = ?,
                        score = ?, keyword = ?, fetched_at = ?, updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (
                        product["name"],
                        new_price,
                        product.get("shopName", ""),
                        int(product.get("sales", 0)),
                        float(product.get("score", 0)),
                        product.get("keyword", ""),
                        fetched_at,
                        now,
                        record_id,
                        user_id,
                    ),
                )
            else:
                cursor = connection.execute(
                    f"""
                    INSERT INTO {table} (
                        user_id, name, price, shop_name, sales, score,
                        url, keyword, fetched_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        product["name"],
                        float(product["price"]),
                        product.get("shopName", ""),
                        int(product.get("sales", 0)),
                        float(product.get("score", 0)),
                        product["url"],
                        product.get("keyword", ""),
                        fetched_at,
                        now,
                    ),
                )
                record_id = int(cursor.lastrowid)
            stored.append(_goods_row(platform, record_id, product))
    return stored


def ensure_demo_catalog(user_id: str) -> int:
    with connect() as connection:
        total = sum(
            int(
                connection.execute(
                    f"SELECT COUNT(*) AS count FROM {TABLE_BY_PLATFORM[platform]} WHERE user_id = ?",
                    (user_id,),
                ).fetchone()["count"]
            )
            for platform in PLATFORMS
        )
    if total:
        return 0
    products: list[dict[str, Any]] = []
    for keyword in ("袜子", "蓝牙耳机", "保温杯"):
        for platform in PLATFORMS:
            products.extend(_demo_platform_products(keyword, platform, 10))
    return len(_persist_goods_rows(user_id, products))


def _apply_filters(rows: list[dict], filters: dict[str, Any]) -> list[dict]:
    result = []
    for row in rows:
        price = float(row["price"])
        score = float(row["score"])
        sales = int(row["sales"])
        if filters.get("priceMin") is not None and price < filters["priceMin"]:
            continue
        if filters.get("priceMax") is not None and price > filters["priceMax"]:
            continue
        if filters.get("scoreMin") is not None and score < filters["scoreMin"]:
            continue
        if filters.get("salesMin") is not None and sales < filters["salesMin"]:
            continue
        result.append(row)
    return result


def _add_composite_scores(rows: list[dict]) -> None:
    if not rows:
        return
    prices = [float(row["price"]) for row in rows]
    sales = [int(row["sales"]) for row in rows]
    scores = [float(row["score"]) for row in rows]

    def normalize(value: float, values: list[float]) -> float:
        low, high = min(values), max(values)
        if math.isclose(low, high):
            return 0.5
        return (value - low) / (high - low)

    for row in rows:
        composite = (
            0.30 * normalize(float(row["score"]), scores)
            + 0.35 * normalize(float(row["sales"]), [float(item) for item in sales])
            - 0.35 * normalize(float(row["price"]), prices)
        )
        row["compositeScore"] = round(composite, 4)


def compute_facts(rows: list[dict]) -> dict[str, Any]:
    if not rows:
        return {
            "count": 0,
            "platformCounts": {},
            "price": None,
            "score": None,
            "sales": None,
        }
    prices = [float(row["price"]) for row in rows]
    scores = [float(row["score"]) for row in rows]
    sales = [int(row["sales"]) for row in rows]
    platform_counts: dict[str, int] = {}
    for row in rows:
        platform = str(row.get("platform") or "")
        platform_counts[platform] = platform_counts.get(platform, 0) + 1
    return {
        "count": len(rows),
        "platformCounts": platform_counts,
        "price": {
            "min": round(min(prices), 2),
            "max": round(max(prices), 2),
            "avg": round(sum(prices) / len(prices), 2),
        },
        "score": {
            "min": round(min(scores), 2),
            "max": round(max(scores), 2),
            "avg": round(sum(scores) / len(scores), 2),
        },
        "sales": {
            "min": min(sales),
            "max": max(sales),
            "avg": round(sum(sales) / len(sales), 2),
        },
    }


def _contract(
    *,
    kind: str,
    title: str,
    rows: list[dict],
    groups: dict[str, list[dict]] | None,
    errors: list[dict],
    freshness: str,
    elapsed: int,
    trace_id: str,
    is_demo: bool = True,
) -> dict:
    return {
        "kind": kind,
        "title": title,
        "rows": rows,
        "groups": groups or {},
        "facts": compute_facts(rows),
        "errors": errors,
        "freshness": freshness,
        "elapsed": elapsed,
        "traceId": trace_id,
        "source": "demo" if is_demo else "catalog",
        "isDemo": is_demo,
    }


async def _fetch_platform(keyword: str, platform: str, count: int = 10) -> list[dict]:
    return await asyncio.wait_for(
        asyncio.to_thread(_demo_platform_products, keyword, platform, count),
        timeout=8,
    )


async def compare_agent(
    user_id: str,
    keyword: str,
    *,
    top_k: int = 10,
    filters: dict[str, Any] | None = None,
    trace: PriceTrace | None = None,
) -> dict:
    started = time.perf_counter()
    trace = trace or PriceTrace(user_id)
    trace.add("compare.start", f"开始比较 {keyword}", detail={"keyword": keyword, "topK": top_k})
    tasks = []
    for platform in PLATFORMS:
        trace.add("compare.platform.start", f"检索{PLATFORM_LABELS[platform]}", detail={"platform": platform})
        tasks.append(_fetch_platform(keyword, platform, max(top_k, 10)))
    settled = await asyncio.gather(*tasks, return_exceptions=True)
    products: list[dict] = []
    errors: list[dict] = []
    for platform, result in zip(PLATFORMS, settled):
        if isinstance(result, Exception):
            errors.append(
                {
                    "platform": platform,
                    "platformLabel": PLATFORM_LABELS[platform],
                    "reason": str(result),
                }
            )
            trace.add(
                "compare.platform",
                f"{PLATFORM_LABELS[platform]}检索失败",
                detail={"platform": platform, "reason": str(result)},
                level="warn",
            )
        else:
            # Deduplicate within a platform by normalized product name.
            seen: set[str] = set()
            for product in result:
                normalized = re.sub(r"\s+", "", product["name"]).lower()
                if normalized in seen:
                    continue
                seen.add(normalized)
                product["platform"] = platform
                products.append(product)
            trace.add(
                "compare.platform",
                f"{PLATFORM_LABELS[platform]}获取 {len(result)} 条",
                detail={"platform": platform, "count": len(result)},
            )
    products = _apply_filters(products, filters or {})
    persisted = _persist_goods_rows(user_id, products)
    _add_composite_scores(persisted)
    trace.add(
        "compare.persist",
        f"写入商品库 {len(persisted)} 条",
        detail={"count": len(persisted)},
    )
    groups: dict[str, list[dict]] = {}
    flat_rows: list[dict] = []
    for platform in PLATFORMS:
        group = [row for row in persisted if row["platform"] == platform]
        group.sort(
            key=lambda row: (
                float(row.get("compositeScore", 0)),
                float(row["score"]),
            ),
            reverse=True,
        )
        group = group[:top_k]
        if group:
            groups[platform] = group
            flat_rows.extend(group)
    elapsed = int((time.perf_counter() - started) * 1000)
    data = _contract(
        kind="compare",
        title=f"{keyword} 三平台比价",
        rows=flat_rows,
        groups=groups,
        errors=errors,
        freshness=f"刚刚 · {_now_iso()}",
        elapsed=elapsed,
        trace_id=trace.trace_id,
    )
    data["dataText"] = _render_data_text(data)
    trace.add(
        "compare.done",
        f"比价完成，共 {len(flat_rows)} 条结果",
        detail={"count": len(flat_rows), "errors": len(errors)},
        duration_ms=elapsed,
    )
    trace.add("blackboard.write", "比价结果写入黑板", detail={"kind": "compare"})
    return data


def _extract_platforms(text: str) -> list[str]:
    lowered = text.lower()
    found: list[str] = []
    for platform, aliases in PLATFORM_ALIASES.items():
        if any(alias in lowered for alias in aliases):
            found.append(platform)
    return found


def _keyword_patterns(keyword: str) -> list[str]:
    patterns = [f"%{keyword}%"]
    if len(keyword) >= 2 and keyword[-1] in {"子", "儿"}:
        patterns.append(f"%{keyword[:-1]}%")
    return patterns


def _extract_keyword(text: str) -> str:
    for keyword in sorted(KNOWN_KEYWORDS, key=len, reverse=True):
        if keyword in text:
            return keyword
    quoted = re.search(r"[“\"《]([\u4e00-\u9fffA-Za-z0-9]{2,20})[”\"》]", text)
    if quoted:
        return quoted.group(1)
    cleaned = text
    for aliases in PLATFORM_ALIASES.values():
        for alias in aliases:
            cleaned = re.sub(re.escape(alias), " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\d+(?:\.\d+)?\s*(?:元|块|分|条|小时|天)?", " ", cleaned)
    stop_words = (
        "查询",
        "查一下",
        "查",
        "拉",
        "拿",
        "给我",
        "低于",
        "不超过",
        "以下",
        "不低于",
        "大于",
        "高于",
        "超过",
        "评分",
        "销量",
        "最便宜",
        "最贵",
        "评分最高",
        "最新",
        "最近",
        "筛选",
        "我要买",
        "想买",
        "准备买",
        "购买",
        "给我份报告",
        "份报告",
        "分析",
        "报告",
        "比较一下",
        "对比一下",
        "那个",
        "哪个",
        "哪款",
        "它们",
        "更划算",
        "划算",
        "哪个好",
        "哪个划算",
        "怎么选",
        "买哪个",
        "选哪个",
        "推荐哪个",
        "值得买",
        "这些",
        "上面的",
        "刚才",
        "商品",
        "数据",
        "记录",
        "当前",
        "库里",
        "有多少",
        "多少条",
        "几条",
        "数量",
        "吗",
        "所有",
        "全部",
        "并且",
        "而且",
        "或者",
        "的",
        "里",
        "中",
        "和",
        "与",
        "或",
    )
    for word in sorted(stop_words, key=len, reverse=True):
        cleaned = cleaned.replace(word, " ")
    tokens = re.findall(r"[\u4e00-\u9fffA-Za-z]{2,20}", cleaned)
    stop_tokens = {
        "什么",
        "哪些",
        "怎么",
        "一下",
        "价格",
        "现在",
        "多少",
        "数据",
        "记录",
    }
    candidates = [token for token in tokens if token not in stop_tokens]
    return max(candidates, key=len) if candidates else ""


def _parse_constraints(text: str) -> dict[str, Any]:
    constraints: dict[str, Any] = {
        "priceMin": None,
        "priceMax": None,
        "priceMinExclusive": False,
        "priceMaxExclusive": False,
        "scoreMin": None,
        "scoreExclusive": False,
        "salesMin": None,
        "sort": None,
        "limit": None,
        "hours": None,
    }
    price_text = re.sub(
        r"(?:评分|销量)\s*(?:大于等于|大于|高于|不低于|超过|低于|小于|不超过|以下|>=|<=|>|<)\s*\d+(?:\.\d+)?",
        " ",
        text,
    )
    range_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:元|块)?\s*(?:到|至|~|-)\s*(\d+(?:\.\d+)?)\s*(?:元|块)?",
        price_text,
    )
    if range_match:
        constraints["priceMin"] = float(range_match.group(1))
        constraints["priceMax"] = float(range_match.group(2))
    else:
        price_matches = re.findall(
            r"(?:价格)?\s*(低于|不超过|以下|小于|<=|不低于|大于等于|至少|>=|高于|大于|超过|>)\s*(\d+(?:\.\d+)?)",
            price_text,
        )
        for operator, value in price_matches:
            number = float(value)
            if operator in {"低于", "不超过", "以下", "小于", "<="}:
                constraints["priceMax"] = number
                constraints["priceMaxExclusive"] = operator in {"低于", "小于", "<"}
            else:
                constraints["priceMin"] = number
                constraints["priceMinExclusive"] = operator in {"高于", "大于", "超过", ">"}
    score_match = re.search(
        r"评分\s*(大于等于|大于|高于|不低于|超过|>=|>)\s*(\d+(?:\.\d+)?)",
        text,
    )
    if score_match:
        constraints["scoreMin"] = float(score_match.group(2))
        constraints["scoreExclusive"] = score_match.group(1) in {"大于", "高于", "超过", ">"}
    sales_match = re.search(
        r"销量\s*(?:大于等于|大于|高于|不低于|超过|>=|>)\s*(\d+)",
        text,
    )
    if sales_match:
        constraints["salesMin"] = int(sales_match.group(1))
    sort_rules = (
        (("最便宜", "价格最低", "最低价"), "price_asc"),
        (("最贵", "价格最高"), "price_desc"),
        (("评分最高",), "score_desc"),
        (("销量最高", "卖得最好"), "sales_desc"),
        (("最新",), "latest"),
    )
    for phrases, value in sort_rules:
        if any(phrase in text for phrase in phrases):
            constraints["sort"] = value
            break
    limit_match = re.search(r"(\d+)\s*条", text)
    if limit_match:
        constraints["limit"] = min(200, max(1, int(limit_match.group(1))))
    hours_match = re.search(r"最近\s*(\d+)\s*(小时|天)", text)
    if hours_match:
        amount = int(hours_match.group(1))
        constraints["hours"] = amount * (24 if hours_match.group(2) == "天" else 1)
    return constraints


def _is_count_query(text: str) -> bool:
    return bool(
        re.search(
            r"有多少|多少条|几条|数量|总数|多少商品|有多少数据|"
            r"有\s*\d+\s*条.{0,8}(?:吗|么|嘛)|是不是\s*\d+\s*条",
            text,
        )
    )


def parse_query_plan(text: str) -> dict[str, Any]:
    platforms = _extract_platforms(text)
    constraints = _parse_constraints(text)
    keyword = _extract_keyword(text)
    id_match = re.search(r"(?:id|ID|记录)\s*[:：#]?\s*(\d+)", text)
    record_id = int(id_match.group(1)) if id_match else None
    if record_id is not None:
        keyword = ""
    query_mode = "count" if _is_count_query(text) else "list"
    expected_count = None
    if query_mode == "count":
        count_match = re.search(r"(?:有|是)?\s*(\d+)\s*条", text)
        if count_match:
            expected_count = int(count_match.group(1))
        constraints["limit"] = None
    missing: list[str] = []
    if len(platforms) > 1 or "或" in text or "或者" in text:
        missing.append("先确认要查询哪个平台，以及多个条件是同时满足还是任一满足")
    elif not platforms:
        missing.append("要查询哪个平台：淘宝、拼多多还是京东？")
    if query_mode == "list" and not keyword and record_id is None:
        missing.append("要查询什么商品？")
    return {
        "platforms": platforms[:1],
        "recordId": record_id,
        "keyword": keyword,
        "queryMode": query_mode,
        "expectedCount": expected_count,
        **constraints,
        "missing": missing,
    }


def build_query_sql(plan: dict[str, Any], user_id: str) -> tuple[str, list[Any]]:
    if len(plan.get("platforms") or []) != 1:
        raise ValueError("缺少唯一平台")
    try:
        spec = SQLQuerySpec.model_validate(
            {
                "platform": plan["platforms"][0],
                "user_id": user_id,
                "recordId": plan.get("recordId"),
                "keyword": plan.get("keyword") or None,
                "queryMode": plan.get("queryMode") or "list",
                "priceMin": plan.get("priceMin"),
                "priceMax": plan.get("priceMax"),
                "priceMinExclusive": bool(plan.get("priceMinExclusive")),
                "priceMaxExclusive": bool(plan.get("priceMaxExclusive")),
                "scoreMin": plan.get("scoreMin"),
                "scoreExclusive": bool(plan.get("scoreExclusive")),
                "salesMin": plan.get("salesMin"),
                "sort": plan.get("sort"),
                "limit": int(plan.get("limit") or 10),
                "hours": plan.get("hours"),
            }
        )
    except ValidationError as exc:
        raise ValueError("查询条件未通过 Pydantic 校验") from exc
    table = _platform_catalog_table(spec.platform)
    if table not in {f"{item}_goods" for item in PLATFORMS}:
        raise ValueError("表不在白名单内")
    conditions = ["user_id = ?"]
    params: list[Any] = [spec.user_id]
    if spec.recordId is not None:
        conditions.append("id = ?")
        params.append(spec.recordId)
    if spec.keyword:
        patterns = _keyword_patterns(spec.keyword)
        conditions.append(
            "(" + " OR ".join("name LIKE ?" for _ in patterns) + " OR keyword = ?)"
        )
        params.extend([*patterns, spec.keyword])
    if spec.priceMin is not None:
        conditions.append(
            "price > ?" if spec.priceMinExclusive else "price >= ?"
        )
        params.append(spec.priceMin)
    if spec.priceMax is not None:
        conditions.append(
            "price < ?" if spec.priceMaxExclusive else "price <= ?"
        )
        params.append(spec.priceMax)
    if spec.scoreMin is not None:
        operator = ">" if spec.scoreExclusive else ">="
        conditions.append(f"score {operator} ?")
        params.append(spec.scoreMin)
    if spec.salesMin is not None:
        conditions.append("sales >= ?")
        params.append(spec.salesMin)
    if spec.hours:
        conditions.append("fetched_at >= ?")
        params.append((_now() - timedelta(hours=spec.hours)).isoformat())
    where_sql = " AND ".join(conditions)
    if spec.queryMode == "count":
        sql = f"SELECT COUNT(*) AS count FROM {table} WHERE {where_sql}"
        return sql, params
    columns = (
        "id, name, price, shop_name, sales, score, url, keyword, fetched_at"
    )
    for column in columns.replace(" ", "").split(","):
        if column not in GOODS_COLUMNS:
            raise ValueError("列不在白名单内")
    sql = f"SELECT {columns} FROM {table} WHERE {where_sql}"
    order_map = {
        "price_asc": "price ASC",
        "price_desc": "price DESC",
        "score_desc": "score DESC",
        "sales_desc": "sales DESC",
        "latest": "fetched_at DESC",
    }
    order = order_map.get(spec.sort or "", "score DESC, sales DESC")
    sql += f" ORDER BY {order}, id DESC LIMIT ?"
    params.append(spec.limit)
    return sql, params


def _log_operation(
    user_id: str,
    *,
    action: str,
    raw_text: str,
    sql_text: str,
    status: str,
    detail: dict[str, Any],
) -> None:
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO op_log (
                user_id, action, raw_text, sql_text, status, detail, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                action,
                raw_text,
                sql_text,
                status,
                json.dumps(detail, ensure_ascii=False, default=str),
                _now_iso(),
            ),
        )


async def query_agent(
    user_id: str,
    text: str,
    *,
    trace: PriceTrace | None = None,
    model_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    trace = trace or PriceTrace(user_id)
    trace.add("nl2sql.parse", "解析自然语言查询条件", detail={"text": text})
    plan, _completion = await _query_plan_with_model(
        user_id=user_id,
        trace=trace,
        text=text,
        model_config=model_config,
    )
    trace.add(
        "nl2sql.plan_ready",
        "查询条件已校验",
        detail={"plan": plan, "source": plan.get("source", "rules")},
    )
    if plan["missing"]:
        message = "；".join(plan["missing"])
        trace.add("nl2sql.clarify", message, level="warn")
        _log_operation(
            user_id,
            action="query",
            raw_text=text,
            sql_text="",
            status="clarify",
            detail={"message": message, "plan": plan},
        )
        return {
            "status": "clarify",
            "message": message,
            "data": None,
            "traceId": trace.trace_id,
        }
    try:
        sql, params = build_query_sql(plan, user_id)
    except ValueError as exc:
        trace.add("nl2sql.rejected", str(exc), level="error")
        _log_operation(
            user_id,
            action="query",
            raw_text=text,
            sql_text="",
            status="rejected",
            detail={"reason": str(exc)},
        )
        return {
            "status": "error",
            "message": str(exc),
            "data": None,
            "traceId": trace.trace_id,
        }
    trace.add("nl2sql.sql", "生成白名单参数化 SQL", detail={"sql": sql, "params": params})
    platform = plan["platforms"][0]
    with connect() as connection:
        raw_rows = connection.execute(sql, params).fetchall()
    elapsed = int((time.perf_counter() - started) * 1000)
    if plan.get("queryMode") == "count":
        total = int(raw_rows[0]["count"]) if raw_rows else 0
        platform_label = PLATFORM_LABELS[platform]
        keyword = str(plan.get("keyword") or "")
        subject = f"符合“{keyword}”条件的" if keyword else ""
        expected = plan.get("expectedCount")
        if expected is not None:
            if total == int(expected):
                answer_text = (
                    f"是的，{platform_label}当前共有 {total} 条{subject}商品数据。"
                )
            else:
                answer_text = (
                    f"不是，{platform_label}当前共有 {total} 条{subject}商品数据，"
                    f"不是 {expected} 条。"
                )
        else:
            answer_text = (
                f"{platform_label}当前共有 {total} 条{subject}商品数据。"
            )
        data = {
            "kind": "query",
            "title": f"{platform_label}商品数据统计",
            "rows": [],
            "groups": {},
            "facts": {
                "count": total,
                "platformCounts": {platform: total},
                "price": None,
                "score": None,
                "sales": None,
            },
            "errors": [],
            "freshness": f"刚刚 · {_now_iso()}",
            "elapsed": elapsed,
            "traceId": trace.trace_id,
            "source": "demo",
            "isDemo": True,
            "queryMode": "count",
            "rowType": "count",
            "count": total,
            "expectedCount": expected,
            "answerText": answer_text,
            "dataText": answer_text,
            "sql": sql,
        }
        _log_operation(
            user_id,
            action="query",
            raw_text=text,
            sql_text=sql,
            status="ok",
            detail={
                "mode": "count",
                "count": total,
                "expectedCount": expected,
                "params": params,
            },
        )
        trace.add(
            "nl2sql.execute",
            f"统计查询完成，共 {total} 条",
            detail={"mode": "count", "count": total},
            duration_ms=elapsed,
        )
        return {
            "status": "ok",
            "message": "",
            "data": data,
            "traceId": trace.trace_id,
        }
    rows = [
        _goods_row(
            platform,
            int(row["id"]),
            {
                "name": row["name"],
                "price": row["price"],
                "shopName": row["shop_name"],
                "sales": row["sales"],
                "score": row["score"],
                "url": row["url"],
                "keyword": row["keyword"],
                "fetchedAt": row["fetched_at"],
            },
        )
        for row in raw_rows
    ]
    _add_composite_scores(rows)
    data = _contract(
        kind="query",
        title=f"{PLATFORM_LABELS[platform]} · {plan['keyword']} 查库结果",
        rows=rows,
        groups=None,
        errors=[],
        freshness=_freshness_from_rows(rows),
        elapsed=elapsed,
        trace_id=trace.trace_id,
        is_demo=any(row.get("isDemo") for row in rows) if rows else True,
    )
    data["sql"] = sql
    data["limit"] = plan.get("limit") or 10
    data["dataText"] = _render_data_text(data)
    _log_operation(
        user_id,
        action="query",
        raw_text=text,
        sql_text=sql,
        status="ok",
        detail={"rowCount": len(rows), "params": params},
    )
    trace.add(
        "nl2sql.execute",
        f"执行查询，返回 {len(rows)} 条",
        detail={"rowCount": len(rows)},
        duration_ms=elapsed,
    )
    trace.add("query.done", "查库完成", detail={"count": len(rows)}, duration_ms=elapsed)
    trace.add("blackboard.write", "查询结果写入黑板", detail={"kind": "query", "count": len(rows)})
    return {
        "status": "ok",
        "message": "",
        "data": data,
        "traceId": trace.trace_id,
    }


def _freshness_from_rows(rows: list[dict]) -> str:
    if not rows:
        return "库中暂无数据"
    latest = max(str(row.get("fetchedAt") or "") for row in rows)
    return f"库内最新于 {latest}" if latest else "库内数据"


def query_price_changes(
    user_id: str,
    text: str,
    *,
    trace: PriceTrace | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    trace = trace or PriceTrace(user_id)
    keyword = _extract_keyword(text)
    platforms = _extract_platforms(text)
    trace.add(
        "query.price_history.start",
        "查询价格变化",
        detail={"keyword": keyword, "platforms": platforms},
    )
    conditions = ["user_id = ?"]
    params: list[Any] = [user_id]
    if keyword:
        patterns = _keyword_patterns(keyword)
        conditions.append(
            "(" + " OR ".join("name LIKE ?" for _ in patterns) + ")"
        )
        params.extend(patterns)
    if len(platforms) == 1:
        conditions.append("platform = ?")
        params.append(platforms[0])
    sql = f"""
        SELECT * FROM goods_price_history
        WHERE {' AND '.join(conditions)}
        ORDER BY id DESC LIMIT 50
    """
    with connect() as connection:
        history = connection.execute(sql, params).fetchall()
    rows: list[dict] = []
    for row in history:
        old_price = round(float(row["old_price"]), 2)
        new_price = round(float(row["new_price"]), 2)
        change = round(new_price - old_price, 2)
        percent = round((change / old_price * 100), 2) if old_price else 0.0
        rows.append(
            {
                "id": int(row["id"]),
                "platform": row["platform"],
                "platformLabel": PLATFORM_LABELS.get(row["platform"], row["platform"]),
                "name": row["name"],
                "price": new_price,
                "oldPrice": old_price,
                "change": change,
                "changePercent": percent,
                "sales": 0,
                "score": 0,
                "shopName": "",
                "url": row["url"],
                "fetchedAt": row["fetched_at"],
                "rowType": "price_change",
            }
        )
    elapsed = int((time.perf_counter() - started) * 1000)
    data = _contract(
        kind="query",
        title=f"{keyword or '商品'}价格变化",
        rows=rows,
        groups=None,
        errors=[],
        freshness=_freshness_from_rows(rows),
        elapsed=elapsed,
        trace_id=trace.trace_id,
    )
    data["rowType"] = "price_change"
    data["dataText"] = _render_data_text(data)
    _log_operation(
        user_id,
        action="query",
        raw_text=text,
        sql_text=sql.strip(),
        status="ok",
        detail={"rowCount": len(rows), "path": "price_history"},
    )
    trace.add(
        "query.price_history.done",
        f"返回 {len(rows)} 条价格变化",
        duration_ms=elapsed,
    )
    if rows:
        trace.add("blackboard.write", "价格变化结果写入黑板", detail={"kind": "query"})
    return {
        "status": "ok",
        "message": "" if rows else "当前账号还没有价格变动记录。",
        "data": data,
        "traceId": trace.trace_id,
    }


def query_memory(user_id: str, text: str, *, trace: PriceTrace | None = None) -> dict[str, Any]:
    trace = trace or PriceTrace(user_id)
    keyword = _extract_keyword(text)
    platforms = _extract_platforms(text)
    selected = platforms if len(platforms) == 1 else list(PLATFORMS)
    trace.add(
        "query.memory.start",
        "查询账号历史商品",
        detail={"keyword": keyword, "platforms": selected},
    )
    rows: list[dict] = []
    for platform in selected:
        table = _platform_catalog_table(platform)
        conditions = ["user_id = ?"]
        params: list[Any] = [user_id]
        if keyword:
            patterns = _keyword_patterns(keyword)
            conditions.append(
                "(" + " OR ".join("name LIKE ?" for _ in patterns) + ")"
            )
            params.extend(patterns)
        sql = (
            f"SELECT id, name, price, shop_name, sales, score, url, keyword, fetched_at "
            f"FROM {table} WHERE {' AND '.join(conditions)} "
            f"ORDER BY fetched_at DESC, id DESC LIMIT 20"
        )
        with connect() as connection:
            raw_rows = connection.execute(sql, params).fetchall()
        rows.extend(
            _goods_row(
                platform,
                int(row["id"]),
                {
                    "name": row["name"],
                    "price": row["price"],
                    "shopName": row["shop_name"],
                    "sales": row["sales"],
                    "score": row["score"],
                    "url": row["url"],
                    "keyword": row["keyword"],
                    "fetchedAt": row["fetched_at"],
                },
            )
            for row in raw_rows
        )
    rows.sort(key=lambda row: str(row.get("fetchedAt") or ""), reverse=True)
    rows = rows[:20]
    _add_composite_scores(rows)
    elapsed = 0
    data = _contract(
        kind="query",
        title=f"{keyword or '商品'} · 历史记录",
        rows=rows,
        groups=None,
        errors=[],
        freshness=_freshness_from_rows(rows),
        elapsed=elapsed,
        trace_id=trace.trace_id,
    )
    data["dataText"] = _render_data_text(data)
    _log_operation(
        user_id,
        action="query",
        raw_text=text,
        sql_text="-- multi-platform historical goods lookup",
        status="ok",
        detail={"rowCount": len(rows), "path": "history_memory"},
    )
    trace.add("query.memory.done", f"返回历史商品 {len(rows)} 条", duration_ms=elapsed)
    if rows:
        trace.add("blackboard.write", "历史查询结果写入黑板", detail={"kind": "query"})
    return {
        "status": "ok",
        "message": "" if rows else "当前账号没有对应的历史商品记录。",
        "data": data,
        "traceId": trace.trace_id,
    }


def _render_data_text(data: dict) -> str:
    rows = data.get("rows") or []
    if not rows:
        return "当前没有可展示的数据。"
    if data.get("rowType") == "price_change" or rows[0].get("rowType") == "price_change":
        lines = [
            "| 平台 | 商品名 | 原价 | 现价 | 变动 | 变动比例 | 抓取时间 |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for row in rows:
            lines.append(
                f"| {row['platformLabel']} | {row['name']} | {row['oldPrice']} | "
                f"{row['price']} | {row['change']} | {row['changePercent']}% | {row['fetchedAt']} |"
            )
        return "\n".join(lines)
    lines = [
        "| 平台 | 商品名 | 价格 | 店铺 | 销量 | 评分 | 综合分 | 抓取时间 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['platformLabel']} | {row['name']} | {row['price']} | "
            f"{row['shopName']} | {row['sales']} | {row['score']} | "
            f"{row.get('compositeScore', 0)} | {row['fetchedAt']} |"
        )
    return "\n".join(lines)


def _all_rows(data: dict) -> list[dict]:
    groups = data.get("groups") or {}
    if groups:
        rows: list[dict] = []
        for platform in PLATFORMS:
            rows.extend(groups.get(platform) or [])
        return rows
    return list(data.get("rows") or [])


async def report_agent(
    data: dict | None,
    *,
    user_id: str,
    trace: PriceTrace | None = None,
    model_config: dict[str, Any] | None = None,
) -> str:
    started = time.perf_counter()
    trace = trace or PriceTrace(user_id)
    trace.add("report.start", "报告 Agent 读取黑板数据")
    if not data:
        trace.add("report.done", "无有效数据，拒绝生成分析", level="warn")
        return "## 结论\n当前没有可分析的数据，请先执行比价或查库。"
    rows = _all_rows(data)
    if not rows:
        trace.add("report.done", "数据行为空，拒绝生成分析", level="warn")
        return "## 结论\n当前数据为空，无法生成可靠分析。"
    facts = data.get("facts") or compute_facts(rows)
    platforms = {
        str(row.get("platform")) for row in rows if row.get("platform")
    }
    platform_labels = [
        PLATFORM_LABELS.get(platform, platform) for platform in PLATFORMS if platform in platforms
    ]
    if any(row.get("rowType") == "price_change" for row in rows):
        template = _price_change_report(rows, trace, started)
        return await _polish_report_with_model(
            template=template,
            data=data,
            user_id=user_id,
            trace=trace,
            model_config=model_config,
        )

    best = max(
        rows,
        key=lambda row: (
            float(row.get("compositeScore", 0)),
            float(row.get("score", 0)),
        ),
    )
    cheapest = min(rows, key=lambda row: float(row["price"]))
    most_stable = max(
        rows,
        key=lambda row: (
            float(row.get("score", 0)),
            int(row.get("sales", 0)),
        ),
    )
    price_facts = facts["price"]
    score_facts = facts["score"]
    sales_facts = facts["sales"]
    platform_counts = facts["platformCounts"]
    conclusion_prefix = (
        "" if len(platforms) > 1 else f"注意：当前只有{platform_labels[0]}有数据，以下不是三平台综合结论。\n\n"
    )
    lines = [
        "## 结论",
        f"{conclusion_prefix}综合最优为{facts and best['platformLabel']}的《{best['name']}》，"
        f"价格 {best['price']} 元，销量 {best['sales']}，评分 {best['score']}。",
        "",
        "## 对比",
        f"- 共 {facts['count']} 条数据，平台分布："
        + "，".join(
            f"{PLATFORM_LABELS.get(key, key)} {value} 条"
            for key, value in platform_counts.items()
        )
        + "。",
        f"- 价格带 {price_facts['min']}–{price_facts['max']} 元，均价 {price_facts['avg']} 元。",
        f"- 评分带 {score_facts['min']}–{score_facts['max']}，均分 {score_facts['avg']}。",
        f"- 销量区间 {sales_facts['min']}–{sales_facts['max']}，均值 {sales_facts['avg']}。",
        "",
        "## 建议",
        f"- 最省：{cheapest['platformLabel']}《{cheapest['name']}》，{cheapest['price']} 元。",
        f"- 最稳：{most_stable['platformLabel']}《{most_stable['name']}》，评分 {most_stable['score']}、销量 {most_stable['sales']}。",
        f"- 综合最优：{best['platformLabel']}《{best['name']}》，综合分 {best.get('compositeScore', 0)}。",
        "",
        "## 风险",
    ]
    risks: list[str] = []
    if len(platforms) < 2:
        risks.append("当前只有单个平台数据，无法形成平台间交叉验证。")
    median_sales = statistics.median([int(row["sales"]) for row in rows])
    for row in rows:
        if float(row["price"]) < float(price_facts["avg"]) * 0.7:
            risks.append(
                f"{row['platformLabel']}《{row['name']}》价格 {row['price']} 元显著低于均价，需核实同款与售后条件。"
            )
        if float(row["score"]) >= 4.7 and int(row["sales"]) < median_sales * 0.5:
            risks.append(
                f"{row['platformLabel']}《{row['name']}》评分 {row['score']} 但销量 {row['sales']} 偏低，存在评分与销量不匹配。"
            )
    if not risks:
        risks.append("未发现明显价格异常，但仍应以下单页实时信息为准。")
    lines.extend(f"- {risk}" for risk in risks[:4])
    report = "\n".join(lines)
    elapsed = int((time.perf_counter() - started) * 1000)
    trace.add(
        "report.done",
        "基于当前黑板数据生成四段报告",
        detail={"rowCount": len(rows), "platformCount": len(platforms)},
        duration_ms=elapsed,
    )
    return await _polish_report_with_model(
        template=report,
        data=data,
        user_id=user_id,
        trace=trace,
        model_config=model_config,
    )


def _price_change_report(
    rows: list[dict],
    trace: PriceTrace,
    started: float,
) -> str:
    drops = [row for row in rows if float(row.get("change", 0)) < 0]
    raises = [row for row in rows if float(row.get("change", 0)) > 0]
    biggest = min(rows, key=lambda row: float(row.get("changePercent", 0)))
    lines = [
        "## 结论",
        f"共记录 {len(rows)} 次价格变动，其中降价 {len(drops)} 次、涨价 {len(raises)} 次；"
        f"最大降幅来自{biggest['platformLabel']}《{biggest['name']}》，变动比例 {biggest['changePercent']}%。",
        "",
        "## 对比",
        f"- 原价区间 {min(row['oldPrice'] for row in rows)}–{max(row['oldPrice'] for row in rows)} 元。",
        f"- 现价区间 {min(row['price'] for row in rows)}–{max(row['price'] for row in rows)} 元。",
        "",
        "## 建议",
        "- 最省：优先查看降幅最大的记录；下单前确认优惠券和商品版本一致。",
        "- 最稳：销量、评分未变化时，价格变动仅代表抓取时刻，不代表长期趋势。",
        "- 综合最优：结合最新抓取时间与历史变动再决定。",
        "",
        "## 风险",
        "- 价格记录来自抓取快照，结账页仍可能因活动、地区或库存发生变化。",
    ]
    elapsed = int((time.perf_counter() - started) * 1000)
    trace.add(
        "report.done",
        "基于价格历史生成四段报告",
        detail={"rowCount": len(rows)},
        duration_ms=elapsed,
    )
    return "\n".join(lines)


def write_blackboard(
    user_id: str,
    session_key: str,
    data: dict,
) -> None:
    clean_session = (session_key or "default").strip()[:128] or "default"
    now = _now_iso()
    payload = json.dumps(data, ensure_ascii=False, default=str)
    cache_key = f"{user_id}:{clean_session}"
    _BLACKBOARD_CACHE[cache_key] = {
        "kind": data.get("kind", "compare"),
        "query": data.get("title", ""),
        "payload": data,
        "updated_at": now,
    }
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO agent_context (
                user_id, session_key, kind, query, payload, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, session_key) DO UPDATE SET
                kind = excluded.kind,
                query = excluded.query,
                payload = excluded.payload,
                updated_at = excluded.updated_at
            """,
            (
                user_id,
                clean_session,
                data.get("kind", "compare"),
                data.get("title", ""),
                payload,
                now,
            ),
        )
        keep = connection.execute(
            """
            SELECT session_key FROM agent_context
            WHERE user_id = ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (user_id, BLACKBOARD_LIMIT),
        ).fetchall()
        keep_keys = [row["session_key"] for row in keep]
        if keep_keys:
            placeholders = ",".join("?" for _ in keep_keys)
            connection.execute(
                f"""
                DELETE FROM agent_context
                WHERE user_id = ? AND session_key NOT IN ({placeholders})
                """,
                (user_id, *keep_keys),
            )


def read_blackboard(
    user_id: str,
    session_key: str,
    *,
    max_age_minutes: int = BLACKBOARD_TTL_MINUTES,
) -> dict | None:
    clean_session = (session_key or "default").strip()[:128] or "default"
    cache_key = f"{user_id}:{clean_session}"
    cached = _BLACKBOARD_CACHE.get(cache_key)
    if cached:
        if _age_minutes(cached["updated_at"]) <= max_age_minutes:
            return cached["payload"]
        _BLACKBOARD_CACHE.pop(cache_key, None)
    with connect() as connection:
        row = connection.execute(
            """
            SELECT payload, updated_at FROM agent_context
            WHERE user_id = ? AND session_key = ?
            """,
            (user_id, clean_session),
        ).fetchone()
    if not row or _age_minutes(row["updated_at"]) > max_age_minutes:
        return None
    try:
        payload = json.loads(row["payload"])
    except (TypeError, ValueError):
        return None
    _BLACKBOARD_CACHE[cache_key] = {
        "kind": payload.get("kind", "compare"),
        "query": payload.get("title", ""),
        "payload": payload,
        "updated_at": row["updated_at"],
    }
    return payload


def _age_minutes(value: str) -> float:
    try:
        return max(0.0, (_now() - _parse_iso(value)).total_seconds() / 60)
    except ValueError:
        return BLACKBOARD_TTL_MINUTES + 1


def _has_write_intent(text: str) -> bool:
    if re.search(
        r"删除|删掉|移除|去掉|新增|添加|增加|上架|加入|更新|编辑|修改",
        text,
    ):
        return True
    return bool(
        re.search(
            r"(?:把|将).{0,24}(?:价格|名称|销量|评分|店铺|链接|商品|记录).{0,24}(?:改|设|调整|删)",
            text,
        )
    )


def _detect_write_task(text: str) -> GoodsWriteOperation | None:
    platforms = _extract_platforms(text)
    if len(platforms) > 1:
        return None
    platform = platforms[0] if platforms else None

    if re.search(r"改|调整|更新|编辑|修改", text) or re.search(
        r"(?:把|将).{0,40}设",
        text,
    ):
        fields: dict[str, Any] = {}
        value_end = r"(?=(?:[，,。;；\n]|价格|销量|评分|店铺|链接|URL|url|关键词|$))"
        name_match = re.search(
            r"(?:商品名称|商品名|名称|名字)\s*(?:改|设|调整|更新|修改)?(?:成|为)?\s*"
            r"(.{1,255}?)" + value_end,
            text,
        )
        if name_match:
            fields["newName"] = name_match.group(1).strip()
        shop_match = re.search(
            r"(?:店铺|商家|店名)\s*(?:改|设|调整|更新|修改)?(?:成|为)?\s*"
            r"(.{1,255}?)" + value_end,
            text,
        )
        if shop_match:
            fields["newShopName"] = shop_match.group(1).strip()
        price_match = re.search(
            r"价格\s*(?:改|设|调整|更新|修改)?(?:成|为)?\s*(\d+(?:\.\d+)?)",
            text,
        )
        if price_match:
            fields["newPrice"] = round(float(price_match.group(1)), 2)
        sales_match = re.search(
            r"销量\s*(?:改|设|调整|更新|修改)?(?:成|为)?\s*(\d+)",
            text,
        )
        if sales_match:
            fields["newSales"] = int(sales_match.group(1))
        score_match = re.search(
            r"评分\s*(?:改|设|调整|更新|修改)?(?:成|为)?\s*(\d+(?:\.\d+)?)",
            text,
        )
        if score_match:
            fields["newScore"] = round(float(score_match.group(1)), 2)
        url_match = re.search(
            r"(?:链接|URL|url)\s*(?:改|设|调整|更新|修改)?(?:成|为)?\s*(https?://[^\s，,。;；]+)",
            text,
        )
        if url_match:
            fields["newUrl"] = url_match.group(1)
        keyword_match = re.search(
            r"(?:关键词|分类)\s*(?:改|设|调整|更新|修改)?(?:成|为)?\s*"
            r"(.{1,128}?)" + value_end,
            text,
        )
        if keyword_match:
            fields["newKeyword"] = keyword_match.group(1).strip()
        if fields:
            id_match = re.search(r"(?:id|ID|记录)\s*[:：#]?\s*(\d+)", text)
            constraints = _parse_constraints(text)
            keyword = _extract_keyword(text)
            try:
                return _GOODS_OPERATION_ADAPTER.validate_python(
                    {
                        "action": "update",
                        "platform": platform,
                        "recordId": (
                            int(id_match.group(1)) if id_match else None
                        ),
                        "filterKeyword": keyword or None,
                        "filterPriceMin": constraints.get("priceMin"),
                        "filterPriceMax": constraints.get("priceMax"),
                        "filterPriceMinExclusive": constraints.get(
                            "priceMinExclusive",
                            False,
                        ),
                        "filterPriceMaxExclusive": constraints.get(
                            "priceMaxExclusive",
                            False,
                        ),
                        "filterScoreMin": constraints.get("scoreMin"),
                        "filterSalesMin": constraints.get("salesMin"),
                        **fields,
                        "rawText": text,
                    }
                )
            except ValidationError:
                return None

    if re.search(r"删除|删掉|移除|去掉", text):
        id_match = re.search(r"(?:id|ID|记录)\s*[:：#]?\s*(\d+)", text)
        if id_match:
            try:
                return _GOODS_OPERATION_ADAPTER.validate_python(
                    {
                        "action": "delete",
                        "platform": platform,
                        "recordId": int(id_match.group(1)),
                        "rawText": text,
                    }
                )
            except ValidationError:
                return None
        constraints = _parse_constraints(text)
        keyword = _extract_keyword(text)
        try:
            return _GOODS_OPERATION_ADAPTER.validate_python(
                {
                    "action": "delete",
                    "platform": platform,
                    "recordId": None,
                    "keyword": keyword or None,
                    "priceMin": constraints.get("priceMin"),
                    "priceMax": constraints.get("priceMax"),
                    "priceMinExclusive": constraints.get(
                        "priceMinExclusive",
                        False,
                    ),
                    "priceMaxExclusive": constraints.get(
                        "priceMaxExclusive",
                        False,
                    ),
                    "scoreMin": constraints.get("scoreMin"),
                    "salesMin": constraints.get("salesMin"),
                    "rawText": text,
                }
            )
        except ValidationError:
            return None

    if re.search(r"新增|添加|增加|上架|加入", text) and platform:
        name_match = re.search(
            r"(?:商品名称|商品名|名称|名字)\s*[:：]?\s*"
            r"(.{2,80}?)(?=(?:[，,。;；\n]|价格|售价|销量|评分|店铺|链接|$))",
            text,
        )
        if not name_match:
            name_match = re.search(
                r"(?:商品)\s*[:：]?\s*"
                r"(.{2,80}?)(?=(?:[，,。;；\n]|价格|售价|销量|评分|店铺|链接|$))",
                text,
            )
        price_match = re.search(
            r"(?:价格|售价)\s*[:：]?\s*(\d+(?:\.\d+)?)",
            text,
        )
        if not name_match or not price_match:
            return None
        shop_match = re.search(
            r"(?:店铺|商家|店名)\s*[:：]?\s*([^，,。;；\n]{1,80})",
            text,
        )
        sales_match = re.search(r"销量\s*[:：]?\s*(\d+)", text)
        score_match = re.search(
            r"评分\s*[:：]?\s*(\d+(?:\.\d+)?)",
            text,
        )
        url_match = re.search(r"https?://[^\s，,。;；]+", text)
        try:
            return _GOODS_OPERATION_ADAPTER.validate_python(
                {
                    "action": "insert",
                    "platform": platform,
                    "name": name_match.group(1).strip(),
                    "price": float(price_match.group(1)),
                    "shopName": shop_match.group(1).strip() if shop_match else "",
                    "sales": int(sales_match.group(1)) if sales_match else 0,
                    "score": float(score_match.group(1)) if score_match else 4.5,
                    "url": url_match.group(0) if url_match else "",
                    "rawText": text,
                }
            )
        except ValidationError:
            return None
    return None


def _bulk_delete_where(
    operation: DeleteGoodsOperation,
    user_id: str,
) -> tuple[str, list[Any]]:
    conditions = ["user_id = ?"]
    params: list[Any] = [user_id]
    if operation.keyword:
        patterns = _keyword_patterns(operation.keyword)
        conditions.append(
            "("
            + " OR ".join("name LIKE ?" for _ in patterns)
            + " OR keyword = ?)"
        )
        params.extend([*patterns, operation.keyword])
    if operation.priceMin is not None:
        operator = ">" if operation.priceMinExclusive else ">="
        conditions.append(f"price {operator} ?")
        params.append(operation.priceMin)
    if operation.priceMax is not None:
        operator = "<" if operation.priceMaxExclusive else "<="
        conditions.append(f"price {operator} ?")
        params.append(operation.priceMax)
    if operation.scoreMin is not None:
        conditions.append("score >= ?")
        params.append(operation.scoreMin)
    if operation.salesMin is not None:
        conditions.append("sales >= ?")
        params.append(operation.salesMin)
    return " AND ".join(conditions), params


def _bulk_update_where(
    operation: UpdateGoodsOperation,
    user_id: str,
) -> tuple[str, list[Any]]:
    conditions = ["user_id = ?"]
    params: list[Any] = [user_id]
    if operation.filterKeyword:
        patterns = _keyword_patterns(operation.filterKeyword)
        conditions.append(
            "("
            + " OR ".join("name LIKE ?" for _ in patterns)
            + " OR keyword = ?)"
        )
        params.extend([*patterns, operation.filterKeyword])
    if operation.filterPriceMin is not None:
        operator = ">" if operation.filterPriceMinExclusive else ">="
        conditions.append(f"price {operator} ?")
        params.append(operation.filterPriceMin)
    if operation.filterPriceMax is not None:
        operator = "<" if operation.filterPriceMaxExclusive else "<="
        conditions.append(f"price {operator} ?")
        params.append(operation.filterPriceMax)
    if operation.filterScoreMin is not None:
        conditions.append("score >= ?")
        params.append(operation.filterScoreMin)
    if operation.filterSalesMin is not None:
        conditions.append("sales >= ?")
        params.append(operation.filterSalesMin)
    return " AND ".join(conditions), params


def _update_assignments(
    operation: UpdateGoodsOperation,
    now: str,
) -> tuple[list[str], list[Any]]:
    assignments: list[str] = []
    params: list[Any] = []
    for value, column in (
        (operation.newName, "name"),
        (operation.newPrice, "price"),
        (operation.newShopName, "shop_name"),
        (operation.newSales, "sales"),
        (operation.newScore, "score"),
        (operation.newUrl, "url"),
        (operation.newKeyword, "keyword"),
    ):
        if value is not None:
            assignments.append(f"{column} = ?")
            params.append(value)
    assignments.append("updated_at = ?")
    params.append(now)
    return assignments, params


def _create_audit_task(
    user_id: str,
    message: str,
    trace: PriceTrace,
) -> dict | None:
    operation = _detect_write_task(message)
    if not operation:
        if _has_write_intent(message):
            return {
                "status": "clarify",
                "message": "写操作参数未通过 Pydantic 校验，请补充平台、记录 ID、名称或价格。",
            }
        return None
    now = _now_iso()
    task_platform = operation.platform or "all"
    preview_count: int | None = None

    if isinstance(operation, InsertGoodsOperation) and not operation.url:
        operation = operation.model_copy(
            update={
                "url": (
                    f"https://manual.example/{operation.platform}/"
                    f"{uuid.uuid4().hex[:16]}"
                )
            }
        )

    if isinstance(operation, UpdateGoodsOperation):
        assignments, value_params = _update_assignments(operation, now)
        if operation.recordId is not None:
            if not operation.platform:
                return {
                    "status": "clarify",
                    "message": "按记录 ID 修改时必须指定平台。",
                }
            table = _platform_catalog_table(operation.platform)
            with connect() as connection:
                target = connection.execute(
                    f"SELECT id FROM {table} WHERE id = ? AND user_id = ?",
                    (operation.recordId, user_id),
                ).fetchone()
            if not target:
                return {
                    "status": "clarify",
                    "message": (
                        f"没有找到平台 {PLATFORM_LABELS[operation.platform]} 的记录 "
                        f"id={operation.recordId}。"
                    ),
                }
            preview_sql = (
                f"UPDATE {table} SET {', '.join(assignments)} "
                "WHERE id = ? AND user_id = ?"
            )
            params: Any = [*value_params, operation.recordId, user_id]
            preview_count = 1
        else:
            target_platforms = (
                [operation.platform] if operation.platform else list(PLATFORMS)
            )
            statements: list[dict[str, Any]] = []
            total = 0
            with connect() as connection:
                for target_platform in target_platforms:
                    target_table = _platform_catalog_table(target_platform)
                    where_sql, where_params = _bulk_update_where(
                        operation,
                        user_id,
                    )
                    count_row = connection.execute(
                        f"SELECT COUNT(*) AS count FROM {target_table} "
                        f"WHERE {where_sql}",
                        where_params,
                    ).fetchone()
                    total += int(count_row["count"])
                    statements.append(
                        {
                            "platform": target_platform,
                            "table": target_table,
                            "where": where_sql,
                            "targetParams": where_params,
                        }
                    )
            if total == 0:
                return {
                    "status": "clarify",
                    "message": "没有找到符合修改条件的商品记录。",
                }
            preview_count = total
            preview_sql = "\n".join(
                f"UPDATE {statement['table']} SET {', '.join(assignments)} "
                f"WHERE {statement['where']}"
                for statement in statements
            )
            params = {
                "mode": "bulk",
                "count": total,
                "statements": statements,
            }
    elif isinstance(operation, DeleteGoodsOperation):
        if operation.recordId is not None:
            if not operation.platform:
                return {
                    "status": "clarify",
                    "message": "按记录 ID 删除时必须指定平台。",
                }
            table = _platform_catalog_table(operation.platform)
            with connect() as connection:
                target = connection.execute(
                    f"SELECT id FROM {table} WHERE id = ? AND user_id = ?",
                    (operation.recordId, user_id),
                ).fetchone()
            if not target:
                return {
                    "status": "clarify",
                    "message": (
                        f"没有找到平台 {PLATFORM_LABELS[operation.platform]} 的记录 "
                        f"id={operation.recordId}。"
                    ),
                }
            preview_sql = f"DELETE FROM {table} WHERE id = ? AND user_id = ?"
            params: Any = [operation.recordId, user_id]
            preview_count = 1
        else:
            target_platforms = (
                [operation.platform] if operation.platform else list(PLATFORMS)
            )
            statements: list[dict[str, Any]] = []
            total = 0
            with connect() as connection:
                for target_platform in target_platforms:
                    target_table = _platform_catalog_table(target_platform)
                    where_sql, statement_params = _bulk_delete_where(
                        operation,
                        user_id,
                    )
                    count_row = connection.execute(
                        f"SELECT COUNT(*) AS count FROM {target_table} "
                        f"WHERE {where_sql}",
                        statement_params,
                    ).fetchone()
                    total += int(count_row["count"])
                    statements.append(
                        {
                            "platform": target_platform,
                            "table": target_table,
                            "where": where_sql,
                            "params": statement_params,
                        }
                    )
            if total == 0:
                return {
                    "status": "clarify",
                    "message": "没有找到符合删除条件的商品记录。",
                }
            preview_count = total
            preview_sql = "\n".join(
                f"DELETE FROM {statement['table']} WHERE {statement['where']}"
                for statement in statements
            )
            params = {
                "mode": "bulk",
                "count": total,
                "statements": statements,
            }
    elif isinstance(operation, InsertGoodsOperation):
        table = _platform_catalog_table(operation.platform)
        with connect() as connection:
            duplicate = connection.execute(
                f"SELECT id FROM {table} WHERE user_id = ? AND url = ?",
                (user_id, operation.url),
            ).fetchone()
        if duplicate:
            return {
                "status": "clarify",
                "message": "该商品链接已经存在，请改用修改价格工单。",
            }
        preview_sql = (
            f"INSERT INTO {table} ("
            "user_id, name, price, shop_name, sales, score, url, keyword, "
            "fetched_at, updated_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = [
            user_id,
            operation.name,
            operation.price,
            operation.shopName,
            operation.sales,
            operation.score,
            operation.url,
            "手工新增",
            now,
            now,
        ]
    else:
        return {
            "status": "clarify",
            "message": "不支持的写操作类型。",
        }

    op_json = operation.model_dump()
    with connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO goods_audit_task (
                op_user_id, trace_id, action, platform, raw_text, op_json,
                preview_sql, params_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (
                user_id,
                trace.trace_id,
                operation.action,
                task_platform,
                message,
                json.dumps(op_json, ensure_ascii=False),
                preview_sql,
                json.dumps(params, ensure_ascii=False),
                now,
            ),
        )
        task_id = int(cursor.lastrowid)
    trace.add(
        "human_approval_agent.run",
        f"{operation.action} 操作进入人工确认工单 #{task_id}",
        detail={
            "taskId": task_id,
            "action": operation.action,
            "platform": task_platform,
            "previewSql": preview_sql,
            "previewCount": preview_count,
        },
    )
    _log_operation(
        user_id,
        action=operation.action,
        raw_text=message,
        sql_text=preview_sql,
        status="pending",
        detail={
            "taskId": task_id,
            "params": params,
            "previewCount": preview_count,
        },
    )
    confirm_message = (
        f"已生成工单 #{task_id}，确认后将删除 {preview_count} 条记录，当前数据未修改。"
        if preview_count is not None and operation.action == "delete"
        else f"已生成工单 #{task_id}，必须由你人工确认后才会执行，当前数据未修改。"
    )
    return {
        "status": "awaiting_human_approval",
        "taskId": task_id,
        "message": confirm_message,
        "task": get_audit_task(user_id, task_id),
    }


def _response(
    *,
    status: str,
    which_agent: str,
    trace_id: str,
    data: dict | None = None,
    data_text: str = "",
    report_text: str = "",
    message: str = "",
) -> dict:
    return {
        "status": status,
        "data_text": data_text or message,
        "report_text": report_text,
        "which_agent": which_agent,
        "trace_id": trace_id,
        "data": data,
        "message": message,
    }


def _route_decision(message: str, latest: dict | None) -> dict[str, Any]:
    report_requested = any(
        term in message for term in ("报告", "分析", "总结", "推荐")
    )
    reference = any(
        term in message
        for term in (
            "这些",
            "上面的",
            "刚才",
            "这份",
            "当前数据",
            "已有数据",
            "那个",
            "哪个",
            "哪款",
            "它们",
        )
    )
    followup_analysis = any(
        term in message
        for term in (
            "更划算",
            "哪个好",
            "哪个划算",
            "比较一下",
            "对比一下",
            "怎么选",
            "买哪个",
            "选哪个",
            "推荐哪个",
            "值得买",
        )
    )
    price_change = bool(
        re.search(r"降了|涨了|便宜了多少|降价|涨价|价格变化|降了多少|涨了多少", message)
    )
    current_price = bool(
        re.search(r"现在多少钱|现价|现在卖多少|现在价格", message)
    )
    memory = bool(re.search(r"我以前|我之前|上次|之前买", message))
    buy = bool(re.search(r"我要买|想买|准备买|购买", message))
    known_keyword = any(keyword in message for keyword in KNOWN_KEYWORDS)
    compare_requested = any(
        term in message for term in ("比价", "比较", "对比", "价格", "多少钱")
    )
    platform_present = bool(_extract_platforms(message))
    query_signal = platform_present or bool(
        re.search(
            r"\d+\s*条|低于|高于|不超过|不低于|评分|销量|筛选|最便宜|最贵|评分最高|最新|拉.{0,3}\d+|拿.{0,3}\d+",
            message,
        )
    )
    keyword = _extract_keyword(message)
    if report_requested and latest and reference:
        return {"action": "report", "reason": "报告 + 有效黑板数据 + 指代上文"}
    if (
        followup_analysis
        and latest
        and (not keyword or keyword in str(latest.get("title") or ""))
    ):
        return {
            "action": "report",
            "reason": "指代已有结果，继续分析哪个更划算，不重新取数",
        }
    if price_change:
        return {"action": "price_history", "reason": "价格变化优先"}
    if current_price:
        return {
            "action": "compare_with_report" if report_requested else "compare",
            "reason": "现价词压过回忆",
        }
    if memory:
        return {"action": "history_memory", "reason": "历史回忆路径"}
    if query_signal and not buy:
        return {
            "action": "query_with_report" if report_requested else "query",
            "reason": "查库信号且无购买意图",
        }
    if report_requested and latest and not keyword:
        return {"action": "report", "reason": "报告 + 已有数据 + 未提新商品"}
    if report_requested and not latest and not keyword:
        return {"action": "clarify_report", "reason": "要报告但没有数据或商品"}
    if (
        not buy
        and not known_keyword
        and not compare_requested
        and not report_requested
        and not query_signal
        and not followup_analysis
        and not price_change
        and not memory
    ):
        return {
            "action": "chat",
            "reason": "没有比价、查库或报告意图，转聊天 Agent",
        }
    return {
        "action": "compare_with_report" if report_requested else "compare",
        "reason": "默认走比价",
        "filters": _parse_constraints(message),
        "keyword": keyword,
    }


async def _llm_route_decision(
    *,
    user_id: str,
    trace_id: str,
    message: str,
    latest: dict | None,
    rule: dict[str, Any],
    model_config: dict[str, Any] | None,
) -> tuple[dict[str, Any], Any]:
    if not model_connection(model_config):
        return {**rule, "source": "rules"}, None
    trace = PriceTrace(user_id, trace_id)
    trace.add("route_agent.llm_start", "路由 Agent 请求模型进行多 Agent 路由")
    latest_summary = (
        {
            "title": latest.get("title"),
            "kind": latest.get("kind"),
            "rowCount": len(latest.get("rows") or []),
            "freshness": latest.get("freshness"),
        }
        if latest
        else None
    )
    allowed = [
        "compare",
        "compare_with_report",
        "query",
        "query_with_report",
        "price_history",
        "history_memory",
        "report",
        "clarify_report",
    ]
    prompt = [
        SystemMessage(
            content=(
                "你是比价多 Agent 项目的编排路由器。只输出一个 JSON 对象，不要输出解释。"
                f"允许的 action: {allowed}。"
                "audit 写操作只允许由确定性规则识别，你不要自行返回 audit。"
                "需要购买/比价选 compare，需要查库条件选 query，价格变化选 price_history，"
                "指代已有数据且要报告选 report，已有数据直接分析选 report。"
                "compare 可返回 keyword 和 filters；filters 支持 "
                "priceMin/priceMax/scoreMin/salesMin。"
                '格式示例：{"action":"compare","keyword":"袜子",'
                '"filters":{"priceMin":null,"priceMax":100,"scoreMin":null,"salesMin":null},'
                '"reason":"用户在购买前比价"}'
            )
        ),
        HumanMessage(
            content=(
                f"用户消息：{message}\n"
                f"规则初判：{json.dumps(rule, ensure_ascii=False)}\n"
                f"黑板摘要：{json.dumps(latest_summary, ensure_ascii=False)}"
            )
        ),
    ]
    completion = await complete_llm(
        prompt,
        temperature=0.0,
        max_tokens=500,
        model_config=model_config,
    )
    if completion.fallback:
        trace.add(
            "route_agent.llm_fallback",
            "模型路由失败，回退规则",
            level="warn",
            detail=_llm_trace_detail(
                agent="route_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="model_call_failed",
            ),
            duration_ms=completion.latency_ms,
        )
        return {**rule, "source": "rules_fallback"}, completion
    _record_price_model_call(user_id, trace_id, "route", completion)
    payload = _extract_json_object(completion.content)
    if not payload or payload.get("action") not in allowed:
        trace.add(
            "route_agent.llm_fallback",
            "模型返回非法路由，回退规则",
            level="warn",
            detail=_llm_trace_detail(
                agent="route_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="invalid_route_json",
            ),
            duration_ms=completion.latency_ms,
        )
        return {**rule, "source": "rules_fallback"}, completion

    guarded_rules = {"price_history", "history_memory", "audit"}
    action = (
        rule["action"]
        if rule.get("action") in guarded_rules
        else str(payload["action"])
    )
    keyword = _clean_model_text(payload.get("keyword"), 40)
    if not keyword:
        keyword = str(rule.get("keyword") or _extract_keyword(message) or "")
    raw_filters = payload.get("filters")
    model_filters = raw_filters if isinstance(raw_filters, dict) else {}
    rule_filters = rule.get("filters") or {}
    filters: dict[str, Any] = {}
    for key in ("priceMin", "priceMax", "scoreMin", "salesMin"):
        rule_value = rule_filters.get(key)
        filters[key] = (
            rule_value
            if rule_value is not None
            else _optional_number(model_filters.get(key))
        )
    if (
        filters.get("priceMin") is not None
        and filters.get("priceMax") is not None
        and filters["priceMin"] > filters["priceMax"]
    ):
        filters["priceMin"], filters["priceMax"] = (
            filters["priceMax"],
            filters["priceMin"],
        )
    decision = {
        **rule,
        "action": action,
        "keyword": keyword,
        "filters": filters,
        "reason": f"模型路由：{str(payload.get('reason') or '')[:160]}",
        "source": "llm",
    }
    trace.add(
        "route_agent.llm_call",
        f"模型选择 {action}",
        detail={
            **_llm_trace_detail(
                agent="route_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="accepted",
                parsed={
                    "action": action,
                    "keyword": keyword,
                    "filters": filters,
                },
            ),
            "action": action,
            "keyword": keyword,
            "filters": filters,
            "used_model": True,
        },
        duration_ms=completion.latency_ms,
    )
    return decision, completion


def _completed_agents(state: PriceGraphState) -> list[str]:
    return [
        str(item.get("agent") or "")
        for item in state.get("execution_history") or []
    ]


def _rule_main_decision(state: PriceGraphState) -> dict[str, Any]:
    message = state["message"]
    latest = state.get("latest")
    history = list(state.get("execution_history") or [])
    completed = _completed_agents(state)
    iteration = int(state.get("main_iteration") or 0)
    if iteration >= 8:
        return {
            "next": "finalize",
            "keyword": None,
            "filters": {},
            "reason": "达到主 Agent 最大循环次数，输出当前结果",
            "source": "rules",
        }
    if _has_write_intent(message) and "human_approval_agent" not in completed:
        return {
            "next": "human_approval_agent",
            "keyword": None,
            "filters": {},
            "reason": "写操作必须人工确认",
            "source": "rules",
        }
    if history and state.get("status") in {"clarify", "error"}:
        return {
            "next": "finalize",
            "keyword": None,
            "filters": {},
            "reason": "子 Agent 需要补充信息，结束本轮",
            "source": "rules",
        }
    rule = _route_decision(message, latest)
    action = rule["action"]
    if not history:
        mapping = {
            "audit": "human_approval_agent",
            "compare": "compare_agent",
            "compare_with_report": "compare_agent",
            "query": "query_agent",
            "query_with_report": "query_agent",
            "price_history": "price_history_agent",
            "history_memory": "history_memory_agent",
            "report": "report_agent",
            "clarify_report": "clarify",
            "chat": "chat_agent",
        }
        next_agent = mapping.get(action, "compare_agent")
        return {
            "next": next_agent,
            "keyword": str(rule.get("keyword") or ""),
            "filters": rule.get("filters") or {},
            "reason": rule.get("reason") or "规则选择子 Agent",
            "source": "rules",
        }
    if "human_approval_agent" in completed:
        next_agent = "finalize"
    elif "report_agent" in completed:
        next_agent = "finalize"
    elif any(
        agent in completed
        for agent in ("price_history_agent", "history_memory_agent")
    ):
        next_agent = "finalize"
    elif state.get("data") and action in {
        "compare_with_report",
        "query_with_report",
    } and "report_agent" not in completed:
        next_agent = "report_agent"
    else:
        next_agent = "finalize"
    return {
        "next": next_agent,
        "keyword": str(rule.get("keyword") or ""),
        "filters": rule.get("filters") or {},
        "reason": "子 Agent 已返回，主 Agent 判断下一步",
        "source": "rules",
    }


async def _llm_main_decision(
    *,
    user_id: str,
    trace_id: str,
    state: PriceGraphState,
    model_config: dict[str, Any] | None,
) -> tuple[dict[str, Any], Any]:
    rule_decision = _rule_main_decision(state)
    if not model_connection(model_config):
        return rule_decision, None
    trace = PriceTrace(user_id, trace_id)
    iteration = int(state.get("main_iteration") or 0) + 1
    history = list(state.get("execution_history") or [])
    latest = state.get("latest")
    data = state.get("data")
    completed = _completed_agents(state)
    trace.add(
        "main_agent.llm_start",
        f"主 Agent 第 {iteration} 轮判断下一步",
        detail={
            "agent": "main_agent",
            "iteration": iteration,
            "completedAgents": completed,
        },
    )
    latest_summary = (
        {
            "title": latest.get("title"),
            "kind": latest.get("kind"),
            "rowCount": len(latest.get("rows") or []),
            "freshness": latest.get("freshness"),
        }
        if latest
        else None
    )
    current_data_summary = (
        {
            "title": data.get("title"),
            "kind": data.get("kind"),
            "rowCount": len(data.get("rows") or []),
        }
        if data
        else None
    )
    recent_dialog = [
        {
            "role": str(item.get("role") or ""),
            "content": str(item.get("content") or "")[:500],
        }
        for item in list(state.get("history") or [])[-8:]
    ]
    allowed_next = [
        "compare_agent",
        "query_agent",
        "price_history_agent",
        "history_memory_agent",
        "report_agent",
        "chat_agent",
        "human_approval_agent",
        "clarify",
        "finalize",
    ]
    prompt = [
        SystemMessage(
            content=(
                "你是比价多 Agent 的主 Agent（Supervisor）。"
                "你负责接收输入、根据意图选择子 Agent，并在子 Agent 返回后根据执行历史和当前结果"
                "决定继续调用子 Agent 还是 finalize。只输出一个 JSON 对象。"
                f"next 仅允许：{allowed_next}。"
                "业务流程：比较请求可先 compare_agent，再 report_agent；"
                "查库+报告先 query_agent，再 report_agent；"
                "报告请求调用 report_agent；写操作必须调用 human_approval_agent；"
                "没有比价、查库、报告或历史诉求时调用 chat_agent；"
                "同一子 Agent 不重复调用；完成后必须 finalize。"
                "价格变化用 price_history_agent，历史回忆用 history_memory_agent。"
                '格式：{"next":"report_agent","keyword":"袜子",'
                '"filters":{"priceMin":null,"priceMax":null,"scoreMin":null,"salesMin":null},'
                '"reason":"已有查询结果，用户要求报告"}'
            )
        ),
        HumanMessage(
            content=(
                f"用户输入：{state['message']}\n"
                f"最近对话：{json.dumps(recent_dialog, ensure_ascii=False)}\n"
                f"规则建议：{json.dumps(rule_decision, ensure_ascii=False)}\n"
                f"黑板摘要：{json.dumps(latest_summary, ensure_ascii=False)}\n"
                f"当前执行结果：{json.dumps(current_data_summary, ensure_ascii=False)}\n"
                f"执行历史：{json.dumps(history, ensure_ascii=False)}\n"
                f"已完成 Agent：{json.dumps(completed, ensure_ascii=False)}"
            )
        ),
    ]
    completion = await complete_llm(
        prompt,
        temperature=0.0,
        max_tokens=600,
        model_config=model_config,
    )
    if completion.fallback:
        trace.add(
            "main_agent.llm_fallback",
            "主 Agent 模型调用失败，回退规则调度",
            level="warn",
            detail=_llm_trace_detail(
                agent="main_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="model_call_failed",
            ),
            duration_ms=completion.latency_ms,
        )
        return {**rule_decision, "source": "rules_fallback"}, completion
    _record_price_model_call(user_id, trace_id, "main", completion)
    payload = _extract_json_object(completion.content)
    if not payload:
        trace.add(
            "main_agent.llm_fallback",
            "主 Agent 返回非法 JSON，回退规则调度",
            level="warn",
            detail=_llm_trace_detail(
                agent="main_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="invalid_json",
            ),
            duration_ms=completion.latency_ms,
        )
        return {**rule_decision, "source": "rules_fallback"}, completion
    try:
        decision = MainAgentDecision.model_validate(payload)
    except ValidationError:
        trace.add(
            "main_agent.llm_fallback",
            "主 Agent 决策未通过 Pydantic 校验，回退规则调度",
            level="warn",
            detail=_llm_trace_detail(
                agent="main_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="pydantic_failed",
                parsed=payload,
            ),
            duration_ms=completion.latency_ms,
        )
        return {**rule_decision, "source": "rules_fallback"}, completion

    next_agent = decision.next
    validation = "pydantic_passed"
    if (
        _has_write_intent(state["message"])
        and "human_approval_agent" not in completed
    ):
        next_agent = "human_approval_agent"
        validation = "forced_human_approval"
    elif (
        "human_approval_agent" in completed
        or "report_agent" in completed
        or "price_history_agent" in completed
        or "history_memory_agent" in completed
    ):
        next_agent = "finalize"
        validation = "guard_cycle_complete"
    elif rule_decision["next"] == "report_agent" and next_agent != "report_agent":
        next_agent = "report_agent"
        validation = "guard_report_required"
    elif rule_decision["next"] == "chat_agent" and next_agent != "chat_agent":
        next_agent = "chat_agent"
        validation = "guard_chat_fallback"
    elif rule_decision["next"] == "finalize":
        next_agent = "finalize"
        validation = "guard_cycle_complete"
    elif next_agent in completed and next_agent not in {"finalize", "clarify"}:
        next_agent = rule_decision["next"]
        validation = "guard_avoid_repeat"
    elif (
        not history
        and next_agent in {"finalize", "clarify"}
        and rule_decision["next"] not in {"finalize", "clarify"}
    ):
        next_agent = rule_decision["next"]
        validation = "guard_prevent_early_finish"
    elif iteration >= 8:
        next_agent = "finalize"
        validation = "max_iterations"

    keyword = decision.keyword or str(rule_decision.get("keyword") or "")
    filters = decision.filters.model_dump()
    runtime_decision = {
        "next": next_agent,
        "keyword": keyword,
        "filters": filters,
        "reason": decision.reason or rule_decision.get("reason", ""),
        "source": "llm",
    }
    trace.add(
        "main_agent.llm_call",
        f"主 Agent 第 {iteration} 轮选择 {next_agent}",
        detail={
            **_llm_trace_detail(
                agent="main_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation=validation,
                parsed=decision.model_dump(),
            ),
            "iteration": iteration,
            "selectedAgent": next_agent,
        },
        duration_ms=completion.latency_ms,
    )
    return runtime_decision, completion


def _validate_model_query_plan(
    payload: dict[str, Any],
    message: str,
) -> dict[str, Any] | None:
    try:
        model = ModelQueryPlan.model_validate(payload)
    except ValidationError:
        return None
    if _is_count_query(message) and model.queryMode != "count":
        return None
    missing: list[str] = []
    if "或" in message or "或者" in message:
        missing.append("请说明多个平台或条件是要同时满足还是任一满足")
    if not model.platform:
        missing.append("要查询哪个平台：淘宝、拼多多还是京东？")
    effective_keyword = None if model.recordId is not None else model.keyword
    if (
        model.queryMode == "list"
        and not effective_keyword
        and model.recordId is None
    ):
        missing.append("要查询什么商品？")
    if model.needClarify and model.clarifyQuestion:
        missing = [model.clarifyQuestion.strip()]
    return {
        "platforms": [model.platform] if model.platform else [],
        "recordId": model.recordId,
        "keyword": effective_keyword or "",
        "queryMode": model.queryMode,
        "expectedCount": model.expectedCount,
        "priceMin": model.priceMin,
        "priceMax": model.priceMax,
        "priceMinExclusive": model.priceMinExclusive,
        "priceMaxExclusive": model.priceMaxExclusive,
        "scoreMin": model.scoreMin,
        "scoreExclusive": model.scoreExclusive,
        "salesMin": model.salesMin,
        "sort": model.sort,
        "limit": model.limit,
        "hours": model.hours,
        "missing": missing,
    }


async def _query_plan_with_model(
    *,
    user_id: str,
    trace: PriceTrace,
    text: str,
    model_config: dict[str, Any] | None,
) -> tuple[dict[str, Any], Any]:
    rule_plan = parse_query_plan(text)
    if not model_connection(model_config):
        return {**rule_plan, "source": "rules"}, None
    trace.add("query_agent.llm_start", "查库 Agent 请求模型解析自然语言条件")
    prompt = [
        SystemMessage(
            content=(
                "你是查库 Agent 的条件解析器。只输出 JSON，不生成 SQL。"
                "平台仅允许 taobao/pdd/jd 或 null；"
                "sort 仅允许 price_asc/price_desc/score_desc/sales_desc/latest/null；"
                "limit 最大 200；条件之间只支持 AND。"
                "若用户提到多个平台或“或”，必须返回 needClarify=true。"
                "询问有多少条/多少商品/有 N 条吗时，queryMode 必须是 count，"
                "有明确验证数字时填入 expectedCount；count 模式 keyword 可为 null。"
                "按记录 ID 查询时填写 recordId，此时 keyword 可为 null。"
                "JSON 字段：platform, recordId, keyword, queryMode, expectedCount, "
                "priceMin, priceMax, priceMinExclusive, priceMaxExclusive, scoreMin, "
                "scoreExclusive, salesMin, sort, limit, hours, needClarify, clarifyQuestion。"
            )
        ),
        HumanMessage(
            content=(
                f"用户原话：{text}\n"
                f"规则解析：{json.dumps(rule_plan, ensure_ascii=False)}"
            )
        ),
    ]
    completion = await complete_llm(
        prompt,
        temperature=0.0,
        max_tokens=500,
        model_config=model_config,
    )
    if completion.fallback:
        trace.add(
            "query_agent.llm_fallback",
            "模型条件解析失败，回退规则",
            level="warn",
            detail=_llm_trace_detail(
                agent="query_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="model_call_failed",
            ),
            duration_ms=completion.latency_ms,
        )
        return {**rule_plan, "source": "rules_fallback"}, completion
    _record_price_model_call(user_id, trace.trace_id, "query-plan", completion)
    payload = _extract_json_object(completion.content)
    if not payload:
        trace.add(
            "query_agent.llm_fallback",
            "模型返回非法 JSON，回退规则",
            level="warn",
            detail=_llm_trace_detail(
                agent="query_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="invalid_json",
            ),
            duration_ms=completion.latency_ms,
        )
        return {**rule_plan, "source": "rules_fallback"}, completion
    plan = _validate_model_query_plan(payload, text)
    if plan is None:
        trace.add(
            "query_agent.llm_fallback",
            "模型条件未通过 Pydantic 校验，回退规则",
            level="warn",
            detail=_llm_trace_detail(
                agent="query_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="pydantic_failed",
                parsed=payload,
            ),
            duration_ms=completion.latency_ms,
        )
        return {**rule_plan, "source": "rules_fallback"}, completion
    plan["source"] = "llm"
    trace.add(
        "query_agent.llm_call",
        "模型解析为结构化查询条件",
        detail={
            **_llm_trace_detail(
                agent="query_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="pydantic_passed",
                parsed=plan,
            ),
            "platforms": plan["platforms"],
            "keyword": plan["keyword"],
            "priceMin": plan["priceMin"],
            "priceMax": plan["priceMax"],
            "scoreMin": plan["scoreMin"],
            "sort": plan["sort"],
            "limit": plan["limit"],
            "missing": plan["missing"],
        },
        duration_ms=completion.latency_ms,
    )
    return plan, completion


_REPORT_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])-?\d+(?:\.\d+)?%?")


async def _polish_report_with_model(
    *,
    template: str,
    data: dict[str, Any],
    user_id: str,
    trace: PriceTrace,
    model_config: dict[str, Any] | None,
) -> str:
    if not model_connection(model_config):
        return template
    trace.add("report_agent.llm_start", "报告 Agent 请求模型润色报告")
    prompt = [
        SystemMessage(
            content=(
                "你是报告 Agent 的表达润色器。必须保留四个二级标题："
                "## 结论、## 对比、## 建议、## 风险。"
                "只能润色语言，严禁新增、删除或修改任何数字，"
                "所有数字必须原样来自给定模板和事实数据；不得编造结论。"
                "只输出最终 Markdown 报告。"
            )
        ),
        HumanMessage(
            content=(
                f"事实数据：{json.dumps(data.get('facts') or {}, ensure_ascii=False)}\n\n"
                f"待润色报告：\n{template}"
            )
        ),
    ]
    completion = await complete_llm(
        prompt,
        temperature=0.1,
        max_tokens=1400,
        model_config=model_config,
    )
    if completion.fallback:
        trace.add(
            "report_agent.llm_fallback",
            "模型润色失败，保留模板报告",
            level="warn",
            detail=_llm_trace_detail(
                agent="report_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="model_call_failed",
            ),
            duration_ms=completion.latency_ms,
        )
        return template
    _record_price_model_call(user_id, trace.trace_id, "report-polish", completion)
    polished = completion.content.strip()
    headings = ("## 结论", "## 对比", "## 建议", "## 风险")
    if len(polished) < 80 or any(heading not in polished for heading in headings):
        trace.add(
            "report_agent.llm_fallback",
            "模型输出缺少固定结构，保留模板报告",
            level="warn",
            detail=_llm_trace_detail(
                agent="report_agent",
                messages=prompt,
                completion=completion,
                model_config=model_config,
                validation="headings_failed",
            ),
            duration_ms=completion.latency_ms,
        )
        return template
    template_numbers = set(_REPORT_NUMBER_PATTERN.findall(template))
    polished_numbers = set(_REPORT_NUMBER_PATTERN.findall(polished))
    if not polished_numbers.issubset(template_numbers):
        trace.add(
            "report_agent.llm_fallback",
            "模型润色引入模板外数字，已回退模板",
            level="warn",
            detail={
                **_llm_trace_detail(
                    agent="report_agent",
                    messages=prompt,
                    completion=completion,
                    model_config=model_config,
                    validation="numbers_failed",
                ),
                "unexpectedNumbers": sorted(polished_numbers - template_numbers),
            },
            duration_ms=completion.latency_ms,
        )
        return template
    trace.add(
        "report_agent.llm_call",
        "模型完成报告润色且数字校验通过",
        detail=_llm_trace_detail(
            agent="report_agent",
            messages=prompt,
            completion=completion,
            model_config=model_config,
            validation="numbers_passed",
        ),
        duration_ms=completion.latency_ms,
    )
    return polished


def _state_trace(state: PriceGraphState) -> PriceTrace:
    return PriceTrace(state["user_id"], state["trace_id"])


def _append_execution(
    state: PriceGraphState,
    agent: str,
    status: str,
    summary: str,
) -> list[dict[str, Any]]:
    return [
        *list(state.get("execution_history") or []),
        {
            "agent": agent,
            "status": status,
            "summary": summary[:300],
        },
    ]


async def _main_agent_node(state: PriceGraphState) -> dict[str, Any]:
    trace = _state_trace(state)
    latest = state.get("latest")
    if latest is None and not state.get("execution_history"):
        latest = read_blackboard(state["user_id"], state["session_key"])
    decision_state: PriceGraphState = {**state, "latest": latest}
    decision, _completion = await _llm_main_decision(
        user_id=state["user_id"],
        trace_id=state["trace_id"],
        state=decision_state,
        model_config=state.get("model_config"),
    )
    iteration = int(state.get("main_iteration") or 0) + 1
    trace.add(
        "main_agent.decision",
        f"主 Agent 第 {iteration} 轮选择 {decision['next']}",
        detail={
            **decision,
            "selectedAgent": decision["next"],
            "iteration": iteration,
            "completedAgents": _completed_agents(state),
        },
    )
    return {
        "latest": latest,
        "active_task": decision,
        "next_agent": str(decision["next"]),
        "main_iteration": iteration,
    }


async def _audit_node(state: PriceGraphState) -> dict[str, Any]:
    trace = _state_trace(state)
    result = _create_audit_task(state["user_id"], state["message"], trace)
    history = _append_execution(
        state,
        "human_approval_agent",
        "ok" if result else "clarify",
        (result or {}).get("message", "等待人工确认"),
    )
    if result is None:
        return {
            "status": "clarify",
            "which_agent": "human_approval",
            "message_text": "没有识别到可执行的写操作。",
            "execution_history": history,
        }
    if result.get("status") == "clarify":
        return {
            "status": "clarify",
            "which_agent": "human_approval",
            "message_text": result["message"],
            "execution_history": history,
        }
    return {
        "status": "awaiting_human_approval",
        "which_agent": "human_approval",
        "data": result.get("task"),
        "message_text": result["message"],
        "execution_history": history,
    }


async def _compare_node(state: PriceGraphState) -> dict[str, Any]:
    trace = _state_trace(state)
    decision = state.get("active_task") or {}
    keyword = str(decision.get("keyword") or _extract_keyword(state["message"]) or "")
    if not keyword:
        trace.add(
            "compare_agent.run",
            "比价 Agent 需要商品关键词",
            detail={"status": "clarify", "keyword": ""},
            level="warn",
        )
        return {
            "status": "clarify",
            "which_agent": "compare",
            "message_text": "要比较什么商品？请告诉我商品名称。",
            "execution_history": _append_execution(
                state,
                "compare_agent",
                "clarify",
                "缺少比较商品",
            ),
        }
    data = await compare_agent(
        state["user_id"],
        keyword,
        top_k=10,
        filters=decision.get("filters") or {},
        trace=trace,
    )
    write_blackboard(state["user_id"], state["session_key"], data)
    trace.add(
        "compare_agent.run",
        f"比价 Agent 完成 {keyword} 三平台检索",
        detail={
            "keyword": keyword,
            "filters": decision.get("filters") or {},
            "platformCounts": {
                platform: len(rows)
                for platform, rows in (data.get("groups") or {}).items()
            },
            "rowCount": len(data.get("rows") or []),
            "errors": data.get("errors") or [],
            "elapsedMs": data.get("elapsed"),
            "status": "ok",
        },
        duration_ms=data.get("elapsed"),
    )
    return {
        "data": data,
        "data_text": data.get("dataText", ""),
        "status": "ok",
        "which_agent": "compare",
        "execution_history": _append_execution(
            state,
            "compare_agent",
            "ok",
            f"完成 {keyword} 三平台比价，共 {len(data.get('rows') or [])} 条",
        ),
    }


async def _query_node(state: PriceGraphState) -> dict[str, Any]:
    trace = _state_trace(state)
    result = await query_agent(
        state["user_id"],
        state["message"],
        trace=trace,
        model_config=state.get("model_config"),
    )
    if result["status"] == "clarify":
        trace.add(
            "query_agent.run",
            "查库 Agent 需要补充条件",
            detail={
                "status": "clarify",
                "message": result["message"],
            },
            level="warn",
        )
        return {
            "status": "clarify",
            "which_agent": "query",
            "message_text": result["message"],
            "execution_history": _append_execution(
                state,
                "query_agent",
                "clarify",
                result["message"],
            ),
        }
    data = result.get("data")
    if data:
        write_blackboard(state["user_id"], state["session_key"], data)
    trace.add(
        "query_agent.run",
        (
            f"查库 Agent 统计到 {data.get('count')} 条商品数据"
            if (data or {}).get("rowType") == "count"
            else f"查库 Agent 返回 {len((data or {}).get('rows') or [])} 条"
        ),
        detail={
            "status": result["status"],
            "rowCount": len((data or {}).get("rows") or []),
            "queryMode": (data or {}).get("queryMode", "list"),
            "count": (data or {}).get("count"),
            "answer": (data or {}).get("answerText"),
            "sql": (data or {}).get("sql"),
            "title": (data or {}).get("title"),
            "elapsedMs": (data or {}).get("elapsed"),
        },
        duration_ms=(data or {}).get("elapsed"),
    )
    return {
        "status": result["status"],
        "which_agent": "query",
        "data": data,
        "data_text": (data or {}).get("dataText", ""),
        "message_text": result.get("message", ""),
        "execution_history": _append_execution(
            state,
            "query_agent",
            result["status"],
            f"查库返回 {len((data or {}).get('rows') or [])} 条",
        ),
    }


async def _price_history_node(state: PriceGraphState) -> dict[str, Any]:
    trace = _state_trace(state)
    result = query_price_changes(state["user_id"], state["message"], trace=trace)
    if result.get("data"):
        write_blackboard(state["user_id"], state["session_key"], result["data"])
    trace.add(
        "query_agent.run",
        f"查库 Agent 价格历史返回 {len((result.get('data') or {}).get('rows') or [])} 条",
        detail={
            "path": "price_history",
            "status": result["status"],
            "rowCount": len((result.get("data") or {}).get("rows") or []),
        },
    )
    return {
        "status": result["status"],
        "which_agent": "query",
        "data": result.get("data"),
        "data_text": (result.get("data") or {}).get("dataText", ""),
        "message_text": result.get("message", ""),
        "execution_history": _append_execution(
            state,
            "price_history_agent",
            result["status"],
            f"价格历史返回 {len((result.get('data') or {}).get('rows') or [])} 条",
        ),
    }


async def _history_memory_node(state: PriceGraphState) -> dict[str, Any]:
    trace = _state_trace(state)
    result = query_memory(state["user_id"], state["message"], trace=trace)
    if result.get("data"):
        write_blackboard(state["user_id"], state["session_key"], result["data"])
    trace.add(
        "query_agent.run",
        f"查库 Agent 历史商品返回 {len((result.get('data') or {}).get('rows') or [])} 条",
        detail={
            "path": "history_memory",
            "status": result["status"],
            "rowCount": len((result.get("data") or {}).get("rows") or []),
        },
    )
    return {
        "status": result["status"],
        "which_agent": "query",
        "data": result.get("data"),
        "data_text": (result.get("data") or {}).get("dataText", ""),
        "message_text": result.get("message", ""),
        "execution_history": _append_execution(
            state,
            "history_memory_agent",
            result["status"],
            f"历史商品返回 {len((result.get('data') or {}).get('rows') or [])} 条",
        ),
    }


async def _report_node(state: PriceGraphState) -> dict[str, Any]:
    trace = _state_trace(state)
    data = state.get("data") or state.get("latest")
    if not data:
        trace.add(
            "report_agent.run",
            "报告 Agent 缺少可分析数据",
            detail={"status": "clarify"},
            level="warn",
        )
        return {
            "status": "clarify",
            "which_agent": "report",
            "message_text": "要分析什么商品？请先提供商品名，或先完成一次比价。",
            "execution_history": _append_execution(
                state,
                "report_agent",
                "clarify",
                "缺少可分析数据",
            ),
        }
    report_text = await report_agent(
        data,
        user_id=state["user_id"],
        trace=trace,
        model_config=state.get("model_config"),
    )
    trace.add(
        "report_agent.run",
        f"报告 Agent 生成《{data.get('title', '当前数据')}》四段报告",
        detail={
            "title": data.get("title"),
            "rowCount": len(_all_rows(data)),
            "report": report_text,
            "status": "ok",
        },
    )
    return {
        "data": data,
        "data_text": data.get("dataText", ""),
        "report_text": report_text,
        "which_agent": "report",
        "status": "ok",
        "execution_history": _append_execution(
            state,
            "report_agent",
            "ok",
            f"生成 {data.get('title', '当前数据')} 四段报告",
        ),
    }


def _fallback_chat_answer(message: str) -> str:
    if any(term in message for term in ("能做什么", "怎么用", "功能", "帮助")):
        return (
            "我可以帮你比较淘宝、拼多多、京东商品价格，按条件查询当前账号的商品数据库，"
            "查询价格历史，或对已有数据生成四段分析报告。你也可以直接和我闲聊。"
        )
    return (
        "你好，我是比价助手的聊天 Agent。你可以让我比较商品、查询数据库、查看价格变化或生成报告；"
        "如果只是普通问题，也可以直接和我聊。"
    )


async def _chat_agent_node(state: PriceGraphState) -> dict[str, Any]:
    trace = _state_trace(state)
    conversation = list(state.get("history") or [])[-8:]
    prompt = [
        SystemMessage(
            content=(
                "你是 MyAgentMind 比价多 Agent 系统中的聊天 Agent。"
                "当用户没有比价、查库、价格历史或报告意图时，你负责自然对话和介绍系统能力。"
                "不要编造任何商品价格、销量、库存或平台数据；涉及这些内容时应提示主 Agent 调用对应数据 Agent。"
                "回答简洁、友好，并结合最近对话上下文。"
            )
        )
    ]
    for item in conversation:
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        if item.get("role") == "assistant":
            prompt.append(AIMessage(content=content))
        else:
            prompt.append(HumanMessage(content=content))
    prompt.append(HumanMessage(content=state["message"]))
    used_model = False
    answer = _fallback_chat_answer(state["message"])
    if model_connection(state.get("model_config")):
        completion = await complete_llm(
            prompt,
            temperature=0.4,
            max_tokens=800,
            model_config=state.get("model_config"),
        )
        _record_price_model_call(
            state["user_id"],
            state["trace_id"],
            "chat",
            completion,
        )
        if not completion.fallback and completion.content.strip():
            answer = completion.content.strip()
            used_model = True
            trace.add(
                "chat_agent.llm_call",
                "聊天 Agent 调用模型生成回复",
                detail=_llm_trace_detail(
                    agent="chat_agent",
                    messages=prompt,
                    completion=completion,
                    model_config=state.get("model_config"),
                    validation="accepted",
                ),
                duration_ms=completion.latency_ms,
            )
        else:
            trace.add(
                "chat_agent.llm_fallback",
                "聊天 Agent 模型不可用，使用本地兜底",
                level="warn",
                detail=_llm_trace_detail(
                    agent="chat_agent",
                    messages=prompt,
                    completion=completion,
                    model_config=state.get("model_config"),
                    validation="model_call_failed",
                ),
                duration_ms=completion.latency_ms,
            )
    trace.add(
        "chat_agent.run",
        "聊天 Agent 生成通用回复",
        detail={
            "status": "ok",
            "answer": answer,
            "usedModel": used_model,
        },
    )
    return {
        "status": "ok",
        "which_agent": "chat",
        "message_text": answer,
        "execution_history": _append_execution(
            state,
            "chat_agent",
            "ok",
            "聊天 Agent 完成回复",
        ),
    }


async def _clarify_node(state: PriceGraphState) -> dict[str, Any]:
    return {
        "status": "clarify",
        "which_agent": "main_agent",
        "message_text": "要分析什么商品？请先提供商品名，或先完成一次比价。",
        "execution_history": _append_execution(
            state,
            "main_agent",
            "clarify",
            "缺少必要信息",
        ),
    }


def _aggregate_which_agent(state: PriceGraphState) -> str:
    completed = set(_completed_agents(state))
    if "human_approval_agent" in completed:
        return "human_approval"
    if "compare_agent" in completed and "report_agent" in completed:
        return "compare+report"
    if "query_agent" in completed and "report_agent" in completed:
        return "query+report"
    if "compare_agent" in completed:
        return "compare"
    if "query_agent" in completed or "price_history_agent" in completed or "history_memory_agent" in completed:
        return "query"
    if "report_agent" in completed:
        return "report"
    if "chat_agent" in completed:
        return "chat"
    return str(state.get("which_agent") or "main_agent")


async def _finalize_node(state: PriceGraphState) -> dict[str, Any]:
    trace = _state_trace(state)
    which_agent = _aggregate_which_agent(state)
    response = _response(
        status=state.get("status", "ok"),
        which_agent=which_agent,
        trace_id=state["trace_id"],
        data=state.get("data"),
        data_text=state.get("data_text", ""),
        report_text=state.get("report_text", ""),
        message=state.get("message_text", ""),
    )
    trace.add(
        "output.response",
        "主 Agent 完成循环并输出最终结果",
        detail={
            "iterations": state.get("main_iteration", 0),
            "completedAgents": _completed_agents(state),
            "which_agent": which_agent,
            "status": response["status"],
            "hasData": bool(response.get("data")),
            "hasReport": bool(response.get("report_text")),
        },
    )
    return {"response": response}


def _main_route(state: PriceGraphState) -> str:
    return str(state.get("next_agent") or "finalize")


def _build_price_graph():
    graph = StateGraph(PriceGraphState)
    graph.add_node("main_agent", _main_agent_node)
    graph.add_node("human_approval_agent", _audit_node)
    graph.add_node("compare_agent", _compare_node)
    graph.add_node("query_agent", _query_node)
    graph.add_node("price_history_agent", _price_history_node)
    graph.add_node("history_memory_agent", _history_memory_node)
    graph.add_node("report_agent", _report_node)
    graph.add_node("chat_agent", _chat_agent_node)
    graph.add_node("clarify", _clarify_node)
    graph.add_node("finalize", _finalize_node)
    graph.add_edge(START, "main_agent")
    graph.add_conditional_edges(
        "main_agent",
        _main_route,
        {
            "human_approval_agent": "human_approval_agent",
            "compare_agent": "compare_agent",
            "query_agent": "query_agent",
            "price_history_agent": "price_history_agent",
            "history_memory_agent": "history_memory_agent",
            "report_agent": "report_agent",
            "chat_agent": "chat_agent",
            "clarify": "clarify",
            "finalize": "finalize",
        },
    )
    for agent_node in (
        "human_approval_agent",
        "compare_agent",
        "query_agent",
        "price_history_agent",
        "history_memory_agent",
        "report_agent",
        "chat_agent",
    ):
        graph.add_edge(agent_node, "main_agent")
    graph.add_edge("clarify", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


price_agent_graph = _build_price_graph()


async def handle_chat(
    user_id: str,
    message: str,
    *,
    session_key: str = "default",
    model_config: dict[str, Any] | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict:
    trace_id = _trace_id()
    trace = PriceTrace(user_id, trace_id)
    trace.add(
        "http.request",
        message[:200],
        detail={"message": message, "framework": "langgraph"},
    )
    ensure_demo_catalog(user_id)
    state = await price_agent_graph.ainvoke(
        {
            "user_id": user_id,
            "session_key": session_key,
            "message": message,
            "history": history or [],
            "model_config": model_config or {},
            "trace_id": trace_id,
            "main_iteration": 0,
            "execution_history": [],
        },
        config={"recursion_limit": 40},
    )
    return state.get("response") or _response(
        status="error",
        which_agent="orchestrator",
        trace_id=trace_id,
        message="比价多 Agent 没有返回有效结果。",
    )


async def direct_compare(
    user_id: str,
    keyword: str,
    *,
    top_k: int = 10,
) -> dict:
    ensure_demo_catalog(user_id)
    trace = PriceTrace(user_id)
    trace.add("http.request", "直接调用比价 Agent")
    data = await compare_agent(user_id, keyword, top_k=top_k, trace=trace)
    write_blackboard(user_id, "direct", data)
    trace.add(
        "compare_agent.run",
        f"比价 Agent 直接返回 {len(data.get('rows') or [])} 条",
        detail={
            "keyword": keyword,
            "rowCount": len(data.get("rows") or []),
            "errors": data.get("errors") or [],
        },
    )
    return _response(
        status="ok",
        which_agent="compare",
        trace_id=trace.trace_id,
        data=data,
        data_text=data.get("dataText", ""),
    )


async def direct_query(
    user_id: str,
    text: str,
    *,
    model_config: dict[str, Any] | None = None,
) -> dict:
    ensure_demo_catalog(user_id)
    trace = PriceTrace(user_id)
    trace.add("http.request", "直接调用查库 Agent")
    result = await query_agent(
        user_id,
        text,
        trace=trace,
        model_config=model_config,
    )
    if result.get("data"):
        write_blackboard(user_id, "direct", result["data"])
    trace.add(
        "query_agent.run",
        (
            f"查库 Agent 直接统计到 {result['data'].get('count')} 条商品数据"
            if (result.get("data") or {}).get("rowType") == "count"
            else f"查库 Agent 直接返回 {len((result.get('data') or {}).get('rows') or [])} 条"
        ),
        detail={
            "status": result["status"],
            "rowCount": len((result.get("data") or {}).get("rows") or []),
            "queryMode": (result.get("data") or {}).get("queryMode", "list"),
            "count": (result.get("data") or {}).get("count"),
            "sql": (result.get("data") or {}).get("sql"),
        },
    )
    return _response(
        status=result["status"],
        which_agent="query",
        trace_id=trace.trace_id,
        data=result.get("data"),
        data_text=(result.get("data") or {}).get("dataText", ""),
        message=result.get("message", ""),
    )


async def direct_report(
    user_id: str,
    session_key: str = "direct",
    *,
    model_config: dict[str, Any] | None = None,
) -> dict:
    trace = PriceTrace(user_id)
    trace.add("http.request", "直接调用报告 Agent")
    latest = read_blackboard(user_id, session_key)
    report_text = await report_agent(
        latest,
        user_id=user_id,
        trace=trace,
        model_config=model_config,
    )
    trace.add(
        "report_agent.run",
        "报告 Agent 直接生成报告",
        detail={
            "report": report_text,
            "rowCount": len(_all_rows(latest)) if latest else 0,
        },
    )
    return _response(
        status="ok" if latest else "clarify",
        which_agent="report",
        trace_id=trace.trace_id,
        data=latest,
        data_text=(latest or {}).get("dataText", ""),
        report_text=report_text,
        message="" if latest else "当前会话还没有可分析的数据。",
    )


def get_trace(user_id: str, trace_id: str) -> dict | None:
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
    result = {
        "traceId": trace_id,
        "events": [
            {
                "id": row["id"],
                "stage": row["stage"],
                "level": row["level"],
                "message": row["message"],
                "detail": json.loads(row["detail"] or "{}"),
                "durationMs": row["duration_ms"],
                "createdAt": row["created_at"],
            }
            for row in rows
        ],
    }
    return sanitize_trace_value(result)


def list_recent_traces(user_id: str, limit: int = 30) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT t.trace_id, MIN(t.created_at) AS created_at,
                   COUNT(*) AS event_count,
                   (SELECT message FROM trace_log first
                    WHERE first.trace_id = t.trace_id AND first.user_id = ?
                    ORDER BY first.id ASC LIMIT 1) AS title
            FROM trace_log t
            WHERE t.user_id = ?
            GROUP BY t.trace_id
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (user_id, user_id, limit),
        ).fetchall()
    return [
        {
            "traceId": row["trace_id"],
            "title": row["title"] or "",
            "eventCount": row["event_count"],
            "createdAt": row["created_at"],
        }
        for row in rows
    ]


def list_audit_tasks(user_id: str) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM goods_audit_task
            WHERE op_user_id = ?
            ORDER BY created_at DESC
            LIMIT 50
            """,
            (user_id,),
        ).fetchall()
    return [_audit_task_dict(row) for row in rows]


def get_audit_task(user_id: str, task_id: int) -> dict | None:
    with connect() as connection:
        row = connection.execute(
            """
            SELECT * FROM goods_audit_task
            WHERE id = ? AND op_user_id = ?
            """,
            (task_id, user_id),
        ).fetchone()
    return _audit_task_dict(row) if row else None


def _audit_task_dict(row) -> dict:
    return {
        "id": row["id"],
        "traceId": row["trace_id"] if "trace_id" in row.keys() else "",
        "action": row["action"],
        "platform": row["platform"],
        "rawText": row["raw_text"],
        "operation": json.loads(row["op_json"] or "{}"),
        "previewSql": row["preview_sql"],
        "params": json.loads(row["params_json"] or "[]"),
        "status": row["status"],
        "auditorId": row["auditor_id"],
        "rejectReason": row["reject_reason"],
        "resultRows": row["result_rows"],
        "createdAt": row["created_at"],
        "decidedAt": row["decided_at"],
    }


def review_audit_task(
    user_id: str,
    task_id: int,
    *,
    decision: str,
    reason: str = "",
) -> dict | None:
    if decision not in {"approved", "rejected"}:
        raise ValueError("审批决定不合法")
    trace_id = ""
    trace_events: list[tuple[str, str, dict[str, Any], str]] = []
    with transaction() as connection:
        row = connection.execute(
            """
            SELECT * FROM goods_audit_task
            WHERE id = ? AND op_user_id = ?
            """,
            (task_id, user_id),
        ).fetchone()
        if not row:
            return None
        if row["status"] != "pending":
            raise ValueError("工单已经处理")
        trace_id = str(row["trace_id"] or _trace_id())
        now = _now_iso()
        if decision == "rejected":
            connection.execute(
                """
                UPDATE goods_audit_task
                SET status = 'rejected', auditor_id = ?, reject_reason = ?,
                    decided_at = ?
                WHERE id = ?
                """,
                (user_id, reason[:512], now, task_id),
            )
            connection.execute(
                """
                INSERT INTO op_log (
                    user_id, action, raw_text, sql_text, status, detail, created_at
                ) VALUES (?, ?, ?, ?, 'rejected', ?, ?)
                """,
                (
                    user_id,
                    row["action"],
                    row["raw_text"],
                    row["preview_sql"],
                    json.dumps({"taskId": task_id, "reason": reason}, ensure_ascii=False),
                    now,
                ),
            )
            updated = connection.execute(
                "SELECT * FROM goods_audit_task WHERE id = ?",
                (task_id,),
            ).fetchone()
            result = _audit_task_dict(updated)
            trace_events.append(
                (
                    "human_approval.rejected",
                    f"人工拒绝工单 #{task_id}",
                    {"taskId": task_id, "action": row["action"], "reason": reason},
                    "warn",
                )
            )
        else:
            task_platform = str(row["platform"])
            raw_operation = json.loads(row["op_json"] or "{}")
            legacy_update = (
                raw_operation.get("action") == "update"
                and "newPrice" in raw_operation
                and "rawText" in raw_operation
                and "oldPrice" in raw_operation
            )
            try:
                if legacy_update:
                    operation = _GOODS_OPERATION_ADAPTER.validate_python(
                        {
                            "action": "update",
                            "platform": task_platform,
                            "recordId": raw_operation["recordId"],
                            "newPrice": raw_operation["newPrice"],
                            "rawText": raw_operation["rawText"],
                        }
                    )
                else:
                    operation = _GOODS_OPERATION_ADAPTER.validate_python(
                        raw_operation
                    )
            except ValidationError as exc:
                raise ValueError("工单操作未通过 Pydantic 校验") from exc
            if (
                operation.platform is not None
                and task_platform not in {"all", operation.platform}
            ):
                raise ValueError("工单平台不一致")

            if isinstance(operation, UpdateGoodsOperation):
                assignments, value_params = _update_assignments(operation, now)
                if operation.recordId is not None:
                    if not operation.platform:
                        raise ValueError("按记录 ID 修改时必须指定平台")
                    table = _platform_catalog_table(operation.platform)
                    expected_sql = (
                        f"UPDATE {table} SET {', '.join(assignments)} "
                        "WHERE id = ? AND user_id = ?"
                    )
                    if row["preview_sql"] != expected_sql:
                        raise ValueError("预生成 SQL 未通过白名单校验")
                    target = connection.execute(
                        f"SELECT id, name, price, url FROM {table} "
                        "WHERE id = ? AND user_id = ?",
                        (operation.recordId, user_id),
                    ).fetchone()
                    if not target:
                        raise ValueError("目标商品不存在")
                    if operation.newPrice is not None:
                        old_price = round(float(target["price"]), 2)
                        new_price = round(operation.newPrice, 2)
                        if abs(old_price - new_price) >= 0.005:
                            connection.execute(
                                """
                                INSERT INTO goods_price_history (
                                    user_id, platform, url, name,
                                    old_price, new_price, fetched_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    user_id,
                                    operation.platform,
                                    target["url"],
                                    target["name"],
                                    old_price,
                                    new_price,
                                    now,
                                ),
                            )
                    cursor = connection.execute(
                        expected_sql,
                        [*value_params, operation.recordId, user_id],
                    )
                    affected_rows = cursor.rowcount
                else:
                    target_platforms = (
                        [operation.platform]
                        if operation.platform
                        else list(PLATFORMS)
                    )
                    statements: list[dict[str, Any]] = []
                    for target_platform in target_platforms:
                        target_table = _platform_catalog_table(target_platform)
                        where_sql, target_params = _bulk_update_where(
                            operation,
                            user_id,
                        )
                        expected_sql = (
                            f"UPDATE {target_table} SET {', '.join(assignments)} "
                            f"WHERE {where_sql}"
                        )
                        targets = connection.execute(
                            f"SELECT id, name, price, url FROM {target_table} "
                            f"WHERE {where_sql}",
                            target_params,
                        ).fetchall()
                        statements.append(
                            {
                                "platform": target_platform,
                                "sql": expected_sql,
                                "targetParams": target_params,
                                "targets": targets,
                            }
                        )
                    if row["preview_sql"] != "\n".join(
                        item["sql"] for item in statements
                    ):
                        raise ValueError("批量预生成 SQL 未通过白名单校验")
                    affected_rows = 0
                    for statement in statements:
                        if operation.newPrice is not None:
                            new_price = round(operation.newPrice, 2)
                            for target in statement["targets"]:
                                old_price = round(float(target["price"]), 2)
                                if abs(old_price - new_price) >= 0.005:
                                    connection.execute(
                                        """
                                        INSERT INTO goods_price_history (
                                            user_id, platform, url, name,
                                            old_price, new_price, fetched_at
                                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                                        """,
                                        (
                                            user_id,
                                            statement["platform"],
                                            target["url"],
                                            target["name"],
                                            old_price,
                                            new_price,
                                            now,
                                        ),
                                    )
                        cursor = connection.execute(
                            statement["sql"],
                            [*value_params, *statement["targetParams"]],
                        )
                        affected_rows += cursor.rowcount
                detail = {
                    "taskId": task_id,
                    "action": "update",
                    "rowCount": affected_rows,
                    "fields": [
                        key
                        for key in (
                            "newName",
                            "newPrice",
                            "newShopName",
                            "newSales",
                            "newScore",
                            "newUrl",
                            "newKeyword",
                        )
                        if getattr(operation, key) is not None
                    ],
                }
            elif isinstance(operation, DeleteGoodsOperation):
                if operation.recordId is not None:
                    if not operation.platform:
                        raise ValueError("按记录 ID 删除时必须指定平台")
                    table = _platform_catalog_table(operation.platform)
                    expected_sql = (
                        f"DELETE FROM {table} WHERE id = ? AND user_id = ?"
                    )
                    if row["preview_sql"] != expected_sql:
                        raise ValueError("预生成 SQL 未通过白名单校验")
                    cursor = connection.execute(
                        expected_sql,
                        (operation.recordId, user_id),
                    )
                    if cursor.rowcount == 0:
                        raise ValueError("目标商品不存在")
                    affected_rows = cursor.rowcount
                else:
                    target_platforms = (
                        [operation.platform]
                        if operation.platform
                        else list(PLATFORMS)
                    )
                    statements = []
                    for target_platform in target_platforms:
                        target_table = _platform_catalog_table(target_platform)
                        where_sql, target_params = _bulk_delete_where(
                            operation,
                            user_id,
                        )
                        statements.append(
                            {
                                "sql": (
                                    f"DELETE FROM {target_table} "
                                    f"WHERE {where_sql}"
                                ),
                                "targetParams": target_params,
                            }
                        )
                    if row["preview_sql"] != "\n".join(
                        item["sql"] for item in statements
                    ):
                        raise ValueError("批量预生成 SQL 未通过白名单校验")
                    affected_rows = 0
                    for statement in statements:
                        cursor = connection.execute(
                            statement["sql"],
                            statement["targetParams"],
                        )
                        affected_rows += cursor.rowcount
                    if affected_rows == 0:
                        raise ValueError("没有找到符合条件的商品记录")
                detail = {
                    "taskId": task_id,
                    "action": "delete",
                    "rowCount": affected_rows,
                }
            else:
                table = _platform_catalog_table(operation.platform)
                expected_sql = (
                    f"INSERT INTO {table} ("
                    "user_id, name, price, shop_name, sales, score, url, keyword, "
                    "fetched_at, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                )
                if row["preview_sql"] != expected_sql:
                    raise ValueError("预生成 SQL 未通过白名单校验")
                duplicate = connection.execute(
                    f"SELECT id FROM {table} WHERE user_id = ? AND url = ?",
                    (user_id, operation.url),
                ).fetchone()
                if duplicate:
                    raise ValueError("商品链接已存在，不能重复新增")
                cursor = connection.execute(
                    expected_sql,
                    (
                        user_id,
                        operation.name,
                        operation.price,
                        operation.shopName,
                        operation.sales,
                        operation.score,
                        operation.url,
                        "手工新增",
                        now,
                        now,
                    ),
                )
                detail = {
                    "taskId": task_id,
                    "action": "insert",
                    "rowCount": cursor.rowcount,
                    "recordId": cursor.lastrowid,
                }
                affected_rows = cursor.rowcount

            connection.execute(
                """
                UPDATE goods_audit_task
                SET status = 'approved', auditor_id = ?, result_rows = ?,
                    decided_at = ?
                WHERE id = ?
                """,
                (user_id, affected_rows, now, task_id),
            )
            connection.execute(
                """
                INSERT INTO op_log (
                    user_id, action, raw_text, sql_text, status, detail, created_at
                ) VALUES (?, ?, ?, ?, 'ok', ?, ?)
                """,
                (
                    user_id,
                    operation.action,
                    row["raw_text"],
                    row["preview_sql"],
                    json.dumps(detail, ensure_ascii=False),
                    now,
                ),
            )
            updated = connection.execute(
                "SELECT * FROM goods_audit_task WHERE id = ?",
                (task_id,),
            ).fetchone()
            result = _audit_task_dict(updated)
            trace_events.extend(
                [
                    (
                        "human_approval.approved",
                        f"人工确认通过工单 #{task_id}",
                        {"taskId": task_id, "action": operation.action},
                        "info",
                    ),
                    (
                        "human_approval.executed",
                        f"人工确认后执行 {operation.action}",
                        detail,
                        "info",
                    ),
                ]
            )
    trace = PriceTrace(user_id, trace_id)
    for stage, message, detail, level in trace_events:
        trace.add(stage, message, detail=detail, level=level)
    return result
