from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import statistics
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

from ..database import connect, transaction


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
                    json.dumps(detail or {}, ensure_ascii=False, default=str),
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
        "这些",
        "上面的",
        "刚才",
        "商品",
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
    stop_tokens = {"什么", "哪些", "怎么", "一下", "价格", "现在", "多少", "多少", "多少", "多少", "多少"}
    candidates = [token for token in tokens if token not in stop_tokens]
    return max(candidates, key=len) if candidates else ""


def _parse_constraints(text: str) -> dict[str, Any]:
    constraints: dict[str, Any] = {
        "priceMin": None,
        "priceMax": None,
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
            else:
                constraints["priceMin"] = number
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


def parse_query_plan(text: str) -> dict[str, Any]:
    platforms = _extract_platforms(text)
    constraints = _parse_constraints(text)
    keyword = _extract_keyword(text)
    missing: list[str] = []
    if len(platforms) > 1 or "或" in text or "或者" in text:
        missing.append("先确认要查询哪个平台，以及多个条件是同时满足还是任一满足")
    elif not platforms:
        missing.append("要查询哪个平台：淘宝、拼多多还是京东？")
    if not keyword:
        missing.append("要查询什么商品？")
    return {
        "platforms": platforms[:1],
        "keyword": keyword,
        **constraints,
        "missing": missing,
    }


def build_query_sql(plan: dict[str, Any], user_id: str) -> tuple[str, list[Any]]:
    if len(plan.get("platforms") or []) != 1:
        raise ValueError("缺少唯一平台")
    platform = plan["platforms"][0]
    table = _platform_catalog_table(platform)
    if table not in {f"{item}_goods" for item in PLATFORMS}:
        raise ValueError("表不在白名单内")
    columns = (
        "id, name, price, shop_name, sales, score, url, keyword, fetched_at"
    )
    for column in columns.replace(" ", "").split(","):
        if column not in GOODS_COLUMNS:
            raise ValueError("列不在白名单内")
    sql = f"SELECT {columns} FROM {table} WHERE user_id = ?"
    params: list[Any] = [user_id]
    if plan.get("keyword"):
        patterns = _keyword_patterns(str(plan["keyword"]))
        sql += " AND (" + " OR ".join("name LIKE ?" for _ in patterns) + " OR keyword = ?)"
        params.extend([*patterns, plan["keyword"]])
    if plan.get("priceMin") is not None:
        sql += " AND price >= ?"
        params.append(plan["priceMin"])
    if plan.get("priceMax") is not None:
        sql += " AND price <= ?"
        params.append(plan["priceMax"])
    if plan.get("scoreMin") is not None:
        operator = ">" if plan.get("scoreExclusive") else ">="
        sql += f" AND score {operator} ?"
        params.append(plan["scoreMin"])
    if plan.get("salesMin") is not None:
        sql += " AND sales >= ?"
        params.append(plan["salesMin"])
    if plan.get("hours"):
        sql += " AND fetched_at >= ?"
        params.append((_now() - timedelta(hours=int(plan["hours"]))).isoformat())
    order_map = {
        "price_asc": "price ASC",
        "price_desc": "price DESC",
        "score_desc": "score DESC",
        "sales_desc": "sales DESC",
        "latest": "fetched_at DESC",
    }
    order = order_map.get(str(plan.get("sort") or ""), "score DESC, sales DESC")
    sql += f" ORDER BY {order}, id DESC LIMIT ?"
    params.append(int(plan.get("limit") or 10))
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


def query_agent(
    user_id: str,
    text: str,
    *,
    trace: PriceTrace | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    trace = trace or PriceTrace(user_id)
    trace.add("nl2sql.parse", "解析自然语言查询条件", detail={"text": text})
    plan = parse_query_plan(text)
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
    elapsed = int((time.perf_counter() - started) * 1000)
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


def report_agent(
    data: dict | None,
    *,
    user_id: str,
    trace: PriceTrace | None = None,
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
        return _price_change_report(rows, trace, started)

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
    return report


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


def _detect_write_task(text: str) -> dict | None:
    platform = _extract_platforms(text)
    if len(platform) != 1:
        return None
    match = re.search(
        r"(?:把|将)?\s*(?:淘宝|天猫|拼多多|京东|pdd|taobao|jd)?\s*(?:id|ID)?\s*(\d+)\s*"
        r"(?:的)?价格\s*(?:改|设|调整)(?:成|为)?\s*(\d+(?:\.\d+)?)",
        text,
    )
    if not match:
        return None
    return {
        "platform": platform[0],
        "recordId": int(match.group(1)),
        "newPrice": round(float(match.group(2)), 2),
        "rawText": text,
    }


def _create_audit_task(
    user_id: str,
    message: str,
    trace: PriceTrace,
) -> dict | None:
    parsed = _detect_write_task(message)
    if not parsed:
        return None
    table = _platform_catalog_table(parsed["platform"])
    with connect() as connection:
        target = connection.execute(
            f"""
            SELECT id, name, price FROM {table}
            WHERE id = ? AND user_id = ?
            """,
            (parsed["recordId"], user_id),
        ).fetchone()
    if not target:
        return {
            "status": "clarify",
            "message": (
                f"没有找到平台 {PLATFORM_LABELS[parsed['platform']]} 的记录 "
                f"id={parsed['recordId']}。"
            ),
        }
    now = _now_iso()
    op_json = {
        **parsed,
        "oldPrice": round(float(target["price"]), 2),
        "name": target["name"],
    }
    preview_sql = (
        f"UPDATE {table} SET price = ?, updated_at = ? "
        "WHERE id = ? AND user_id = ?"
    )
    params = [
        parsed["newPrice"],
        now,
        parsed["recordId"],
        user_id,
    ]
    with transaction() as connection:
        cursor = connection.execute(
            """
            INSERT INTO goods_audit_task (
                op_user_id, action, platform, raw_text, op_json,
                preview_sql, params_json, status, created_at
            ) VALUES (?, 'update', ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (
                user_id,
                parsed["platform"],
                message,
                json.dumps(op_json, ensure_ascii=False),
                preview_sql,
                json.dumps(params, ensure_ascii=False),
                now,
            ),
        )
        task_id = int(cursor.lastrowid)
    trace.add(
        "audit.task_created",
        f"写操作转为待审工单 #{task_id}",
        detail={"taskId": task_id, "previewSql": preview_sql},
    )
    _log_operation(
        user_id,
        action="update",
        raw_text=message,
        sql_text=preview_sql,
        status="pending",
        detail={"taskId": task_id, "params": params},
    )
    return {
        "status": "pending_approval",
        "taskId": task_id,
        "message": f"已生成待审工单 #{task_id}，审核通过前不会修改数据。",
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
        term in message for term in ("这些", "上面的", "刚才", "这份", "当前数据", "已有数据")
    )
    price_change = bool(
        re.search(r"降了|涨了|便宜了多少|降价|涨价|价格变化|降了多少|涨了多少", message)
    )
    current_price = bool(
        re.search(r"现在多少钱|现价|现在卖多少|现在价格", message)
    )
    memory = bool(re.search(r"我以前|我之前|上次|之前买", message))
    buy = bool(re.search(r"我要买|想买|准备买|购买", message))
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
    return {
        "action": "compare_with_report" if report_requested else "compare",
        "reason": "默认走比价",
        "filters": _parse_constraints(message),
        "keyword": keyword,
    }


async def handle_chat(
    user_id: str,
    message: str,
    *,
    session_key: str = "default",
) -> dict:
    trace = PriceTrace(user_id)
    started = time.perf_counter()
    trace.add("http.request", message[:200], detail={"message": message})
    ensure_demo_catalog(user_id)
    audit = _create_audit_task(user_id, message, trace)
    if audit is not None:
        if audit.get("status") == "clarify":
            response = _response(
                status="clarify",
                which_agent="audit",
                trace_id=trace.trace_id,
                message=audit["message"],
            )
        else:
            response = _response(
                status="pending_approval",
                which_agent="audit",
                trace_id=trace.trace_id,
                data=audit.get("task"),
                message=audit["message"],
            )
        trace.add("http.response", "HTTP 响应完成", duration_ms=int((time.perf_counter() - started) * 1000))
        return response

    latest = read_blackboard(user_id, session_key)
    decision = _route_decision(message, latest)
    trace.add("route.decide", f"路由到 {decision['action']}", detail=decision)
    action = decision["action"]
    if action == "clarify_report":
        response = _response(
            status="clarify",
            which_agent="report",
            trace_id=trace.trace_id,
            message="要分析什么商品？请先提供商品名，或先完成一次比价。",
        )
    elif action == "report":
        report_text = report_agent(latest, user_id=user_id, trace=trace)
        response = _response(
            status="ok",
            which_agent="report",
            trace_id=trace.trace_id,
            data=latest,
            data_text=(latest or {}).get("dataText", ""),
            report_text=report_text,
        )
    elif action == "price_history":
        result = query_price_changes(user_id, message, trace=trace)
        if result.get("data"):
            write_blackboard(user_id, session_key, result["data"])
        response = _response(
            status=result["status"],
            which_agent="query",
            trace_id=trace.trace_id,
            data=result.get("data"),
            data_text=(result.get("data") or {}).get("dataText", ""),
            message=result.get("message", ""),
        )
    elif action == "history_memory":
        result = query_memory(user_id, message, trace=trace)
        if result.get("data"):
            write_blackboard(user_id, session_key, result["data"])
        response = _response(
            status=result["status"],
            which_agent="query",
            trace_id=trace.trace_id,
            data=result.get("data"),
            data_text=(result.get("data") or {}).get("dataText", ""),
            message=result.get("message", ""),
        )
    elif action in {"query", "query_with_report"}:
        result = query_agent(user_id, message, trace=trace)
        if result["status"] == "clarify":
            response = _response(
                status="clarify",
                which_agent="query",
                trace_id=trace.trace_id,
                message=result["message"],
            )
        else:
            data = result.get("data")
            if data:
                write_blackboard(user_id, session_key, data)
            report_text = ""
            if action == "query_with_report" and data:
                report_text = report_agent(data, user_id=user_id, trace=trace)
            response = _response(
                status=result["status"],
                which_agent="query+report" if report_text else "query",
                trace_id=trace.trace_id,
                data=data,
                data_text=(data or {}).get("dataText", ""),
                report_text=report_text,
                message=result.get("message", ""),
            )
    else:
        keyword = decision.get("keyword") or _extract_keyword(message)
        if not keyword:
            response = _response(
                status="clarify",
                which_agent="compare",
                trace_id=trace.trace_id,
                message="要比较什么商品？请告诉我商品名称。",
            )
        else:
            data = await compare_agent(
                user_id,
                keyword,
                top_k=10,
                filters=decision.get("filters") or {},
                trace=trace,
            )
            write_blackboard(user_id, session_key, data)
            report_text = ""
            if action == "compare_with_report":
                report_text = report_agent(data, user_id=user_id, trace=trace)
            response = _response(
                status="ok",
                which_agent="compare+report" if report_text else "compare",
                trace_id=trace.trace_id,
                data=data,
                data_text=data.get("dataText", ""),
                report_text=report_text,
            )
    trace.add("http.response", "HTTP 响应完成", duration_ms=int((time.perf_counter() - started) * 1000))
    return response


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
    return _response(
        status="ok",
        which_agent="compare",
        trace_id=trace.trace_id,
        data=data,
        data_text=data.get("dataText", ""),
    )


def direct_query(user_id: str, text: str) -> dict:
    ensure_demo_catalog(user_id)
    trace = PriceTrace(user_id)
    trace.add("http.request", "直接调用查库 Agent")
    result = query_agent(user_id, text, trace=trace)
    if result.get("data"):
        write_blackboard(user_id, "direct", result["data"])
    return _response(
        status=result["status"],
        which_agent="query",
        trace_id=trace.trace_id,
        data=result.get("data"),
        data_text=(result.get("data") or {}).get("dataText", ""),
        message=result.get("message", ""),
    )


def direct_report(user_id: str, session_key: str = "direct") -> dict:
    trace = PriceTrace(user_id)
    trace.add("http.request", "直接调用报告 Agent")
    latest = read_blackboard(user_id, session_key)
    report_text = report_agent(latest, user_id=user_id, trace=trace)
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
    return {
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
                    "update",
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
            return _audit_task_dict(updated)

        platform = str(row["platform"])
        table = _platform_catalog_table(platform)
        params = json.loads(row["params_json"])
        if row["preview_sql"] != (
            f"UPDATE {table} SET price = ?, updated_at = ? "
            "WHERE id = ? AND user_id = ?"
        ):
            raise ValueError("预生成 SQL 未通过白名单校验")
        if str(params[-1]) != str(user_id):
            raise ValueError("工单账号参数不匹配")
        record_id = int(params[2])
        new_price = round(float(params[0]), 2)
        target = connection.execute(
            f"SELECT id, name, price, url FROM {table} WHERE id = ? AND user_id = ?",
            (record_id, user_id),
        ).fetchone()
        if not target:
            raise ValueError("目标商品不存在")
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
                    platform,
                    target["url"],
                    target["name"],
                    old_price,
                    new_price,
                    now,
                ),
            )
        cursor = connection.execute(
            f"""
            UPDATE {table}
            SET price = ?, updated_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (new_price, now, record_id, user_id),
        )
        connection.execute(
            """
            UPDATE goods_audit_task
            SET status = 'approved', auditor_id = ?, result_rows = ?,
                decided_at = ?
            WHERE id = ?
            """,
            (user_id, cursor.rowcount, now, task_id),
        )
        connection.execute(
            """
            INSERT INTO op_log (
                user_id, action, raw_text, sql_text, status, detail, created_at
            ) VALUES (?, 'update', ?, ?, 'ok', ?, ?)
            """,
            (
                user_id,
                row["raw_text"],
                row["preview_sql"],
                json.dumps(
                    {"taskId": task_id, "rowCount": cursor.rowcount, "newPrice": new_price},
                    ensure_ascii=False,
                ),
                now,
            ),
        )
        updated = connection.execute(
            "SELECT * FROM goods_audit_task WHERE id = ?",
            (task_id,),
        ).fetchone()
        return _audit_task_dict(updated)
