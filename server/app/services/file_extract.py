from __future__ import annotations

import json
import os
import re
import uuid
import zipfile
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from pypdf import PdfReader

from ..ai import complete, model_connection
from ..database import connect, transaction
from .monitor import record_call


PROMPT_SOURCE_TYPES = {"manual", "copied"}
PROMPT_SYSTEM_TEMPLATE = """你是提示词生成专家。
根据用户提供的文档类型、字段清单以及每个字段的提取要求，生成一份字段提取提示词。

生成规则：
1. 明确任务：读取文档内容，提取指定字段；
2. 逐字段写清提取说明；若某字段未提供提取要求，按该文档类型的通用取值规范补充说明，不得省略该字段，不得编造业务规则；
3. 强制要求最终只输出标准 JSON，不要任何解释文字、不要前置说明、不要 Markdown 代码块标记；
4. JSON 的 key 使用字段名称原文；
5. 文档中不存在的字段，值填 null；
6. 只输出生成的提示词本身，不要输出额外评论。"""

FIELD_EXTRACTION_OUTPUT_CONTRACT = """必须遵守以下输出契约：
1. 最终只输出一个标准 JSON 对象；
2. JSON 的 key 必须与字段清单中的字段名称完全一致；
3. 文档中不存在的字段值必须为 null，不得编造；
4. 不要输出解释、备注、前后说明、Markdown 代码块标记或 JSON 之外的任何文字。"""

JSON_REPAIR_SYSTEM_PROMPT = """你是 JSON 输出修复器。
请把用户提供的模型原始输出转换成符合字段清单的标准 JSON 对象。
只输出一个 JSON 对象，不要解释，不要 Markdown 代码块，不要输出额外文字。"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_fields(fields: list[dict] | None, *, required: bool) -> list[dict]:
    if fields is None:
        if required:
            raise ValueError("字段清单不能为空")
        return []
    normalized: list[dict] = []
    names: set[str] = set()
    for item in fields:
        if not isinstance(item, dict):
            raise ValueError("字段清单格式不正确")
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError("字段名称不能为空")
        if name in names:
            raise ValueError(f"字段名称重复：{name}")
        names.add(name)
        field: dict[str, str] = {"name": name}
        requirement = item.get("requirement")
        if requirement is not None and str(requirement).strip():
            field["requirement"] = str(requirement).strip()
        normalized.append(field)
    if required and not normalized:
        raise ValueError("至少需要一个提取字段")
    return normalized


def list_prompt_library(user_id: str) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM user_prompt_library
            WHERE user_id = ? AND is_deleted = 0
            ORDER BY updated_at DESC, id DESC
            """,
            (user_id,),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "name": row["prompt_name"],
            "related_fields": json.loads(row["related_fields"]),
            "remark": row["remark"],
            "source_type": row["source_type"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]


def _owned_prompt_row(user_id: str, prompt_id: int):
    with connect() as connection:
        row = connection.execute(
            """
            SELECT * FROM user_prompt_library
            WHERE id = ? AND user_id = ? AND is_deleted = 0
            """,
            (prompt_id, user_id),
        ).fetchone()
    if not row:
        raise PermissionError("无权访问该提示词")
    return row


def get_prompt_detail(user_id: str, prompt_id: int) -> dict:
    row = _owned_prompt_row(user_id, prompt_id)
    content = _repair_saved_prompt(row)
    return {
        "id": row["id"],
        "name": row["prompt_name"],
        "related_fields": json.loads(row["related_fields"]),
        "remark": row["remark"],
        "source_type": row["source_type"],
        "prompt_content": content,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def create_prompt(
    user_id: str,
    *,
    name: str,
    related_fields: list[dict] | None,
    remark: str,
    prompt_content: str,
    source_type: str = "manual",
) -> dict:
    if source_type not in PROMPT_SOURCE_TYPES | {"auto_generated"}:
        raise ValueError("提示词来源不合法")
    clean_name = name.strip()
    content = prompt_content.strip()
    if not clean_name:
        raise ValueError("提示词名称不能为空")
    if not content:
        raise ValueError("提示词正文不能为空")
    fields = normalize_fields(related_fields, required=False)
    now = _now_iso()
    with transaction() as connection:
        cursor = connection.execute(
            """
            INSERT INTO user_prompt_library (
                user_id, prompt_name, related_fields, remark,
                source_type, prompt_content, created_at, updated_at, is_deleted
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                user_id,
                clean_name[:128],
                json.dumps(fields, ensure_ascii=False),
                remark.strip(),
                source_type,
                content,
                now,
                now,
            ),
        )
        prompt_id = int(cursor.lastrowid)
    return get_prompt_detail(user_id, prompt_id)


def update_prompt(
    user_id: str,
    prompt_id: int,
    *,
    name: str,
    related_fields: list[dict] | None,
    remark: str,
    prompt_content: str,
) -> dict:
    _owned_prompt_row(user_id, prompt_id)
    clean_name = name.strip()
    content = prompt_content.strip()
    if not clean_name or not content:
        raise ValueError("提示词名称和正文不能为空")
    fields = normalize_fields(related_fields, required=False)
    with transaction() as connection:
        connection.execute(
            """
            UPDATE user_prompt_library
            SET prompt_name = ?, related_fields = ?, remark = ?,
                prompt_content = ?, updated_at = ?
            WHERE id = ? AND user_id = ? AND is_deleted = 0
            """,
            (
                clean_name[:128],
                json.dumps(fields, ensure_ascii=False),
                remark.strip(),
                content,
                _now_iso(),
                prompt_id,
                user_id,
            ),
        )
    return get_prompt_detail(user_id, prompt_id)


def delete_prompt(user_id: str, prompt_id: int) -> bool:
    _owned_prompt_row(user_id, prompt_id)
    with transaction() as connection:
        cursor = connection.execute(
            """
            UPDATE user_prompt_library
            SET is_deleted = 1, updated_at = ?
            WHERE id = ? AND user_id = ? AND is_deleted = 0
            """,
            (_now_iso(), prompt_id, user_id),
        )
    return cursor.rowcount > 0


def add_contract_log(
    *,
    trace_id: str,
    user_id: str,
    step_name: str,
    step_desc: str,
    input_payload: Any,
    output_payload: Any,
    status: str = "success",
    error_msg: str = "",
) -> None:
    with transaction() as connection:
        connection.execute(
            """
            INSERT INTO file_extract_log (
                trace_id, user_id, step_name, step_desc,
                input_payload, output_payload, status, error_msg, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                user_id,
                step_name,
                step_desc,
                json.dumps(input_payload, ensure_ascii=False, default=str),
                json.dumps(output_payload, ensure_ascii=False, default=str),
                status,
                error_msg[:4000],
                _now_iso(),
            ),
        )


def get_contract_trace(user_id: str, trace_id: str) -> list[dict]:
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
        raise PermissionError("无权访问该 Trace")
    return [
        {
            "id": row["id"],
            "trace_id": row["trace_id"],
            "step_name": row["step_name"],
            "step_desc": row["step_desc"],
            "input": json.loads(row["input_payload"]),
            "output": json.loads(row["output_payload"]),
            "status": row["status"],
            "error_msg": row["error_msg"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def _docx_text(raw: bytes) -> str:
    try:
        with zipfile.ZipFile(BytesIO(raw)) as archive:
            xml = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError("DOCX 文件解析失败") from exc
    root = ElementTree.fromstring(xml)
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for paragraph in root.findall(".//w:p", namespace):
        text = "".join(node.text or "" for node in paragraph.findall(".//w:t", namespace))
        if text.strip():
            paragraphs.append(text.strip())
    if not paragraphs:
        raise ValueError("DOCX 中没有可提取文本")
    return "\n\n".join(paragraphs)


async def _mineru_parse(filename: str, raw: bytes) -> str | None:
    endpoint = os.getenv("MINERU_API_URL", "").strip().rstrip("/")
    if not endpoint:
        return None
    try:
        async with httpx.AsyncClient(timeout=180, trust_env=False) as client:
            response = await client.post(
                f"{endpoint}/file_parse",
                files={"files": (filename, raw)},
                data={"return_md": "true"},
            )
            response.raise_for_status()
            payload = response.json()
        if isinstance(payload.get("markdown"), str):
            return payload["markdown"]
        content = payload.get("md_content") or payload.get("content")
        if isinstance(content, str):
            return content
        results = payload.get("results") or payload.get("data")
        if isinstance(results, dict):
            for value in results.values():
                if isinstance(value, dict) and isinstance(value.get("md_content"), str):
                    return value["md_content"]
        return None
    except Exception as exc:
        raise ValueError("MinerU 解析服务调用失败") from exc


async def parse_contract_document(filename: str, raw: bytes) -> tuple[str, str]:
    suffix = Path(filename).suffix.lower().lstrip(".")
    mineru_text = await _mineru_parse(filename, raw)
    if mineru_text and mineru_text.strip():
        return mineru_text.strip(), "mineru"
    if suffix == "pdf":
        try:
            reader = PdfReader(BytesIO(raw))
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ValueError("PDF 文件解析失败") from exc
        if not text.strip():
            raise ValueError("PDF 没有可提取文本，请配置 MinerU 处理扫描件")
        return text.strip(), "local_pdf_fallback"
    if suffix == "docx":
        return _docx_text(raw), "local_docx_fallback"
    if suffix in {"png", "jpg", "jpeg", "webp", "bmp"}:
        raise ValueError("图片文件需要配置 MINERU_API_URL")
    raise ValueError("目前支持 PDF、DOCX 和图片文件")


def _default_requirement(doc_type: str, field_name: str) -> str:
    if "金额" in field_name:
        return "保留原文金额数值与单位；如无明确数值则填 null，不得推测"
    if any(term in field_name for term in ("日期", "时间", "期限")):
        return "按原文识别日期，优先统一为 yyyy-MM-dd，无法确定则填 null"
    if any(term in field_name for term in ("名称", "甲方", "乙方", "主体")):
        return "保留文件原文中的完整名称，不得自行缩写"
    return f"按{doc_type}的通用取值规范提取原文信息；无法确认或不存在时填 null，不得编造"


def _local_prompt(doc_type: str, fields: list[dict]) -> str:
    lines = [
        "你是文件信息提取助手。请阅读给定文件文本，严格提取以下字段：",
    ]
    for index, field in enumerate(fields, start=1):
        requirement = field.get("requirement") or _default_requirement(
            doc_type, field["name"]
        )
        lines.append(f"{index}. {field['name']}：{requirement}。")
    lines.extend(
        [
            "若某个字段在文档中不存在或无法确认，值必须为 null，不得编造。",
            "只输出标准 JSON 对象，key 必须与上述字段名称完全一致。",
            "禁止解释文字、前后说明和 Markdown 代码块标记。",
        ]
    )
    return "\n".join(lines)


def _is_demo_fallback_prompt(content: str) -> bool:
    return (
        "本地演示回复" in content
        and "当前对话模块已经接通前端" in content
    )


def _repair_saved_prompt(row: Any) -> str:
    content = str(row["prompt_content"] or "")
    if (
        row["source_type"] != "auto_generated"
        or not _is_demo_fallback_prompt(content)
    ):
        return content
    try:
        fields = normalize_fields(
            json.loads(row["related_fields"] or "[]"),
            required=False,
        )
    except (TypeError, ValueError, json.JSONDecodeError):
        fields = []
    doc_type = str(row["prompt_name"] or "").removesuffix("-提取提示词").strip()
    repaired = _local_prompt(doc_type or "文件", fields)
    with transaction() as connection:
        connection.execute(
            """
            UPDATE user_prompt_library
            SET prompt_content = ?, updated_at = ?
            WHERE id = ? AND user_id = ?
              AND source_type = 'auto_generated'
              AND prompt_content = ?
            """,
            (
                repaired,
                _now_iso(),
                row["id"],
                row["user_id"],
                content,
            ),
        )
    return repaired


async def generate_extraction_prompt(
    *,
    doc_type: str,
    fields: list[dict],
    model_config: dict,
    user_id: str | None = None,
    trace_id: str | None = None,
) -> str:
    clean_type = doc_type.strip()
    if not clean_type:
        raise ValueError("文件类型不能为空")
    normalized = normalize_fields(fields, required=True)
    if not model_connection(model_config):
        content = _local_prompt(clean_type, normalized)
        if user_id:
            record_call(
                user_id=user_id,
                feature="file-extract",
                trace_id=f"{trace_id}:prompt" if trace_id else None,
            )
        return content
    payload = {"doc_type": clean_type, "field_list": normalized}
    result = await complete(
        [
            SystemMessage(content=PROMPT_SYSTEM_TEMPLATE),
            HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
        ],
        temperature=0.1,
        model_config=model_config,
    )
    if user_id:
        used_model = not result.fallback
        record_call(
            user_id=user_id,
            feature="file-extract",
            input_tokens=result.input_tokens if used_model else 0,
            output_tokens=result.output_tokens if used_model else 0,
            latency_ms=result.latency_ms,
            trace_id=f"{trace_id}:prompt" if trace_id else None,
        )
    content = result.content.strip()
    if result.fallback or _is_demo_fallback_prompt(content) or not content:
        return _local_prompt(clean_type, normalized)
    return content


async def regenerate_prompt(
    user_id: str,
    prompt_id: int,
    *,
    name: str,
    related_fields: list[dict] | None,
    remark: str,
    model_config: dict,
) -> dict:
    _owned_prompt_row(user_id, prompt_id)
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("提示词名称不能为空")
    fields = normalize_fields(related_fields, required=True)
    doc_type = clean_name.removesuffix("-提取提示词").strip() or clean_name
    trace_id = f"file-prompt-{uuid.uuid4().hex[:20]}"
    input_payload = {
        "prompt_id": prompt_id,
        "doc_type": doc_type,
        "field_list": fields,
    }
    content = await generate_extraction_prompt(
        doc_type=doc_type,
        fields=fields,
        model_config=model_config,
        user_id=user_id,
        trace_id=trace_id,
    )
    updated = update_prompt(
        user_id,
        prompt_id,
        name=clean_name,
        related_fields=fields,
        remark=remark,
        prompt_content=content,
    )
    add_contract_log(
        trace_id=trace_id,
        user_id=user_id,
        step_name="generate_extract_prompt",
        step_desc="根据当前字段清单重新生成提示词",
        input_payload=input_payload,
        output_payload={"prompt_content": content, "prompt_id": prompt_id},
    )
    return updated


DIGITS = "零壹贰叁肆伍陆柒捌玖"
UNITS = ["", "拾", "佰", "仟"]
BIG_UNITS = ["", "万", "亿", "兆"]


def _four_digits(number: int) -> str:
    result = ""
    zero = False
    for position in range(3, -1, -1):
        divisor = 10**position
        digit = number // divisor
        number %= divisor
        if digit:
            if zero and result:
                result += "零"
            result += DIGITS[digit] + UNITS[position]
            zero = False
        elif result:
            zero = True
    return result


def _rmb_upper(value: str) -> str:
    cleaned = value.replace(",", "").replace("￥", "").replace("¥", "").strip()
    try:
        amount = Decimal(cleaned)
    except InvalidOperation:
        return value
    if amount < 0:
        return value
    integer = int(amount)
    fraction = int((amount - Decimal(integer)) * 100)
    groups: list[int] = []
    while integer:
        groups.append(integer % 10000)
        integer //= 10000
    if not groups:
        integer_text = "零"
    else:
        pieces: list[str] = []
        need_zero = False
        for index in range(len(groups) - 1, -1, -1):
            group = groups[index]
            if group == 0:
                need_zero = bool(pieces)
                continue
            if pieces and (need_zero or group < 1000):
                pieces.append("零")
            pieces.append(_four_digits(group) + BIG_UNITS[index])
            need_zero = False
        integer_text = "".join(pieces)
    jiao, fen = divmod(fraction, 10)
    result = "人民币" + integer_text + "元"
    if jiao or fen:
        result += (DIGITS[jiao] + "角" if jiao else "零") + (
            DIGITS[fen] + "分" if fen else ""
        )
    else:
        result += "整"
    return result


def _normalize_date(value: str) -> str:
    match = re.search(r"(\d{4})[年./-](\d{1,2})[月./-](\d{1,2})日?", value)
    if not match:
        return value.strip()
    return f"{int(match.group(1)):04d}-{int(match.group(2)):02d}-{int(match.group(3)):02d}"


def _local_field_value(name: str, requirement: str, markdown: str) -> Any:
    text = markdown.replace("\r\n", "\n")
    patterns = [
        rf"(?m){re.escape(name)}\s*[:：]\s*([^\n，,；;]+)",
    ]
    if "甲方" in name:
        patterns.insert(0, r"(?m)甲方(?:名称)?\s*[:：]\s*([^\n，,；;]+)")
    if "乙方" in name:
        patterns.insert(0, r"(?m)乙方(?:名称)?\s*[:：]\s*([^\n，,；;]+)")
    value: str | None = None
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            value = match.group(1).strip()
            break
    if value is None and "金额" in name:
        match = re.search(
            r"(?:[^\s:：\n]{0,6}金额|金额)\s*[:：]?\s*(?:人民币|RMB)?\s*([0-9][0-9,]*(?:\.\d+)?)",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            value = match.group(1)
    if value is None and any(term in name for term in ("日期", "时间", "期限")):
        match = re.search(r"\d{4}[年./-]\d{1,2}[月./-]\d{1,2}日?", text)
        if match:
            value = match.group(0)
    if value is None:
        return None
    if "大写" in requirement or "汉字金额" in requirement:
        return _rmb_upper(value)
    if any(term in name for term in ("日期", "时间", "期限")):
        return _normalize_date(value)
    return value


def _strict_json(raw: str, fields: list[dict] | None = None) -> dict:
    text = raw.lstrip("\ufeff").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        return payload
    if payload is not None:
        raise ValueError("字段提取结果必须是 JSON 对象")

    decoder = json.JSONDecoder()
    expected_names = {
        str(field.get("name", ""))
        for field in fields or []
        if str(field.get("name", "")).strip()
    }
    candidates: list[tuple[int, int, int, dict]] = []
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(candidate, dict):
            continue
        matched = len(expected_names & set(candidate))
        candidates.append((matched, len(candidate), -index, candidate))
    if candidates:
        return max(candidates, key=lambda item: item[:3])[3]
    raise ValueError("字段提取结果不是合法 JSON")


def _local_extract_fields(
    markdown: str,
    fields: list[dict],
) -> tuple[str, dict]:
    result = {
        field["name"]: _local_field_value(
            field["name"],
            field.get("requirement", ""),
            markdown,
        )
        for field in fields
    }
    return json.dumps(result, ensure_ascii=False), result


def _record_extraction_usage(
    *,
    user_id: str | None,
    trace_id: str | None,
    suffix: str,
    completion: Any,
) -> None:
    if not user_id:
        return
    used_model = not completion.fallback
    record_call(
        user_id=user_id,
        feature="file-extract",
        input_tokens=completion.input_tokens if used_model else 0,
        output_tokens=completion.output_tokens if used_model else 0,
        latency_ms=completion.latency_ms,
        trace_id=f"{trace_id}:{suffix}" if trace_id else None,
    )


async def extract_contract_fields(
    *,
    markdown: str,
    prompt_content: str,
    fields: list[dict],
    model_config: dict,
    user_id: str | None = None,
    trace_id: str | None = None,
) -> tuple[str, dict]:
    if not model_connection(model_config):
        raw, result = _local_extract_fields(markdown, fields)
        if user_id:
            record_call(
                user_id=user_id,
                feature="file-extract",
                trace_id=f"{trace_id}:extract" if trace_id else None,
            )
        return raw, result
    completion = await complete(
        [
            SystemMessage(
                content=(
                    f"{prompt_content.strip()}\n\n"
                    f"{FIELD_EXTRACTION_OUTPUT_CONTRACT}"
                )
            ),
            HumanMessage(content=markdown),
        ],
        temperature=0,
        model_config=model_config,
    )
    _record_extraction_usage(
        user_id=user_id,
        trace_id=trace_id,
        suffix="extract",
        completion=completion,
    )
    if completion.fallback:
        return _local_extract_fields(markdown, fields)
    raw = completion.content.strip()
    try:
        return raw, _strict_json(raw, fields)
    except ValueError:
        repair_input = {
            "expected_field_names": [
                str(field.get("name", "")).strip()
                for field in fields
                if str(field.get("name", "")).strip()
            ],
            "raw_output": raw,
        }
        repair = await complete(
            [
                SystemMessage(content=JSON_REPAIR_SYSTEM_PROMPT),
                HumanMessage(
                    content=json.dumps(repair_input, ensure_ascii=False)
                ),
            ],
            temperature=0,
            model_config=model_config,
        )
        _record_extraction_usage(
            user_id=user_id,
            trace_id=trace_id,
            suffix="extract:repair",
            completion=repair,
        )
        if not repair.fallback:
            repaired_raw = repair.content.strip()
            try:
                return repaired_raw, _strict_json(repaired_raw, fields)
            except ValueError:
                pass
        return _local_extract_fields(markdown, fields)


async def run_contract_extract(
    *,
    user_id: str,
    filename: str,
    raw_file: bytes,
    doc_type: str | None,
    fields: list[dict] | None,
    prompt_id: int | None,
    force_regenerate: bool,
    model_config: dict,
) -> dict:
    trace_id = f"file-{uuid.uuid4().hex[:20]}"
    parse_input = {"filename": filename, "size": len(raw_file)}
    try:
        markdown, parser_mode = await parse_contract_document(filename, raw_file)
        add_contract_log(
            trace_id=trace_id,
            user_id=user_id,
            step_name="parse_mineru",
            step_desc="解析文件为 Markdown",
            input_payload=parse_input,
            output_payload={"markdown": markdown, "parser_mode": parser_mode},
        )
    except Exception as exc:
        add_contract_log(
            trace_id=trace_id,
            user_id=user_id,
            step_name="error",
            step_desc="parse_mineru 步骤失败",
            input_payload=parse_input,
            output_payload={},
            status="failed",
            error_msg=str(exc),
        )
        raise

    if prompt_id is not None and not force_regenerate:
        detail = get_prompt_detail(user_id, prompt_id)
        prompt_content = detail["prompt_content"]
        prompt_source = "user_selected"
        related_fields = detail["related_fields"]
        used_prompt_id = detail["id"]
    else:
        generator_input: dict[str, Any] = {
            "doc_type": str(doc_type or ""),
            "field_list": fields or [],
        }
        try:
            clean_doc_type = str(doc_type or "").strip()
            if not clean_doc_type:
                raise ValueError("文件类型不能为空")
            normalized_fields = normalize_fields(fields, required=True)
            generator_input = {
                "doc_type": clean_doc_type,
                "field_list": normalized_fields,
            }
            prompt_content = await generate_extraction_prompt(
                doc_type=clean_doc_type,
                fields=normalized_fields,
                model_config=model_config,
                user_id=user_id,
                trace_id=trace_id,
            )
        except Exception as exc:
            add_contract_log(
                trace_id=trace_id,
                user_id=user_id,
                step_name="generate_extract_prompt",
                step_desc="生成字段提取提示词失败",
                input_payload=generator_input,
                output_payload={},
                status="failed",
                error_msg=str(exc),
            )
            add_contract_log(
                trace_id=trace_id,
                user_id=user_id,
                step_name="error",
                step_desc="generate_extract_prompt 步骤失败",
                input_payload=generator_input,
                output_payload={},
                status="failed",
                error_msg=str(exc),
            )
            raise
        record = create_prompt(
            user_id,
            name=f"{clean_doc_type}-提取提示词",
            related_fields=normalized_fields,
            remark="系统根据字段清单自动生成",
            prompt_content=prompt_content,
            source_type="auto_generated",
        )
        used_prompt_id = int(record["id"])
        prompt_source = "auto_generated"
        related_fields = normalized_fields
        add_contract_log(
            trace_id=trace_id,
            user_id=user_id,
            step_name="generate_extract_prompt",
            step_desc="根据文件类型和字段清单生成 Extraction Prompt",
            input_payload=generator_input,
            output_payload={"prompt_content": prompt_content, "prompt_id": used_prompt_id},
        )

    extract_input = {
        "markdown": markdown,
        "prompt_content": prompt_content,
        "prompt_id": used_prompt_id,
        "prompt_source": prompt_source,
        "fields": related_fields,
    }
    try:
        raw_result, parsed = await extract_contract_fields(
            markdown=markdown,
            prompt_content=prompt_content,
            fields=related_fields,
            model_config=model_config,
            user_id=user_id,
            trace_id=trace_id,
        )
        add_contract_log(
            trace_id=trace_id,
            user_id=user_id,
            step_name="field_extract",
            step_desc="使用最终提示词提取文件字段",
            input_payload=extract_input,
            output_payload={"raw": raw_result, "result": parsed},
        )
    except Exception as exc:
        add_contract_log(
            trace_id=trace_id,
            user_id=user_id,
            step_name="field_extract",
            step_desc="字段提取失败",
            input_payload=extract_input,
            output_payload={},
            status="failed",
            error_msg=str(exc),
        )
        add_contract_log(
            trace_id=trace_id,
            user_id=user_id,
            step_name="error",
            step_desc="字段提取步骤失败",
            input_payload=extract_input,
            output_payload={},
            status="failed",
            error_msg=str(exc),
        )
        raise

    return {
        "trace_id": trace_id,
        "prompt_id": used_prompt_id,
        "used_prompt_content": prompt_content,
        "prompt_source": prompt_source,
        "extract_result": parsed,
    }
