from __future__ import annotations

from typing import Any


HIDDEN_SYSTEM_PROMPT = "[已隐藏 System 提示词]"

_SYSTEM_PROMPT_KEYS = {
    "system",
    "system_prompt",
    "systemprompt",
    "system_message",
    "systemmessage",
    "system_content",
    "systemcontent",
}


def sanitize_trace_value(value: Any) -> Any:
    """Recursively hide system prompt bodies from public trace responses."""
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        for key, item in value.items():
            normalized = str(key).replace("-", "_").lower()
            if normalized in _SYSTEM_PROMPT_KEYS:
                output[key] = HIDDEN_SYSTEM_PROMPT
            else:
                output[key] = sanitize_trace_value(item)
        return output
    if isinstance(value, list):
        return [sanitize_trace_value(item) for item in value]
    return value
