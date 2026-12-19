from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, List, Optional, Tuple

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from pydantic import PrivateAttr

from .config import settings


def message_text(message: BaseMessage | Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", item.get("content", ""))))
        return "".join(parts)
    return str(content or "")


def estimate_tokens(text: str) -> int:
    chinese = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    other = max(0, len(text or "") - chinese)
    return max(1, int(chinese * 0.7 + other * 0.25))


def history_tokens(messages: List[BaseMessage]) -> Tuple[int, int]:
    input_text = "\n".join(message_text(item) for item in messages)
    output_text = message_text(messages[-1]) if messages else ""
    return estimate_tokens(input_text), estimate_tokens(output_text)


@dataclass(frozen=True)
class ModelConnection:
    api_key: str
    base_url: str
    model: str


def model_connection(model_config: Optional[dict] = None) -> Optional[ModelConnection]:
    """Resolve the current user's model first, then the server default."""
    configured = model_config or {}
    if configured.get("useDemoMode"):
        return None
    api_key = str(configured.get("apiKey", "")).strip()
    if api_key:
        return ModelConnection(
            api_key=api_key,
            base_url=str(configured.get("baseUrl", settings.llm_base_url)),
            model=str(configured.get("model", settings.primary_model)),
        )
    if settings.has_llm_key:
        return ModelConnection(
            api_key=settings.deepseek_api_key,
            base_url=settings.llm_base_url,
            model=settings.primary_model,
        )
    return None


def _demo_answer(messages: List[BaseMessage]) -> str:
    human_messages = [
        message_text(item)
        for item in messages
        if getattr(item, "type", "") in {"human", "user"}
    ]
    question = human_messages[-1].strip() if human_messages else "你好"
    compact_question = " ".join(question.split())[:100]
    return f"""这是对“{compact_question}”的本地演示回复。

当前对话模块已经接通前端、SSE 流式输出、会话持久化和用量统计。配置模型服务后，这里会直接替换为真实模型生成的回答，前端交互无需修改。

> 本地演示模式不调用外部模型。配置 `DEEPSEEK_API_KEY` 并设置 `AI_DEMO_MODE=false` 后即可切换为真实模型。"""


class DemoChatModel(BaseChatModel):
    """LangChain-compatible local model used for demos and tests."""

    model_name: str = "workmind-core-demo"
    temperature: float = 0.3
    _delay: float = PrivateAttr(default=0.002)

    @property
    def _llm_type(self) -> str:
        return "workmind-core-demo"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content=_demo_answer(messages)))
            ]
        )

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        text = _demo_answer(messages)
        for index in range(0, len(text), 12):
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=text[index : index + 12])
            )
            if self._delay:
                await asyncio.sleep(self._delay)


def make_demo_model(temperature: float = 0.3) -> DemoChatModel:
    return DemoChatModel(temperature=temperature)


def make_chat_model(
    temperature: float = 0.7,
    streaming: bool = True,
    max_tokens: Optional[int] = None,
    model_config: Optional[dict] = None,
) -> BaseChatModel:
    connection = model_connection(model_config)
    if not connection:
        return make_demo_model(temperature=temperature)
    return ChatOpenAI(
        model=connection.model,
        api_key=connection.api_key,
        base_url=connection.base_url,
        temperature=temperature,
        streaming=streaming,
        max_tokens=max_tokens,
        timeout=45,
        max_retries=1,
    )


@dataclass
class Completion:
    content: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    fallback: bool = False


async def complete(
    messages: List[BaseMessage],
    *,
    temperature: float = 0.3,
    max_tokens: Optional[int] = None,
    model_config: Optional[dict] = None,
) -> Completion:
    started = time.perf_counter()
    fallback = False
    content = ""
    input_tokens = 0
    output_tokens = 0

    if model_connection(model_config):
        try:
            model = make_chat_model(
                temperature=temperature,
                streaming=False,
                max_tokens=max_tokens,
                model_config=model_config,
            )
            result = await model.ainvoke(messages)
            content = message_text(result)
            usage = getattr(result, "usage_metadata", None) or {}
            input_tokens = int(usage.get("input_tokens", 0))
            output_tokens = int(usage.get("output_tokens", 0))
        except Exception:
            fallback = True

    if not content:
        fallback = True
        demo = make_demo_model(temperature=temperature)
        result = await demo.ainvoke(messages)
        content = message_text(result)
        input_tokens, _ = history_tokens(messages)
        output_tokens = estimate_tokens(content)

    return Completion(
        content=content.strip(),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=int((time.perf_counter() - started) * 1000),
        fallback=fallback,
    )


class TextStream:
    """Unified streaming wrapper with transparent local fallback."""

    def __init__(
        self,
        messages: List[BaseMessage],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        model_config: Optional[dict] = None,
    ) -> None:
        self.messages = messages
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.model_config = model_config
        self.input_tokens = 0
        self.output_tokens = 0
        self.latency_ms = 0
        self.fallback = False

    def __aiter__(self) -> AsyncIterator[str]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[str]:
        started = time.perf_counter()
        produced = ""
        if model_connection(self.model_config):
            try:
                model = make_chat_model(
                    temperature=self.temperature,
                    streaming=True,
                    max_tokens=self.max_tokens,
                    model_config=self.model_config,
                )
                async for chunk in model.astream(self.messages):
                    text = message_text(chunk)
                    if text:
                        produced += text
                        yield text
                    usage = getattr(chunk, "usage_metadata", None) or {}
                    if usage:
                        self.input_tokens = int(usage.get("input_tokens", 0))
                        self.output_tokens = int(usage.get("output_tokens", 0))
                if produced:
                    self._finish(started, produced)
                    return
            except Exception:
                self.fallback = True

        self.fallback = True
        if produced:
            yield "\n\n（模型连接中断，以下为本地演示模型补充结果）\n\n"
        demo = make_demo_model(temperature=self.temperature)
        async for chunk in demo.astream(self.messages):
            text = message_text(chunk)
            if text:
                produced += text
                yield text
        self._finish(started, produced)

    def _finish(self, started: float, produced: str) -> None:
        self.latency_ms = int((time.perf_counter() - started) * 1000)
        if not self.input_tokens:
            self.input_tokens, _ = history_tokens(self.messages)
        if not self.output_tokens:
            self.output_tokens = estimate_tokens(produced)


def stream_text(
    messages: List[BaseMessage],
    *,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    model_config: Optional[dict] = None,
) -> TextStream:
    return TextStream(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        model_config=model_config,
    )


def system_and_user(system: str, user: str) -> List[BaseMessage]:
    return [SystemMessage(content=system), HumanMessage(content=user)]
