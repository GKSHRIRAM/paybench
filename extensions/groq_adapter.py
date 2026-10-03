"""Async streaming GroqCloud adapter with true TTFT and HTTP 429 backoff."""

from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Any, Dict, List, Optional

from openai import APIConnectionError, APIStatusError, AsyncOpenAI, RateLimitError
from pydantic import BaseModel, Field

from extensions.config import GroqConfig, ModelPricing


class ToolCall(BaseModel):
    id: str
    name: str
    arguments_raw: str = ""

    def parsed_arguments(self) -> Dict[str, Any]:
        if not self.arguments_raw.strip():
            return {}
        try:
            parsed = json.loads(self.arguments_raw)
        except json.JSONDecodeError:
            return {"_raw_invalid_json": self.arguments_raw}
        return parsed if isinstance(parsed, dict) else {"_value": parsed}


class TurnResult(BaseModel):
    content: str = ""
    tool_calls: List[ToolCall] = Field(default_factory=list)
    ttft_ms: Optional[float] = None
    total_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    finish_reason: Optional[str] = None
    model: str = ""
    retries: int = 0


def compute_cost_usd(
    input_tokens: int,
    output_tokens: int,
    pricing: ModelPricing,
) -> float:
    return (
        (input_tokens * pricing.input_per_1m_usd)
        + (output_tokens * pricing.output_per_1m_usd)
    ) / 1_000_000.0


def _extract_retry_after_seconds(exc: Exception) -> Optional[float]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _chunk_has_payload(delta: Any) -> bool:
    """Return True only if a streamed delta carries non-empty content or tool_calls."""
    content = getattr(delta, "content", None)
    if isinstance(content, str) and len(content) > 0:
        return True
    tool_calls = getattr(delta, "tool_calls", None)
    if tool_calls:
        for tc in tool_calls:
            fn = getattr(tc, "function", None)
            if fn is not None:
                if getattr(fn, "name", None) or getattr(fn, "arguments", None):
                    return True
            if getattr(tc, "id", None):
                return True
    return False


class GroqAdapter:
    """OpenAI-compatible async streaming client for GroqCloud.

    Guarantees:
    - Enforces ``max_concurrency <= 2`` via an asyncio.Semaphore.
    - Measures true streamed TTFT on the first chunk containing non-empty
      ``delta.content`` or ``delta.tool_calls``.
    - Retries HTTP 429 and transient 5xx/connection errors with exponential
      backoff honoring ``Retry-After`` headers.
    """

    def __init__(
        self,
        api_key: str,
        groq_config: Optional[GroqConfig] = None,
        client: Optional[AsyncOpenAI] = None,
    ) -> None:
        self.config = groq_config or GroqConfig()
        capped_concurrency = min(max(1, self.config.max_concurrency), 2)
        self._semaphore = asyncio.Semaphore(capped_concurrency)
        self._client = client or AsyncOpenAI(
            api_key=api_key,
            base_url=self.config.base_url,
            timeout=self.config.timeout_seconds,
            max_retries=0,  # Managed explicitly below to honor Retry-After & log retries
        )

    async def chat_turn(
        self,
        model_pricing: ModelPricing,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> TurnResult:
        """Execute a single streamed completion turn with concurrency cap & backoff."""
        async with self._semaphore:
            return await self._chat_turn_with_retries(
                model_pricing=model_pricing,
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
            )

    async def _chat_turn_with_retries(
        self,
        model_pricing: ModelPricing,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: float,
        max_tokens: int,
    ) -> TurnResult:
        attempt = 0
        while True:
            try:
                result = await self._stream_once(
                    model_pricing=model_pricing,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                result.retries = attempt
                return result
            except (RateLimitError, APIConnectionError, APIStatusError) as exc:
                status_code = getattr(exc, "status_code", None)
                is_retryable = (
                    isinstance(exc, (RateLimitError, APIConnectionError))
                    or (status_code is not None and (status_code == 429 or status_code >= 500))
                )
                if not is_retryable or attempt >= self.config.max_retries:
                    raise

                retry_after = _extract_retry_after_seconds(exc)
                response = getattr(exc, "response", None)
                headers = getattr(response, "headers", None) or {}
                should_retry_hdr = str(
                    headers.get("x-should-retry") or headers.get("X-Should-Retry") or ""
                ).lower()
                if should_retry_hdr == "false" or (
                    retry_after is not None and retry_after > 120.0
                ):
                    raise

                base_delay = min(60.0, (2.0 ** attempt) + random.uniform(0.1, 0.75))
                delay = max(retry_after, base_delay) if retry_after is not None else base_delay
                attempt += 1
                await asyncio.sleep(delay)

    async def _stream_once(
        self,
        model_pricing: ModelPricing,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: float,
        max_tokens: int,
    ) -> TurnResult:
        kwargs: Dict[str, Any] = {
            "model": model_pricing.id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        content_parts: List[str] = []
        tc_buffers: Dict[int, Dict[str, str]] = {}
        ttft_ms: Optional[float] = None
        finish_reason: Optional[str] = None
        input_tokens = 0
        output_tokens = 0

        t0 = time.perf_counter()
        stream = await self._client.chat.completions.create(**kwargs)
        async for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue

            choice = choices[0]
            if getattr(choice, "finish_reason", None):
                finish_reason = choice.finish_reason

            delta = getattr(choice, "delta", None)
            if delta is None:
                continue

            # True streamed TTFT: record only on first non-empty content or tool_calls delta.
            if ttft_ms is None and _chunk_has_payload(delta):
                ttft_ms = (time.perf_counter() - t0) * 1000.0

            delta_content = getattr(delta, "content", None)
            if delta_content:
                content_parts.append(delta_content)

            delta_tcs = getattr(delta, "tool_calls", None)
            if delta_tcs:
                for tc in delta_tcs:
                    idx = int(getattr(tc, "index", 0) or 0)
                    buf = tc_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if getattr(tc, "id", None):
                        buf["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            buf["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            buf["arguments"] += fn.arguments

        total_ms = (time.perf_counter() - t0) * 1000.0
        tool_calls = [
            ToolCall(
                id=buf["id"] or f"call_{idx}",
                name=buf["name"],
                arguments_raw=buf["arguments"],
            )
            for idx, buf in sorted(tc_buffers.items())
        ]
        cost_usd = compute_cost_usd(input_tokens, output_tokens, model_pricing)

        return TurnResult(
            content="".join(content_parts),
            tool_calls=tool_calls,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            finish_reason=finish_reason,
            model=model_pricing.id,
        )

    async def close(self) -> None:
        await self._client.close()
