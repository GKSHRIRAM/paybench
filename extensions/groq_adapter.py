"""Async streaming GroqCloud adapter with true TTFT and HTTP 429 backoff."""

from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Any, Callable, Dict, List, Optional

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError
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


class ErrorClassification(BaseModel):
    category: str
    status_code: Optional[int] = None
    retryable: bool = False
    is_traffic_wait: bool = False
    user_message: str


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


def classify_api_error(exc: Exception) -> ErrorClassification:
    """Classify client, server, rate-limit, and network errors deterministically."""
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    should_retry_hdr = str(
        headers.get("x-should-retry") or headers.get("X-Should-Retry") or ""
    ).lower()
    retry_after = _extract_retry_after_seconds(exc)

    if status_code == 400:
        return ErrorClassification(
            category="bad_request",
            status_code=400,
            retryable=False,
            user_message="Bad request (HTTP 400): payload or parameter rejected by provider.",
        )
    if status_code == 401:
        return ErrorClassification(
            category="auth_error",
            status_code=401,
            retryable=False,
            user_message="Authentication failed (HTTP 401): check your API key in .env.",
        )
    if status_code == 403:
        return ErrorClassification(
            category="forbidden",
            status_code=403,
            retryable=False,
            user_message="Access denied (HTTP 403): key lacks permission for this model or route.",
        )
    if status_code == 404:
        return ErrorClassification(
            category="model_not_found",
            status_code=404,
            retryable=False,
            user_message="Model or endpoint not found (HTTP 404): verify the model ID.",
        )
    if status_code == 408:
        return ErrorClassification(
            category="request_timeout",
            status_code=408,
            retryable=True,
            is_traffic_wait=True,
            user_message="Provider request timed out (HTTP 408).",
        )
    if status_code == 422:
        return ErrorClassification(
            category="validation_error",
            status_code=422,
            retryable=False,
            user_message="Unprocessable entity (HTTP 422): request schema rejected.",
        )
    if isinstance(exc, RateLimitError) or status_code == 429:
        if should_retry_hdr == "false" or (retry_after is not None and retry_after > 120.0):
            wait_hint = f" (resets in ~{int(retry_after)}s)" if retry_after is not None else ""
            return ErrorClassification(
                category="daily_quota_exhausted",
                status_code=429,
                retryable=False,
                user_message=f"Daily request/token quota exhausted (HTTP 429){wait_hint}.",
            )
        return ErrorClassification(
            category="rate_limit_rpm_tpm",
            status_code=429,
            retryable=True,
            is_traffic_wait=True,
            user_message="Rate limit hit (HTTP 429 RPM/TPM).",
        )
    if status_code == 503:
        return ErrorClassification(
            category="server_capacity",
            status_code=503,
            retryable=True,
            is_traffic_wait=True,
            user_message="Model provider at capacity (HTTP 503).",
        )
    if status_code in (500, 502, 504):
        return ErrorClassification(
            category="server_error",
            status_code=status_code,
            retryable=True,
            is_traffic_wait=True,
            user_message=f"Upstream server error (HTTP {status_code}).",
        )
    if isinstance(
        exc,
        (APIConnectionError, APITimeoutError, httpx.TimeoutException, httpx.ConnectError),
    ):
        return ErrorClassification(
            category="network_error",
            status_code=None,
            retryable=True,
            is_traffic_wait=True,
            user_message="Transient network or timeout error reaching provider.",
        )
    return ErrorClassification(
        category="unknown_error",
        status_code=status_code,
        retryable=False,
        user_message=str(exc) or exc.__class__.__name__,
    )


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
        on_wait: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> TurnResult:
        """Execute a single streamed completion turn with concurrency cap & backoff."""
        async with self._semaphore:
            return await self._chat_turn_with_retries(
                model_pricing=model_pricing,
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                on_wait=on_wait,
            )

    async def _chat_turn_with_retries(
        self,
        model_pricing: ModelPricing,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: float,
        max_tokens: int,
        on_wait: Optional[Callable[[Dict[str, Any]], None]] = None,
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
            except (
                RateLimitError,
                APIConnectionError,
                APITimeoutError,
                APIStatusError,
                httpx.TimeoutException,
                httpx.ConnectError,
            ) as exc:
                info = classify_api_error(exc)
                if not info.retryable or attempt >= self.config.max_retries:
                    raise

                retry_after = _extract_retry_after_seconds(exc)
                base_delay = min(30.0, (2.0 ** attempt) + random.uniform(0.1, 0.75))
                delay = max(retry_after, base_delay) if retry_after is not None else base_delay
                attempt += 1
                if on_wait is not None:
                    on_wait(
                        {
                            "status_code": info.status_code,
                            "category": info.category,
                            "wait_seconds": round(delay, 1),
                            "attempt": attempt,
                            "max_retries": self.config.max_retries,
                            "message": info.user_message,
                        }
                    )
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
