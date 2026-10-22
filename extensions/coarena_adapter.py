"""OpenAI-compatible Coarena Labs adapter, model discovery, and feedback helpers.

Inherits true streamed TTFT measurement, streamed tool-call assembly,
concurrency capping (``max_concurrency <= 2``), HTTP 429 ``Retry-After``
backoff, and daily-quota fail-fast directly from ``GroqAdapter``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx
from openai import AsyncOpenAI

from extensions.config import CoarenaConfig, GroqConfig
from extensions.groq_adapter import GroqAdapter

DEFAULT_COARENA_BASE_URL = "https://coarena.ai/api/v1"


class CoarenaAdapter(GroqAdapter):
    """Async streaming OpenAI-compatible client pointed at Coarena Labs."""

    def __init__(
        self,
        api_key: str,
        coarena_config: Optional[CoarenaConfig] = None,
        client: Optional[AsyncOpenAI] = None,
    ) -> None:
        cfg = coarena_config or CoarenaConfig()
        self.coarena_config = cfg
        base_cfg = GroqConfig(
            base_url=cfg.base_url,
            max_concurrency=cfg.max_concurrency,
            max_retries=cfg.max_retries,
            timeout_seconds=cfg.timeout_seconds,
        )
        super().__init__(api_key=api_key, groq_config=base_cfg, client=client)


def list_openai_compat_models(
    api_key: str,
    base_url: str,
    timeout: float = 20.0,
) -> List[Dict[str, Any]]:
    """Fetch available model definitions from any OpenAI-compatible ``GET /models`` endpoint."""
    url = f"{base_url.rstrip('/')}/models"
    resp = httpx.get(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    resp.raise_for_status()
    body = resp.json()
    if isinstance(body, dict) and isinstance(body.get("data"), list):
        return body["data"]
    if isinstance(body, list):
        return body
    return []


def list_coarena_models(
    api_key: str,
    base_url: str = DEFAULT_COARENA_BASE_URL,
    timeout: float = 20.0,
) -> List[Dict[str, Any]]:
    """Fetch available model definitions from ``GET {base_url}/models``."""
    return list_openai_compat_models(api_key=api_key, base_url=base_url, timeout=timeout)


def submit_coarena_feedback(
    api_key: str,
    payload: Dict[str, Any],
    base_url: str = DEFAULT_COARENA_BASE_URL,
    timeout: float = 20.0,
) -> Dict[str, Any]:
    """Rate a reply via ``POST {base_url}/feedback``."""
    url = f"{base_url.rstrip('/')}/feedback"
    resp = httpx.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    try:
        data = resp.json()
        return data if isinstance(data, dict) else {"result": data}
    except ValueError:
        return {"status_code": resp.status_code, "text": resp.text}
