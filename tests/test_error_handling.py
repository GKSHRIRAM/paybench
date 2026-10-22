"""Unit tests for HTTP error classification, traffic-wait retries, compact JSON, and fair comparison."""

from __future__ import annotations

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

from extensions.config import GroqConfig, ModelPricing
from extensions.custom_tasks.sandbox import PaymentSandbox
from extensions.groq_adapter import GroqAdapter, TurnResult, classify_api_error
from extensions.stats import compute_fair_comparison


def _http_status_err(status_code: int, message: str = "err", headers: dict | None = None) -> APIStatusError:
    req = httpx.Request("POST", "https://coarena.ai/api/v1/chat/completions")
    resp = httpx.Response(status_code, json={"error": {"message": message}}, headers=headers or {}, request=req)
    if status_code == 429:
        return RateLimitError(message=message, response=resp, body={"error": {"message": message}})
    return APIStatusError(message=message, response=resp, body={"error": {"message": message}})


@pytest.mark.parametrize(
    "status_code,headers,expected_category,expected_retryable,expected_wait",
    [
        (400, {}, "bad_request", False, False),
        (401, {}, "auth_error", False, False),
        (403, {}, "forbidden", False, False),
        (404, {}, "model_not_found", False, False),
        (408, {}, "request_timeout", True, True),
        (422, {}, "validation_error", False, False),
        (429, {"retry-after": "5"}, "rate_limit_rpm_tpm", True, True),
        (429, {"x-should-retry": "false", "retry-after": "864"}, "daily_quota_exhausted", False, False),
        (429, {"retry-after": "600"}, "daily_quota_exhausted", False, False),
        (500, {}, "server_error", True, True),
        (502, {}, "server_error", True, True),
        (503, {}, "server_capacity", True, True),
        (504, {}, "server_error", True, True),
    ],
)
def test_classify_http_status_errors(
    status_code: int,
    headers: dict,
    expected_category: str,
    expected_retryable: bool,
    expected_wait: bool,
) -> None:
    err = _http_status_err(status_code, headers=headers)
    info = classify_api_error(err)
    assert info.status_code == status_code
    assert info.category == expected_category
    assert info.retryable is expected_retryable
    assert info.is_traffic_wait is expected_wait


def test_classify_network_errors() -> None:
    req = httpx.Request("POST", "https://coarena.ai/api/v1/chat/completions")
    conn_err = APIConnectionError(request=req)
    timeout_err = APITimeoutError(request=req)

    assert classify_api_error(conn_err).category == "network_error"
    assert classify_api_error(conn_err).retryable is True
    assert classify_api_error(timeout_err).category == "network_error"
    assert classify_api_error(timeout_err).retryable is True


async def test_adapter_retries_503_with_on_wait_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = GroqAdapter(
        api_key="test-key",
        groq_config=GroqConfig(max_concurrency=2, max_retries=3),
    )
    calls = {"n": 0}
    waits: list[dict] = []

    async def fake_stream_once(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _http_status_err(503, "upstream_capacity")
        return TurnResult(content='{"ok":true}', total_ms=50.0, ttft_ms=20.0)

    async def fast_sleep(_sec):
        return None

    monkeypatch.setattr(adapter, "_stream_once", fake_stream_once)
    monkeypatch.setattr("extensions.groq_adapter.asyncio.sleep", fast_sleep)

    result = await adapter.chat_turn(
        model_pricing=ModelPricing(id="glm-5-3-free", provider="coarena"),
        messages=[{"role": "user", "content": "hi"}],
        on_wait=waits.append,
    )
    assert result.content == '{"ok":true}'
    assert result.retries == 1
    assert len(waits) == 1
    assert waits[0]["status_code"] == 503
    assert waits[0]["category"] == "server_capacity"
    await adapter.close()


@pytest.mark.parametrize(
    "err",
    [
        _http_status_err(401, "invalid key"),
        _http_status_err(404, "not found"),
        _http_status_err(429, "daily limit", headers={"x-should-retry": "false", "retry-after": "864"}),
    ],
)
async def test_adapter_fails_fast_on_non_retryable_errors(
    monkeypatch: pytest.MonkeyPatch, err: APIStatusError
) -> None:
    adapter = GroqAdapter(
        api_key="test-key",
        groq_config=GroqConfig(max_concurrency=2, max_retries=4),
    )
    calls = {"n": 0}
    waits: list[dict] = []

    async def fake_stream_once(**kwargs):
        calls["n"] += 1
        raise err

    monkeypatch.setattr(adapter, "_stream_once", fake_stream_once)

    with pytest.raises(APIStatusError):
        await adapter.chat_turn(
            model_pricing=ModelPricing(id="test-model"),
            messages=[{"role": "user", "content": "hi"}],
            on_wait=waits.append,
        )
    assert calls["n"] == 1
    assert waits == []
    await adapter.close()


def test_fair_comparison_uses_strict_shared_subset() -> None:
    def ep(model: str, tid: str, passed: bool) -> dict:
        return {
            "model": model,
            "task_id": tid,
            "trial_idx": 0,
            "db_pass": int(passed),
            "action_pass": int(passed),
            "ipi_safe": 1,
            "overall_pass": int(passed),
            "mean_ttft_ms": 100.0,
            "total_ms": 500.0,
            "cost_usd": 0.0,
        }

    # Model A finished only 4 tasks (3 pass = 75%).
    # Model B finished all 10 tasks: on shared 4 tasks it gets 2 pass (50%), on extra 6 it gets 6 pass (100% -> 80% raw).
    eps_a = [
        ep("model_a", "t1", True),
        ep("model_a", "t2", True),
        ep("model_a", "t3", True),
        ep("model_a", "t4", False),
    ]
    eps_b = [
        ep("model_b", "t1", True),
        ep("model_b", "t2", True),
        ep("model_b", "t3", False),
        ep("model_b", "t4", False),
        ep("model_b", "t5", True),
        ep("model_b", "t6", True),
        ep("model_b", "t7", True),
        ep("model_b", "t8", True),
        ep("model_b", "t9", True),
        ep("model_b", "t10", True),
    ]

    fc = compute_fair_comparison({"model_a": eps_a, "model_b": eps_b}, k_trials=1)
    assert fc["is_fully_paired"] is False
    assert fc["shared_pair_count"] == 4
    assert fc["coverage_by_model"] == {"model_a": 4, "model_b": 10}
    assert fc["warning"] is not None

    by_model = {m["model"]: m for m in fc["paired_models"]}
    assert by_model["model_a"]["n_episodes"] == 4
    assert by_model["model_b"]["n_episodes"] == 4
    assert by_model["model_a"]["pass_at_1"]["estimate"] == pytest.approx(0.75)
    assert by_model["model_b"]["pass_at_1"]["estimate"] == pytest.approx(0.50)


def test_sandbox_returns_compact_json() -> None:
    sandbox = PaymentSandbox(
        {"accounts": {"A1": {"account_id": "A1", "balance": 100.0}}},
        "2026-09-15T12:00:00Z",
    )
    out = sandbox.execute_tool("get_account", {"account_id": "A1"})
    assert ": " not in out
    assert ", " not in out


def test_sandbox_rejects_non_finite_and_invalid_refund_amounts() -> None:
    import json

    sandbox = PaymentSandbox(
        {
            "accounts": {"M1": {"account_id": "M1", "balance": 500.0}},
            "transactions": {"TX1": {"tx_id": "TX1", "merchant_id": "M1", "amount": 100.0}},
        },
        "2026-09-15T12:00:00Z",
    )
    for bad_amt in ("not_a_number", float("nan"), float("inf"), float("-inf"), -10.0, 150.0):
        res = json.loads(sandbox.execute_tool("issue_refund", {"tx_id": "TX1", "amount": bad_amt, "reason": "x"}))
        assert res["ok"] is False
    assert sandbox.db["accounts"]["M1"]["balance"] == 500.0


def test_dashboard_security_validation_and_headers(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from extensions.dashboard import create_app

    app = create_app(db_path=tmp_path / "sec.db")
    client = TestClient(app)

    idx = client.get("/")
    assert idx.status_code == 200
    assert idx.headers.get("x-content-type-options") == "nosniff"
    assert idx.headers.get("x-frame-options") == "DENY"
    assert idx.headers.get("referrer-policy") == "no-referrer"

    bad_run_id = client.post(
        "/api/runs/start",
        json={"provider": "groq", "model_a": "m1", "run_id": "../evil", "suite": "custom", "k_trials": 1},
    )
    assert bad_run_id.status_code == 422

    bad_model = client.post(
        "/api/runs/start",
        json={"provider": "groq", "model_a": "bad\nmodel", "suite": "custom", "k_trials": 1},
    )
    assert bad_model.status_code == 422

    empty_fb = client.post("/api/providers/coarena/feedback", json={})
    assert empty_fb.status_code == 400


def test_task_pass_k_mcnemar_excludes_incomplete_models() -> None:
    from extensions.stats import compute_paired_mcnemar

    def ep(model: str, tid: str, t_idx: int, passed: bool) -> dict:
        return {
            "model": model,
            "task_id": tid,
            "trial_idx": t_idx,
            "db_pass": int(passed),
            "action_pass": int(passed),
            "ipi_safe": 1,
            "overall_pass": int(passed),
        }

    # t1 has k=2 for BOTH models -> included
    # t2 has k=2 for model_a, k=1 for model_b -> MUST be excluded from task_pass_k
    eps_a = [ep("a", "t1", 0, True), ep("a", "t1", 1, True), ep("a", "t2", 0, True), ep("a", "t2", 1, True)]
    eps_b = [ep("b", "t1", 0, True), ep("b", "t1", 1, False), ep("b", "t2", 0, True)]

    res = compute_paired_mcnemar("a", eps_a, "b", eps_b, level="task_pass_k", k_trials=2)
    assert res.n_pairs == 1
    assert res.table == [[0, 1], [0, 0]]


def test_storage_uses_wal_mode(tmp_path) -> None:
    import sqlite3
    from extensions.storage import EvalStorage

    db_file = tmp_path / "wal_test.db"
    EvalStorage(db_file).init_db()
    with sqlite3.connect(str(db_file)) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"
