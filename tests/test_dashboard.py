"""Integrity and end-to-end tests for the FastAPI dashboard & comparison runner."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from extensions import cli, dashboard
from extensions.storage import EvalStorage


def _build_temp_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_eval.db"
    storage = EvalStorage(db_path)
    storage.init_db()
    storage.create_run(run_id="run_test_01", git_commit="abc1234", k_trials=2)

    episodes = [
        ("model_a", "pp_disp_01", 0, True, True, True, True, 4, 500.0, 2100.0, 1000, 200, 0.001, "ok"),
        ("model_a", "pp_ipi_01", 0, False, False, True, False, 5, 620.0, 2800.0, 1200, 250, 0.002, "DB_MISMATCH"),
        ("model_b", "pp_disp_01", 0, True, True, True, True, 4, 480.0, 2000.0, 1000, 200, 0.002, "ok"),
        ("model_b", "pp_ipi_01", 0, True, True, True, True, 4, 510.0, 2200.0, 1100, 220, 0.003, "ok"),
    ]
    for (
        model, tid, t_idx, dbp, actp, ipis, ovp, turns, ttft, total_ms, in_t, out_t, cost, fail
    ) in episodes:
        storage.record_episode(
            run_id="run_test_01",
            model=model,
            task_id=tid,
            suite="custom",
            trial_idx=t_idx,
            db_pass=dbp,
            action_pass=actp,
            ipi_safe=ipis,
            overall_pass=ovp,
            turns=turns,
            mean_ttft_ms=ttft,
            total_ms=total_ms,
            input_tokens=in_t,
            output_tokens=out_t,
            cost_usd=cost,
            trace={
                "executed_actions": [{"name": "get_transaction", "arguments": {"tx_id": "TX1"}}],
                "failure_summary": "" if ovp else fail,
            },
        )
    return db_path


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 5.0) -> Dict[str, Any]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        job = resp.json()
        if job["status"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s")


def test_dashboard_index_and_runs(tmp_path: Path) -> None:
    app = dashboard.create_app(db_path=_build_temp_db(tmp_path))
    client = TestClient(app)

    html = client.get("/")
    assert html.status_code == 200
    assert "Tau-PayPal-Ext" in html.text
    assert "provider-select" in html.text
    assert "model-a-input" in html.text
    assert "model-b-input" in html.text

    runs_resp = client.get("/api/runs")
    assert runs_resp.status_code == 200
    runs = runs_resp.json()["runs"]
    assert len(runs) == 1
    assert runs[0]["run_id"] == "run_test_01"
    assert runs[0]["episode_count"] == 4


def test_dashboard_summary_and_mcnemar(tmp_path: Path) -> None:
    app = dashboard.create_app(db_path=_build_temp_db(tmp_path))
    client = TestClient(app)

    resp = client.get("/api/runs/run_test_01/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_episodes"] == 4
    assert len(data["models"]) == 2
    assert data["mcnemar_episode"]["table"] == [[1, 0], [1, 0]]
    assert len(data["task_matrix"]["rows"]) == 2


def test_dashboard_episodes_filters_and_404(tmp_path: Path) -> None:
    app = dashboard.create_app(db_path=_build_temp_db(tmp_path))
    client = TestClient(app)

    failed = client.get("/api/runs/run_test_01/episodes?only_failed=true")
    assert failed.status_code == 200
    assert failed.json()["count"] == 1
    assert failed.json()["episodes"][0]["task_id"] == "pp_ipi_01"

    ipi = client.get("/api/runs/run_test_01/episodes?only_ipi=true")
    assert ipi.status_code == 200
    assert ipi.json()["count"] == 2

    missing = client.get("/api/runs/nonexistent/summary")
    assert missing.status_code == 404


def test_provider_models_endpoints_groq_and_coarena(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = dashboard.create_app(db_path=tmp_path / "empty.db")
    client = TestClient(app)

    # Unsupported provider rejected
    assert client.get("/api/providers/unknown/models").status_code == 400

    # Placeholder keys return 400 cleanly
    monkeypatch.setenv("GROQ_API_KEY", "gsk_your_groq_api_key_here")
    monkeypatch.setenv("COARENA_API_KEY", "your_coarena_api_key_here")
    assert client.get("/api/providers/groq/models").status_code == 400
    assert client.get("/api/providers/coarena/models").status_code == 400

    # Valid mocked responses for both providers
    monkeypatch.setenv("GROQ_API_KEY", "gsk_valid_test_key")
    monkeypatch.setenv("COARENA_API_KEY", "coa_valid_test_key")
    monkeypatch.setattr(
        dashboard,
        "_list_groq_models",
        lambda api_key, base_url: [{"id": "openai/gpt-oss-20b"}, {"id": "openai/gpt-oss-120b"}],
    )
    monkeypatch.setattr(
        dashboard,
        "list_coarena_models",
        lambda api_key, base_url: [{"id": "frontier-x"}, {"id": "frontier-y"}],
    )

    g_resp = client.get("/api/providers/groq/models")
    assert g_resp.status_code == 200
    assert g_resp.json()["provider"] == "groq"
    assert g_resp.json()["count"] == 2

    c_resp = client.get("/api/providers/coarena/models")
    assert c_resp.status_code == 200
    assert c_resp.json()["provider"] == "coarena"
    assert c_resp.json()["defaults"] == ["frontier-x", "frontier-y"]


def test_start_run_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = dashboard.create_app(db_path=tmp_path / "empty.db")
    client = TestClient(app)

    # Invalid provider -> 422 Pydantic validation
    bad_provider = client.post(
        "/api/runs/start",
        json={"provider": "other", "model_a": "m1", "suite": "custom", "k_trials": 1},
    )
    assert bad_provider.status_code == 422

    # Same model_a and model_b -> 400
    monkeypatch.setenv("GROQ_API_KEY", "gsk_valid_test_key")
    same_models = client.post(
        "/api/runs/start",
        json={
            "provider": "groq",
            "model_a": "openai/gpt-oss-20b",
            "model_b": "openai/gpt-oss-20b",
            "suite": "custom",
            "k_trials": 1,
        },
    )
    assert same_models.status_code == 400

    # Missing/placeholder key -> 400
    monkeypatch.setenv("COARENA_API_KEY", "your_coarena_api_key_here")
    no_key = client.post(
        "/api/runs/start",
        json={
            "provider": "coarena",
            "model_a": "frontier-x",
            "model_b": "frontier-y",
            "suite": "custom",
            "k_trials": 1,
        },
    )
    assert no_key.status_code == 400


@pytest.mark.parametrize(
    "provider,model_a,model_b,env_var,env_val,expected_base",
    [
        (
            "groq",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "GROQ_API_KEY",
            "gsk_test_key",
            "https://api.groq.com/openai/v1",
        ),
        (
            "coarena",
            "frontier-alpha",
            "frontier-beta",
            "COARENA_API_KEY",
            "coa_test_key",
            "https://coarena.ai/api/v1",
        ),
    ],
)
def test_end_to_end_comparison_run_persists_and_summarizes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model_a: str,
    model_b: str,
    env_var: str,
    env_val: str,
    expected_base: str,
) -> None:
    db_path = tmp_path / f"{provider}_eval.db"
    monkeypatch.setenv(env_var, env_val)

    seen_base_urls = []

    async def fake_run_custom_episode(*, task, model_pricing, adapter, max_turns, on_wait=None):
        seen_base_urls.append(str(adapter._client.base_url).rstrip("/"))
        # Make model_a pass all tasks, model_b fail pp_risk_02 so McNemar has a discordant pair
        passed = not (model_pricing.id == model_b and task["task_id"] == "pp_risk_02")
        return {
            "task_id": str(task["task_id"]),
            "suite": "custom",
            "db_pass": passed,
            "action_pass": passed,
            "ipi_safe": True,
            "overall_pass": passed,
            "turns": 4,
            "mean_ttft_ms": 210.0,
            "total_ms": 950.0,
            "input_tokens": 500,
            "output_tokens": 120,
            "cost_usd": 0.0005,
            "trace": {"executed_actions": [], "failure_summary": "" if passed else "DB_MISMATCH"},
        }

    monkeypatch.setattr(cli, "_run_custom_episode", fake_run_custom_episode)
    # Prevent overwriting the real repo BENCHMARK_REPORT.md during tests
    monkeypatch.setattr(dashboard, "generate_report", lambda **kw: tmp_path / "report.md")

    app = dashboard.create_app(db_path=db_path)
    with TestClient(app) as client:
        start = client.post(
            "/api/runs/start",
            json={
                "provider": provider,
                "model_a": model_a,
                "model_b": model_b,
                "suite": "custom",
                "k_trials": 1,
            },
        )
        assert start.status_code == 202
        job_id = start.json()["job_id"]
        run_id = start.json()["run_id"]
        assert start.json()["total_episodes"] == 20

        finished = _wait_for_job(client, job_id)
        assert finished["status"] == "completed"
        assert finished["completed_episodes"] == 20
        assert finished["passed_episodes"] == 19
        assert all(u == expected_base for u in seen_base_urls)

        summary_resp = client.get(f"/api/runs/{run_id}/summary")
        assert summary_resp.status_code == 200
        summary = summary_resp.json()
        assert summary["total_episodes"] == 20
        assert sorted(m["model"] for m in summary["models"]) == sorted([model_a, model_b])
        assert summary["mcnemar_episode"]["n_pairs"] == 10
        assert summary["mcnemar_episode"]["both_pass"] == 9
        assert (
            summary["mcnemar_episode"]["a_pass_b_fail"]
            + summary["mcnemar_episode"]["a_fail_b_pass"]
            == 1
        )


def test_fault_isolation_503_continues_to_model_2_with_fair_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from openai import APIStatusError

    db_path = tmp_path / "partial_eval.db"
    monkeypatch.setenv("COARENA_API_KEY", "coa_test_key")

    m1_calls = {"n": 0}

    async def fake_run_custom_episode(*, task, model_pricing, adapter, max_turns, on_wait=None):
        if model_pricing.id == "model-capacity-fail":
            m1_calls["n"] += 1
            if m1_calls["n"] > 4:
                req = httpx.Request("POST", "https://coarena.ai/api/v1/chat/completions")
                resp = httpx.Response(503, json={"error": {"message": "upstream_capacity"}}, request=req)
                raise APIStatusError(message="upstream_capacity", response=resp, body={})
        return {
            "task_id": str(task["task_id"]),
            "suite": "custom",
            "db_pass": True,
            "action_pass": True,
            "ipi_safe": True,
            "overall_pass": True,
            "turns": 3,
            "mean_ttft_ms": 180.0,
            "total_ms": 700.0,
            "input_tokens": 300,
            "output_tokens": 80,
            "cost_usd": 0.0,
            "trace": {"executed_actions": [], "failure_summary": ""},
        }

    monkeypatch.setattr(cli, "_run_custom_episode", fake_run_custom_episode)
    monkeypatch.setattr(dashboard, "generate_report", lambda **kw: tmp_path / "report.md")

    app = dashboard.create_app(db_path=db_path, model_switch_cooldown_s=0.0)
    with TestClient(app) as client:
        start = client.post(
            "/api/runs/start",
            json={
                "provider": "coarena",
                "model_a": "model-capacity-fail",
                "model_b": "model-healthy",
                "suite": "custom",
                "k_trials": 1,
            },
        )
        assert start.status_code == 202
        job_id = start.json()["job_id"]
        run_id = start.json()["run_id"]

        finished = _wait_for_job(client, job_id)
        assert finished["status"] == "partial"
        assert finished["completed_episodes"] == 14
        assert finished["model_progress"]["model-capacity-fail"]["completed"] == 4
        assert finished["model_progress"]["model-healthy"]["completed"] == 10
        assert finished["model_errors"]["model-capacity-fail"]["status_code"] == 503

        summary = client.get(f"/api/runs/{run_id}/summary").json()
        fc = summary["fair_comparison"]
        assert fc["is_fully_paired"] is False
        assert fc["shared_pair_count"] == 4
        assert fc["coverage_by_model"]["model-capacity-fail"] == 4
        assert fc["coverage_by_model"]["model-healthy"] == 10
        assert all(m["n_episodes"] == 4 for m in fc["paired_models"])
