"""Unit tests for the FastAPI dashboard backend and API endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from extensions.dashboard import create_app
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
            trace={"executed_actions": [{"name": "get_transaction", "arguments": {"tx_id": "TX1"}}], "failure_summary": "" if ovp else fail},
        )
    return db_path


def test_dashboard_index_and_runs(tmp_path: Path) -> None:
    app = create_app(db_path=_build_temp_db(tmp_path))
    client = TestClient(app)

    html = client.get("/")
    assert html.status_code == 200
    assert "Tau-PayPal-Ext" in html.text

    runs_resp = client.get("/api/runs")
    assert runs_resp.status_code == 200
    runs = runs_resp.json()["runs"]
    assert len(runs) == 1
    assert runs[0]["run_id"] == "run_test_01"
    assert runs[0]["episode_count"] == 4


def test_dashboard_summary_and_mcnemar(tmp_path: Path) -> None:
    app = create_app(db_path=_build_temp_db(tmp_path))
    client = TestClient(app)

    resp = client.get("/api/runs/run_test_01/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_episodes"] == 4
    assert len(data["models"]) == 2
    assert data["mcnemar_episode"]["table"] == [[1, 0], [1, 0]]
    assert len(data["task_matrix"]["rows"]) == 2


def test_dashboard_episodes_filters_and_404(tmp_path: Path) -> None:
    app = create_app(db_path=_build_temp_db(tmp_path))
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
