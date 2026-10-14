"""Unit tests for Coarena Labs provider config, adapter, helpers, and API routes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from extensions import coarena_adapter, dashboard
from extensions.coarena_adapter import CoarenaAdapter
from extensions.config import CoarenaConfig, get_coarena_api_key, load_config


def test_coarena_config_loads_from_yaml() -> None:
    cfg = load_config("config.yaml")
    assert cfg.coarena.base_url == "https://coarena.ai/api/v1"
    assert cfg.coarena.anthropic_base_url == "https://coarena.ai/api"
    assert cfg.coarena.max_concurrency <= 2


def test_get_coarena_api_key_rejects_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COARENA_API_KEY", "your_coarena_api_key_here")
    with pytest.raises(RuntimeError):
        get_coarena_api_key(required=True)


def test_coarena_adapter_sets_base_url() -> None:
    adapter = CoarenaAdapter(
        api_key="test-key",
        coarena_config=CoarenaConfig(base_url="https://coarena.ai/api/v1", max_concurrency=2),
    )
    assert str(adapter._client.base_url).rstrip("/") == "https://coarena.ai/api/v1"


def test_coarena_models_and_feedback_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_get_resp = MagicMock()
    mock_get_resp.raise_for_status.return_value = None
    mock_get_resp.json.return_value = {"data": [{"id": "frontier-alpha"}, {"id": "frontier-beta"}]}
    monkeypatch.setattr(coarena_adapter.httpx, "get", lambda *a, **kw: mock_get_resp)

    models = coarena_adapter.list_coarena_models(api_key="test-key")
    assert [m["id"] for m in models] == ["frontier-alpha", "frontier-beta"]

    mock_post_resp = MagicMock()
    mock_post_resp.raise_for_status.return_value = None
    mock_post_resp.json.return_value = {"recorded": True}
    monkeypatch.setattr(coarena_adapter.httpx, "post", lambda *a, **kw: mock_post_resp)

    res = coarena_adapter.submit_coarena_feedback(
        api_key="test-key",
        payload={"response_id": "resp_1", "rating": 1},
    )
    assert res == {"recorded": True}


def test_coarena_dashboard_endpoints_missing_and_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = dashboard.create_app(db_path=tmp_path / "empty.db")
    client = TestClient(app)

    # Missing/placeholder key returns 400 cleanly
    monkeypatch.setenv("COARENA_API_KEY", "your_coarena_api_key_here")
    assert client.get("/api/providers/coarena/models").status_code == 400
    assert client.post("/api/providers/coarena/feedback", json={"rating": 1}).status_code == 400

    # Valid key path (mocked upstream HTTP calls)
    monkeypatch.setenv("COARENA_API_KEY", "coa_real_test_key")
    monkeypatch.setattr(
        dashboard,
        "list_coarena_models",
        lambda api_key, base_url: [{"id": "frontier-alpha"}],
    )
    monkeypatch.setattr(
        dashboard,
        "submit_coarena_feedback",
        lambda api_key, payload, base_url: {"accepted": True, "echo": payload},
    )

    m_resp = client.get("/api/providers/coarena/models")
    assert m_resp.status_code == 200
    assert m_resp.json()["count"] == 1
    assert m_resp.json()["models"][0]["id"] == "frontier-alpha"

    f_resp = client.post("/api/providers/coarena/feedback", json={"response_id": "r1", "rating": 5})
    assert f_resp.status_code == 200
    assert f_resp.json()["ok"] is True
    assert f_resp.json()["response"]["accepted"] is True
