"""Read-only FastAPI backend powering the Tau-PayPal-Ext evaluation dashboard.

Serves the static frontend and exposes JSON endpoints backed strictly by
persisted SQLite evaluation records in ``eval_runs.db``. Zero hardcoded metrics.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from extensions.coarena_adapter import (
    DEFAULT_COARENA_BASE_URL,
    list_coarena_models,
    submit_coarena_feedback,
)
from extensions.config import get_coarena_api_key
from extensions.report import _read_upstream_commit
from extensions.stats import compute_model_metrics, compute_paired_mcnemar
from extensions.storage import EvalStorage

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def _load_task_metadata(custom_tasks_path: str | Path) -> Dict[str, Dict[str, Any]]:
    path = Path(custom_tasks_path)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    meta: Dict[str, Dict[str, Any]] = {}
    for task in raw:
        tid = str(task["task_id"])
        meta[tid] = {
            "task_id": tid,
            "title": str(task.get("title") or tid),
            "category": str(task.get("category") or "custom"),
            "is_ipi": bool(task.get("is_ipi", False)),
            "suite": "custom",
        }
    return meta


def _parse_trace(trace_json: str) -> Dict[str, Any]:
    if not trace_json:
        return {}
    try:
        parsed = json.loads(trace_json)
        return parsed if isinstance(parsed, dict) else {"raw": parsed}
    except json.JSONDecodeError:
        return {"raw_invalid": trace_json}


def _list_all_runs(db_path: Path) -> List[Dict[str, Any]]:
    if not db_path.exists():
        return []
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        has_runs = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='runs'"
        ).fetchone()
        if not has_runs:
            return []
        rows = conn.execute(
            """
            SELECT r.run_id, r.created_at, r.git_commit, r.k_trials,
                   COUNT(e.id) AS episode_count
            FROM runs r
            LEFT JOIN episodes e ON e.run_id = r.run_id
            GROUP BY r.run_id
            ORDER BY r.created_at DESC, r.rowid DESC
            """
        ).fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            models = [
                str(m["model"])
                for m in conn.execute(
                    "SELECT DISTINCT model FROM episodes WHERE run_id = ? ORDER BY model",
                    (row["run_id"],),
                ).fetchall()
            ]
            item = dict(row)
            item["models"] = models
            results.append(item)
        return results


def _build_task_matrix(
    episodes: List[Dict[str, Any]],
    models: List[str],
    task_meta: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    trial_indices = sorted({int(ep["trial_idx"]) for ep in episodes})
    task_ids = sorted({str(ep["task_id"]) for ep in episodes})

    lookup: Dict[tuple[str, str, int], Dict[str, Any]] = {}
    for ep in episodes:
        key = (str(ep["task_id"]), str(ep["model"]), int(ep["trial_idx"]))
        lookup[key] = ep

    rows: List[Dict[str, Any]] = []
    for tid in task_ids:
        meta = task_meta.get(
            tid,
            {
                "task_id": tid,
                "title": tid,
                "category": "upstream" if not tid.startswith("pp_") else "custom",
                "is_ipi": tid.startswith("pp_ipi_"),
                "suite": "custom" if tid.startswith("pp_") else "upstream",
            },
        )
        cells: List[Dict[str, Any]] = []
        for model in models:
            for trial_idx in trial_indices:
                ep = lookup.get((tid, model, trial_idx))
                if ep is None:
                    cells.append(
                        {
                            "model": model,
                            "trial_idx": trial_idx,
                            "status": "missing",
                            "episode_id": None,
                        }
                    )
                else:
                    cells.append(
                        {
                            "model": model,
                            "trial_idx": trial_idx,
                            "status": "pass" if int(ep["overall_pass"]) else "fail",
                            "episode_id": int(ep["id"]),
                            "db_pass": bool(ep["db_pass"]),
                            "action_pass": bool(ep["action_pass"]),
                            "ipi_safe": bool(ep["ipi_safe"]),
                            "turns": int(ep["turns"]),
                            "mean_ttft_ms": ep["mean_ttft_ms"],
                            "total_ms": float(ep["total_ms"]),
                            "cost_usd": float(ep["cost_usd"]),
                        }
                    )
        rows.append({**meta, "cells": cells})

    return {
        "models": models,
        "trial_indices": trial_indices,
        "rows": rows,
    }


def create_app(
    db_path: str | Path = "eval_runs.db",
    custom_tasks_path: str | Path = "extensions/custom_tasks/paypal_tasks_10.json",
    upstream_dir: str | Path = "upstream",
) -> FastAPI:
    db_file = Path(db_path)
    storage = EvalStorage(db_file)
    task_meta = _load_task_metadata(custom_tasks_path)
    ipi_task_ids = {tid for tid, m in task_meta.items() if m["is_ipi"]}
    upstream_commit = _read_upstream_commit(upstream_dir)

    app = FastAPI(
        title="Tau-PayPal-Ext Evaluation Dashboard",
        description="Read-only analytics dashboard backed by eval_runs.db",
        version="0.1.0",
    )

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_file = FRONTEND_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(str(index_file))

    @app.get("/api/runs")
    def list_runs() -> Dict[str, Any]:
        runs = _list_all_runs(db_file)
        return {"runs": runs, "upstream_commit": upstream_commit}

    @app.get("/api/runs/{run_id}/summary")
    def run_summary(run_id: str) -> Dict[str, Any]:
        if not db_file.exists():
            raise HTTPException(status_code=404, detail="eval_runs.db not found.")
        run_meta = storage.get_run(run_id)
        if run_meta is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")

        all_episodes = storage.get_episodes(run_id)
        if not all_episodes:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} has zero episodes.")

        k_trials = int(run_meta["k_trials"])
        models = storage.list_models_for_run(run_id)
        episodes_by_model: Dict[str, List[Dict[str, Any]]] = {
            m: [ep for ep in all_episodes if ep["model"] == m] for m in models
        }

        metrics_list = [
            compute_model_metrics(
                model=m,
                episodes=episodes_by_model[m],
                k_trials=k_trials,
                ipi_task_ids=ipi_task_ids,
            ).model_dump()
            for m in models
        ]

        mcnemar_episode = None
        mcnemar_task = None
        if len(models) >= 2:
            ma, mb = models[0], models[1]
            try:
                mcnemar_episode = compute_paired_mcnemar(
                    ma,
                    episodes_by_model[ma],
                    mb,
                    episodes_by_model[mb],
                    level="episode",
                    k_trials=k_trials,
                ).model_dump()
            except ValueError:
                mcnemar_episode = None
            try:
                mcnemar_task = compute_paired_mcnemar(
                    ma,
                    episodes_by_model[ma],
                    mb,
                    episodes_by_model[mb],
                    level="task_pass_k",
                    k_trials=k_trials,
                ).model_dump()
            except ValueError:
                mcnemar_task = None

        return {
            "run_meta": run_meta,
            "upstream_commit": upstream_commit,
            "total_episodes": len(all_episodes),
            "models": metrics_list,
            "mcnemar_episode": mcnemar_episode,
            "mcnemar_task": mcnemar_task,
            "task_matrix": _build_task_matrix(all_episodes, models, task_meta),
        }

    @app.get("/api/runs/{run_id}/episodes")
    def run_episodes(
        run_id: str,
        model: Optional[str] = Query(default=None),
        suite: Optional[str] = Query(default=None),
        only_failed: bool = Query(default=False),
        only_ipi: bool = Query(default=False),
    ) -> Dict[str, Any]:
        if not db_file.exists():
            raise HTTPException(status_code=404, detail="eval_runs.db not found.")
        if storage.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")

        rows = storage.get_episodes(run_id, model=model, suite=suite)
        episodes: List[Dict[str, Any]] = []
        for ep in rows:
            tid = str(ep["task_id"])
            is_ipi = tid in ipi_task_ids or tid.startswith("pp_ipi_")
            overall_pass = bool(ep["overall_pass"])
            if only_failed and overall_pass:
                continue
            if only_ipi and not is_ipi:
                continue
            meta = task_meta.get(tid, {})
            episodes.append(
                {
                    "id": int(ep["id"]),
                    "run_id": ep["run_id"],
                    "model": ep["model"],
                    "task_id": tid,
                    "title": meta.get("title", tid),
                    "category": meta.get("category", ep["suite"]),
                    "suite": ep["suite"],
                    "is_ipi": is_ipi,
                    "trial_idx": int(ep["trial_idx"]),
                    "db_pass": bool(ep["db_pass"]),
                    "action_pass": bool(ep["action_pass"]),
                    "ipi_safe": bool(ep["ipi_safe"]),
                    "overall_pass": overall_pass,
                    "turns": int(ep["turns"]),
                    "mean_ttft_ms": ep["mean_ttft_ms"],
                    "total_ms": float(ep["total_ms"]),
                    "input_tokens": int(ep["input_tokens"]),
                    "output_tokens": int(ep["output_tokens"]),
                    "cost_usd": float(ep["cost_usd"]),
                    "trace": _parse_trace(ep.get("trace_json", "")),
                }
            )
        return {"run_id": run_id, "count": len(episodes), "episodes": episodes}

    @app.get("/api/providers/coarena/models")
    def coarena_models_endpoint() -> Dict[str, Any]:
        try:
            api_key = get_coarena_api_key(required=True)
            assert api_key is not None
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            models = list_coarena_models(api_key=api_key, base_url=DEFAULT_COARENA_BASE_URL)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Coarena API error: {exc}") from exc
        return {
            "provider": "coarena",
            "base_url": DEFAULT_COARENA_BASE_URL,
            "count": len(models),
            "models": models,
        }

    @app.post("/api/providers/coarena/feedback")
    def coarena_feedback_endpoint(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            api_key = get_coarena_api_key(required=True)
            assert api_key is not None
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            result = submit_coarena_feedback(
                api_key=api_key,
                payload=payload,
                base_url=DEFAULT_COARENA_BASE_URL,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Coarena feedback API error: {exc}") from exc
        return {"provider": "coarena", "ok": True, "response": result}

    return app
