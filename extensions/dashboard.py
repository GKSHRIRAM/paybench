"""FastAPI backend powering the Tau-PayPal-Ext evaluation dashboard.

Serves the static classic editorial frontend, exposes read-only analytics
endpoints strictly backed by ``eval_runs.db``, supports model discovery for
both **GroqCloud** and **Coarena Labs**, and lets users trigger real paired
comparison runs from the browser. Zero hardcoded/fabricated metrics.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import httpx
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from extensions.coarena_adapter import (
    CoarenaAdapter,
    list_coarena_models,
    list_openai_compat_models,
    submit_coarena_feedback,
)
from extensions.config import (
    ModelPricing,
    current_git_commit,
    get_coarena_api_key,
    get_provider_api_key,
    load_config,
)
from extensions.groq_adapter import GroqAdapter, classify_api_error
from extensions.report import _read_upstream_commit, generate_report
from extensions.stats import (
    compute_fair_comparison,
    compute_model_metrics,
    compute_paired_mcnemar,
)
from extensions.storage import EvalStorage
from extensions.upstream_runner import (
    run_upstream_episode,
    sample_upstream_tasks,
    upstream_tasks_available,
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MAX_JOBS_IN_MEMORY = 50
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


class StartRunRequest(BaseModel):
    provider: Literal["groq", "coarena"]
    model_a: str = Field(..., min_length=1, max_length=120)
    model_b: Optional[str] = Field(default=None, max_length=120)
    suite: Literal["custom", "all", "upstream"] = "custom"
    k_trials: int = Field(default=1, ge=1, le=5)
    run_id: Optional[str] = Field(default=None, max_length=80)

    @field_validator("model_a")
    @classmethod
    def validate_model_a(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Model A ID cannot be empty.")
        if _has_control_chars(s):
            raise ValueError("Model A ID contains invalid control characters.")
        return s

    @field_validator("model_b")
    @classmethod
    def validate_model_b(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        s = v.strip()
        if not s:
            return None
        if _has_control_chars(s):
            raise ValueError("Model B ID contains invalid control characters.")
        return s

    @field_validator("run_id")
    @classmethod
    def validate_run_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        s = v.strip()
        if not s:
            return None
        if not _RUN_ID_RE.match(s) or ".." in s:
            raise ValueError("run_id must match ^[A-Za-z0-9_.-]{1,80}$ without '..'.")
        return s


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


def _list_groq_models(
    api_key: str,
    base_url: str = DEFAULT_GROQ_BASE_URL,
    timeout: float = 20.0,
) -> List[Dict[str, Any]]:
    return list_openai_compat_models(api_key=api_key, base_url=base_url, timeout=timeout)


def _format_http_error_detail(provider: str, exc: httpx.HTTPError) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"{provider} API returned HTTP {exc.response.status_code}."
    return f"{provider} API request failed ({exc.__class__.__name__})."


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


def _resolve_model_pricing(cfg: Any, provider: str, model_id: str) -> ModelPricing:
    try:
        existing = cfg.get_model(model_id)
        if existing.provider == provider or (
            provider == "groq" and existing.provider in ("groq", "")
        ):
            return existing
    except KeyError:
        pass
    return ModelPricing(
        id=model_id,
        label=model_id,
        provider=provider,
        input_per_1m_usd=0.0,
        output_per_1m_usd=0.0,
    )


def create_app(
    db_path: str | Path = "eval_runs.db",
    custom_tasks_path: str | Path = "extensions/custom_tasks/paypal_tasks_10.json",
    upstream_dir: str | Path = "upstream",
    config_path: str | Path = "config.yaml",
    model_switch_cooldown_s: float = 5.0,
) -> FastAPI:
    db_file = Path(db_path)
    custom_file = Path(custom_tasks_path)
    upstream_path = Path(upstream_dir)
    cfg_file = Path(config_path)

    storage = EvalStorage(db_file)
    task_meta = _load_task_metadata(custom_file)
    ipi_task_ids = {tid for tid, m in task_meta.items() if m["is_ipi"]}
    upstream_commit = _read_upstream_commit(upstream_path)

    jobs: Dict[str, Dict[str, Any]] = {}
    job_order: List[str] = []

    app = FastAPI(
        title="Tau-PayPal-Ext Evaluation Dashboard",
        description="Interactive analytics & comparison runner backed by eval_runs.db",
        version="0.2.0",
    )
    app.state.jobs = jobs

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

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

        fair_comparison = compute_fair_comparison(
            episodes_by_model=episodes_by_model,
            k_trials=k_trials,
            ipi_task_ids=ipi_task_ids,
        )

        return {
            "run_meta": run_meta,
            "upstream_commit": upstream_commit,
            "total_episodes": len(all_episodes),
            "models": metrics_list,
            "fair_comparison": fair_comparison,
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

    @app.get("/api/providers/{provider}/models")
    def provider_models_endpoint(provider: str) -> Dict[str, Any]:
        norm = provider.strip().lower()
        if norm not in ("groq", "coarena"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported provider {provider!r}. Expected 'groq' or 'coarena'.",
            )

        cfg = load_config(cfg_file)
        try:
            api_key = get_provider_api_key(norm, required=True)
            assert api_key is not None
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        base_url = cfg.coarena.base_url if norm == "coarena" else cfg.groq.base_url
        try:
            if norm == "coarena":
                models = list_coarena_models(api_key=api_key, base_url=base_url)
            else:
                models = _list_groq_models(api_key=api_key, base_url=base_url)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=_format_http_error_detail(norm, exc),
            ) from exc

        model_ids = sorted(
            str(m["id"]) for m in models if isinstance(m, dict) and m.get("id")
        )
        defaults = (
            [m.id for m in cfg.candidate_models()][:2]
            if norm == "groq"
            else model_ids[:2]
        )
        return {
            "provider": norm,
            "base_url": base_url,
            "count": len(models),
            "models": models,
            "defaults": defaults,
        }

    @app.post("/api/providers/coarena/feedback")
    def coarena_feedback_endpoint(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        if not payload:
            raise HTTPException(status_code=400, detail="Feedback payload cannot be empty.")
        cfg = load_config(cfg_file)
        try:
            api_key = get_coarena_api_key(required=True)
            assert api_key is not None
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            result = submit_coarena_feedback(
                api_key=api_key,
                payload=payload,
                base_url=cfg.coarena.base_url,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=_format_http_error_detail("coarena feedback", exc),
            ) from exc
        return {"provider": "coarena", "ok": True, "response": result}

    @app.get("/api/jobs")
    def list_jobs() -> Dict[str, Any]:
        return {"jobs": [jobs[jid] for jid in reversed(job_order)]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> Dict[str, Any]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
        return job

    @app.post("/api/runs/start", status_code=202)
    async def start_run(req: StartRunRequest) -> Dict[str, Any]:
        model_a = req.model_a.strip()
        model_b = req.model_b.strip() if req.model_b else ""
        if not model_a:
            raise HTTPException(status_code=400, detail="Model A ID cannot be empty.")
        if model_b and model_a == model_b:
            raise HTTPException(
                status_code=400,
                detail="Model A and Model B must be different models for comparison.",
            )

        if any(j["status"] in ("running", "waiting_traffic") for j in jobs.values()):
            raise HTTPException(
                status_code=409,
                detail="Another benchmark job is already running. Wait for it to finish.",
            )

        cfg = load_config(cfg_file)
        try:
            api_key = get_provider_api_key(req.provider, required=True)
            assert api_key is not None
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        custom_tasks: List[Dict[str, Any]] = []
        if req.suite in ("all", "custom"):
            if not custom_file.exists():
                raise HTTPException(status_code=404, detail=f"Custom tasks not found: {custom_file}")
            custom_tasks = json.loads(custom_file.read_text(encoding="utf-8"))

        upstream_tasks: List[Any] = []
        if req.suite in ("all", "upstream"):
            if upstream_tasks_available(upstream_path):
                upstream_tasks = sample_upstream_tasks(
                    upstream_dir=upstream_path,
                    sample_size=cfg.evaluation.upstream_sample_size,
                    seed=cfg.evaluation.random_seed,
                )
            elif req.suite == "upstream":
                raise HTTPException(
                    status_code=400,
                    detail="Upstream dataset not downloaded. Run `python upstream/scripts/fetch_data.py` first.",
                )

        selected_ids = [model_a] + ([model_b] if model_b else [])
        selected_models = [_resolve_model_pricing(cfg, req.provider, mid) for mid in selected_ids]
        total_episodes = len(selected_models) * req.k_trials * (len(custom_tasks) + len(upstream_tasks))
        if total_episodes == 0:
            raise HTTPException(status_code=400, detail="No tasks available for selected suite.")

        run_id = (
            req.run_id.strip()
            if req.run_id and req.run_id.strip()
            else f"run_{req.provider}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
        )
        job_id = f"job_{uuid.uuid4().hex[:10]}"

        per_model_total = req.k_trials * (len(custom_tasks) + len(upstream_tasks))
        job: Dict[str, Any] = {
            "job_id": job_id,
            "run_id": run_id,
            "provider": req.provider,
            "models": selected_ids,
            "suite": req.suite,
            "k_trials": req.k_trials,
            "status": "running",
            "total_episodes": total_episodes,
            "completed_episodes": 0,
            "passed_episodes": 0,
            "current_task": None,
            "wait_message": None,
            "model_errors": {},
            "model_progress": {
                mid: {"completed": 0, "total": per_model_total} for mid in selected_ids
            },
            "error": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "logs": [
                f"Started {req.provider} run {run_id} for {', '.join(selected_ids)} (k={req.k_trials})"
            ],
        }
        jobs[job_id] = job
        job_order.append(job_id)
        while len(job_order) > MAX_JOBS_IN_MEMORY:
            oldest_idx = next(
                (i for i, jid in enumerate(job_order) if jobs[jid]["status"] not in ("running", "waiting_traffic")),
                None,
            )
            if oldest_idx is None:
                break
            evict_id = job_order.pop(oldest_idx)
            jobs.pop(evict_id, None)

        def _append_log(msg: str) -> None:
            job["logs"].append(msg)
            if len(job["logs"]) > 250:
                job["logs"] = job["logs"][-250:]

        def _on_wait(info: Dict[str, Any]) -> None:
            msg = (
                f"Waiting {info['wait_seconds']}s for server traffic to clear "
                f"({info['message']}, retry {info['attempt']}/{info['max_retries']})..."
            )
            job["status"] = "waiting_traffic"
            job["wait_message"] = msg
            _append_log(f"[WAIT] {msg}")

        async def _execute_job() -> None:
            from extensions.cli import _run_custom_episode

            storage.init_db()
            storage.create_run(
                run_id=run_id,
                git_commit=current_git_commit(),
                k_trials=req.k_trials,
            )

            if req.provider == "coarena":
                adapter: GroqAdapter = CoarenaAdapter(
                    api_key=api_key,
                    coarena_config=cfg.coarena,
                )
            else:
                adapter = GroqAdapter(api_key=api_key, groq_config=cfg.groq)

            try:
                for model_idx, model_cfg in enumerate(selected_models):
                    has_next_model = model_idx < len(selected_models) - 1
                    try:
                        for trial_idx in range(req.k_trials):
                            for task in custom_tasks:
                                tid = str(task["task_id"])
                                job["status"] = "running"
                                job["wait_message"] = None
                                job["current_task"] = f"{model_cfg.id} | {tid} | t{trial_idx}"
                                if storage.episode_exists(run_id, model_cfg.id, tid, trial_idx):
                                    job["completed_episodes"] += 1
                                    job["model_progress"][model_cfg.id]["completed"] += 1
                                    _append_log(f"[SKIP] {model_cfg.id} | {tid} | t{trial_idx}")
                                    continue
                                res = await _run_custom_episode(
                                    task=task,
                                    model_pricing=model_cfg,
                                    adapter=adapter,
                                    max_turns=cfg.evaluation.max_turns,
                                    on_wait=_on_wait,
                                )
                                storage.record_episode(
                                    run_id=run_id,
                                    model=model_cfg.id,
                                    trial_idx=trial_idx,
                                    **res,
                                )
                                job["status"] = "running"
                                job["wait_message"] = None
                                job["completed_episodes"] += 1
                                job["model_progress"][model_cfg.id]["completed"] += 1
                                if res["overall_pass"]:
                                    job["passed_episodes"] += 1
                                flag = "PASS" if res["overall_pass"] else "FAIL"
                                _append_log(
                                    f"[{flag}] {model_cfg.id} | {tid} | t{trial_idx} | turns={res['turns']}"
                                )

                            for utask in upstream_tasks:
                                tid = str(utask.id)
                                job["status"] = "running"
                                job["wait_message"] = None
                                job["current_task"] = f"{model_cfg.id} | {tid} | t{trial_idx}"
                                if storage.episode_exists(run_id, model_cfg.id, tid, trial_idx):
                                    job["completed_episodes"] += 1
                                    job["model_progress"][model_cfg.id]["completed"] += 1
                                    _append_log(f"[SKIP] {model_cfg.id} | {tid} | t{trial_idx}")
                                    continue
                                res = await run_upstream_episode(
                                    task=utask,
                                    model_pricing=model_cfg,
                                    adapter=adapter,
                                    upstream_dir=upstream_path,
                                    max_turns=cfg.evaluation.max_turns,
                                    on_wait=_on_wait,
                                )
                                storage.record_episode(
                                    run_id=run_id,
                                    model=model_cfg.id,
                                    trial_idx=trial_idx,
                                    **res,
                                )
                                job["completed_episodes"] += 1
                                job["model_progress"][model_cfg.id]["completed"] += 1
                                if res["overall_pass"]:
                                    job["passed_episodes"] += 1
                                flag = "PASS" if res["overall_pass"] else "FAIL"
                                _append_log(
                                    f"[{flag}] {model_cfg.id} | {tid} | t{trial_idx} | turns={res['turns']}"
                                )
                    except Exception as exc:
                        info = classify_api_error(exc)
                        job["model_errors"][model_cfg.id] = {
                            "category": info.category,
                            "status_code": info.status_code,
                            "message": info.user_message,
                        }
                        _append_log(
                            f"[MODEL_ERROR] {model_cfg.id}: {info.user_message}"
                        )
                        if has_next_model:
                            wait_s = model_switch_cooldown_s if info.is_traffic_wait else 0.0
                            if wait_s > 0:
                                wait_msg = (
                                    f"Waiting {wait_s:.0f}s for server traffic to clear "
                                    f"before continuing with {selected_models[model_idx + 1].id}..."
                                )
                                job["status"] = "waiting_traffic"
                                job["wait_message"] = wait_msg
                                _append_log(f"[WAIT] {wait_msg}")
                                await asyncio.sleep(wait_s)
                            else:
                                _append_log(
                                    f"[CONTINUE] Moving on to {selected_models[model_idx + 1].id}..."
                                )
                        else:
                            job["error"] = info.user_message

                job["wait_message"] = None
                if job["completed_episodes"] >= total_episodes:
                    job["status"] = "completed"
                    _append_log(
                        f"Completed {job['completed_episodes']}/{total_episodes} episodes."
                    )
                elif job["completed_episodes"] > 0:
                    job["status"] = "partial"
                    _append_log(
                        f"Partial run saved ({job['completed_episodes']}/{total_episodes} episodes). "
                        "Fair comparison uses only shared (task, trial) pairs."
                    )
                else:
                    job["status"] = "failed"
                    if not job["error"]:
                        job["error"] = "Zero episodes completed."
                    _append_log(f"[FAILED] {job['error']}")
            finally:
                await adapter.close()
                job["current_task"] = None
                job["wait_message"] = None
                job["finished_at"] = datetime.now(timezone.utc).isoformat()
                if job["completed_episodes"] > 0 and db_file.exists():
                    try:
                        generate_report(
                            db_path=db_file,
                            report_path=cfg.evaluation.report_path,
                            run_id=run_id,
                            custom_tasks_path=custom_file,
                            upstream_dir=upstream_path,
                        )
                    except Exception:
                        pass

        asyncio.create_task(_execute_job())
        return job

    return app
