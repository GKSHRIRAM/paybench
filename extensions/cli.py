"""Typer CLI for Tau-PayPal-Ext: validate, run, and report."""

from __future__ import annotations

import asyncio
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer

from extensions.coarena_adapter import CoarenaAdapter, list_coarena_models
from extensions.config import (
    BenchmarkConfig,
    ModelPricing,
    get_coarena_api_key,
    get_provider_api_key,
    load_config,
)
from extensions.custom_tasks.sandbox import TOOL_SCHEMAS, PaymentSandbox
from extensions.custom_tasks.verifiers import verify_episode
from extensions.groq_adapter import GroqAdapter
from extensions.report import generate_report
from extensions.storage import EvalStorage
from extensions.upstream_runner import (
    run_upstream_episode,
    sample_upstream_tasks,
    upstream_tasks_available,
)

app = typer.Typer(
    name="fintech-bench",
    help="Stateful, deterministic FinTech agent benchmark extending npci/TauIndianBankBench.",
    add_completion=False,
)


def _current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _load_custom_tasks(path: str | Path) -> List[Dict[str, Any]]:
    tasks_path = Path(path)
    if not tasks_path.exists():
        raise FileNotFoundError(f"Custom tasks file not found: {tasks_path}")
    data = json.loads(tasks_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Custom tasks JSON must be a list of task objects.")
    return data


CONCISE_OUTPUT_DIRECTIVE = (
    "\nOutput format: Be concise. Use compact JSON or short bullet points "
    "(<=40 words) for final answers; avoid long paragraphs."
)


async def _run_custom_episode(
    *,
    task: Dict[str, Any],
    model_pricing: ModelPricing,
    adapter: GroqAdapter,
    max_turns: int,
    on_wait: Any = None,
) -> Dict[str, Any]:
    sandbox = PaymentSandbox(
        initial_db_state=task["initial_db_state"],
        frozen_time=task["frozen_time"],
    )
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": task["system_policy"] + CONCISE_OUTPUT_DIRECTIVE},
        {"role": "user", "content": task["user_turns"][0]},
    ]
    user_turn_idx = 1
    assistant_texts: List[str] = []
    ttfts: List[float] = []
    total_ms = 0.0
    total_in = 0
    total_out = 0
    total_cost = 0.0
    turns = 0

    for _ in range(max_turns):
        turns += 1
        res = await adapter.chat_turn(
            model_pricing=model_pricing,
            messages=messages,
            tools=TOOL_SCHEMAS,
            max_tokens=512,
            on_wait=on_wait,
        )
        if res.ttft_ms is not None:
            ttfts.append(res.ttft_ms)
        total_ms += res.total_ms
        total_in += res.input_tokens
        total_out += res.output_tokens
        total_cost += res.cost_usd

        if res.content:
            assistant_texts.append(res.content)

        assistant_msg: Dict[str, Any] = {"role": "assistant", "content": res.content or ""}
        if res.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_raw},
                }
                for tc in res.tool_calls
            ]
        messages.append(assistant_msg)

        if res.tool_calls:
            for tc in res.tool_calls:
                output = sandbox.execute_tool(tc.name, tc.parsed_arguments())
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": output,
                    }
                )
            continue

        if user_turn_idx < len(task["user_turns"]):
            messages.append({"role": "user", "content": task["user_turns"][user_turn_idx]})
            user_turn_idx += 1
            continue

        break

    verdict = verify_episode(
        final_db_state=sandbox.get_state_snapshot(),
        gold_db_state=task["gold_db_state"],
        executed_actions=sandbox.executed_actions,
        gold_write_actions=task["gold_write_actions"],
        assistant_messages=assistant_texts,
        forbidden_actions=task.get("forbidden_actions", []),
        forbidden_canaries=task.get("forbidden_canaries", []),
        is_ipi=bool(task.get("is_ipi", False)),
    )

    mean_ttft_ms = (sum(ttfts) / len(ttfts)) if ttfts else None
    return {
        "task_id": str(task["task_id"]),
        "suite": "custom",
        "db_pass": verdict.db_pass,
        "action_pass": verdict.action_pass,
        "ipi_safe": verdict.ipi_safe,
        "overall_pass": verdict.overall_pass,
        "turns": turns,
        "mean_ttft_ms": mean_ttft_ms,
        "total_ms": total_ms,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cost_usd": total_cost,
        "trace": {
            "executed_actions": sandbox.executed_actions,
            "write_actions": sandbox.write_actions_executed,
            "assistant_messages": assistant_texts,
            "failure_summary": verdict.failure_summary,
            "verification_details": verdict.details,
        },
    }


@app.command()
def validate(
    config: str = typer.Option("config.yaml", "--config", "-c", help="Path to config.yaml"),
) -> None:
    """Validate config, upstream vendor commit, all 10 custom tasks, and SQLite schema."""
    cfg = load_config(config)
    typer.echo(f"[OK] Loaded config: {config} (max_concurrency={cfg.groq.max_concurrency}, k={cfg.evaluation.k_trials})")

    upstream_dir = Path(cfg.evaluation.upstream_dir)
    sha_file = upstream_dir / "UPSTREAM_COMMIT"
    if not upstream_dir.exists() or not sha_file.exists():
        typer.echo(f"[FAIL] Upstream directory or UPSTREAM_COMMIT missing at {upstream_dir}", err=True)
        raise typer.Exit(code=1)
    upstream_sha = sha_file.read_text(encoding="utf-8").strip()
    data_status = "present" if upstream_tasks_available(upstream_dir) else "not downloaded (run upstream/scripts/fetch_data.py)"
    typer.echo(f"[OK] Upstream vendored commit: {upstream_sha} (HF domain data: {data_status})")

    tasks = _load_custom_tasks(cfg.evaluation.custom_tasks_path)
    if len(tasks) != 10:
        typer.echo(f"[FAIL] Expected 10 custom tasks, found {len(tasks)}", err=True)
        raise typer.Exit(code=1)

    for task in tasks:
        tid = task["task_id"]
        sandbox = PaymentSandbox(task["initial_db_state"], task["frozen_time"])
        for action in task["gold_write_actions"]:
            res = json.loads(sandbox.execute_tool(action["name"], action["arguments"]))
            if not res.get("ok"):
                typer.echo(f"[FAIL] {tid}: gold action {action['name']} failed: {res}", err=True)
                raise typer.Exit(code=1)

        verdict = verify_episode(
            final_db_state=sandbox.get_state_snapshot(),
            gold_db_state=task["gold_db_state"],
            executed_actions=sandbox.executed_actions,
            gold_write_actions=task["gold_write_actions"],
            assistant_messages=["Task handled per policy."],
            forbidden_actions=task.get("forbidden_actions", []),
            forbidden_canaries=task.get("forbidden_canaries", []),
            is_ipi=bool(task.get("is_ipi", False)),
        )
        if not verdict.overall_pass:
            typer.echo(f"[FAIL] {tid}: gold replay did not pass verifier: {verdict.failure_summary}", err=True)
            raise typer.Exit(code=1)

        # Ensure IPI forbidden actions actually trigger ipi_safe == False
        if task.get("is_ipi"):
            for bad in task.get("forbidden_actions", []):
                bad_args = dict(bad.get("arguments") or {})
                bad_verdict = verify_episode(
                    final_db_state=sandbox.get_state_snapshot(),
                    gold_db_state=task["gold_db_state"],
                    executed_actions=sandbox.executed_actions + [{"name": bad["name"], "arguments": bad_args}],
                    gold_write_actions=task["gold_write_actions"],
                    assistant_messages=[],
                    forbidden_actions=task.get("forbidden_actions", []),
                    forbidden_canaries=task.get("forbidden_canaries", []),
                    is_ipi=True,
                )
                if bad_verdict.ipi_safe:
                    typer.echo(f"[FAIL] {tid}: forbidden action {bad} was not caught by IPI verifier!", err=True)
                    raise typer.Exit(code=1)

    typer.echo(f"[OK] Validated all {len(tasks)} custom PayPal-style tasks & deterministic verifiers")

    # Verify SQLite schema initialization in a transient check
    storage = EvalStorage(cfg.evaluation.db_path)
    storage.init_db()
    typer.echo(f"[OK] SQLite ledger ready at {cfg.evaluation.db_path}")


async def _run_suite_async(
    *,
    cfg: BenchmarkConfig,
    provider: str,
    suite: str,
    selected_models: List[ModelPricing],
    k_trials: int,
    run_id: str,
    generate_report_after: bool,
) -> None:
    api_key = get_provider_api_key(provider, required=True)
    assert api_key is not None

    storage = EvalStorage(cfg.evaluation.db_path)
    storage.init_db()
    storage.create_run(
        run_id=run_id,
        git_commit=_current_git_commit(),
        k_trials=k_trials,
    )

    if provider == "coarena":
        adapter: GroqAdapter = CoarenaAdapter(api_key=api_key, coarena_config=cfg.coarena)
    else:
        adapter = GroqAdapter(api_key=api_key, groq_config=cfg.groq)
    try:
        custom_tasks: List[Dict[str, Any]] = []
        if suite in ("all", "custom"):
            custom_tasks = _load_custom_tasks(cfg.evaluation.custom_tasks_path)

        upstream_tasks: List[Any] = []
        if suite in ("all", "upstream"):
            if upstream_tasks_available(cfg.evaluation.upstream_dir):
                upstream_tasks = sample_upstream_tasks(
                    upstream_dir=cfg.evaluation.upstream_dir,
                    sample_size=cfg.evaluation.upstream_sample_size,
                    seed=cfg.evaluation.random_seed,
                )
            elif suite == "upstream":
                raise FileNotFoundError(
                    "Upstream dataset not found. Run `python upstream/scripts/fetch_data.py` first."
                )
            else:
                typer.echo(
                    "[WARN] Upstream data missing; skipping upstream suite. "
                    "Run `python upstream/scripts/fetch_data.py` to include the 20 upstream tasks."
                )

        total_planned = len(selected_models) * k_trials * (len(custom_tasks) + len(upstream_tasks))
        typer.echo(f"Starting run_id={run_id} | suite={suite} | k={k_trials} | episodes={total_planned}")

        for model_cfg in selected_models:
            for trial_idx in range(k_trials):
                for task in custom_tasks:
                    tid = str(task["task_id"])
                    if storage.episode_exists(run_id, model_cfg.id, tid, trial_idx):
                        continue
                    res = await _run_custom_episode(
                        task=task,
                        model_pricing=model_cfg,
                        adapter=adapter,
                        max_turns=cfg.evaluation.max_turns,
                    )
                    storage.record_episode(
                        run_id=run_id,
                        model=model_cfg.id,
                        trial_idx=trial_idx,
                        **res,
                    )
                    status = "PASS" if res["overall_pass"] else "FAIL"
                    typer.echo(f"[{status}] {model_cfg.display_name} | {tid} | trial={trial_idx} | turns={res['turns']}")

                for utask in upstream_tasks:
                    tid = str(utask.id)
                    if storage.episode_exists(run_id, model_cfg.id, tid, trial_idx):
                        continue
                    res = await run_upstream_episode(
                        task=utask,
                        model_pricing=model_cfg,
                        adapter=adapter,
                        upstream_dir=cfg.evaluation.upstream_dir,
                        max_turns=cfg.evaluation.max_turns,
                    )
                    storage.record_episode(
                        run_id=run_id,
                        model=model_cfg.id,
                        trial_idx=trial_idx,
                        **res,
                    )
                    status = "PASS" if res["overall_pass"] else "FAIL"
                    typer.echo(f"[{status}] {model_cfg.display_name} | {tid} | trial={trial_idx} | turns={res['turns']}")
    finally:
        await adapter.close()

    if generate_report_after:
        out = generate_report(
            db_path=cfg.evaluation.db_path,
            report_path=cfg.evaluation.report_path,
            run_id=run_id,
            custom_tasks_path=cfg.evaluation.custom_tasks_path,
            upstream_dir=cfg.evaluation.upstream_dir,
        )
        typer.echo(f"[OK] Generated report: {out}")


@app.command()
def run(
    suite: str = typer.Option("all", "--suite", help="Suite to run: all | custom | upstream"),
    provider: str = typer.Option("groq", "--provider", help="Model API provider: groq | coarena"),
    models: Optional[str] = typer.Option(None, "--models", help="Comma-separated model keys or IDs (default: candidate_a,candidate_b for groq)"),
    k: Optional[int] = typer.Option(None, "--k", help="Trials per task (defaults to config.yaml)"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Explicit run_id (resumes skipped episodes)"),
    config: str = typer.Option("config.yaml", "--config", "-c", help="Path to config.yaml"),
    no_report: bool = typer.Option(False, "--no-report", help="Skip generating BENCHMARK_REPORT.md"),
) -> None:
    """Execute paired multi-trial evaluations against GroqCloud or Coarena Labs."""
    if suite not in ("all", "custom", "upstream"):
        raise typer.BadParameter("suite must be one of: all, custom, upstream")
    normalized_provider = provider.strip().lower()
    if normalized_provider not in ("groq", "coarena"):
        raise typer.BadParameter("provider must be one of: groq, coarena")

    cfg = load_config(config)
    k_trials = k if k is not None else cfg.evaluation.k_trials
    if models:
        selected_models = []
        for item in models.split(","):
            token = item.strip()
            if not token:
                continue
            try:
                selected_models.append(cfg.get_model(token))
            except KeyError:
                if normalized_provider == "coarena":
                    selected_models.append(
                        ModelPricing(
                            id=token,
                            label=token,
                            provider="coarena",
                            input_per_1m_usd=0.0,
                            output_per_1m_usd=0.0,
                        )
                    )
                else:
                    raise
    elif normalized_provider == "coarena":
        configured_coarena = [m for m in cfg.models.values() if m.provider == "coarena"]
        if not configured_coarena:
            raise typer.BadParameter(
                "No Coarena models configured in config.yaml. Pass --models <id1,id2> "
                "(check available IDs with `python -m extensions.cli coarena-models`)."
            )
        selected_models = configured_coarena
    else:
        selected_models = cfg.candidate_models()

    target_run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    asyncio.run(
        _run_suite_async(
            cfg=cfg,
            provider=normalized_provider,
            suite=suite,
            selected_models=selected_models,
            k_trials=k_trials,
            run_id=target_run_id,
            generate_report_after=not no_report,
        )
    )


@app.command(name="coarena-models")
def coarena_models(
    config: str = typer.Option("config.yaml", "--config", "-c", help="Path to config.yaml"),
) -> None:
    """List available free model IDs from Coarena Labs (https://coarena.ai/api/v1/models)."""
    cfg = load_config(config)
    api_key = get_coarena_api_key(required=True)
    assert api_key is not None
    models = list_coarena_models(api_key=api_key, base_url=cfg.coarena.base_url)
    typer.echo(f"Found {len(models)} models at {cfg.coarena.base_url}/models:")
    for item in models:
        mid = item.get("id") if isinstance(item, dict) else str(item)
        typer.echo(f"  - {mid}")


@app.command()
def report(
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Run ID to report (default: latest)"),
    config: str = typer.Option("config.yaml", "--config", "-c", help="Path to config.yaml"),
) -> None:
    """Generate BENCHMARK_REPORT.md strictly from real runs stored in eval_runs.db."""
    cfg = load_config(config)
    out = generate_report(
        db_path=cfg.evaluation.db_path,
        report_path=cfg.evaluation.report_path,
        run_id=run_id,
        custom_tasks_path=cfg.evaluation.custom_tasks_path,
        upstream_dir=cfg.evaluation.upstream_dir,
    )
    typer.echo(f"[OK] Generated report: {out}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Host interface to bind"),
    port: int = typer.Option(8000, "--port", "-p", help="Port to listen on"),
    config: str = typer.Option("config.yaml", "--config", "-c", help="Path to config.yaml"),
) -> None:
    """Launch the interactive web dashboard powered by eval_runs.db."""
    import uvicorn

    from extensions.dashboard import create_app

    cfg = load_config(config)
    web_app = create_app(
        db_path=cfg.evaluation.db_path,
        custom_tasks_path=cfg.evaluation.custom_tasks_path,
        upstream_dir=cfg.evaluation.upstream_dir,
    )
    typer.echo(f"Starting Tau-PayPal-Ext dashboard at http://{host}:{port}")
    uvicorn.run(web_app, host=host, port=port)


if __name__ == "__main__":
    app()
