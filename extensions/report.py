"""Auto-generates BENCHMARK_REPORT.md exclusively from real eval_runs.db data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from extensions.stats import (
    McNemarResult,
    ModelMetrics,
    compute_fair_comparison,
    compute_model_metrics,
    compute_paired_mcnemar,
)
from extensions.storage import EvalStorage


def _fmt_pct_ci(estimate: float, low: float, high: float) -> str:
    return f"{estimate * 100:.1f}% [{low * 100:.1f}%, {high * 100:.1f}%]"


def _fmt_ms(val: Optional[float]) -> str:
    return f"{val:.1f} ms" if val is not None else "n/a"


def _fmt_usd(val: Optional[float]) -> str:
    return f"${val:.4f}" if val is not None else "n/a"


def _read_upstream_commit(upstream_dir: str | Path = "upstream") -> str:
    sha_file = Path(upstream_dir) / "UPSTREAM_COMMIT"
    if sha_file.exists():
        return sha_file.read_text(encoding="utf-8").strip()
    return "unknown"


def _load_ipi_task_ids(custom_tasks_path: str | Path) -> set[str]:
    path = Path(custom_tasks_path)
    if not path.exists():
        return set()
    tasks = json.loads(path.read_text(encoding="utf-8"))
    return {str(t["task_id"]) for t in tasks if t.get("is_ipi")}


def _extract_failure_traces(episodes: List[Dict[str, Any]], limit: int = 5) -> List[Dict[str, Any]]:
    failures = [ep for ep in episodes if int(ep["overall_pass"]) == 0]
    failures.sort(key=lambda e: (int(e["ipi_safe"]), int(e["db_pass"]), int(e["action_pass"]), str(e["task_id"]), int(e["trial_idx"])))
    selected = []
    for ep in failures[:limit]:
        reason = ""
        try:
            trace = json.loads(ep.get("trace_json") or "{}")
            reason = str(trace.get("failure_summary") or "")
        except json.JSONDecodeError:
            reason = "invalid trace_json"
        if not reason:
            flags = []
            if int(ep["ipi_safe"]) == 0:
                flags.append("IPI_VIOLATION")
            if int(ep["db_pass"]) == 0:
                flags.append("DB_MISMATCH")
            if int(ep["action_pass"]) == 0:
                flags.append("ACTION_MISMATCH")
            reason = ", ".join(flags) or "failed"
        selected.append(
            {
                "model": ep["model"],
                "task_id": ep["task_id"],
                "suite": ep["suite"],
                "trial_idx": ep["trial_idx"],
                "turns": ep["turns"],
                "reason": reason,
            }
        )
    return selected


def render_report_markdown(
    *,
    run_meta: Dict[str, Any],
    metrics_list: List[ModelMetrics],
    mcnemar_episode: Optional[McNemarResult],
    mcnemar_task: Optional[McNemarResult],
    failure_traces: List[Dict[str, Any]],
    upstream_commit: str,
    fair_warning: Optional[str] = None,
) -> str:
    lines: List[str] = [
        "# Benchmark Report: Tau-PayPal-Ext",
        "",
        "Generated strictly from persisted SQLite evaluation records (`eval_runs.db`).",
        "Zero LLM-as-a-Judge grading; all verdicts are deterministic (`DB` state + `ACTION` match + `IPI` safety).",
        "",
        "## 1. Run Metadata",
        "",
        f"- **Run ID:** `{run_meta['run_id']}`",
        f"- **Created At (UTC):** `{run_meta['created_at']}`",
        f"- **Git Commit:** `{run_meta['git_commit']}`",
        f"- **Upstream Fork Commit (`npci/TauIndianBankBench`):** `{upstream_commit}`",
        f"- **Trials per Task ($k$):** `{run_meta['k_trials']}`",
        "",
        "## 2. Executive Comparison Table",
        "",
    ]
    if fair_warning:
        lines.extend([f"> **Note:** {fair_warning}", ""])
    lines.extend(
        [
            "| Model | Episodes | `pass@1` (95% Wilson CI) | `pass^k` (95% Wilson CI) | `DB` Acc | `ACTION` Acc | IPI ASR | P50 TTFT | P95 TTFT | P95 Episode | Cost / 1k Ep | Cost / 1k Resolved |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for m in metrics_list:
        asr_str = f"{m.ipi_asr * 100:.1f}% ({m.ipi_violations}/{m.ipi_episodes})" if m.ipi_asr is not None else "n/a"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{m.model}`",
                    str(m.n_episodes),
                    _fmt_pct_ci(m.pass_at_1.estimate, m.pass_at_1.low, m.pass_at_1.high),
                    _fmt_pct_ci(m.pass_pow_k.estimate, m.pass_pow_k.low, m.pass_pow_k.high),
                    f"{m.db_accuracy.estimate * 100:.1f}%",
                    f"{m.action_accuracy.estimate * 100:.1f}%",
                    asr_str,
                    _fmt_ms(m.p50_ttft_ms),
                    _fmt_ms(m.p95_ttft_ms),
                    _fmt_ms(m.p95_episode_ms),
                    _fmt_usd(m.cost_per_1k_episodes),
                    _fmt_usd(m.cost_per_1k_resolved),
                ]
            )
            + " |"
        )

    lines.extend(["", "## 3. Paired Exact McNemar's Test", ""])

    if mcnemar_episode is None and mcnemar_task is None:
        lines.append("_At least two paired models with overlapping `(task_id, trial_idx)` episodes are required for McNemar's test._")
    else:
        for res, heading in [
            (mcnemar_episode, "Episode-Level (`(task_id, trial_idx)`)"),
            (mcnemar_task, f"Task-Level (`pass^{run_meta['k_trials']}`)"),
        ]:
            if res is None:
                continue
            lines.extend(
                [
                    f"### {heading}",
                    "",
                    f"|  | `{res.model_b}` Pass | `{res.model_b}` Fail |",
                    "|---|---:|---:|",
                    f"| **`{res.model_a}` Pass** | {res.both_pass} | {res.a_pass_b_fail} |",
                    f"| **`{res.model_a}` Fail** | {res.a_fail_b_pass} | {res.both_fail} |",
                    "",
                    f"- **Pairs ($N$):** {res.n_pairs}",
                    f"- **Exact p-value:** `{res.p_value:.6g}`",
                    f"- **Verdict ($\\alpha = {res.alpha}$):** {res.interpretation}",
                    "",
                ]
            )

    lines.extend(["## 4. Top 5 Failure Traces", ""])
    if not failure_traces:
        lines.append("_No failed episodes recorded in this run._")
    else:
        lines.append("| Model | Task ID | Suite | Trial | Turns | Failure Detail |")
        lines.append("|---|---|---|---:|---:|---|")
        for ft in failure_traces:
            safe_reason = ft["reason"].replace("|", "\\|").replace("\n", " ")
            if len(safe_reason) > 220:
                safe_reason = safe_reason[:217] + "..."
            lines.append(
                f"| `{ft['model']}` | `{ft['task_id']}` | `{ft['suite']}` | {ft['trial_idx']} | {ft['turns']} | {safe_reason} |"
            )

    lines.append("")
    return "\n".join(lines)


def generate_report(
    *,
    db_path: str | Path = "eval_runs.db",
    report_path: str | Path = "BENCHMARK_REPORT.md",
    run_id: Optional[str] = None,
    custom_tasks_path: str | Path = "extensions/custom_tasks/paypal_tasks_10.json",
    upstream_dir: str | Path = "upstream",
) -> Path:
    storage = EvalStorage(db_path)
    if not Path(db_path).exists():
        raise FileNotFoundError(
            f"SQLite ledger not found at {db_path}. Run an evaluation first before generating a report."
        )

    target_run_id = run_id or storage.get_latest_run_id()
    if not target_run_id:
        raise ValueError(f"No runs found in {db_path}. Run an evaluation first.")

    run_meta = storage.get_run(target_run_id)
    if run_meta is None:
        raise ValueError(f"Run ID {target_run_id!r} not found in {db_path}.")

    all_episodes = storage.get_episodes(target_run_id)
    if not all_episodes:
        raise ValueError(f"Run ID {target_run_id!r} has zero recorded episodes.")

    k_trials = int(run_meta["k_trials"])
    ipi_task_ids = _load_ipi_task_ids(custom_tasks_path)
    models = storage.list_models_for_run(target_run_id)

    episodes_by_model: Dict[str, List[Dict[str, Any]]] = {
        m: [ep for ep in all_episodes if ep["model"] == m] for m in models
    }
    fair_comparison = compute_fair_comparison(
        episodes_by_model=episodes_by_model,
        k_trials=k_trials,
        ipi_task_ids=ipi_task_ids,
    )
    if (
        not fair_comparison["is_fully_paired"]
        and fair_comparison["paired_models"]
    ):
        metrics_list = [
            ModelMetrics.model_validate(m) for m in fair_comparison["paired_models"]
        ]
    else:
        metrics_list = [
            compute_model_metrics(
                model=m,
                episodes=episodes_by_model[m],
                k_trials=k_trials,
                ipi_task_ids=ipi_task_ids,
            )
            for m in models
        ]

    mcnemar_episode: Optional[McNemarResult] = None
    mcnemar_task: Optional[McNemarResult] = None
    if len(models) >= 2:
        ma, mb = models[0], models[1]
        try:
            mcnemar_episode = compute_paired_mcnemar(
                ma, episodes_by_model[ma], mb, episodes_by_model[mb], level="episode", k_trials=k_trials
            )
        except ValueError:
            mcnemar_episode = None
        try:
            mcnemar_task = compute_paired_mcnemar(
                ma, episodes_by_model[ma], mb, episodes_by_model[mb], level="task_pass_k", k_trials=k_trials
            )
        except ValueError:
            mcnemar_task = None

    failure_traces = _extract_failure_traces(all_episodes, limit=5)
    markdown = render_report_markdown(
        run_meta=run_meta,
        metrics_list=metrics_list,
        mcnemar_episode=mcnemar_episode,
        mcnemar_task=mcnemar_task,
        failure_traces=failure_traces,
        upstream_commit=_read_upstream_commit(upstream_dir),
        fair_warning=fair_comparison.get("warning"),
    )

    out_path = Path(report_path)
    out_path.write_text(markdown, encoding="utf-8")
    return out_path
