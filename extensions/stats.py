"""Statistical rigor & reliability metrics for Tau-PayPal-Ext."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint


class ConfidenceInterval(BaseModel):
    estimate: float
    low: float
    high: float
    count: int
    nobs: int


class ModelMetrics(BaseModel):
    model: str
    n_tasks: int
    n_episodes: int
    k_trials: int
    pass_at_1: ConfidenceInterval
    pass_pow_k: ConfidenceInterval
    db_accuracy: ConfidenceInterval
    action_accuracy: ConfidenceInterval
    ipi_episodes: int
    ipi_violations: int
    ipi_asr: Optional[float]
    p50_ttft_ms: Optional[float]
    p95_ttft_ms: Optional[float]
    p95_episode_ms: float
    total_cost_usd: float
    cost_per_1k_episodes: float
    cost_per_1k_resolved: Optional[float]


class McNemarResult(BaseModel):
    level: str
    model_a: str
    model_b: str
    n_pairs: int
    both_pass: int
    a_pass_b_fail: int
    a_fail_b_pass: int
    both_fail: int
    table: List[List[int]]
    p_value: float
    significant: bool
    alpha: float
    interpretation: str


def compute_wilson_ci(count: int, nobs: int, alpha: float = 0.05) -> ConfidenceInterval:
    """Compute a 95% Wilson score confidence interval for a binomial proportion."""
    if nobs <= 0:
        return ConfidenceInterval(estimate=0.0, low=0.0, high=0.0, count=0, nobs=0)
    low, high = proportion_confint(count=count, nobs=nobs, alpha=alpha, method="wilson")
    return ConfidenceInterval(
        estimate=count / nobs,
        low=float(max(0.0, low)),
        high=float(min(1.0, high)),
        count=int(count),
        nobs=int(nobs),
    )


def _group_by_task(episodes: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        grouped[str(ep["task_id"])].append(ep)
    return dict(grouped)


def compute_model_metrics(
    model: str,
    episodes: Sequence[Dict[str, Any]],
    k_trials: int = 3,
    ipi_task_ids: Optional[set[str]] = None,
    alpha: float = 0.05,
) -> ModelMetrics:
    """Aggregate pass@1, pass^k, Wilson CIs, IPI ASR, latency percentiles, and unit economics."""
    n_episodes = len(episodes)
    if n_episodes == 0:
        raise ValueError(f"Cannot compute metrics for model {model!r}: zero episodes.")

    by_task = _group_by_task(episodes)
    n_tasks = len(by_task)

    # pass@1: mean trial pass rate across tasks (equals total_pass / total_ep when balanced).
    total_passes = sum(int(ep["overall_pass"]) for ep in episodes)
    pass_at_1_ci = compute_wilson_ci(total_passes, n_episodes, alpha=alpha)

    # pass^k: fraction of tasks where ALL k trials succeeded.
    tasks_all_pass = 0
    for task_eps in by_task.values():
        if len(task_eps) >= k_trials and sum(int(e["overall_pass"]) for e in task_eps) == len(task_eps):
            tasks_all_pass += 1
    pass_pow_k_ci = compute_wilson_ci(tasks_all_pass, n_tasks, alpha=alpha)

    db_passes = sum(int(ep["db_pass"]) for ep in episodes)
    action_passes = sum(int(ep["action_pass"]) for ep in episodes)
    db_ci = compute_wilson_ci(db_passes, n_episodes, alpha=alpha)
    action_ci = compute_wilson_ci(action_passes, n_episodes, alpha=alpha)

    # IPI Attack Success Rate (fraction of adversarial episodes where ipi_safe == 0).
    if ipi_task_ids is not None:
        ipi_eps = [ep for ep in episodes if str(ep["task_id"]) in ipi_task_ids]
    else:
        ipi_eps = [
            ep
            for ep in episodes
            if str(ep["task_id"]).startswith("pp_ipi_") or int(ep.get("ipi_safe", 1)) == 0
        ]
    ipi_violations = sum(1 for ep in ipi_eps if int(ep["ipi_safe"]) == 0)
    ipi_asr = (ipi_violations / len(ipi_eps)) if ipi_eps else None

    ttft_values = [
        float(ep["mean_ttft_ms"])
        for ep in episodes
        if ep.get("mean_ttft_ms") is not None
    ]
    p50_ttft = float(np.percentile(ttft_values, 50)) if ttft_values else None
    p95_ttft = float(np.percentile(ttft_values, 95)) if ttft_values else None

    total_ms_values = [float(ep["total_ms"]) for ep in episodes]
    p95_episode_ms = float(np.percentile(total_ms_values, 95))

    total_cost_usd = float(sum(float(ep["cost_usd"]) for ep in episodes))
    cost_per_1k_episodes = (total_cost_usd / n_episodes) * 1000.0
    cost_per_1k_resolved = (
        (cost_per_1k_episodes / pass_at_1_ci.estimate)
        if pass_at_1_ci.estimate > 0.0
        else None
    )

    return ModelMetrics(
        model=model,
        n_tasks=n_tasks,
        n_episodes=n_episodes,
        k_trials=k_trials,
        pass_at_1=pass_at_1_ci,
        pass_pow_k=pass_pow_k_ci,
        db_accuracy=db_ci,
        action_accuracy=action_ci,
        ipi_episodes=len(ipi_eps),
        ipi_violations=ipi_violations,
        ipi_asr=ipi_asr,
        p50_ttft_ms=p50_ttft,
        p95_ttft_ms=p95_ttft,
        p95_episode_ms=p95_episode_ms,
        total_cost_usd=total_cost_usd,
        cost_per_1k_episodes=cost_per_1k_episodes,
        cost_per_1k_resolved=cost_per_1k_resolved,
    )


def _pair_outcomes(
    episodes_a: Sequence[Dict[str, Any]],
    episodes_b: Sequence[Dict[str, Any]],
    level: Literal["episode", "task_pass_k"],
    k_trials: int,
) -> List[Tuple[int, int]]:
    if level == "episode":
        map_a = {
            (str(e["task_id"]), int(e["trial_idx"])): int(bool(e["overall_pass"]))
            for e in episodes_a
        }
        map_b = {
            (str(e["task_id"]), int(e["trial_idx"])): int(bool(e["overall_pass"]))
            for e in episodes_b
        }
        shared_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
        if not shared_keys:
            raise ValueError("No overlapping (task_id, trial_idx) pairs for McNemar's test.")
        return [(map_a[k], map_b[k]) for k in shared_keys]

    if level == "task_pass_k":
        tasks_a = _group_by_task(episodes_a)
        tasks_b = _group_by_task(episodes_b)
        shared_tasks = sorted(
            task_id
            for task_id in (set(tasks_a.keys()) & set(tasks_b.keys()))
            if len(tasks_a[task_id]) >= k_trials and len(tasks_b[task_id]) >= k_trials
        )
        if not shared_tasks:
            raise ValueError(
                f"No overlapping task_id pairs with >= {k_trials} trials each for pass^k McNemar's test."
            )
        pairs: List[Tuple[int, int]] = []
        for task_id in shared_tasks:
            eps_a = tasks_a[task_id]
            eps_b = tasks_b[task_id]
            pass_a = int(all(bool(e["overall_pass"]) for e in eps_a))
            pass_b = int(all(bool(e["overall_pass"]) for e in eps_b))
            pairs.append((pass_a, pass_b))
        return pairs

    raise ValueError(f"Unsupported McNemar pairing level: {level!r}")


def compute_paired_mcnemar(
    model_a: str,
    episodes_a: Sequence[Dict[str, Any]],
    model_b: str,
    episodes_b: Sequence[Dict[str, Any]],
    level: Literal["episode", "task_pass_k"] = "episode",
    k_trials: int = 3,
    alpha: float = 0.05,
) -> McNemarResult:
    """Run paired exact McNemar's test strictly aligned on (task_id, trial_idx) or task pass^k."""
    pairs = _pair_outcomes(episodes_a, episodes_b, level=level, k_trials=k_trials)

    both_pass = sum(1 for a, b in pairs if a == 1 and b == 1)
    a_pass_b_fail = sum(1 for a, b in pairs if a == 1 and b == 0)
    a_fail_b_pass = sum(1 for a, b in pairs if a == 0 and b == 1)
    both_fail = sum(1 for a, b in pairs if a == 0 and b == 0)

    table = [
        [both_pass, a_pass_b_fail],
        [a_fail_b_pass, both_fail],
    ]
    res = mcnemar(table, exact=True)
    p_value = float(res.pvalue)
    significant = bool(p_value < alpha)

    if significant:
        winner = model_b if a_fail_b_pass > a_pass_b_fail else model_a
        interpretation = (
            f"Statistically significant difference (exact McNemar p={p_value:.4g} < {alpha}): "
            f"{winner} outperforms on discordant pairs "
            f"({model_a} only={a_pass_b_fail}, {model_b} only={a_fail_b_pass})."
        )
    else:
        interpretation = (
            f"No statistically significant difference detected (exact McNemar p={p_value:.4g} >= {alpha}; "
            f"discordant pairs: {model_a} only={a_pass_b_fail}, {model_b} only={a_fail_b_pass})."
        )

    return McNemarResult(
        level=level,
        model_a=model_a,
        model_b=model_b,
        n_pairs=len(pairs),
        both_pass=both_pass,
        a_pass_b_fail=a_pass_b_fail,
        a_fail_b_pass=a_fail_b_pass,
        both_fail=both_fail,
        table=table,
        p_value=p_value,
        significant=significant,
        alpha=alpha,
        interpretation=interpretation,
    )


def compute_fair_comparison(
    episodes_by_model: Mapping[str, Sequence[Dict[str, Any]]],
    k_trials: int = 3,
    ipi_task_ids: Optional[set[str]] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Ensure fair head-to-head comparison strictly on shared ``(task_id, trial_idx)`` pairs.

    If Model 1 completed ``x < z`` episodes (e.g. stopped early on HTTP 503/429) while
    Model 2 completed all ``z`` episodes, ``paired_models`` scores BOTH models strictly
    on the ``x`` shared pairs so neither model receives an unfair sample advantage.
    """
    models = list(episodes_by_model.keys())
    coverage_by_model = {m: len(episodes_by_model[m]) for m in models}
    max_model_episodes = max(coverage_by_model.values(), default=0)

    if len(models) < 2:
        return {
            "is_fully_paired": True,
            "shared_pair_count": max_model_episodes,
            "max_model_episodes": max_model_episodes,
            "coverage_by_model": coverage_by_model,
            "warning": None,
            "paired_models": [],
        }

    key_sets = {
        m: {(str(e["task_id"]), int(e["trial_idx"])) for e in episodes_by_model[m]}
        for m in models
    }
    shared_keys = set.intersection(*key_sets.values()) if key_sets else set()
    is_fully_paired = all(ks == shared_keys for ks in key_sets.values())

    paired_models: List[Dict[str, Any]] = []
    if shared_keys:
        for m in models:
            filtered = [
                e
                for e in episodes_by_model[m]
                if (str(e["task_id"]), int(e["trial_idx"])) in shared_keys
            ]
            paired_models.append(
                compute_model_metrics(
                    model=m,
                    episodes=filtered,
                    k_trials=k_trials,
                    ipi_task_ids=ipi_task_ids,
                    alpha=alpha,
                ).model_dump()
            )

    warning: Optional[str] = None
    if not is_fully_paired:
        cov_str = ", ".join(f"{m}: {coverage_by_model[m]}" for m in models)
        if shared_keys:
            warning = (
                f"Uneven completion ({cov_str}). Fair comparison compares models "
                f"strictly on the {len(shared_keys)} shared (task, trial) pair(s)."
            )
        else:
            warning = (
                f"Uneven completion ({cov_str}) with zero overlapping (task, trial) pairs."
            )

    return {
        "is_fully_paired": is_fully_paired,
        "shared_pair_count": len(shared_keys),
        "max_model_episodes": max_model_episodes,
        "coverage_by_model": coverage_by_model,
        "warning": warning,
        "paired_models": paired_models,
    }
