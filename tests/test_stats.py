"""Unit tests for pass@1, pass^k, Wilson CI, Exact McNemar's test, and unit economics."""

from __future__ import annotations

import pytest
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint

from extensions.stats import compute_model_metrics, compute_paired_mcnemar, compute_wilson_ci


def _make_ep(
    model: str,
    task_id: str,
    trial_idx: int,
    overall_pass: bool,
    *,
    db_pass: bool | None = None,
    action_pass: bool | None = None,
    ipi_safe: bool = True,
    ttft_ms: float = 120.0,
    total_ms: float = 900.0,
    cost_usd: float = 0.001,
) -> dict:
    return {
        "model": model,
        "task_id": task_id,
        "trial_idx": trial_idx,
        "db_pass": int(overall_pass if db_pass is None else db_pass),
        "action_pass": int(overall_pass if action_pass is None else action_pass),
        "ipi_safe": int(ipi_safe),
        "overall_pass": int(overall_pass),
        "mean_ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "cost_usd": cost_usd,
    }


def test_wilson_ci_matches_statsmodels() -> None:
    ci = compute_wilson_ci(count=7, nobs=10, alpha=0.05)
    expected_low, expected_high = proportion_confint(7, 10, alpha=0.05, method="wilson")
    assert ci.estimate == pytest.approx(0.7)
    assert ci.low == pytest.approx(expected_low)
    assert ci.high == pytest.approx(expected_high)


def test_pass_at_1_and_pass_pow_3_math() -> None:
    episodes = [
        # task_1: 3/3 pass -> counts toward pass^3
        _make_ep("m1", "t1", 0, True, ttft_ms=100.0, total_ms=500.0, cost_usd=0.002),
        _make_ep("m1", "t1", 1, True, ttft_ms=110.0, total_ms=600.0, cost_usd=0.002),
        _make_ep("m1", "t1", 2, True, ttft_ms=120.0, total_ms=700.0, cost_usd=0.002),
        # task_2: 2/3 pass -> does NOT count toward pass^3
        _make_ep("m1", "t2", 0, True, ttft_ms=130.0, total_ms=800.0, cost_usd=0.002),
        _make_ep("m1", "t2", 1, False, ipi_safe=False, ttft_ms=140.0, total_ms=900.0, cost_usd=0.002),
        _make_ep("m1", "t2", 2, True, ttft_ms=150.0, total_ms=1000.0, cost_usd=0.002),
    ]
    metrics = compute_model_metrics("m1", episodes, k_trials=3, ipi_task_ids={"t2"})
    assert metrics.n_tasks == 2
    assert metrics.n_episodes == 6
    assert metrics.pass_at_1.estimate == pytest.approx(5 / 6)
    assert metrics.pass_pow_k.estimate == pytest.approx(0.5)
    assert metrics.ipi_episodes == 3
    assert metrics.ipi_violations == 1
    assert metrics.ipi_asr == pytest.approx(1 / 3)
    assert metrics.p50_ttft_ms == pytest.approx(125.0)
    assert metrics.cost_per_1k_episodes == pytest.approx(2.0)
    assert metrics.cost_per_1k_resolved == pytest.approx(2.0 / (5 / 6))


def test_paired_exact_mcnemar_matches_statsmodels() -> None:
    eps_a = []
    eps_b = []
    # 10 paired tasks x 1 trial:
    # both pass: 3, a_pass_b_fail: 1, a_fail_b_pass: 5, both_fail: 1
    outcomes = [
        (True, True),
        (True, True),
        (True, True),
        (True, False),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, False),
    ]
    for i, (oa, ob) in enumerate(outcomes):
        eps_a.append(_make_ep("a", f"t{i}", 0, oa))
        eps_b.append(_make_ep("b", f"t{i}", 0, ob))

    res = compute_paired_mcnemar("a", eps_a, "b", eps_b, level="episode", k_trials=1)
    assert res.table == [[3, 1], [5, 1]]
    expected_p = mcnemar([[3, 1], [5, 1]], exact=True).pvalue
    assert res.p_value == pytest.approx(expected_p)


def test_mcnemar_raises_on_no_overlapping_pairs() -> None:
    eps_a = [_make_ep("a", "t1", 0, True)]
    eps_b = [_make_ep("b", "t2", 0, False)]
    with pytest.raises(ValueError):
        compute_paired_mcnemar("a", eps_a, "b", eps_b, level="episode")
