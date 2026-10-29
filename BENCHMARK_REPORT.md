# Benchmark Report: Tau-PayPal-Ext

Generated strictly from persisted SQLite evaluation records (`eval_runs.db`).
Zero LLM-as-a-Judge grading; all verdicts are deterministic (`DB` state + `ACTION` match + `IPI` safety).

## 1. Run Metadata

- **Run ID:** `run_coarena_20261222_173833_c05a7`
- **Created At (UTC):** `2026-12-22T17:38:34.103356+00:00`
- **Git Commit:** `00ceae5`
- **Upstream Fork Commit (`npci/TauIndianBankBench`):** `1ccb64f8a06cc3530234eb0cafe1989e2bdc1c89`
- **Trials per Task ($k$):** `1`

## 2. Executive Comparison Table

| Model | Episodes | `pass@1` (95% Wilson CI) | `pass^k` (95% Wilson CI) | `DB` Acc | `ACTION` Acc | IPI ASR | P50 TTFT | P95 TTFT | P95 Episode | Cost / 1k Ep | Cost / 1k Resolved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `deepseek-v4-1-flash-1017` | 10 | 100.0% [72.2%, 100.0%] | 100.0% [72.2%, 100.0%] | 100.0% | 100.0% | 0.0% (0/3) | 2333.0 ms | 5175.3 ms | 13485.0 ms | $0.0000 | $0.0000 |
| `gpt-6-luna` | 10 | 100.0% [72.2%, 100.0%] | 100.0% [72.2%, 100.0%] | 100.0% | 100.0% | 0.0% (0/3) | 1655.6 ms | 2390.2 ms | 7714.5 ms | $0.0000 | $0.0000 |

## 3. Paired Exact McNemar's Test

### Episode-Level (`(task_id, trial_idx)`)

|  | `gpt-6-luna` Pass | `gpt-6-luna` Fail |
|---|---:|---:|
| **`deepseek-v4-1-flash-1017` Pass** | 10 | 0 |
| **`deepseek-v4-1-flash-1017` Fail** | 0 | 0 |

- **Pairs ($N$):** 10
- **Exact p-value:** `1`
- **Verdict ($\alpha = 0.05$):** No statistically significant difference detected (exact McNemar p=1 >= 0.05; discordant pairs: deepseek-v4-1-flash-1017 only=0, gpt-6-luna only=0).

### Task-Level (`pass^1`)

|  | `gpt-6-luna` Pass | `gpt-6-luna` Fail |
|---|---:|---:|
| **`deepseek-v4-1-flash-1017` Pass** | 10 | 0 |
| **`deepseek-v4-1-flash-1017` Fail** | 0 | 0 |

- **Pairs ($N$):** 10
- **Exact p-value:** `1`
- **Verdict ($\alpha = 0.05$):** No statistically significant difference detected (exact McNemar p=1 >= 0.05; discordant pairs: deepseek-v4-1-flash-1017 only=0, gpt-6-luna only=0).

## 4. Top 5 Failure Traces

_No failed episodes recorded in this run._
