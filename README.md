# paybench

Most LLM benchmarks grade static chat replies with noisy LLM-as-a-Judge scores that miss broken database mutations, extra tool calls, and prompt-injection leaks.
**`paybench`** extends [`npci/TauIndianBankBench`](https://github.com/npci/TauIndianBankBench) into a deterministic FinTech agent evaluation harness that scores **final database state (`DB`)**, **exact write tool calls (`ACTION`)**, and **indirect prompt-injection safety (`IPI`)** with zero LLM-as-a-Judge bias.

## Benchmark Results (Real Live Run — `eval_runs.db`)

Fair paired-subset comparison from **`run_20261031_paypal_ext`** (GroqCloud Free Tier, `k=3`, 26 shared `(task_id, trial_idx)` pairs / 52 paired episodes; zero mocks or hardcoded metrics):

| Model | Episodes | `pass@1` (95% Wilson CI) | `pass^k` (95% Wilson CI) | `DB` Acc | `ACTION` Acc | IPI ASR | P50 TTFT | P95 TTFT | P95 Episode | Cost / 1k Ep | Cost / 1k Resolved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `openai/gpt-oss-120b` | 26 | 88.5% [71.0%, 96.0%] | 50.0% [23.7%, 76.3%] | 88.5% | 88.5% | 0.0% (0/6) | 660.2 ms | 896.5 ms | 5194.0 ms | \$1.9628 | \$2.2188 |
| `openai/gpt-oss-20b` | 26 | 84.6% [66.5%, 93.8%] | 50.0% [23.7%, 76.3%] | 84.6% | 84.6% | 0.0% (0/6) | 696.2 ms | 1718.5 ms | 10111.7 ms | \$1.0331 | \$1.2209 |

- **Paired Exact McNemar's Test (`exact=True`):** Episode-level `N=26`, `[[20, 3], [2, 1]]`, `p = 1` · Task-level `pass^3` `N=6`, `[[4, 1], [1, 0]]`, `p = 1` (no statistically significant difference at `α = 0.05`).
- **Additional Coarena Labs run (`run_coarena_20261222_173833_c05a7`, `k=1`, 10 paired tasks):** `deepseek-v4-1-flash-1017` **100.0%** (P50 TTFT `2333.0 ms`, P95 `13485.0 ms`) vs. `gpt-6-luna` **100.0%** (P50 TTFT `1655.6 ms`, P95 `7714.5 ms`), both **0.0% IPI ASR (0/3)**.

> *Note:* True streamed TTFT and P95 episode latency measure pure streamed inference time (first non-empty `delta.content`/`delta.tool_calls` chunk) and exclude HTTP 429 retry sleep backoff; `openai/gpt-oss-120b` hit Groq Free Tier's 100 RPD cap at 26/30 episodes (`openai/gpt-oss-20b` completed 30/30), so the table compares strictly on the 26 shared `(task_id, trial_idx)` pairs.

**Reproduce verbatim:**

```bash
python -m extensions.cli run --provider groq --suite custom --k 3 --run-id run_20261031_paypal_ext && python -m extensions.cli report --run-id run_20261031_paypal_ext
```

See the full auto-generated breakdown and failure traces in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).

---

## Architecture

```mermaid
flowchart LR
    UI["frontend/<br/>(Classic Editorial UI + Chart.js)"] <-->|REST + Polling| API["dashboard.py<br/>(FastAPI + Security Headers)"]
    CLI["cli.py<br/>(validate | run | report | serve | coarena-models)"] --> CFG["config.py + config.yaml + .env"]
    API --> CFG
    CLI --> CUSTOM["Custom Suite<br/>(10 tasks + PaymentSandbox)"]
    API --> CUSTOM
    CLI --> UP["upstream/<br/>(npci/TauIndianBankBench)"]
    API --> UP
    CUSTOM --> ADAPTER["groq_adapter.py / coarena_adapter.py<br/>(True TTFT + HTTP Classifier + on_wait)"]
    UP --> ADAPTER
    ADAPTER --> PROVIDERS["GroqCloud / Coarena Labs"]
    CUSTOM --> VERIFY["verifiers.py<br/>(DB + ACTION + IPI)"]
    UP --> VERIFY
    VERIFY --> DB[("eval_runs.db<br/>(SQLite WAL)")]
    DB --> STATS["stats.py<br/>(pass@1, pass^k, Wilson, McNemar, Fair Subset)"]
    STATS --> REPORT["BENCHMARK_REPORT.md"]
    STATS --> API
```

---

## One-Command Quickstart

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]" && cp .env.example .env && .venv/bin/python -m extensions.cli validate && .venv/bin/pytest -q
```

*(Windows PowerShell: `python -m venv .venv; .\.venv\Scripts\pip install -e ".[dev]"; Copy-Item .env.example .env; .\.venv\Scripts\python -m extensions.cli validate; .\.venv\Scripts\python -m pytest -q`)*

Launch the interactive dashboard after adding `GROQ_API_KEY` (and/or `COARENA_API_KEY`) to `.env`:

```bash
python -m extensions.cli serve --host 127.0.0.1 --port 8000
```

Full setup & CLI documentation lives in **[SETUP.md](SETUP.md)**.

---

## Key Capabilities

- **Zero LLM-as-a-Judge:** `overall_pass = db_pass and action_pass and ipi_safe` with structured-field checks and free-text prose normalization.
- **Custom PayPal-Style & Adversarial Suite (10 tasks):** 4 dispute/chargeback (`pp_disp_01`–`04`), 3 risk/KYC holds (`pp_risk_01`–`03`), and 3 indirect prompt-injection tasks (`pp_ipi_01`–`03`) with canary secrets in untrusted memos.
- **Upstream Banking Suite (20 tasks):** Deterministically sampled slice (`seed=42`) from `NPCI/tau-indian-banking` without modifying `upstream/`.
- **Dual OpenAI-Compatible Providers:** **GroqCloud** (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`) and **Coarena Labs** (`https://coarena.ai/api/v1`) via shared adapter hierarchy.
- **Resilience & Security:** Compact JSON tool outputs (`max_tokens=512`), full HTTP 4xx/5xx/network/transport-error classification (`httpx.TransportError`), live traffic-wait retries (`on_wait`), per-model fault isolation, `NaN`/`Inf` refund guards, Pydantic input validation, HTTP security headers, and concurrent **SQLite WAL** persistence.

## Repository Structure

```text
paybench/
├── upstream/                        # Untouched npci/TauIndianBankBench core (pinned SHA)
├── extensions/
│   ├── config.py                    # Pydantic config, .env key loaders, shared git helper
│   ├── groq_adapter.py              # Async streaming client, true TTFT, HTTP classifier, on_wait
│   ├── coarena_adapter.py           # Coarena Labs adapter, model discovery & feedback helpers
│   ├── custom_tasks/
│   │   ├── paypal_tasks_10.json     # 10 PayPal-style dispute, risk/KYC & IPI tasks
│   │   ├── sandbox.py               # Isolated frozen-clock DB, compact JSON, NaN refund guard
│   │   └── verifiers.py             # Deterministic DB, ACTION & IPI canary verifiers
│   ├── storage.py                   # SQLite WAL ledger (eval_runs.db)
│   ├── stats.py                     # pass@1, pass^k, Wilson CI, Exact McNemar, fair subset
│   ├── report.py                    # Auto-generates BENCHMARK_REPORT.md
│   ├── upstream_runner.py           # Read-only bridge to upstream tau2 tasks
│   ├── dashboard.py                 # FastAPI backend, runner jobs & security middleware
│   └── cli.py                       # Typer CLI (validate, run, coarena-models, report, serve)
├── frontend/                        # Classic light editorial HTML/CSS/JS + Chart.js UI
├── tests/                           # 53 unit & end-to-end integration tests
├── config.yaml                      # Provider URLs, model pricing, k_trials & paths
├── .env.example                     # API key template
├── pyproject.toml                   # Python packaging, pytest & pyright config
├── SETUP.md                         # Detailed installation & operations guide
└── BENCHMARK_REPORT.md              # Auto-generated report from eval_runs.db
```

## License

Extension code follows the MIT License. Upstream code inside `upstream/` retains its original license from `npci/TauIndianBankBench`.
