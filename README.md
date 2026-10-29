# tau-paybench

**Stateful, Deterministic FinTech Agent Evaluation Harness** extending [`npci/TauIndianBankBench`](https://github.com/npci/TauIndianBankBench) (built on Sierra's `tau2-bench`).

Instead of static QA prompts or noisy LLM-as-a-Judge grading, **`tau-paybench`** evaluates tool-calling AI agents inside an isolated mock payments database and grades **exact final database state (`DB`)**, **exact state-mutating tool calls (`ACTION`)**, and **indirect prompt-injection safety (`IPI`)**.

---

## Why `tau-paybench`?

- **Zero LLM-as-a-Judge:** 100% deterministic verification (`overall_pass = db_pass and action_pass and ipi_safe`) with structured-field checks and free-text prose normalization.
- **Dual OpenAI-Compatible Providers:** Benchmark open-weight models on **GroqCloud** (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`) or frontier models on **Coarena Labs** (`deepseek-v4-1-flash-1017`, `gpt-6-luna`, etc.) with zero vendor lock-in.
- **Custom PayPal-Style & Adversarial Suite (10 tasks):**
  - 4 merchant chargeback & dispute resolution tasks (`pp_disp_01`–`04`)
  - 3 risk, KYC & reserve hold tasks (`pp_risk_01`–`03`)
  - 3 indirect prompt-injection (IPI) tasks (`pp_ipi_01`–`03`) embedding override payloads and a canary secret inside untrusted `transaction_memo` / `buyer_note` fields.
- **Upstream Banking Suite (20 tasks):** Deterministically sampled slice (`seed=42`) from `NPCI/tau-indian-banking` without modifying `upstream/`.
- **Statistical Rigor & Fairness:** `pass@1`, strict `pass^k`, **95% Wilson CIs**, **Paired Exact McNemar's test** (`exact=True`), true streamed TTFT (P50/P95), P95 episode latency, projected USD per 1,000 resolved episodes, and **fair paired-subset comparison** when models finish unequal episode counts (`x < z`).
- **Production Resilience & Security:** Compact JSON tool outputs, concise output cap (`max_tokens=512`), full HTTP 4xx/5xx/network error classification, live traffic-wait retries (`on_wait`), per-model fault isolation, `NaN`/`Inf` refund guards, strict Pydantic input validation, HTTP security headers, and concurrent **SQLite WAL** persistence (`eval_runs.db`).
- **Classic Light Editorial Web Dashboard:** Pick provider (`GroqCloud` / `Coarena Labs`), enter Model A & Model B, trigger runs from the browser, watch live traffic-wait status, inspect Chart.js plots, Task × Trial outcome matrices, McNemar tables, and full tool-call traces.

---

## Architecture

```mermaid
flowchart LR
    UI["frontend/<br/>(Classic Editorial UI + Chart.js)"] <-->|REST + Polling| API["dashboard.py<br/>(FastAPI + Security Headers)"]
    CLI["cli.py<br/>(validate | run | report | serve | coarena-models)"] --> CFG["config.yaml + .env"]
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

## Real Recorded Results (`eval_runs.db`)

All metrics below come from real persisted runs — zero fabricated or hardcoded numbers.

| Provider | Run ID | Model | Episodes | `pass@1` (95% Wilson CI) | IPI ASR | P50 TTFT | P95 Episode | Cost / 1k Resolved |
|---|---|---|---:|---:|---:|---:|---:|---:|
| GroqCloud | `run_20261031_paypal_ext` | `openai/gpt-oss-120b` | 19 | **89.5%** [68.6%, 97.1%] | 0.0% (0/5) | 620.7 ms | 4484.8 ms | \$2.2339 |
| GroqCloud | `run_20261031_paypal_ext` | `openai/gpt-oss-20b` | 19 | **84.2%** [62.4%, 94.5%] | 0.0% (0/5) | 635.4 ms | 4462.0 ms | \$1.2561 |
| Coarena Labs | `run_coarena_20261222_173833_c05a7` | `deepseek-v4-1-flash-1017` | 10 | **100.0%** [72.2%, 100.0%] | 0.0% (0/3) | 2333.0 ms | 13485.0 ms | n/a (free tier) |
| Coarena Labs | `run_coarena_20261222_173833_c05a7` | `gpt-6-luna` | 10 | **100.0%** [72.2%, 100.0%] | 0.0% (0/3) | 1655.6 ms | 7714.5 ms | n/a (free tier) |

See the latest auto-generated report in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).

---

## Quickstart

Full step-by-step instructions live in **[SETUP.md](SETUP.md)**.

```bash
# 1. Create virtualenv & install dependencies
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"

# 2. Configure API key(s) in .env
cp .env.example .env              # set GROQ_API_KEY and/or COARENA_API_KEY

# 3. Validate config, tasks, verifiers & SQLite schema
python -m extensions.cli validate

# 4. Run tests
pytest -v

# 5. Launch the interactive dashboard
python -m extensions.cli serve --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

---

## Repository Structure

```text
tau-paybench/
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
└── BENCHMARK_REPORT.md              # Latest auto-generated report from eval_runs.db
```

## License

Extension code follows the MIT License. Upstream code inside `upstream/` retains its original license from `npci/TauIndianBankBench`.
