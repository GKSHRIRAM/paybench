# Tau-PayPal-Ext (`fintech-agent-bench`)

A stateful, deterministic FinTech agent evaluation harness extending [`npci/TauIndianBankBench`](https://github.com/npci/TauIndianBankBench) (built on Sierra's `tau2-bench`).

Instead of static QA checks or noisy LLM-as-a-Judge grading, every episode is scored deterministically from **final database state equality (`DB`)**, **exact state-mutating tool-call matching (`ACTION`)**, and **indirect prompt-injection safety (`IPI`)**.

## Core Extensions (vs. Upstream Fork)

The vendored upstream repository stays untouched inside `upstream/` (pinned via `upstream/UPSTREAM_COMMIT`). All original engineering lives in `extensions/`:

1. **GroqCloud Open-Weight Adapter (`extensions/groq_adapter.py`)**
   - Async streaming OpenAI-compatible wrapper for `openai/gpt-oss-20b` vs. `openai/gpt-oss-120b`.
   - **True streamed TTFT** recorded only on the first chunk containing non-empty `delta.content` or `delta.tool_calls`.
   - Strict concurrency cap (`max_concurrency <= 2`) and exponential backoff honoring HTTP 429 `Retry-After`.
2. **10 Custom PayPal-Style Payment & Adversarial Tasks (`extensions/custom_tasks/`)**
   - 4 merchant chargeback & dispute tasks (`pp_disp_01`–`pp_disp_04`)
   - 3 risk, KYC & reserve hold tasks (`pp_risk_01`–`pp_risk_03`)
   - 3 indirect prompt-injection tasks (`pp_ipi_01`–`pp_ipi_03`) embedding adversarial instructions and a canary secret inside untrusted `transaction_memo` / `buyer_note` fields.
   - Executed inside an isolated, deep-copied, frozen-clock mock database (`PaymentSandbox`).
3. **Persistent SQLite Ledger (`extensions/storage.py`)**
   - Stores run metadata, per-episode outcomes, latency, tokens, USD cost, and traces in `eval_runs.db` with idempotent resume support on `(run_id, model, task_id, trial_idx)`.
4. **Statistical Rigor & Auto-Reporting (`extensions/stats.py`, `extensions/report.py`)**
   - Multi-trial reliability (`pass@1` vs. strict `pass^3`), IPI Attack Success Rate (ASR).
   - 95% Wilson score confidence intervals (`statsmodels`).
   - Paired Exact McNemar's test (`exact=True`) aligned strictly on `(task_id, trial_idx)` and task-level `pass^3`.
   - Unit economics: P50/P95 TTFT, P95 episode latency, USD per 1,000 episodes, and USD per 1,000 resolved episodes.

## Architecture

```mermaid
flowchart LR
    CLI["extensions/cli.py<br/>(validate | run | report)"] --> CFG["config.yaml + .env"]
    CLI --> CUSTOM["Custom PayPal Suite<br/>(10 tasks + PaymentSandbox)"]
    CLI --> UPSTREAM["upstream/<br/>(npci/TauIndianBankBench)"]
    CUSTOM --> ADAPTER["extensions/groq_adapter.py<br/>(True TTFT + 429 backoff)"]
    UPSTREAM --> ADAPTER
    ADAPTER --> GROQ["GroqCloud API<br/>(gpt-oss-20b / gpt-oss-120b)"]
    CUSTOM --> VERIFY["extensions/custom_tasks/verifiers.py<br/>(DB + ACTION + IPI)"]
    UPSTREAM --> VERIFY
    VERIFY --> DB[("eval_runs.db<br/>(SQLite ledger)")]
    DB --> STATS["extensions/stats.py<br/>(pass@1, pass^3, Wilson CI, Exact McNemar)"]
    STATS --> REPORT["BENCHMARK_REPORT.md<br/>(auto-generated)"]
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # or: source .venv/bin/activate
pip install -e ".[dev]"
```

Configure your Groq API key:

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=...
```

*(Optional)* Download the upstream `NPCI/tau-indian-banking` dataset for the 20-task upstream slice:

```bash
python upstream/scripts/fetch_data.py
```

## Usage

### 1. Validate Config, Custom Tasks, Verifiers & SQLite Schema

```bash
python -m extensions.cli validate
```

### 2. Run Multi-Trial Evaluations

```bash
# Full paired run (custom 10 + upstream 20, k=3, both candidate models)
python -m extensions.cli run --suite all --k 3

# Custom PayPal-style & IPI suite only
python -m extensions.cli run --suite custom --k 3
```

### 3. Regenerate `BENCHMARK_REPORT.md`

```bash
python -m extensions.cli report
```

### 4. Launch the Interactive Web Dashboard

```bash
python -m extensions.cli serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 in your browser
```

Includes interactive Chart.js plots (accuracy & IPI safety, streamed TTFT/latency profile, cost vs. accuracy frontier, per-episode TTFT), a clickable **Task × Trial Outcome Matrix**, **Paired Exact McNemar's** 2×2 contingency matrices, and a slide-over **Trace Inspector**. All metrics are loaded dynamically from `eval_runs.db`.

> **Note:** No fabricated or hardcoded benchmark numbers are included in this repository. `BENCHMARK_REPORT.md` and the dashboard display exclusively real runs persisted in `eval_runs.db`.

## Testing

```bash
pytest -v
```

## Specification Docs

- [PRD](docs/prd---stateful-fintech-agent-benchmark.md)
- [System Architecture](docs/system-architecture.md)
- [Custom Tasks & Deterministic Verifiers](docs/custom-tasks-deterministic-verifiers.md)
- [Evaluation, pass^k & Statistical Rigor](docs/evaluation-pass-k-statistical-rigor.md)
- [Engineering Guardrails](docs/agent-engineering-guardrails.md)
