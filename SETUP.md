# Setup Guide (`tau-paybench`)

Step-by-step instructions to install, configure, validate, run benchmarks, and launch the web dashboard locally.

---

## 1. Prerequisites

- **Python 3.11+** (tested on Python 3.13.2)
- **Git**
- At least one free-tier API key:
  - **GroqCloud:** <https://console.groq.com/keys>
  - **Coarena Labs:** <https://coarena.ai> (`https://coarena.ai/api/v1`)

---

## 2. Clone & Create Virtual Environment

```bash
git clone <your-repo-url> tau-paybench
cd tau-paybench

python -m venv .venv
```

Activate the environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

---

## 3. Install Dependencies

Install core + dev dependencies:

```bash
pip install -e ".[dev]"
```

*(Optional — only needed if running the 20 upstream `NPCI/tau-indian-banking` tasks)*:

```bash
pip install "huggingface_hub>=0.25" "deepdiff>=8.4.2" "loguru>=0.7.3" "docstring-parser>=0.16" "addict>=2.4.0" "toml>=0.10.2" "tenacity>=9.0.0" "litellm>=1.84.0,<1.85" "fastapi>=0.115.11" "uvicorn>=0.34.0"
```

Download the public upstream dataset (`NPCI/tau-indian-banking`, no `HF_TOKEN` required):

```bash
python upstream/scripts/fetch_data.py
```

---

## 4. Configure Environment Variables & Settings

Copy the template and add your API key(s):

```bash
cp .env.example .env
```

Edit `.env` (never commit this file — it is gitignored):

```dotenv
GROQ_API_KEY=gsk_your_real_groq_key
COARENA_API_KEY=your_real_coarena_key
```

Review [config.yaml](config.yaml) if you want to adjust:
- `groq.max_concurrency` / `coarena.max_concurrency` (capped at `<= 2` to respect free-tier rate limits)
- `models` pricing estimates used for projected **USD / 1,000 resolved episodes**
- `evaluation.k_trials`, `evaluation.upstream_sample_size`, `evaluation.random_seed`, `evaluation.max_turns`

---

## 5. Verify Installation

Run the harness validator (checks config, upstream SHA, all 10 custom tasks, gold replays, IPI traps, and SQLite WAL initialization):

```bash
python -m extensions.cli validate
```

Run the full automated test suite (53 unit & integration tests):

```bash
pytest -v
```

*(Optional)* Check linting:

```bash
ruff check extensions tests
```

---

## 6. CLI Workflows

### List Live Coarena Models

```bash
python -m extensions.cli coarena-models
```

### Run Benchmarks via GroqCloud

```bash
# Custom 10-task PayPal & IPI suite (recommended first run)
python -m extensions.cli run --provider groq --suite custom --k 3

# Full suite (10 custom + 20 upstream tasks)
python -m extensions.cli run --provider groq --suite all --k 3
```

### Run Benchmarks via Coarena Labs

```bash
python -m extensions.cli run --provider coarena --models deepseek-v4-1-flash-1017,gpt-6-luna --suite custom --k 1
```

### Resume an Interrupted Run

All episodes are persisted idempotently in `eval_runs.db` keyed by `(run_id, model, task_id, trial_idx)`. Re-run with the same `--run-id` to skip completed episodes:

```bash
python -m extensions.cli run --provider groq --suite custom --k 3 --run-id <existing_run_id>
```

### Regenerate `BENCHMARK_REPORT.md`

```bash
python -m extensions.cli report
# or for a specific run:
python -m extensions.cli report --run-id <run_id>
```

---

## 7. Launch the Interactive Web Dashboard

```bash
python -m extensions.cli serve --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser. From the dashboard you can:
1. Pick a **Service Provider** (`GroqCloud` or `Coarena Labs`) and click **Fetch Models**.
2. Enter **Model A** and **Model B** (autocomplete enabled), pick **Suite** & **Trials (`k`)**, and click **Run Benchmark**.
3. Monitor live progress and **Waiting for Traffic** retry banners (if Model A hits a persistent `503`/`429`, the runner cools down and continues with Model B).
4. Compare uneven runs fairly using the **Shared Paired Subset (Fair)** toggle.
5. Click any cell in the **Task × Trial Matrix** or row in the **Episode Explorer** to open the **Trace Inspector**.

### Available API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/runs` | List all persisted runs from `eval_runs.db` |
| `GET` | `/api/runs/{run_id}/summary` | Metrics, Wilson CIs, McNemar tables, task matrix & `fair_comparison` |
| `GET` | `/api/runs/{run_id}/episodes` | Filterable episodes & parsed traces (`model`, `suite`, `only_failed`, `only_ipi`) |
| `GET` | `/api/providers/{groq\|coarena}/models` | Fetch live model IDs using server-side `.env` key |
| `POST` | `/api/providers/coarena/feedback` | Proxy reply rating feedback to Coarena |
| `POST` | `/api/runs/start` | Start an async fault-isolated comparison job (`202 Accepted`) |
| `GET` | `/api/jobs` / `/api/jobs/{job_id}` | Inspect live job status, progress & traffic-wait logs |

---

## 8. Troubleshooting

- **`HTTP 401` (Authentication failed):** Check `GROQ_API_KEY` or `COARENA_API_KEY` in `.env` (no quotes or placeholder text).
- **`HTTP 429` (Daily quota exhausted):** Groq's Free Tier caps `gpt-oss-20b` / `gpt-oss-120b` at **100 RPD / 8K TPM** (~19–20 episodes/day per model). The runner fails fast and saves all completed episodes; resume with `--run-id` after the rolling 24h window resets.
- **`HTTP 503` (Provider at capacity):** Transient capacity errors retry automatically with live UI wait notices; persistent errors isolate the affected model and continue with the second model so you still get a fair paired subset.
- **Port 8000 busy:** Pass `--port 8001` to `python -m extensions.cli serve`.
- **Windows OpenBLAS memory error when running parallel Python commands:** Set `$env:OPENBLAS_NUM_THREADS = "1"`.
