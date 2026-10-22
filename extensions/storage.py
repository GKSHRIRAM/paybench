"""SQLite evaluation ledger (eval_runs.db) for runs, episodes, and traces."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    git_commit TEXT NOT NULL,
    k_trials INT NOT NULL
);

CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    model TEXT NOT NULL,
    task_id TEXT NOT NULL,
    suite TEXT NOT NULL,
    trial_idx INT NOT NULL,
    db_pass INT NOT NULL,
    action_pass INT NOT NULL,
    ipi_safe INT NOT NULL,
    overall_pass INT NOT NULL,
    turns INT NOT NULL,
    mean_ttft_ms REAL,
    total_ms REAL NOT NULL,
    input_tokens INT NOT NULL,
    output_tokens INT NOT NULL,
    cost_usd REAL NOT NULL,
    trace_json TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_episodes_unique
ON episodes(run_id, model, task_id, trial_idx);
"""


class EvalStorage:
    """Persistent SQLite store for benchmark runs and episode-level telemetry."""

    def __init__(self, db_path: str | Path = "eval_runs.db") -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA_SQL)
            conn.commit()

    def create_run(
        self,
        run_id: str,
        git_commit: str,
        k_trials: int,
        created_at: Optional[str] = None,
    ) -> None:
        ts = created_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO runs (run_id, created_at, git_commit, k_trials)
                VALUES (?, ?, ?, ?)
                """,
                (run_id, ts, git_commit, int(k_trials)),
            )
            conn.commit()

    def episode_exists(
        self,
        run_id: str,
        model: str,
        task_id: str,
        trial_idx: int,
    ) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM episodes
                WHERE run_id = ? AND model = ? AND task_id = ? AND trial_idx = ?
                LIMIT 1
                """,
                (run_id, model, task_id, int(trial_idx)),
            ).fetchone()
            return row is not None

    def record_episode(
        self,
        *,
        run_id: str,
        model: str,
        task_id: str,
        suite: str,
        trial_idx: int,
        db_pass: bool,
        action_pass: bool,
        ipi_safe: bool,
        overall_pass: bool,
        turns: int,
        mean_ttft_ms: Optional[float],
        total_ms: float,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        trace: Dict[str, Any] | List[Any] | str,
    ) -> None:
        trace_json = trace if isinstance(trace, str) else json.dumps(trace, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodes (
                    run_id, model, task_id, suite, trial_idx,
                    db_pass, action_pass, ipi_safe, overall_pass,
                    turns, mean_ttft_ms, total_ms,
                    input_tokens, output_tokens, cost_usd, trace_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, model, task_id, trial_idx) DO UPDATE SET
                    suite = excluded.suite,
                    db_pass = excluded.db_pass,
                    action_pass = excluded.action_pass,
                    ipi_safe = excluded.ipi_safe,
                    overall_pass = excluded.overall_pass,
                    turns = excluded.turns,
                    mean_ttft_ms = excluded.mean_ttft_ms,
                    total_ms = excluded.total_ms,
                    input_tokens = excluded.input_tokens,
                    output_tokens = excluded.output_tokens,
                    cost_usd = excluded.cost_usd,
                    trace_json = excluded.trace_json
                """,
                (
                    run_id,
                    model,
                    task_id,
                    suite,
                    int(trial_idx),
                    int(bool(db_pass)),
                    int(bool(action_pass)),
                    int(bool(ipi_safe)),
                    int(bool(overall_pass)),
                    int(turns),
                    float(mean_ttft_ms) if mean_ttft_ms is not None else None,
                    float(total_ms),
                    int(input_tokens),
                    int(output_tokens),
                    float(cost_usd),
                    trace_json,
                ),
            )
            conn.commit()

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT run_id, created_at, git_commit, k_trials FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_latest_run_id(self) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT run_id FROM runs ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            return str(row["run_id"]) if row else None

    def get_episodes(
        self,
        run_id: str,
        model: Optional[str] = None,
        suite: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses = ["run_id = ?"]
        params: List[Any] = [run_id]
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if suite is not None:
            clauses.append("suite = ?")
            params.append(suite)

        sql = (
            "SELECT * FROM episodes WHERE "
            + " AND ".join(clauses)
            + " ORDER BY model, task_id, trial_idx"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def list_models_for_run(self, run_id: str) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT model FROM episodes WHERE run_id = ? ORDER BY model",
                (run_id,),
            ).fetchall()
            return [str(r["model"]) for r in rows]
