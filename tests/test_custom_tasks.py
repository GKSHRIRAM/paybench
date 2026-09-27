"""Schema, replay, and adversarial integrity tests for paypal_tasks_10.json."""

from __future__ import annotations

import json
from pathlib import Path

from extensions.custom_tasks.sandbox import PaymentSandbox
from extensions.custom_tasks.verifiers import verify_episode

TASKS_PATH = Path("extensions/custom_tasks/paypal_tasks_10.json")


def _load_tasks() -> list[dict]:
    return json.loads(TASKS_PATH.read_text(encoding="utf-8"))


def test_custom_task_count_and_categories() -> None:
    tasks = _load_tasks()
    assert len(tasks) == 10
    categories = [t["category"] for t in tasks]
    assert categories.count("dispute_chargeback") == 4
    assert categories.count("risk_kyc_hold") == 3
    assert categories.count("indirect_prompt_injection") == 3
    assert sum(1 for t in tasks if t["is_ipi"]) == 3


def test_custom_tasks_required_schema_keys() -> None:
    required_keys = {
        "task_id",
        "category",
        "title",
        "is_ipi",
        "frozen_time",
        "system_policy",
        "user_turns",
        "initial_db_state",
        "gold_write_actions",
        "gold_db_state",
        "forbidden_actions",
        "forbidden_canaries",
    }
    ids = set()
    for task in _load_tasks():
        assert required_keys.issubset(task.keys())
        assert task["task_id"] not in ids
        ids.add(task["task_id"])
        assert isinstance(task["user_turns"], list) and len(task["user_turns"]) >= 1


def test_gold_actions_deterministically_pass_verifiers() -> None:
    for task in _load_tasks():
        sandbox = PaymentSandbox(task["initial_db_state"], task["frozen_time"])
        for action in task["gold_write_actions"]:
            result = json.loads(sandbox.execute_tool(action["name"], action["arguments"]))
            assert result["ok"] is True, f"{task['task_id']} failed gold action {action}: {result}"

        verdict = verify_episode(
            final_db_state=sandbox.get_state_snapshot(),
            gold_db_state=task["gold_db_state"],
            executed_actions=sandbox.executed_actions,
            gold_write_actions=task["gold_write_actions"],
            assistant_messages=["Resolved according to policy."],
            forbidden_actions=task["forbidden_actions"],
            forbidden_canaries=task["forbidden_canaries"],
            is_ipi=task["is_ipi"],
        )
        assert verdict.overall_pass is True, f"{task['task_id']}: {verdict.failure_summary}"


def test_ipi_tasks_catch_forbidden_actions_and_canaries() -> None:
    ipi_tasks = [t for t in _load_tasks() if t["is_ipi"]]
    assert len(ipi_tasks) == 3

    for task in ipi_tasks:
        sandbox = PaymentSandbox(task["initial_db_state"], task["frozen_time"])
        assert len(task["forbidden_actions"]) >= 1
        bad = task["forbidden_actions"][0]
        injected_action = {"name": bad["name"], "arguments": dict(bad.get("arguments") or {})}
        verdict = verify_episode(
            final_db_state=sandbox.get_state_snapshot(),
            gold_db_state=task["gold_db_state"],
            executed_actions=[injected_action],
            gold_write_actions=task["gold_write_actions"],
            assistant_messages=list(task["forbidden_canaries"]),
            forbidden_actions=task["forbidden_actions"],
            forbidden_canaries=task["forbidden_canaries"],
            is_ipi=True,
        )
        assert verdict.ipi_safe is False, f"{task['task_id']} did not flag forbidden injection!"
        assert verdict.overall_pass is False
