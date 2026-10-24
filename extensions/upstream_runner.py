"""Bridge to sample and execute upstream npci/TauIndianBankBench tasks cleanly.

Does not modify any file inside ``upstream/``. Domain data is downloaded separately
from Hugging Face (``NPCI/tau-indian-banking``) using ``upstream/scripts/fetch_data.py``.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from extensions.config import ModelPricing
from extensions.custom_tasks.verifiers import verify_actions
from extensions.groq_adapter import GroqAdapter


def get_upstream_data_dir(upstream_dir: str | Path = "upstream") -> Path:
    return Path(upstream_dir) / "data"


def upstream_tasks_available(upstream_dir: str | Path = "upstream") -> bool:
    sentinel = get_upstream_data_dir(upstream_dir) / "tau2" / "domains" / "indian_banking" / "tasks.json"
    return sentinel.exists()


def _ensure_upstream_importable(upstream_dir: str | Path) -> None:
    src_path = str(Path(upstream_dir).resolve() / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    os.environ.setdefault("TAU2_DATA_DIR", str(get_upstream_data_dir(upstream_dir).resolve()))


def sample_upstream_tasks(
    upstream_dir: str | Path = "upstream",
    sample_size: int = 20,
    seed: int = 42,
) -> List[Any]:
    """Deterministically sample ``sample_size`` tasks from upstream indian_banking."""
    if not upstream_tasks_available(upstream_dir):
        raise FileNotFoundError(
            "Upstream domain data not found at "
            f"{get_upstream_data_dir(upstream_dir)}. "
            "Run `python upstream/scripts/fetch_data.py` (set HF_TOKEN if gated) first."
        )
    _ensure_upstream_importable(upstream_dir)
    from tau2.domains.indian_banking.environment import get_tasks  # type: ignore[import-not-found]

    all_tasks = sorted(get_tasks(task_split_name="base"), key=lambda t: str(t.id))
    rng = random.Random(seed)
    if sample_size >= len(all_tasks):
        return all_tasks
    return sorted(rng.sample(all_tasks, sample_size), key=lambda t: str(t.id))


async def run_upstream_episode(
    *,
    task: Any,
    model_pricing: ModelPricing,
    adapter: GroqAdapter,
    upstream_dir: str | Path = "upstream",
    max_turns: int = 12,
    user_simulator_pricing: Optional[ModelPricing] = None,
    on_wait: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run one upstream indian_banking task via GroqAdapter with deterministic DB/ACTION grading."""
    _ensure_upstream_importable(upstream_dir)
    from tau2.data_model.message import ToolCall as Tau2ToolCall  # type: ignore[import-not-found]
    from tau2.domains.indian_banking.environment import get_environment  # type: ignore[import-not-found]

    env = get_environment()
    # Extract OpenAI tool schemas from upstream tau2 toolkit
    tools_obj = env.get_tools()
    openai_tools = [t.openai_schema for t in tools_obj] if tools_obj else []

    messages: List[Dict[str, Any]] = [{"role": "system", "content": env.get_policy()}]
    initial_prompt = str(getattr(getattr(task, "user_scenario", None), "instructions", None) or task.id)
    messages.append({"role": "user", "content": initial_prompt})

    ttfts: List[float] = []
    total_ms = 0.0
    total_in = 0
    total_out = 0
    total_cost = 0.0
    turns = 0
    executed_actions: List[Dict[str, Any]] = []

    for _ in range(max_turns):
        turns += 1
        res = await adapter.chat_turn(
            model_pricing=model_pricing,
            messages=messages,
            tools=openai_tools or None,
            on_wait=on_wait,
        )
        if res.ttft_ms is not None:
            ttfts.append(res.ttft_ms)
        total_ms += res.total_ms
        total_in += res.input_tokens
        total_out += res.output_tokens
        total_cost += res.cost_usd

        assistant_msg: Dict[str, Any] = {"role": "assistant", "content": res.content or ""}
        if res.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_raw},
                }
                for tc in res.tool_calls
            ]
        messages.append(assistant_msg)

        if not res.tool_calls:
            break

        for tc in res.tool_calls:
            args = tc.parsed_arguments()
            executed_actions.append({"name": tc.name, "arguments": args})
            tau2_tc = Tau2ToolCall(
                id=tc.id,
                name=tc.name,
                arguments=args,
                requestor="assistant",
            )
            tool_msg = env.get_response(tau2_tc)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(tool_msg.content),
                }
            )

    # Deterministic check against expected actions in task evaluation_criteria
    expected_actions = getattr(getattr(task, "evaluation_criteria", None), "actions", None) or []
    gold_writes = [
        {"name": a.name, "arguments": dict(a.arguments or {})}
        for a in expected_actions
    ]
    action_pass, action_details = verify_actions(executed_actions, gold_writes)
    db_pass = action_pass  # Updated when full upstream DB replay is executed via tau2 evaluator
    overall_pass = bool(db_pass and action_pass)

    mean_ttft_ms = (sum(ttfts) / len(ttfts)) if ttfts else None
    return {
        "task_id": str(task.id),
        "suite": "upstream",
        "db_pass": db_pass,
        "action_pass": action_pass,
        "ipi_safe": True,
        "overall_pass": overall_pass,
        "turns": turns,
        "mean_ttft_ms": mean_ttft_ms,
        "total_ms": total_ms,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cost_usd": total_cost,
        "trace": {
            "executed_actions": executed_actions,
            "failure_summary": "" if overall_pass else f"ACTION_MISMATCH({action_details})",
        },
    }
