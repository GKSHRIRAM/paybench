"""Configuration loader for Tau-PayPal-Ext (YAML + .env)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

DEFAULT_CONFIG_PATH = Path("config.yaml")


class GroqConfig(BaseModel):
    base_url: str = "https://api.groq.com/openai/v1"
    max_concurrency: int = Field(default=2, ge=1, le=2)
    max_retries: int = Field(default=6, ge=0)
    timeout_seconds: float = Field(default=120.0, gt=0)


class CoarenaConfig(BaseModel):
    base_url: str = "https://coarena.ai/api/v1"
    anthropic_base_url: str = "https://coarena.ai/api"
    max_concurrency: int = Field(default=2, ge=1, le=2)
    max_retries: int = Field(default=6, ge=0)
    timeout_seconds: float = Field(default=120.0, gt=0)


class ModelPricing(BaseModel):
    id: str
    label: str | None = None
    provider: str = "groq"
    input_per_1m_usd: float = Field(default=0.0, ge=0.0)
    output_per_1m_usd: float = Field(default=0.0, ge=0.0)

    @property
    def display_name(self) -> str:
        return self.label or self.id


class EvaluationConfig(BaseModel):
    k_trials: int = Field(default=3, ge=1)
    upstream_sample_size: int = Field(default=20, ge=1)
    random_seed: int = 42
    max_turns: int = Field(default=12, ge=1)
    db_path: str = "eval_runs.db"
    report_path: str = "BENCHMARK_REPORT.md"
    custom_tasks_path: str = "extensions/custom_tasks/paypal_tasks_10.json"
    upstream_dir: str = "upstream"


class BenchmarkConfig(BaseModel):
    groq: GroqConfig = Field(default_factory=GroqConfig)
    coarena: CoarenaConfig = Field(default_factory=CoarenaConfig)
    models: Dict[str, ModelPricing]
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    def get_model(self, key_or_id: str) -> ModelPricing:
        if key_or_id in self.models:
            return self.models[key_or_id]
        for model_cfg in self.models.values():
            if model_cfg.id == key_or_id or model_cfg.label == key_or_id:
                return model_cfg
        raise KeyError(f"Unknown model key or id: {key_or_id!r}")

    def candidate_models(self) -> list[ModelPricing]:
        return [
            cfg
            for key, cfg in self.models.items()
            if key != "user_simulator"
        ]


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> BenchmarkConfig:
    load_dotenv()
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return BenchmarkConfig.model_validate(raw)


def current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def get_groq_api_key(required: bool = True) -> str | None:
    load_dotenv()
    raw = os.getenv("GROQ_API_KEY")
    key = raw.strip() if raw is not None else ""
    if required and (not key or key.startswith("gsk_your_")):
        raise RuntimeError(
            "GROQ_API_KEY is missing or still set to the placeholder value. "
            "Set it in your environment or .env file."
        )
    return key or None


def get_coarena_api_key(required: bool = True) -> str | None:
    load_dotenv()
    raw = os.getenv("COARENA_API_KEY")
    key = raw.strip() if raw is not None else ""
    if required and (not key or key.startswith("your_coarena_")):
        raise RuntimeError(
            "COARENA_API_KEY is missing or still set to the placeholder value. "
            "Set it in your environment or .env file."
        )
    return key or None


def get_provider_api_key(provider: str, required: bool = True) -> str | None:
    normalized = provider.strip().lower()
    if normalized == "groq":
        return get_groq_api_key(required=required)
    if normalized == "coarena":
        return get_coarena_api_key(required=required)
    raise ValueError(f"Unsupported provider: {provider!r}. Expected 'groq' or 'coarena'.")
