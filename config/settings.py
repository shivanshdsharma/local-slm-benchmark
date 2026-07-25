"""Typed, env-driven configuration.

Reads from .env or environment variables. Every value has a sensible default,
so the app runs with zero config out of the box.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import field_validator
from pydantic_settings import BaseSettings


ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # --- Ollama connection ---------------------------------------------------
    ollama_host: str = "http://localhost:11434"

    # --- Models --------------------------------------------------------------
    slm_models: list[str] = ["llama3.2:3b", "mistral:7b", "llama3.1:8b"]
    slm_default_model: str = "mistral:7b"

    # --- Generation defaults -------------------------------------------------
    slm_temperature: float = 0.2
    slm_top_p: float = 0.9
    slm_max_tokens: int = 256
    slm_seed: int = 42

    # --- Benchmark protocol --------------------------------------------------
    slm_warmup_runs: int = 1
    slm_repeats: int = 3

    # --- FastAPI -------------------------------------------------------------
    slm_api_host: str = "0.0.0.0"
    slm_api_port: int = 8000

    # --- Logging -------------------------------------------------------------
    slm_log_level: str = "INFO"

    # --- Paths ---------------------------------------------------------------
    reports_dir: Path = ROOT_DIR / "reports"
    figures_dir: Path = ROOT_DIR / "reports" / "figures"

    model_config = {"env_file": str(ROOT_DIR / ".env"), "env_file_encoding": "utf-8"}

    @field_validator("slm_models", mode="before")
    @classmethod
    def parse_models(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [m.strip() for m in v.split(",") if m.strip()]
        return list(v)

    @property
    def gen_options(self) -> dict[str, Any]:
        return {
            "temperature": self.slm_temperature,
            "top_p": self.slm_top_p,
            "seed": self.slm_seed,
            "num_predict": self.slm_max_tokens,
        }

    def ensure_dirs(self) -> None:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    return Settings()