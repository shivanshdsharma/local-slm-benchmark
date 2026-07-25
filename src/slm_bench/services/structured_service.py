"""Structured extraction via Instructor + Ollama's OpenAI-compatible endpoint."""

from __future__ import annotations

import time
from typing import Any

import instructor
from openai import OpenAI
from pydantic import BaseModel

from src.slm_bench.schemas.structured import SCHEMA_REGISTRY
from src.slm_bench.logging_config import get_logger

log = get_logger(__name__)


class StructuredService:
    def __init__(self, ollama_host: str = "http://localhost:11434") -> None:
        self.client = instructor.from_openai(
            OpenAI(base_url=f"{ollama_host}/v1", api_key="ollama"),
            mode=instructor.Mode.JSON,
        )

    def extract(
        self,
        model: str,
        text: str,
        task: str = "ticket",
        max_retries: int = 2,
    ) -> dict[str, Any]:
        schema = SCHEMA_REGISTRY.get(task)
        if schema is None:
            raise ValueError(f"Unknown task '{task}'. Available: {list(SCHEMA_REGISTRY)}")

        t0 = time.perf_counter()
        result = self.client.chat.completions.create(
            model=model,
            response_model=schema,
            max_retries=max_retries,
            temperature=0,
            messages=[
                {"role": "system", "content": f"Extract structured data using the '{task}' schema."},
                {"role": "user", "content": text},
            ],
        )
        latency = time.perf_counter() - t0

        return {
            "model": model,
            "task": task,
            "result": result.model_dump(),
            "latency_s": round(latency, 3),
        }

    def available_tasks(self) -> list[str]:
        return list(SCHEMA_REGISTRY.keys())