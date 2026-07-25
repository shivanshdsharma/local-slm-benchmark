"""Data models for benchmark measurements."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional


@dataclass(frozen=True)
class Prompt:
    id: str
    category: str
    system: str
    user: str


@dataclass
class RunMetrics:
    ttft_ms: Optional[float]
    wall_s: float
    ollama_total_s: Optional[float]
    load_ms: Optional[float]
    prompt_tokens: Optional[int]
    gen_tokens: Optional[int]
    tokens_per_sec: Optional[float]
    prompt_tps: Optional[float]
    tpot_ms: Optional[float]
    output_chars: int

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_PROMPTS: list[Prompt] = [
    Prompt(
        id="factual_qa",
        category="short-factual",
        system="You are a concise assistant. Answer in one sentence.",
        user="What is the difference between latency and throughput?",
    ),
    Prompt(
        id="reasoning",
        category="reasoning",
        system="You are a careful reasoner. Show brief steps, then the answer.",
        user=(
            "A server handles 3 requests/sec. Each request needs 2 sequential model "
            "calls of 400 ms each. What is the max sustainable requests/sec on one worker?"
        ),
    ),
    Prompt(
        id="generation",
        category="long-generation",
        system="You are a technical writer.",
        user="Explain what GGUF Q4 quantization does to a model, in about 120 words.",
    ),
]


def safe_div(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if not num or not den:
        return None
    return num / den