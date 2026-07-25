"""Chat service — non-streaming and SSE-streaming completions."""

from __future__ import annotations

import time
from typing import Any, Generator, Optional

from src.slm_bench.ollama_client import OllamaManager, _get
from src.slm_bench.logging_config import get_logger

log = get_logger(__name__)


def chat_completion(
    mgr: OllamaManager,
    model: str,
    messages: list[dict[str, str]],
    options: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Non-streaming chat. Returns content + timing metadata."""
    t0 = time.perf_counter()
    resp = mgr.chat(model, messages, options, stream=False)
    wall = time.perf_counter() - t0

    content = _get(_get(resp, "message"), "content", "")
    eval_count = _get(resp, "eval_count")
    eval_dur_ns = _get(resp, "eval_duration")

    tps = None
    if eval_count and eval_dur_ns:
        tps = eval_count / (eval_dur_ns / 1e9)

    return {
        "model": model,
        "content": content,
        "tokens": eval_count,
        "tokens_per_sec": round(tps, 1) if tps else None,
        "wall_s": round(wall, 3),
    }


def chat_stream(
    mgr: OllamaManager,
    model: str,
    messages: list[dict[str, str]],
    options: Optional[dict[str, Any]] = None,
) -> Generator[dict[str, Any], None, None]:
    """Yields SSE-ready dicts. Final chunk includes timing metadata."""
    t0 = time.perf_counter()
    ttft_sent = False

    for chunk in mgr.chat_stream(model, messages, options):
        event: dict[str, Any] = {
            "token": chunk["content"],
            "done": chunk["done"],
        }

        if chunk["content"] and not ttft_sent:
            event["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            ttft_sent = True

        if chunk["done"]:
            raw = chunk["raw"]
            eval_count = _get(raw, "eval_count")
            eval_dur = _get(raw, "eval_duration")
            tps = None
            if eval_count and eval_dur:
                tps = eval_count / (eval_dur / 1e9)
            event["wall_s"] = round(time.perf_counter() - t0, 3)
            event["tokens"] = eval_count
            event["tokens_per_sec"] = round(tps, 1) if tps else None

        yield event