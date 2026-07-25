"""Benchmark runner — the core measurement loop."""

from __future__ import annotations

import time
from typing import Any, Iterable, Optional

from src.slm_bench.benchmarking.metrics import Prompt, RunMetrics, safe_div
from src.slm_bench.logging_config import get_logger
from src.slm_bench.ollama_client import OllamaManager, _get

log = get_logger(__name__)


def run_single_generation(
    mgr: OllamaManager,
    model: str,
    messages: list[dict[str, str]],
    options: dict[str, Any],
) -> RunMetrics:
    """Stream one completion and capture wall-clock + Ollama-native metrics."""
    t0 = time.perf_counter()
    ttft: Optional[float] = None
    pieces: list[str] = []
    final: Any = None

    for chunk in mgr.chat_stream(model, messages, options):
        if chunk["content"] and ttft is None:
            ttft = time.perf_counter() - t0
        pieces.append(chunk["content"])
        if chunk["done"]:
            final = chunk["raw"]

    wall = time.perf_counter() - t0

    eval_count = _get(final, "eval_count")
    eval_dur_ns = _get(final, "eval_duration")
    prompt_count = _get(final, "prompt_eval_count")
    prompt_dur_ns = _get(final, "prompt_eval_duration")
    total_dur_ns = _get(final, "total_duration")
    load_dur_ns = _get(final, "load_duration")

    return RunMetrics(
        ttft_ms=(ttft * 1000) if ttft is not None else None,
        wall_s=wall,
        ollama_total_s=safe_div(total_dur_ns, 1e9),
        load_ms=safe_div(load_dur_ns, 1e6),
        prompt_tokens=prompt_count,
        gen_tokens=eval_count,
        tokens_per_sec=safe_div(eval_count, safe_div(eval_dur_ns, 1e9)),
        prompt_tps=safe_div(prompt_count, safe_div(prompt_dur_ns, 1e9)),
        tpot_ms=safe_div(safe_div(eval_dur_ns, 1e6), eval_count),
        output_chars=len("".join(pieces)),
    )


def benchmark_model(
    mgr: OllamaManager,
    model: str,
    prompts: Iterable[Prompt],
    gen_options: dict[str, Any],
    warmup_runs: int = 1,
    repeats: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Warm up, snapshot memory, then repeat every prompt and collect rows."""
    meta: dict[str, Any] = {
        "model": model,
        "cold_load_s": None,
        "mem_bytes": None,
        "placement": None,
    }

    for i in range(max(1, warmup_runs)):
        w = run_single_generation(
            mgr,
            model,
            [{"role": "user", "content": "Reply with the single word: ready."}],
            {**gen_options, "num_predict": 8},
        )
        if i == 0 and w.load_ms:
            meta["cold_load_s"] = w.load_ms / 1000

    meta.update(mgr.loaded_model_memory(model))

    rows: list[dict[str, Any]] = []
    for p in prompts:
        for r in range(repeats):
            try:
                m = run_single_generation(
                    mgr,
                    model,
                    [
                        {"role": "system", "content": p.system},
                        {"role": "user", "content": p.user},
                    ],
                    gen_options,
                )
                row = m.to_dict()
                row.update(model=model, prompt_id=p.id, category=p.category, repeat=r)
                rows.append(row)
            except Exception as exc:
                log.error("run failed [%s/%s r%d]: %s", model, p.id, r, exc)

    return rows, meta


def run_full_benchmark(
    mgr: OllamaManager,
    models: list[str],
    prompts: list[Prompt],
    gen_options: dict[str, Any],
    warmup_runs: int = 1,
    repeats: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the benchmark across all models. Returns (all_rows, all_meta)."""
    all_rows: list[dict[str, Any]] = []
    all_meta: list[dict[str, Any]] = []

    for model in models:
        log.info("Benchmarking %s …", model)
        mgr.ensure_model(model)
        rows, meta = benchmark_model(mgr, model, prompts, gen_options, warmup_runs, repeats)
        all_rows.extend(rows)
        all_meta.append(meta)
        if meta.get("mem_bytes"):
            log.info(
                "  %s | mem=%.2f GB (%s) | cold-load=%.2fs",
                model,
                meta["mem_bytes"] / 1e9,
                meta["placement"],
                meta.get("cold_load_s") or 0.0,
            )

    return all_rows, all_meta