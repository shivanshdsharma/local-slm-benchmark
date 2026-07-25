"""Benchmark trigger endpoint — runs the full suite and returns results."""

from __future__ import annotations

from fastapi import APIRouter, Depends
import pandas as pd

from config.settings import Settings
from src.slm_bench.api.dependencies import get_cached_settings, get_ollama_manager
from src.slm_bench.benchmarking.metrics import DEFAULT_PROMPTS
from src.slm_bench.benchmarking.runner import run_full_benchmark
from src.slm_bench.benchmarking.reporting import aggregate
from src.slm_bench.ollama_client import OllamaManager

router = APIRouter(prefix="/benchmark", tags=["benchmark"])


@router.post("")
def run_benchmark(
    mgr: OllamaManager = Depends(get_ollama_manager),
    cfg: Settings = Depends(get_cached_settings),
):
    cfg.ensure_dirs()

    all_rows, all_meta = run_full_benchmark(
        mgr=mgr,
        models=cfg.slm_models,
        prompts=DEFAULT_PROMPTS,
        gen_options=cfg.gen_options,
        warmup_runs=cfg.slm_warmup_runs,
        repeats=cfg.slm_repeats,
    )

    df_runs = pd.DataFrame(all_rows)
    df_meta = pd.DataFrame(all_meta)
    df_runs.to_csv(cfg.reports_dir / "raw_runs.csv", index=False)

    summary = aggregate(df_runs, df_meta, cfg.slm_models)

    return {
        "status": "complete",
        "models": cfg.slm_models,
        "runs": len(all_rows),
        "summary": summary[
            ["model", "med_tokens_per_sec", "mean_ttft_ms", "mean_tpot_ms", "mem_gb"]
        ].to_dict(orient="records"),
    }