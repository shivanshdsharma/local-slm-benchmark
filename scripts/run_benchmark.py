"""Run the full benchmark from CLI. Run: python scripts/run_benchmark.py"""

import sys
sys.path.insert(0, ".")

import pandas as pd

from config.settings import get_settings
from src.slm_bench.benchmarking.metrics import DEFAULT_PROMPTS
from src.slm_bench.benchmarking.runner import run_full_benchmark
from src.slm_bench.benchmarking.reporting import aggregate, generate_dashboard, build_markdown_report
from src.slm_bench.ollama_client import OllamaManager, collect_system_info
from src.slm_bench.logging_config import setup_logging


def main() -> None:
    cfg = get_settings()
    setup_logging(cfg.slm_log_level)
    cfg.ensure_dirs()

    mgr = OllamaManager(cfg.ollama_host)
    if not mgr.ping():
        print(f"ERROR: Cannot reach Ollama at {cfg.ollama_host}.")
        sys.exit(1)

    sysinfo = collect_system_info(cfg.ollama_host)
    print(f"Host: {sysinfo['os']} | CPU: {sysinfo['processor']} | RAM: {sysinfo['total_ram_gb']} GB")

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
    generate_dashboard(summary, cfg.slm_models, cfg.figures_dir / "benchmark_dashboard.png")

    print("\n" + summary[["model", "med_tokens_per_sec", "mean_ttft_ms", "mem_gb"]].to_string(index=False))
    print(f"\nResults saved to {cfg.reports_dir}/")


if __name__ == "__main__":
    main()