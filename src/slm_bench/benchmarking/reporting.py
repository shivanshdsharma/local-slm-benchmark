"""Aggregation, chart generation, and Markdown report builder."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from src.slm_bench.logging_config import get_logger

log = get_logger(__name__)


def p95(series: pd.Series) -> float:
    return float(np.percentile(series.dropna(), 95)) if series.notna().any() else float("nan")


def aggregate(
    df_runs: pd.DataFrame,
    df_meta: pd.DataFrame,
    model_order: list[str],
) -> pd.DataFrame:
    summary = (
        df_runs.groupby("model")
        .agg(
            med_tokens_per_sec=("tokens_per_sec", "median"),
            mean_ttft_ms=("ttft_ms", "mean"),
            p95_wall_s=("wall_s", p95),
            mean_tpot_ms=("tpot_ms", "mean"),
            mean_prompt_tps=("prompt_tps", "mean"),
            mean_gen_tokens=("gen_tokens", "mean"),
        )
        .reset_index()
        .merge(df_meta, on="model", how="left")
    )
    summary["mem_gb"] = (summary["mem_bytes"] / 1e9).round(2)
    summary["__order"] = summary["model"].map({m: i for i, m in enumerate(model_order)})
    summary = summary.sort_values("__order").drop(columns="__order").reset_index(drop=True)
    return summary


def generate_dashboard(
    summary: pd.DataFrame,
    model_order: list[str],
    out_path: Path,
) -> Path:
    sns.set_theme(style="whitegrid", context="talk")
    palette = sns.color_palette("viridis", n_colors=len(model_order))

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Local SLM Benchmark — same hardware, identical settings", fontsize=18, y=1.02)

    panels = [
        ("med_tokens_per_sec", "Generation throughput", "tokens / sec", axes[0, 0]),
        ("mean_ttft_ms", "Time to first token", "ms", axes[0, 1]),
        ("mean_tpot_ms", "Time per output token", "ms/token", axes[1, 0]),
        ("mem_gb", "Resident memory footprint", "GB", axes[1, 1]),
    ]
    for col, title, ylab, ax in panels:
        sns.barplot(
            data=summary, x="model", y=col, order=model_order,
            hue="model", palette=palette, legend=False, ax=ax,
        )
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("")
        ax.set_ylabel(ylab)
        ax.tick_params(axis="x", rotation=15)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.1f", padding=3, fontsize=10)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("Saved dashboard → %s", out_path)
    return out_path


def generate_frontier(
    frontier: pd.DataFrame,
    model_order: list[str],
    out_path: Path,
) -> Path:
    sns.set_theme(style="whitegrid", context="talk")
    palette = sns.color_palette("viridis", n_colors=len(model_order))

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.scatterplot(
        data=frontier, x="med_tokens_per_sec", y="category_accuracy_pct",
        size="mem_gb", sizes=(200, 1200), hue="model", palette=palette,
        legend="brief", ax=ax,
    )
    for _, row in frontier.iterrows():
        ax.annotate(
            row["model"], (row["med_tokens_per_sec"], row["category_accuracy_pct"]),
            xytext=(8, 8), textcoords="offset points", fontsize=11,
        )
    ax.set_xlabel("Speed → (median tokens / sec)")
    ax.set_ylabel("Quality → (triage accuracy %)")
    ax.set_title("Speed vs. Quality — bubble size = memory footprint")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("Saved frontier → %s", out_path)
    return out_path


def build_markdown_report(
    summary: pd.DataFrame,
    quality: pd.DataFrame,
    sysinfo: dict[str, Any],
    reports_dir: Path,
    repeats: int = 3,
    temperature: float = 0.2,
    max_tokens: int = 256,
) -> Path:
    merged = summary.merge(quality, on="model")
    fastest = merged.loc[merged["med_tokens_per_sec"].idxmax(), "model"]
    leanest = merged.loc[merged["mem_gb"].idxmin(), "model"]
    best_q = merged.loc[merged["category_accuracy_pct"].idxmax(), "model"]

    table = summary[[
        "model", "med_tokens_per_sec", "mean_ttft_ms",
        "mean_tpot_ms", "p95_wall_s", "mem_gb", "cold_load_s",
    ]].round(2).rename(columns={
        "model": "Model", "med_tokens_per_sec": "tok/s (med)",
        "mean_ttft_ms": "TTFT ms", "mean_tpot_ms": "TPOT ms/tok",
        "p95_wall_s": "p95 latency s", "mem_gb": "Memory GB",
        "cold_load_s": "Cold-load s",
    })

    qtable = quality.round(1).rename(columns={
        "model": "Model", "schema_valid_pct": "Schema-valid %",
        "category_accuracy_pct": "Accuracy %", "mean_structured_s": "Structured s",
    })

    lines = [
        "# Local SLM Benchmark — Results",
        "",
        (
            f"_Generated {time.strftime('%Y-%m-%d %H:%M')} · "
            f"repeats={repeats}, temp={temperature}, max_tokens={max_tokens}_"
        ),
        "",
        "## Host",
        "",
        f"- **OS:** {sysinfo['os']}",
        f"- **CPU:** {sysinfo['processor']} ({sysinfo['logical_cpus']} logical cores)",
        f"- **RAM:** {sysinfo['total_ram_gb']} GB",
        f"- **Ollama:** {sysinfo['ollama_version']} · **Python:** {sysinfo['python']}",
        "",
        "## Performance",
        "",
        table.to_markdown(index=False),
        "",
        "## Structured-Output Quality (Instructor + Pydantic)",
        "",
        qtable.to_markdown(index=False),
        "",
        "## Headline Trade-Offs",
        "",
        f"- **Fastest:** `{fastest}` — best for latency-sensitive, high-volume work.",
        f"- **Leanest:** `{leanest}` — best where memory (cost / what fits) is the constraint.",
        f"- **Best quality:** `{best_q}` — best when correctness outweighs speed.",
        "",
        "![dashboard](figures/benchmark_dashboard.png)",
        "",
        "![frontier](figures/speed_quality_frontier.png)",
    ]
    out = reports_dir / "benchmark_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    log.info("Report written → %s", out)
    return out