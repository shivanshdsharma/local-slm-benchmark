"""Unit tests for benchmarking helpers."""

import sys
sys.path.insert(0, ".")

from src.slm_bench.benchmarking.metrics import safe_div, RunMetrics


def test_safe_div_normal():
    assert safe_div(10, 2) == 5.0


def test_safe_div_zero_denominator():
    assert safe_div(10, 0) is None


def test_safe_div_none_inputs():
    assert safe_div(None, 5) is None
    assert safe_div(5, None) is None


def test_run_metrics_to_dict():
    m = RunMetrics(
        ttft_ms=50.0, wall_s=1.5, ollama_total_s=1.4, load_ms=0.0,
        prompt_tokens=20, gen_tokens=100, tokens_per_sec=66.7,
        prompt_tps=400.0, tpot_ms=15.0, output_chars=500,
    )
    d = m.to_dict()
    assert d["tokens_per_sec"] == 66.7
    assert d["gen_tokens"] == 100