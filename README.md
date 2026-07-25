# Local SLM Benchmark — Offline Inference with Ollama

A production-grade benchmarking framework that runs small language models **entirely offline** via [Ollama](https://ollama.com), compares their performance on identical hardware, and exposes a FastAPI service with structured output extraction via [Instructor](https://python.useinstructor.com/) + Pydantic.

Built to demonstrate real-world understanding of **privacy, latency, cost, and quality trade-offs** in local LLM deployment.

---

## Key Results (Intel Mac, CPU-only, 8.6 GB RAM)

### Performance

| Model | tok/s (med) | TTFT ms | TPOT ms/tok | p95 Latency s | Memory GB |
|:--|--:|--:|--:|--:|--:|
| llama3.2:3b | 7.84 | 2,646 | 138.8 | 15.9 | 2.56 |
| mistral:7b | 2.06 | 4,374 | 455.0 | 48.4 | 5.03 |
| llama3.1:8b | 0.44 | 23,026 | 5,206.6 | 417.4 | 5.58 |

### Structured-Output Quality (Instructor + Pydantic)

| Model | Schema-valid % | Accuracy % |
|:--|--:|--:|
| llama3.2:3b | 75 | 25 |
| mistral:7b | 100 | 100 |
| llama3.1:8b | 100 | 75 |

### Speed vs. Quality Frontier

![dashboard](reports/figures/benchmark_dashboard.png)

![frontier](reports/figures/speed_quality_frontier.png)

### Trade-Off Summary

- **Fastest:** `llama3.2:3b` — 18x faster than llama3.1:8b, but only 25% triage accuracy. Good for autocomplete, not for user-facing structured tasks.
- **Best quality:** `mistral:7b` — 100% schema-valid, 100% accuracy. The only model safe to put behind a production `/extract` endpoint.
- **Memory = cost:** llama3.2:3b fits in 2.56 GB; the 8B models need 5+ GB. On an 8 GB machine, you can only run one 7B+ model at a time.
- **Privacy:** Every token stayed on-device. Zero data left the machine, zero API cost, zero rate limits.

---

## Features

- **Offline inference** — all models run locally via Ollama, no internet required after setup
- **Benchmarking harness** — measures TTFT, TPOT, tok/s, cold-load time, and memory footprint
- **Structured output** — Instructor + Pydantic enforce JSON schemas with retry logic
- **FastAPI service** — `/chat`, `/chat/stream` (SSE), `/extract`, `/models`, `/benchmark`, `/health`
- **Streaming** — Server-Sent Events for real-time token delivery
- **Auto-generated reports** — Markdown tables, dashboard charts, and speed-vs-quality frontier plot
- **Quantization-aware** — documents GGUF Q4 trade-offs in practice, not just theory

---

## Project Structure

---

## Quick Start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running

### Setup

```bash
# Clone
git clone https://github.com/shivanshdsharma/local-slm-benchmark.git
cd local-slm-benchmark

# Environment
conda create -n slm-bench python=3.11 -y
conda activate slm-bench
pip install -r requirements.txt

# Config
cp .env.example .env

# Pull models (~11 GB)
ollama pull llama3.2:3b
ollama pull mistral:7b
ollama pull llama3.1:8b
```

### Run the benchmark

```bash
# Option A: Notebook (interactive, with charts)
jupyter notebook notebooks/01_model_benchmarking.ipynb

# Option B: CLI
python scripts/run_benchmark.py
```

### Start the API

```bash
uvicorn src.slm_bench.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### API Examples

```bash
# Health check
curl http://localhost:8000/health

# Chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is GGUF?"}]}'

# Structured extraction
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text":"App crashes when uploading PDFs over 10MB","task":"ticket"}'

# List models
curl http://localhost:8000/models
```

---

## Tech Stack

| Layer | Tool |
|:--|:--|
| Local inference | Ollama (GGUF quantized models) |
| API framework | FastAPI + Uvicorn |
| Structured output | Instructor + Pydantic |
| Streaming | SSE via sse-starlette |
| Benchmarking | Custom harness (wall-clock + Ollama-native metrics) |
| Analysis | pandas, seaborn, matplotlib |
| Config | pydantic-settings + .env |

---

## What This Demonstrates

1. **Local LLM deployment** — running models offline with zero cloud dependency
2. **Quantitative benchmarking** — measuring what matters (TTFT, TPOT, tok/s, memory), not just vibes
3. **Quality measurement** — schema-valid rate and task accuracy via Instructor, not just speed
4. **Production patterns** — FastAPI with DI, SSE streaming, health checks, graceful error handling
5. **Trade-off reasoning** — documented evidence for choosing the right model for a given constraint

---

## License

MIT