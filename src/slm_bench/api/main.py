"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from config.settings import get_settings
from src.slm_bench.api.dependencies import get_ollama_manager
from src.slm_bench.api.routers import chat, models, benchmark, extract
from src.slm_bench.api.schemas import HealthResponse
from src.slm_bench.logging_config import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = get_settings()
    setup_logging(cfg.slm_log_level)
    cfg.ensure_dirs()
    yield


app = FastAPI(
    title="Local SLM Benchmark API",
    version="0.1.0",
    description="Offline inference, benchmarking, and structured extraction via Ollama.",
    lifespan=lifespan,
)

app.include_router(chat.router)
app.include_router(models.router)
app.include_router(benchmark.router)
app.include_router(extract.router)


@app.get("/health", response_model=HealthResponse)
def health():
    mgr = get_ollama_manager()
    return HealthResponse(
        status="ok" if mgr.ping() else "degraded",
        ollama_reachable=mgr.ping(),
        ollama_version=mgr.ollama_version(),
        models_loaded=sorted(mgr.installed_models()),
    )