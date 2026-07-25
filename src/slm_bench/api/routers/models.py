"""Model management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.slm_bench.api.dependencies import get_ollama_manager
from src.slm_bench.api.schemas import ModelInfoResponse
from src.slm_bench.ollama_client import OllamaManager

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=list[str])
def list_models(mgr: OllamaManager = Depends(get_ollama_manager)):
    return sorted(mgr.installed_models())


@router.get("/{model:path}", response_model=ModelInfoResponse)
def model_info(model: str, mgr: OllamaManager = Depends(get_ollama_manager)):
    info = mgr.model_info(model)
    mem = mgr.loaded_model_memory(model)
    info.update(mem)
    return ModelInfoResponse(**info)


@router.post("/{model:path}/pull")
def pull_model(model: str, mgr: OllamaManager = Depends(get_ollama_manager)):
    try:
        mgr.ensure_model(model)
        return {"status": "ok", "model": model}
    except Exception as exc:
        raise HTTPException(502, f"Pull failed: {exc}") from exc