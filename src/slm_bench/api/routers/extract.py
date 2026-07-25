"""Structured extraction endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from config.settings import Settings
from src.slm_bench.api.dependencies import get_cached_settings, get_structured_service
from src.slm_bench.api.schemas import ExtractRequest, ExtractResponse
from src.slm_bench.services.structured_service import StructuredService

router = APIRouter(prefix="/extract", tags=["extract"])


@router.post("", response_model=ExtractResponse)
def extract(
    req: ExtractRequest,
    svc: StructuredService = Depends(get_structured_service),
    cfg: Settings = Depends(get_cached_settings),
):
    model = req.model or cfg.slm_default_model
    try:
        result = svc.extract(model=model, text=req.text, task=req.task)
        return ExtractResponse(**result)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"Extraction failed: {exc}") from exc


@router.get("/tasks", response_model=list[str])
def list_tasks(svc: StructuredService = Depends(get_structured_service)):
    return svc.available_tasks()