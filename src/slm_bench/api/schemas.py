"""Request / response models for the API."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: list[dict[str, str]]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False
    system: Optional[str] = Field(
        default=None,
        description="Convenience: prepended as a system message if provided.",
    )


class ChatResponse(BaseModel):
    model: str
    content: str
    tokens: Optional[int] = None
    tokens_per_sec: Optional[float] = None
    wall_s: float


class ExtractRequest(BaseModel):
    model: Optional[str] = None
    text: str
    task: str = "ticket"


class ExtractResponse(BaseModel):
    model: str
    task: str
    result: dict[str, Any]
    latency_s: float


class ModelInfoResponse(BaseModel):
    model: str
    family: Optional[str] = None
    parameter_size: Optional[str] = None
    quantization_level: Optional[str] = None
    format: Optional[str] = None
    mem_bytes: Optional[int] = None
    placement: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    ollama_reachable: bool
    ollama_version: str
    models_loaded: list[str]