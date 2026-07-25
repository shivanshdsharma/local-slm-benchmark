"""Chat endpoints — sync and SSE streaming."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from sse_starlette.sse import EventSourceResponse

from config.settings import Settings
from src.slm_bench.api.dependencies import get_cached_settings, get_ollama_manager
from src.slm_bench.api.schemas import ChatRequest, ChatResponse
from src.slm_bench.ollama_client import OllamaManager
from src.slm_bench.services.chat_service import (
    chat_completion,
    chat_stream as stream_chat,
)

router = APIRouter(prefix="/chat", tags=["chat"])


def _build_messages(req: ChatRequest) -> list[dict[str, str]]:
    msgs = list(req.messages)
    if req.system:
        msgs.insert(0, {"role": "system", "content": req.system})
    return msgs


def _build_options(req: ChatRequest, cfg: Settings) -> dict:
    return {
        "temperature": req.temperature if req.temperature is not None else cfg.slm_temperature,
        "top_p": req.top_p if req.top_p is not None else cfg.slm_top_p,
        "num_predict": req.max_tokens if req.max_tokens is not None else cfg.slm_max_tokens,
        "seed": cfg.slm_seed,
    }


@router.post("", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    mgr: OllamaManager = Depends(get_ollama_manager),
    cfg: Settings = Depends(get_cached_settings),
) -> ChatResponse:
    model = req.model or cfg.slm_default_model

    if req.stream:
        raise HTTPException(400, "Use POST /chat/stream for streaming responses.")

    try:
        result = chat_completion(mgr, model, _build_messages(req), _build_options(req, cfg))
        return ChatResponse(**result)
    except Exception as exc:
        raise HTTPException(502, f"Ollama error: {exc}") from exc


@router.post("/stream")
def chat_sse(
    req: ChatRequest,
    mgr: OllamaManager = Depends(get_ollama_manager),
    cfg: Settings = Depends(get_cached_settings),
):
    model = req.model or cfg.slm_default_model
    messages = _build_messages(req)
    options = _build_options(req, cfg)

    def event_generator():
        try:
            for event in stream_chat(mgr, model, messages, options):
                yield {"data": json.dumps(event)}
        except Exception as exc:
            yield {"data": json.dumps({"error": str(exc), "done": True})}

    return EventSourceResponse(event_generator())