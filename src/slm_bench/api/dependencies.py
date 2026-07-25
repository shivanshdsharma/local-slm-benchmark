"""FastAPI dependency injection — shared singletons."""

from __future__ import annotations

from functools import lru_cache

from config.settings import Settings, get_settings
from src.slm_bench.ollama_client import OllamaManager
from src.slm_bench.services.structured_service import StructuredService


@lru_cache
def get_cached_settings() -> Settings:
    return get_settings()


@lru_cache
def get_ollama_manager() -> OllamaManager:
    return OllamaManager(host=get_cached_settings().ollama_host)


@lru_cache
def get_structured_service() -> StructuredService:
    return StructuredService(ollama_host=get_cached_settings().ollama_host)