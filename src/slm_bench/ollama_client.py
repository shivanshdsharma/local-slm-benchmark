"""Thin wrapper around the Ollama Python client.

Provides sync chat, model management, and system introspection.
All timing fields from Ollama are in **nanoseconds** — consumers convert.
"""

from __future__ import annotations

import os
import platform
from typing import Any, Generator, Optional

import httpx
import ollama
import psutil

from src.slm_bench.logging_config import get_logger

log = get_logger(__name__)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a dict or a typed Ollama response object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class OllamaManager:
    """Wraps the Ollama Python client with model management helpers."""

    def __init__(self, host: str = "http://localhost:11434") -> None:
        self.host = host
        self.client = ollama.Client(host=host)

    def ping(self) -> bool:
        try:
            httpx.get(f"{self.host}/api/version", timeout=5.0)
            return True
        except Exception:
            return False

    def ollama_version(self) -> str:
        try:
            r = httpx.get(f"{self.host}/api/version", timeout=5.0)
            return r.json().get("version", "unknown")
        except Exception:
            return "unknown"

    def installed_models(self) -> set[str]:
        resp = self.client.list()
        names: set[str] = set()
        for m in _get(resp, "models", []) or []:
            name = _get(m, "model") or _get(m, "name")
            if name:
                names.add(name)
        return names

    def ensure_model(self, model: str) -> None:
        if model in self.installed_models():
            log.info("✓ %s already present", model)
            return
        log.info("↓ pulling %s …", model)
        for _ in self.client.pull(model, stream=True):
            pass
        log.info("✓ pulled %s", model)

    def model_info(self, model: str) -> dict[str, Any]:
        try:
            info = self.client.show(model)
            return {
                "model": model,
                "family": _get(info, "family"),
                "parameter_size": _get(info, "parameter_size"),
                "quantization_level": _get(info, "quantization_level"),
                "format": _get(_get(info, "details"), "format"),
            }
        except Exception as exc:
            log.warning("show() failed for %s: %s", model, exc)
            return {"model": model}

    def loaded_model_memory(self, model: str) -> dict[str, Any]:
        try:
            for m in _get(self.client.ps(), "models", []) or []:
                if (_get(m, "model") or _get(m, "name")) == model:
                    total = _get(m, "size") or 0
                    vram = _get(m, "size_vram", 0) or 0
                    if vram == 0:
                        placement = "CPU"
                    elif vram >= total * 0.99:
                        placement = "GPU"
                    else:
                        placement = "CPU+GPU"
                    return {"mem_bytes": total, "placement": placement}
        except Exception as exc:
            log.warning("ps() failed for %s: %s", model, exc)
        return {"mem_bytes": None, "placement": None}

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: Optional[dict[str, Any]] = None,
        stream: bool = False,
    ) -> Any:
        return self.client.chat(
            model=model,
            messages=messages,
            options=options or {},
            stream=stream,
        )

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: Optional[dict[str, Any]] = None,
    ) -> Generator[dict[str, Any], None, None]:
        for chunk in self.client.chat(
            model=model, messages=messages, options=options or {}, stream=True,
        ):
            yield {
                "content": _get(_get(chunk, "message"), "content", "") or "",
                "done": bool(_get(chunk, "done")),
                "raw": chunk,
            }


def collect_system_info(host: str) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    mgr = OllamaManager(host)
    return {
        "os": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "total_ram_gb": round(vm.total / 1e9, 1),
        "available_ram_gb": round(vm.available / 1e9, 1),
        "ollama_version": mgr.ollama_version(),
    }