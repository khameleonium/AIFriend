"""Ollama VRAM manager for 11 GB GPU budgets (live_dialogue vs voice_lab profiles)."""

from __future__ import annotations

from typing import Literal

import httpx

VRAMProfile = Literal["live_dialogue", "voice_lab"]


class OllamaVRAMManager:
    """Queries and unloads Ollama models to share GPU VRAM cleanly with local TTS/STT."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.active_profile: VRAMProfile = "live_dialogue"

    async def is_running(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(f"{self.base_url}/api/version")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_loaded_models(self) -> list[str]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(f"{self.base_url}/api/ps")
            resp.raise_for_status()
            data = resp.json()
            return [m["name"] for m in data.get("models", []) if "name" in m]

    async def list_installed_models(self) -> list[str]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            return [m["name"] for m in data.get("models", []) if "name" in m]

    async def unload_model(self, model_name: str) -> None:
        """Ask Ollama to immediately evict a model from VRAM via keep_alive=0."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/api/generate",
                json={"model": model_name, "keep_alive": 0},
            )
            resp.raise_for_status()

    async def unload_all(self) -> list[str]:
        """Evict all currently loaded Ollama models from GPU VRAM."""
        loaded = await self.list_loaded_models()
        for model_name in loaded:
            await self.unload_model(model_name)
        return loaded

    async def switch_profile(self, profile: VRAMProfile) -> list[str]:
        """Switch between live_dialogue and voice_lab VRAM profiles."""
        unloaded: list[str] = []
        if profile == "voice_lab" and await self.is_running():
            unloaded = await self.unload_all()
        self.active_profile = profile
        return unloaded
