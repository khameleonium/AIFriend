"""Thin high-level bridge around the upstream OpenJarvis SDK."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from aifriend.config import Settings
from aifriend.jarvis_bridge.config_sync import sync_openjarvis_config


class JarvisBridge:
    """Manages portable OpenJarvis initialization, queries, streaming, and built-in tools."""

    def __init__(self, settings: Settings, *, auto_sync: bool = True) -> None:
        self.settings = settings
        self.config_path: Path = sync_openjarvis_config(settings) if auto_sync else (
            settings.resolve_path(settings.app.data_dir) / "openjarvis" / "config.toml"
        )
        self._jarvis: Any = None

    def _ensure_client(self) -> Any:
        if self._jarvis is None:
            from openjarvis import Jarvis

            self._jarvis = Jarvis(
                config_path=str(self.config_path),
                engine_key="ollama",
                model=self.settings.ollama.default_model,
            )
        return self._jarvis

    def ask(
        self,
        query: str,
        *,
        model: str | None = None,
        agent: str | None = None,
        tools: list[str] | None = None,
        context: bool = True,
    ) -> dict[str, Any]:
        """Run a synchronous query through OpenJarvis and return the full response payload."""
        client = self._ensure_client()
        return client.ask_full(
            query,
            model=model or self.settings.ollama.default_model,
            agent=agent,
            tools=tools,
            context=context,
        )

    async def ask_stream(
        self,
        query: str,
        *,
        model: str | None = None,
        context: bool = True,
    ) -> AsyncIterator[str]:
        """Stream response tokens asynchronously from OpenJarvis."""
        client = self._ensure_client()
        async for token in client.ask_stream(
            query,
            model=model or self.settings.ollama.default_model,
            context=context,
        ):
            yield token

    @staticmethod
    def list_tools() -> list[str]:
        """Return sorted names of all tools currently registered in OpenJarvis."""
        import openjarvis.tools  # noqa: F401
        from openjarvis.core.registry import ToolRegistry

        return sorted(ToolRegistry.keys())

    @staticmethod
    def run_web_search(query: str, *, max_results: int = 5) -> dict[str, Any]:
        """Invoke OpenJarvis's built-in web_search tool directly (useful for diagnostics)."""
        import openjarvis.tools  # noqa: F401
        from openjarvis.core.registry import ToolRegistry

        tool = ToolRegistry.create("web_search")
        res = tool.execute(query=query, max_results=max_results)
        return {
            "success": bool(res.success),
            "content": str(res.content),
            "tool_name": str(res.tool_name),
        }

    def close(self) -> None:
        if self._jarvis is not None:
            self._jarvis.close()
            self._jarvis = None

    def __enter__(self) -> JarvisBridge:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
