"""Thin high-level bridge around the upstream OpenJarvis SDK."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from aifriend.config import Settings
from aifriend.jarvis_bridge.config_sync import sync_openjarvis_config

WEB_SEARCH_ENGINES: tuple[dict[str, str], ...] = (
    {
        "id": "auto",
        "label": "Авто (умный выбор — рекомендуется)",
        "note": (
            "Автоматически пробует рабочие поисковики "
            "(Yahoo → DuckDuckGo → Startpage → Википедия)."
        ),
    },
    {
        "id": "yahoo",
        "label": "Yahoo Search",
        "note": "Быстро и стабильно работает с русскими запросами, даёт прямые ссылки https://.",
    },
    {
        "id": "duckduckgo",
        "label": "DuckDuckGo",
        "note": "Приватный поиск (в некоторых сетях может ограничивать запросы).",
    },
    {
        "id": "startpage",
        "label": "Startpage (индекс Google)",
        "note": "Выдача Google без отслеживания (может зависеть от сети/VPN).",
    },
    {
        "id": "brave",
        "label": "Brave Search",
        "note": "Независимый индекс Brave.",
    },
    {
        "id": "wikipedia",
        "label": "Википедия (RU / EN)",
        "note": "Официальный открытый API Википедии — надёжно для фактов, определений и справок.",
    },
    {
        "id": "mojeek",
        "label": "Mojeek",
        "note": "Независимый поисковый индекс Mojeek.",
    },
)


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
    def run_web_search(
        query: str, *, max_results: int = 5, engine: str = "auto"
    ) -> dict[str, Any]:
        """
        Execute web search using the user-selected search engine (``auto``, ``yahoo``,
        ``duckduckgo``, ``startpage``, ``brave``, ``wikipedia``, ``mojeek``), always
        preferring direct clickable ``https://`` URLs.
        """
        import re

        chosen = (engine or "auto").strip().lower()
        valid_ids = {e["id"] for e in WEB_SEARCH_ENGINES}
        if chosen not in valid_ids:
            chosen = "auto"

        # 1. Explicit Wikipedia API search (100% open & reliable)
        if chosen == "wikipedia":
            wiki_txt = JarvisBridge._wikipedia_api_search(query, max_results=max_results)
            return {
                "success": bool(wiki_txt),
                "content": wiki_txt,
                "engine_used": "wikipedia" if wiki_txt else "",
                "tool_name": "web_search",
            }

        # 2. Explicit DDGS backend selected by the user
        if chosen != "auto":
            txt = JarvisBridge._ddgs_query_backend(query, backend=chosen, max_results=max_results)
            return {
                "success": bool(txt),
                "content": txt,
                "engine_used": chosen if txt else "",
                "tool_name": "web_search",
            }

        # 3. Auto mode: try direct reliable backends first (yahoo -> duckduckgo -> startpage),
        # then OpenJarvis built-in web_search, then Wikipedia API as a guaranteed factual fallback
        for backend in ("yahoo", "duckduckgo", "startpage", "brave", "mojeek"):
            txt = JarvisBridge._ddgs_query_backend(query, backend=backend, max_results=max_results)
            if txt:
                return {
                    "success": True,
                    "content": txt,
                    "engine_used": backend,
                    "tool_name": "web_search",
                }

        try:
            import openjarvis.tools  # noqa: F401
            from openjarvis.core.registry import ToolRegistry

            tool = ToolRegistry.create("web_search")
            res = tool.execute(query=query, max_results=max_results)
            content = str(res.content or "")
            if res.success and re.search(r"Source:\s*https?://", content, re.IGNORECASE):
                return {
                    "success": True,
                    "content": content,
                    "engine_used": "openjarvis",
                    "tool_name": str(res.tool_name),
                }
        except Exception:
            pass

        wiki_txt = JarvisBridge._wikipedia_api_search(query, max_results=max_results)
        return {
            "success": bool(wiki_txt),
            "content": wiki_txt,
            "engine_used": "wikipedia" if wiki_txt else "",
            "tool_name": "web_search",
        }

    @staticmethod
    def _ddgs_query_backend(query: str, *, backend: str, max_results: int = 5) -> str:
        """Query a specific DDGS backend and format results with direct https:// URLs."""
        try:
            from ddgs import DDGS
        except Exception:
            return ""

        has_cyr = any("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in query)
        region = "ru-ru" if has_cyr else "wt-wt"
        try:
            rows = list(
                DDGS().text(query, max_results=max_results, region=region, backend=backend)
            )
        except Exception:
            return ""

        formatted: list[str] = []
        for row in rows:
            href = str(row.get("href") or "").strip()
            if not href.startswith(("http://", "https://")):
                continue
            title = str(row.get("title") or href).strip()
            body = str(row.get("body") or "").strip()
            formatted.append(f"### {title}\nSource: {href}\nSummary: {body}")
        return "\n\n---\n\n".join(formatted)

    @staticmethod
    def _wikipedia_api_search(query: str, *, max_results: int = 4) -> str:
        """Direct Russian/English Wikipedia opensearch + extracts API (no key, no captcha)."""
        import httpx

        has_cyr = any("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in query)
        lang = "ru" if has_cyr else "en"
        base = f"https://{lang}.wikipedia.org/w/api.php"
        try:
            with httpx.Client(timeout=8.0, headers={"User-Agent": "AIFriend/2.0"}) as client:
                r = client.get(
                    base,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srlimit": max(1, min(6, max_results)),
                        "utf8": "1",
                        "format": "json",
                    },
                )
                if r.status_code != 200:
                    return ""
                items = (r.json().get("query") or {}).get("search") or []
                if not items:
                    return ""
                import re
                from urllib.parse import quote

                out: list[str] = []
                for it in items:
                    title = str(it.get("title") or "").strip()
                    if not title:
                        continue
                    snip = re.sub(r"<[^>]+>", "", str(it.get("snippet") or "")).strip()
                    href = f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
                    out.append(f"### {title}\nSource: {href}\nSummary: {snip}")
                return "\n\n---\n\n".join(out)
        except Exception:
            return ""

    def close(self) -> None:
        if self._jarvis is not None:
            self._jarvis.close()
            self._jarvis = None

    def __enter__(self) -> JarvisBridge:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
