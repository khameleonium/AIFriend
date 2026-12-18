"""Generate and synchronize OpenJarvis portable config.toml from AIFriend settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import tomlkit

from aifriend.config import Settings
from aifriend.portable import configure_portable_env


def _ensure_table(doc: tomlkit.TOMLDocument, *keys: str) -> Any:
    current: Any = doc
    for key in keys:
        if key not in current or not isinstance(current[key], dict):
            current[key] = tomlkit.table()
        current = current[key]
    return current


def sync_openjarvis_config(settings: Settings) -> Path:
    """
    Create or update `<openjarvis_home>/config.toml` while preserving any
    user-added sections (such as channel tokens or custom MCP servers).
    """
    paths = configure_portable_env(settings)
    config_path = paths["openjarvis_home"] / "config.toml"
    config_path.parent.mkdir(parents=True, exist_ok=True)

    if config_path.exists():
        doc = tomlkit.parse(config_path.read_text(encoding="utf-8"))
    else:
        doc = tomlkit.document()
        doc.add(tomlkit.comment("Managed by AIFriend v2 (portable OpenJarvis configuration)."))
        doc.add(tomlkit.nl())

    engine_tbl = _ensure_table(doc, "engine")
    engine_tbl["default"] = "ollama"
    ollama_tbl = _ensure_table(doc, "engine", "ollama")
    ollama_tbl["host"] = settings.ollama.base_url

    intel_tbl = _ensure_table(doc, "intelligence")
    intel_tbl["preferred_engine"] = "ollama"
    intel_tbl["default_model"] = settings.ollama.default_model
    intel_tbl.setdefault("temperature", 0.6)
    intel_tbl.setdefault("max_tokens", 1024)

    persona_path = settings.resolve_path(settings.app.persona_path)
    agent_tbl = _ensure_table(doc, "agent")
    agent_tbl.setdefault("default_agent", "orchestrator")
    agent_tbl["system_prompt_path"] = persona_path.as_posix()
    agent_tbl["context_from_memory"] = True

    storage_tbl = _ensure_table(doc, "tools", "storage")
    storage_tbl["default_backend"] = "sqlite"
    storage_tbl["db_path"] = (paths["openjarvis_home"] / "memory.db").as_posix()
    storage_tbl["facts_path"] = (paths["openjarvis_home"] / "memory_facts.jsonl").as_posix()
    storage_tbl["enabled"] = True

    mcp_tbl = _ensure_table(doc, "tools", "mcp")
    mcp_tbl["enabled"] = True

    weather_tbl = _ensure_table(doc, "tools", "weather")
    weather_tbl["lang"] = settings.app.language
    weather_tbl["units"] = "metric"

    speech_tbl = _ensure_table(doc, "speech")
    speech_tbl["language"] = settings.app.language
    speech_tbl["compute_type"] = settings.vram.compute_dtype

    parsed_srv = urlparse(settings.openjarvis.base_url)
    server_tbl = _ensure_table(doc, "server")
    server_tbl["host"] = parsed_srv.hostname or "127.0.0.1"
    server_tbl["port"] = parsed_srv.port or 8000
    server_tbl.setdefault("agent", "orchestrator")
    server_tbl["model"] = settings.ollama.default_model

    config_path.write_text(tomlkit.dumps(doc), encoding="utf-8")
    return config_path
