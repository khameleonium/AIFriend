"""Helpers for configuring OpenJarvis native channels (Telegram, WhatsApp Baileys, Email)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tomlkit

from aifriend.config import Settings
from aifriend.jarvis_bridge.config_sync import sync_openjarvis_config


def configure_telegram_channel(
    settings: Settings,
    *,
    bot_token: str,
    allowed_chat_ids: list[str] | None = None,
) -> Path:
    """Store Telegram bot configuration inside portable (gitignored) data/openjarvis/config.toml."""
    cfg_path = sync_openjarvis_config(settings)
    doc = tomlkit.parse(cfg_path.read_text(encoding="utf-8"))
    ch_tbl = doc.setdefault("channel", tomlkit.table())
    tg_tbl = ch_tbl.setdefault("telegram", tomlkit.table())
    tg_tbl["enabled"] = True
    tg_tbl["bot_token"] = bot_token.strip()
    if allowed_chat_ids is not None:
        tg_tbl["allowed_chat_ids"] = allowed_chat_ids
    cfg_path.write_text(tomlkit.dumps(doc), encoding="utf-8")
    return cfg_path


def configure_whatsapp_baileys_channel(
    settings: Settings,
    *,
    session_dir: Path | None = None,
) -> Path:
    """Configure OpenJarvis WhatsApp Baileys bridge inside the portable data directory."""
    cfg_path = sync_openjarvis_config(settings)
    doc = tomlkit.parse(cfg_path.read_text(encoding="utf-8"))
    wa_dir = session_dir or (cfg_path.parent / "whatsapp_session")
    wa_dir.mkdir(parents=True, exist_ok=True)
    ch_tbl = doc.setdefault("channel", tomlkit.table())
    wa_tbl = ch_tbl.setdefault("whatsapp_baileys", tomlkit.table())
    wa_tbl["enabled"] = True
    wa_tbl["session_dir"] = wa_dir.as_posix()
    cfg_path.write_text(tomlkit.dumps(doc), encoding="utf-8")
    return cfg_path


def get_configured_channels(settings: Settings) -> dict[str, Any]:
    """Inspect which OpenJarvis channels are currently enabled in portable config.toml."""
    cfg_path = settings.resolve_path(settings.app.data_dir) / "openjarvis" / "config.toml"
    if not cfg_path.exists():
        return {}
    doc = tomlkit.parse(cfg_path.read_text(encoding="utf-8"))
    channel_sec = doc.get("channel")
    if not isinstance(channel_sec, dict):
        return {}
    summary: dict[str, Any] = {}
    for ch_name, ch_val in channel_sec.items():
        if isinstance(ch_val, dict):
            summary[str(ch_name)] = {"enabled": bool(ch_val.get("enabled", False))}
    return summary
