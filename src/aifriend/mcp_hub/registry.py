"""Cross-platform MCP server registry (Windows-MCP, Linux desktop, Playwright web chats)."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import tomlkit

from aifriend.config import Settings
from aifriend.jarvis_bridge.config_sync import sync_openjarvis_config
from aifriend.platform import get_platform_adapter
from aifriend.portable import configure_portable_env

DEFAULT_WEB_CHAT_URLS = (
    "https://web.telegram.org/a/",
    "https://web.whatsapp.com/",
)


@dataclass(frozen=True)
class MCPServerSpec:
    id: str
    command: str
    args: list[str]
    platform: str = "all"  # all | windows | linux
    description: str = ""
    enabled: bool = True
    env: dict[str, str] = field(default_factory=dict)

    def to_mcp_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "command": self.command,
            "args": list(self.args),
        }
        if self.env:
            entry["env"] = dict(self.env)
        return entry


def build_mcp_servers(
    settings: Settings,
    *,
    platform_override: str | None = None,
) -> list[MCPServerSpec]:
    """Build active MCP server specifications for the current OS (Windows or Linux)."""
    paths = configure_portable_env(settings)
    plat = get_platform_adapter()
    os_key = platform_override or ("windows" if sys.platform.startswith("win") else "linux")
    npx_cmd = "npx.cmd" if os_key == "windows" else "npx"
    if platform_override is None:
        npx_cmd = plat.npx_executable

    servers: list[MCPServerSpec] = []

    if settings.mcp.browser_chats.enabled:
        profile_dir = str(paths["browser_profile"])
        pw_args = [
            "-y",
            "@playwright/mcp@latest",
            "--user-data-dir",
            profile_dir,
        ]
        if settings.mcp.browser_chats.headless:
            pw_args.append("--headless")
        servers.append(
            MCPServerSpec(
                id="playwright",
                command=npx_cmd,
                args=pw_args,
                platform="all",
                description=(
                    "Кроссплатформенный браузер с сохранённым профилем для веб-чатов "
                    "(Telegram Web, WhatsApp Web, VK и др.) и веб-действий."
                ),
            )
        )

    if settings.mcp.desktop_automation.enabled:
        if os_key == "windows":
            servers.append(
                MCPServerSpec(
                    id="windows-mcp",
                    command="uvx",
                    args=["windows-mcp"],
                    platform="windows",
                    description="Управление Windows через UI Automation (CursorTouch/Windows-MCP).",
                )
            )
        else:
            servers.append(
                MCPServerSpec(
                    id="linux-desktop",
                    command="uvx",
                    args=["mcp-server-desktop-linux"],
                    platform="linux",
                    enabled=False,
                    description=(
                        "Linux desktop MCP (AT-SPI / xdotool / ydotool — включите при установке "
                        "выбранного Linux desktop MCP-сервера)."
                    ),
                )
            )

    return servers


def sync_mcp_configuration(
    settings: Settings,
    *,
    platform_override: str | None = None,
) -> tuple[Path, list[MCPServerSpec]]:
    """
    Write portable `data/mcp_servers.json` and wire enabled MCP servers
    into `<openjarvis_home>/config.toml`.
    """
    paths = configure_portable_env(settings)
    servers = build_mcp_servers(settings, platform_override=platform_override)
    active = [s for s in servers if s.enabled]

    manifest_path = settings.resolve_path(settings.app.data_dir) / "mcp_servers.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "mcpServers": {s.id: s.to_mcp_entry() for s in active},
        "catalog": [asdict(s) for s in servers],
        "browser_profile": str(paths["browser_profile"]),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sync OpenJarvis config.toml and register manifest reference
    oj_cfg_path = sync_openjarvis_config(settings)
    doc = tomlkit.parse(oj_cfg_path.read_text(encoding="utf-8"))
    tools_tbl = doc.setdefault("tools", tomlkit.table())
    mcp_tbl = tools_tbl.setdefault("mcp", tomlkit.table())
    mcp_tbl["enabled"] = True
    mcp_tbl["servers"] = ",".join(f"{s.id}={s.command} {' '.join(s.args)}" for s in active)
    oj_cfg_path.write_text(tomlkit.dumps(doc), encoding="utf-8")

    return manifest_path, servers
