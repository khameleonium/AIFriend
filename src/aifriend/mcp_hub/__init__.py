"""MCP Hub: cross-platform desktop automation, persistent web chats, channels, and safety."""

from aifriend.mcp_hub.channels import (
    configure_telegram_channel,
    configure_whatsapp_baileys_channel,
    get_configured_channels,
)
from aifriend.mcp_hub.registry import (
    DEFAULT_WEB_CHAT_URLS,
    MCPServerSpec,
    build_mcp_servers,
    sync_mcp_configuration,
)
from aifriend.mcp_hub.safety import ActionRiskLevel, ActionSafetyPolicy, SafetyDecision

__all__ = [
    "ActionRiskLevel",
    "ActionSafetyPolicy",
    "DEFAULT_WEB_CHAT_URLS",
    "MCPServerSpec",
    "SafetyDecision",
    "build_mcp_servers",
    "configure_telegram_channel",
    "configure_whatsapp_baileys_channel",
    "get_configured_channels",
    "sync_mcp_configuration",
]
