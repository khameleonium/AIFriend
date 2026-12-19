"""Cross-platform PC Control, MCP stdio bridge, and interactive HUD/Voice confirmation queue."""

from __future__ import annotations

from aifriend.pc_control.confirmations import (
    PendingAction,
    PendingActionManager,
    match_voice_confirmation,
)
from aifriend.pc_control.executor import (
    PCActionExecutor,
    ToolExecOutcome,
    detect_explicit_pc_command,
)
from aifriend.pc_control.mcp_client import MCPStdioClient, MCPToolHub, MCPToolInfo

__all__ = [
    "MCPStdioClient",
    "MCPToolHub",
    "MCPToolInfo",
    "PCActionExecutor",
    "PendingAction",
    "PendingActionManager",
    "ToolExecOutcome",
    "detect_explicit_pc_command",
    "match_voice_confirmation",
]
