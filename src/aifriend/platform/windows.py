"""Windows-specific platform adapter."""

from __future__ import annotations

import shutil

from aifriend.platform.base import PlatformAdapter


def get_windows_adapter() -> PlatformAdapter:
    npx = shutil.which("npx.cmd") or shutil.which("npx") or "npx.cmd"
    return PlatformAdapter(
        os_name="windows",
        desktop_mcp_hint="Windows-MCP (CursorTouch/Windows-MCP via UI Automation)",
        audio_backend_hint="WASAPI / PortAudio (sounddevice)",
        npx_executable=npx,
    )
