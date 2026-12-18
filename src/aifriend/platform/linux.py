"""Linux-specific platform adapter."""

from __future__ import annotations

import os
import shutil

from aifriend.platform.base import PlatformAdapter


def get_linux_adapter() -> PlatformAdapter:
    session_type = os.environ.get("XDG_SESSION_TYPE", "unknown")
    npx = shutil.which("npx") or "npx"
    return PlatformAdapter(
        os_name=f"linux ({session_type})",
        desktop_mcp_hint="Linux Desktop Adapter (AT-SPI / xdotool / ydotool + Playwright MCP)",
        audio_backend_hint="PipeWire / PulseAudio / ALSA (sounddevice)",
        npx_executable=npx,
    )
