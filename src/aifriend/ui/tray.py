"""Optional cross-platform system tray wrapper (graceful no-op when headless/no pystray)."""

from __future__ import annotations

import importlib.util
import webbrowser


def tray_available() -> bool:
    return (
        importlib.util.find_spec("pystray") is not None
        and importlib.util.find_spec("PIL") is not None
    )


def open_web_ui(base_url: str, path: str = "/") -> bool:
    """Open Voice Lab or Live HUD in the user's default browser (Windows + Linux)."""
    target = f"{base_url.rstrip('/')}{path}"
    return webbrowser.open(target)
