"""Cross-platform Desktop UI layer: Live WebSocket HUD and optional tray helper."""

from aifriend.ui.hud_hub import HUDHub
from aifriend.ui.tray import open_web_ui, tray_available

__all__ = ["HUDHub", "open_web_ui", "tray_available"]
