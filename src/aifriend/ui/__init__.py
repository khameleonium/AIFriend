"""Cross-platform Desktop UI layer: Live HUD, Activity Tracker, State & Presets store."""

from aifriend.ui.hud_hub import HUDHub
from aifriend.ui.state_store import ActivityItem, ActivityTracker, StudioStateStore
from aifriend.ui.tray import open_web_ui, tray_available

__all__ = [
    "ActivityItem",
    "ActivityTracker",
    "HUDHub",
    "StudioStateStore",
    "open_web_ui",
    "tray_available",
]
