"""Cross-platform Desktop UI layer: Live HUD, Activity Tracker, State & Presets store."""

from aifriend.ui.hud_hub import HUDHub
from aifriend.ui.state_store import ActivityItem, ActivityTracker, StudioStateStore
from aifriend.ui.tray import (
    AIFriendTray,
    build_tray_icon_image,
    open_web_ui,
    tray_available,
    wait_and_start_tray,
)

__all__ = [
    "AIFriendTray",
    "ActivityItem",
    "ActivityTracker",
    "HUDHub",
    "StudioStateStore",
    "build_tray_icon_image",
    "open_web_ui",
    "tray_available",
    "wait_and_start_tray",
]
