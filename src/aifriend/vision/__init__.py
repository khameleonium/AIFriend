"""Cross-platform screen capture & Vision helpers (Windows + Linux)."""

from __future__ import annotations

from aifriend.vision.region_picker import (
    RegionMode,
    analyze_region_image,
    capture_screen_region_interactive,
    crop_image_bytes,
)
from aifriend.vision.screen import (
    ScreenCaptureResult,
    capture_screen,
    is_vision_request,
    resolve_vision_model,
)

__all__ = [
    "RegionMode",
    "ScreenCaptureResult",
    "analyze_region_image",
    "capture_screen",
    "capture_screen_region_interactive",
    "crop_image_bytes",
    "is_vision_request",
    "resolve_vision_model",
]
