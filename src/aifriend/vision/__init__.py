"""Cross-platform screen capture & Vision helpers (Windows + Linux)."""

from __future__ import annotations

from aifriend.vision.screen import (
    ScreenCaptureResult,
    capture_screen,
    is_vision_request,
    resolve_vision_model,
)

__all__ = [
    "ScreenCaptureResult",
    "capture_screen",
    "is_vision_request",
    "resolve_vision_model",
]
