"""Platform adapter factory."""

from __future__ import annotations

import sys

from aifriend.platform.base import GPUInfo, PlatformAdapter, detect_nvidia_gpu
from aifriend.platform.linux import get_linux_adapter
from aifriend.platform.windows import get_windows_adapter


def get_platform_adapter() -> PlatformAdapter:
    if sys.platform.startswith("win"):
        return get_windows_adapter()
    return get_linux_adapter()


__all__ = ["GPUInfo", "PlatformAdapter", "detect_nvidia_gpu", "get_platform_adapter"]
