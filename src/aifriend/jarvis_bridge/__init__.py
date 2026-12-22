"""Thin integration bridge to OpenJarvis API, portable config, and tools."""

from aifriend.jarvis_bridge.client import WEB_SEARCH_ENGINES, JarvisBridge
from aifriend.jarvis_bridge.config_sync import sync_openjarvis_config

__all__ = ["WEB_SEARCH_ENGINES", "JarvisBridge", "sync_openjarvis_config"]
