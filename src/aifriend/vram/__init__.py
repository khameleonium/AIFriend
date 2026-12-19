"""VRAM orchestration & Smart Memory Guardian."""

from aifriend.vram.guardian import MemoryGuardian, get_system_ram_mb
from aifriend.vram.manager import OllamaVRAMManager, VRAMProfile

__all__ = ["MemoryGuardian", "OllamaVRAMManager", "VRAMProfile", "get_system_ram_mb"]
