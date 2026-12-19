"""Web Chats (Playwright MCP + persistent browser profile) and OpenJarvis native channels."""

from __future__ import annotations

from aifriend.chats.service import ChatsService
from aifriend.chats.store import DEFAULT_WEB_CHATS, WebChatEntry, WebChatRegistry

__all__ = [
    "ChatsService",
    "DEFAULT_WEB_CHATS",
    "WebChatEntry",
    "WebChatRegistry",
]
