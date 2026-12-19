"""Web Chats (Playwright MCP + persistent browser profile) and OpenJarvis native channels."""

from __future__ import annotations

from aifriend.chats.automation import (
    DEFAULT_SORT_PROMPT,
    ChatAutomationEngine,
    ChatEvent,
    ChatRule,
    evaluate_text_against_rule,
)
from aifriend.chats.presets import (
    CHAT_RULE_PRESETS,
    REGEX_HELPER_SNIPPETS,
    evaluate_filter_expression,
)
from aifriend.chats.service import ChatsService
from aifriend.chats.store import DEFAULT_WEB_CHATS, WebChatEntry, WebChatRegistry

__all__ = [
    "CHAT_RULE_PRESETS",
    "ChatAutomationEngine",
    "ChatEvent",
    "ChatRule",
    "ChatsService",
    "DEFAULT_SORT_PROMPT",
    "DEFAULT_WEB_CHATS",
    "REGEX_HELPER_SNIPPETS",
    "WebChatEntry",
    "WebChatRegistry",
    "evaluate_filter_expression",
    "evaluate_text_against_rule",
]
