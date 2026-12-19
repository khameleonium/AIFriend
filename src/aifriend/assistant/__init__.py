"""Stateful streaming conversational assistant session and built-in personas."""

from aifriend.assistant.personas import (
    ASSISTANT_PERSONAS,
    AssistantPersona,
    get_persona,
    infer_gender_from_voice,
    list_personas,
)
from aifriend.assistant.session import AssistantSession, ChatTurnResult
from aifriend.assistant.studio_tools import StudioOrchestrator, detect_explicit_studio_command
from aifriend.assistant.templates import (
    DEFAULT_TEMPLATE_SPECS,
    AssistantTemplateStore,
    TemplateSpec,
)

__all__ = [
    "ASSISTANT_PERSONAS",
    "AssistantPersona",
    "AssistantSession",
    "AssistantTemplateStore",
    "ChatTurnResult",
    "DEFAULT_TEMPLATE_SPECS",
    "StudioOrchestrator",
    "TemplateSpec",
    "detect_explicit_studio_command",
    "get_persona",
    "infer_gender_from_voice",
    "list_personas",
]
