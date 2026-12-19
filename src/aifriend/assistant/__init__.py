"""Stateful streaming conversational assistant session and built-in personas."""

from aifriend.assistant.memory import (
    AssistantMemoryStore,
    MemoryFact,
    detect_memory_command,
    estimate_tokens,
)
from aifriend.assistant.personas import (
    ASSISTANT_PERSONAS,
    AssistantPersona,
    get_persona,
    infer_gender_from_voice,
    list_personas,
)
from aifriend.assistant.session import (
    LLM_ENGINE_PRESETS,
    AssistantSession,
    ChatTurnResult,
    LLMRuntimeOptions,
    inspect_ollama_model_specs,
)
from aifriend.assistant.studio_tools import StudioOrchestrator, detect_explicit_studio_command
from aifriend.assistant.templates import (
    DEFAULT_TEMPLATE_SPECS,
    AssistantTemplateStore,
    TemplateSpec,
)

__all__ = [
    "ASSISTANT_PERSONAS",
    "AssistantMemoryStore",
    "AssistantPersona",
    "AssistantSession",
    "AssistantTemplateStore",
    "ChatTurnResult",
    "DEFAULT_TEMPLATE_SPECS",
    "LLM_ENGINE_PRESETS",
    "LLMRuntimeOptions",
    "MemoryFact",
    "StudioOrchestrator",
    "TemplateSpec",
    "detect_explicit_studio_command",
    "detect_memory_command",
    "estimate_tokens",
    "get_persona",
    "infer_gender_from_voice",
    "inspect_ollama_model_specs",
    "list_personas",
]
