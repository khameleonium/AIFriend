"""Streaming conversational assistant session (Ollama + OpenJarvis web search + Vision-ready)."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx

from aifriend.assistant.memory import (
    AssistantMemoryStore,
    detect_memory_command,
    estimate_tokens,
)
from aifriend.assistant.personas import get_persona, infer_gender_from_voice
from aifriend.assistant.studio_tools import detect_explicit_studio_command
from aifriend.config import Settings
from aifriend.jarvis_bridge import JarvisBridge
from aifriend.pc_control import (
    PCActionExecutor,
    detect_explicit_pc_command,
    match_voice_confirmation,
)
from aifriend.vision import capture_screen, is_vision_request, resolve_vision_model

if TYPE_CHECKING:
    from aifriend.assistant.studio_tools import StudioOrchestrator

_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?…])\s+")
_WEB_HINT_RE = re.compile(
    r"\b(погод[аеу]|курс|новост|сегодня|вчера|сейчас|найд[иё]|поищи|ищи|загугл|погугл"
    r"|в интернете|в сети|ссылк\w*|официальн\w*\s+сайт|сколько стоит|цена|счёт матча"
    r"|weather|news|price|search)\b",
    re.IGNORECASE,
)
_SOURCE_BLOCK_RE = re.compile(
    r"###\s*(?P<title>[^\r\n]+)\r?\n\s*Source:\s*(?P<url>https?://[^\s<>)\]]+)",
    re.IGNORECASE,
)
_RAW_URL_RE = re.compile(r"https?://[^\s<>)\"']+")


def extract_web_sources(web_content: str, *, max_sources: int = 4) -> list[dict[str, str]]:
    """Extract deduplicated ``[{title, url}]`` pairs from OpenJarvis web_search output."""
    if not web_content:
        return []
    sources: list[dict[str, str]] = []
    seen: set[str] = set()

    for m in _SOURCE_BLOCK_RE.finditer(web_content):
        url = m.group("url").rstrip(".,;:!?")
        if not url or url in seen:
            continue
        seen.add(url)
        title = m.group("title").strip().replace("[", "(").replace("]", ")")
        if len(title) > 90:
            title = title[:87].rstrip() + "..."
        sources.append({"title": title or urlparse(url).netloc or url, "url": url})
        if len(sources) >= max_sources:
            return sources

    for m in _RAW_URL_RE.finditer(web_content):
        url = m.group(0).rstrip(".,;:!?")
        if not url or url in seen:
            continue
        seen.add(url)
        host = urlparse(url).netloc or url
        sources.append({"title": host, "url": url})
        if len(sources) >= max_sources:
            break

    return sources


def format_web_sources_block(sources: list[dict[str, str]]) -> str:
    """Format extracted web sources as a clean markdown links footer."""
    if not sources:
        return ""
    lines = ["", "", "🔗 Источники:"]
    for item in sources:
        title = (item.get("title") or item.get("url") or "").strip()
        url = (item.get("url") or "").strip()
        if url:
            lines.append(f"• [{title}]({url})")
    return "\n".join(lines)


@dataclass
class LLMRuntimeOptions:
    """LM-Studio-style fine-grained Ollama inference & memory parameters."""

    num_ctx: int = 8192
    num_gpu: int = -1  # -1 = auto / all layers (or Modelfile default), 0 = CPU only, >0 = exact
    num_predict: int = 0  # 0 = auto from verbosity (220 / 480 / 900)
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1
    seed: int | None = None
    keep_alive: str = "10m"
    think: bool = False
    max_history: int = 20
    persist_history: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LLMRuntimeOptions:
        seed_raw = raw.get("seed")
        seed_val: int | None = None
        if seed_raw not in (None, "", "auto"):
            try:
                seed_val = int(seed_raw)
            except (TypeError, ValueError):
                seed_val = None
        return cls(
            num_ctx=max(1024, min(131072, int(raw.get("num_ctx", 8192)))),
            num_gpu=max(-1, min(256, int(raw.get("num_gpu", -1)))),
            num_predict=max(0, min(16384, int(raw.get("num_predict", 0)))),
            temperature=max(0.0, min(2.0, float(raw.get("temperature", 0.7)))),
            top_p=max(0.05, min(1.0, float(raw.get("top_p", 0.9)))),
            top_k=max(1, min(200, int(raw.get("top_k", 40)))),
            repeat_penalty=max(0.8, min(2.0, float(raw.get("repeat_penalty", 1.1)))),
            seed=seed_val,
            keep_alive=str(raw.get("keep_alive") or "10m").strip(),
            think=bool(raw.get("think", False)),
            max_history=max(4, min(100, int(raw.get("max_history", 20)))),
            persist_history=bool(raw.get("persist_history", True)),
        )


LLM_ENGINE_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "fast_eco",
        "label": "⚡ Быстрый (минимум VRAM)",
        "summary": "Контекст 4K, короткие ответы, выгрузка через 5 мин — идеально для игр в фоне.",
        "options": {
            "num_ctx": 4096,
            "num_gpu": -1,
            "num_predict": 256,
            "temperature": 0.6,
            "top_p": 0.9,
            "top_k": 40,
            "repeat_penalty": 1.1,
            "keep_alive": "5m",
            "think": False,
            "max_history": 14,
        },
    },
    {
        "id": "balanced_11gb",
        "label": "⚖️ Баланс (11 ГБ GPU)",
        "summary": "Оптимально для RTX 2080 Ti: контекст 8K, живые ответы, стабильный запас VRAM.",
        "options": {
            "num_ctx": 8192,
            "num_gpu": -1,
            "num_predict": 0,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "repeat_penalty": 1.1,
            "keep_alive": "10m",
            "think": False,
            "max_history": 24,
        },
    },
    {
        "id": "deep_analysis",
        "label": "🧠 Глубокий анализ (16K)",
        "summary": "Большое окно 16K, подробные ответы и включённое рассуждение (Thinking).",
        "options": {
            "num_ctx": 16384,
            "num_gpu": -1,
            "num_predict": 1200,
            "temperature": 0.5,
            "top_p": 0.92,
            "top_k": 50,
            "repeat_penalty": 1.08,
            "keep_alive": "15m",
            "think": True,
            "max_history": 40,
        },
    },
)


def _estimate_kv_cache_mb(num_ctx: int, total_layers: int) -> int:
    """Rough FP16 KV-cache VRAM estimate (MB) so users understand how num_ctx impacts GPU RAM."""
    layers = max(16, total_layers or 32)
    # Typical GQA 8B/E4B model uses ~0.04-0.08 MB per token across all layers
    return int(round(num_ctx * layers * 0.0022))


async def inspect_ollama_model_specs(
    base_url: str,
    model_name: str,
    *,
    configured_num_ctx: int = 8192,
) -> dict[str, Any]:
    """Query Ollama /api/show to get real layer count, max context, quantization & capabilities."""
    fallback: dict[str, Any] = {
        "model": model_name,
        "available": False,
        "architecture": "",
        "parameter_size": "",
        "quantization": "",
        "total_layers": 0,
        "max_context_length": 0,
        "default_num_gpu": None,
        "default_num_ctx": None,
        "capabilities": [],
        "supports_thinking": False,
        "supports_vision": False,
        "supports_tools": False,
        "estimated_kv_cache_mb": _estimate_kv_cache_mb(configured_num_ctx, 32),
    }
    if not model_name:
        return fallback
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{base_url.rstrip('/')}/api/show",
                json={"name": model_name},
            )
            if resp.status_code != 200:
                return fallback
            data = resp.json()
    except Exception:
        return fallback

    details = data.get("details") or {}
    model_info = data.get("model_info") or {}
    params_text = str(data.get("parameters") or "")
    caps = [str(c) for c in (data.get("capabilities") or [])]

    arch = str(model_info.get("general.architecture") or details.get("family") or "")
    total_layers = 0
    max_ctx = 0
    for k, v in model_info.items():
        lk = str(k).lower()
        if lk.endswith(".block_count") and isinstance(v, int) and v > total_layers:
            total_layers = v
        if lk.endswith(".context_length") and isinstance(v, int) and v > max_ctx:
            max_ctx = v

    def_gpu = None
    def_ctx = None
    m_gpu = re.search(r"\bnum_gpu\s+(-?\d+)", params_text)
    if m_gpu:
        def_gpu = int(m_gpu.group(1))
    m_ctx = re.search(r"\bnum_ctx\s+(\d+)", params_text)
    if m_ctx:
        def_ctx = int(m_ctx.group(1))

    return {
        "model": model_name,
        "available": True,
        "architecture": arch,
        "parameter_size": str(details.get("parameter_size") or ""),
        "quantization": str(details.get("quantization_level") or ""),
        "total_layers": total_layers,
        "max_context_length": max_ctx,
        "default_num_gpu": def_gpu,
        "default_num_ctx": def_ctx,
        "capabilities": caps,
        "supports_thinking": "thinking" in caps,
        "supports_vision": "vision" in caps,
        "supports_tools": "tools" in caps,
        "estimated_kv_cache_mb": _estimate_kv_cache_mb(configured_num_ctx, total_layers or 32),
    }


@dataclass
class ChatTurnResult:
    user_text: str
    assistant_text: str
    used_web_search: bool = False
    model: str = ""
    web_sources: list[dict[str, str]] = field(default_factory=list)


class AssistantSession:
    """
    Stateful Russian/multilingual dialogue session backed by local Ollama streaming,
    OpenJarvis web search, LM-Studio-grade runtime options, and transparent 2-tier memory.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        max_history: int = 20,
        pc_executor: PCActionExecutor | None = None,
        studio: StudioOrchestrator | None = None,
        memory_store: AssistantMemoryStore | None = None,
    ) -> None:
        self.settings = settings
        self.max_history = max_history
        self.pc_executor = pc_executor
        self.studio = studio
        self.memory_store = memory_store or AssistantMemoryStore(
            settings.resolve_path(settings.app.data_dir)
        )
        self.llm_options = LLMRuntimeOptions(
            max_history=max_history,
            keep_alive=settings.ollama.keep_alive,
        )
        self.pc_control_enabled: bool = settings.mcp.desktop_automation.enabled
        self.history: list[dict[str, str]] = []
        self.persona_id: str = "friendly_friend"
        self.gender: str = "auto"  # "auto" | "male" | "female"
        self.verbosity: str = "short"  # "short" | "medium" | "detailed"
        self.temperature: float = 0.7
        self.model: str = settings.ollama.default_model
        self.custom_instructions: str = ""
        self.user_name: str = ""
        self.web_search_engine: str = "auto"
        self.last_web_engine_used: str = ""
        self.last_screenshot_data_url: str = ""
        self.last_vision_model: str = ""
        self.last_web_sources: list[dict[str, str]] = []
        self.last_prompt_eval_count: int = 0
        self.last_eval_count: int = 0
        self._base_persona_text = self._load_persona()

    def apply_llm_options(self, raw: dict[str, Any]) -> LLMRuntimeOptions:
        """Update runtime LLM parameters & sync temperature/max_history."""
        merged = self.llm_options.to_dict()
        merged.update(raw)
        self.llm_options = LLMRuntimeOptions.from_dict(merged)
        self.temperature = self.llm_options.temperature
        self.max_history = self.llm_options.max_history
        return self.llm_options

    def restore_persisted_history(self) -> int:
        if not self.llm_options.persist_history:
            return 0
        loaded = self.memory_store.load_history()
        if loaded:
            self.history = loaded
        return len(self.history)

    def _persist_history_if_enabled(self) -> None:
        if self.llm_options.persist_history:
            self.memory_store.save_history(self.history)

    def _build_base_system_prompt(self, active_voice_id: str = "") -> str:
        """Build system prompt WITHOUT the long-term memory facts block (for token breakdown)."""
        persona = get_persona(self.persona_id)
        parts: list[str] = [persona.system_prompt]

        resolved_gender = (
            infer_gender_from_voice(active_voice_id) if self.gender == "auto" else self.gender
        )
        if resolved_gender == "female":
            parts.append(
                "Говори о себе в женском роде (например: «я поняла», «я готова», «я помогла»)."
            )
        elif resolved_gender == "male":
            parts.append(
                "Говори о себе в мужском роде (например: «я понял», «я готов», «я помог»)."
            )

        verbosity_rules = {
            "short": "Отвечай очень кратко и живо: 1–2 предложения, удобно для восприятия на слух.",
            "medium": "Отвечай сбалансированно: 2–4 понятных предложения по делу.",
            "detailed": "Отвечай развёрнуто и подробно, если вопрос этого требует.",
        }
        parts.append(verbosity_rules.get(self.verbosity, verbosity_rules["short"]))
        parts.append(
            "Избегай markdown-разметки (звёздочек, решёток, таблиц и длинных URL), "
            "потому что твой ответ сразу озвучивается голосом."
        )
        if self.user_name.strip():
            parts.append(f"Пользователя зовут {self.user_name.strip()}.")
        parts.append(
            "КРИТИЧЕСКИ ВАЖНО ПРО ВЕБ-ПОИСК: У тебя ЕСТЬ встроенный рабочий доступ к поиску "
            "в интернете через поисковый модуль AIFriend! НИКОГДА не говори, что ты "
            "«не можешь искать в интернете» или «не имеешь доступа к сети». "
            "Если ниже в сообщении приведены результаты веб-поиска — это ТВОИ реальные свежие "
            "результаты поиска: сразу отвечай уверенно по делу и обязательно приводи прямые "
            "ссылки (URL). Если поиск не нашёл результатов — честно скажи: «Я выполнил поиск, "
            "но подходящих результатов не нашлось» и предложи уточнить запрос или сменить "
            "поисковую систему в настройках."
        )
        if self.pc_executor is not None and self.pc_control_enabled:
            parts.append(
                "КРИТИЧЕСКИ ВАЖНО ПРО УПРАВЛЕНИЕ ПК: У тебя есть реальные инструменты (tools): "
                "pc_launch_app, pc_open_url, pc_media_control, pc_hotkey, pc_system_info, "
                "pc_list_windows, pc_clipboard_read, pc_run_shell. "
                "Ты НЕ умеешь выполнять действия на ПК просто словами! "
                "Если пользователь просит запустить программу, открыть сайт, изменить звук, "
                "проверить ПК/окна/буфер или выполнить команду — ОБЯЗАТЕЛЬНО вызови нужный "
                "инструмент (tool call) и НИКОГДА не отвечай «я запустила» без вызова инструмента."
            )
        if self.studio is not None:
            parts.append(self.studio.get_system_prompt_addition())
        if self.custom_instructions.strip():
            parts.append(f"Дополнительные пожелания: {self.custom_instructions.strip()}")
        return "\n".join(parts)

    def build_system_prompt(self, active_voice_id: str = "") -> str:
        """Assemble live system prompt including active long-term memory facts."""
        base = self._build_base_system_prompt(active_voice_id)
        mem_block = self.memory_store.render_for_prompt()
        if mem_block:
            return f"{base}\n\n{mem_block}"
        return base

    def get_context_breakdown(self, active_voice_id: str = "") -> dict[str, Any]:
        """Transparent breakdown of what is currently inside the LLM context window."""
        base_sys = self._build_base_system_prompt(active_voice_id)
        mem_block = self.memory_store.render_for_prompt()
        sys_tokens = estimate_tokens(base_sys)
        mem_tokens = estimate_tokens(mem_block)

        limit = max(2, int(self.llm_options.max_history))
        active_hist = self.history[-limit:]
        dropped_count = max(0, len(self.history) - len(active_hist))
        hist_tokens = sum(estimate_tokens(m.get("content", "")) + 6 for m in active_hist)

        num_ctx = max(1024, int(self.llm_options.num_ctx))
        total_est = sys_tokens + mem_tokens + hist_tokens
        free_tokens = max(0, num_ctx - total_est)
        used_pct = round(min(100.0, (total_est / num_ctx) * 100.0), 1)
        active_facts = [f for f in self.memory_store.list_facts() if f.enabled]

        return {
            "num_ctx": num_ctx,
            "system_prompt_tokens": sys_tokens,
            "memory_facts_tokens": mem_tokens,
            "history_tokens": hist_tokens,
            "total_used_tokens": total_est,
            "free_tokens": free_tokens,
            "used_pct": used_pct,
            "active_facts_count": len(active_facts),
            "total_facts_count": len(self.memory_store.list_facts()),
            "history_total_messages": len(self.history),
            "history_included_messages": len(active_hist),
            "history_dropped_messages": dropped_count,
            "max_history": limit,
            "persist_history": self.llm_options.persist_history,
            "last_prompt_eval_count": self.last_prompt_eval_count,
            "last_eval_count": self.last_eval_count,
            "recent_history_preview": [
                {
                    "role": m.get("role", "user"),
                    "preview": str(m.get("content", ""))[:120],
                    "tokens": estimate_tokens(m.get("content", "")),
                }
                for m in active_hist[-8:]
            ],
        }

    async def compress_history(self) -> dict[str, Any]:
        """Summarize older messages in self.history via local Ollama to free context tokens."""
        if len(self.history) <= 4:
            return {
                "ok": True,
                "compressed": False,
                "message": "Диалог ещё совсем короткий (≤ 4 сообщений) — сжимать пока нечего.",
                "before_messages": len(self.history),
                "after_messages": len(self.history),
            }

        older = self.history[:-4]
        recent = self.history[-4:]
        transcript = "\n".join(
            f"{'Пользователь' if m['role'] == 'user' else 'Ассистент'}: {m['content']}"
            for m in older
        )[:7000]

        summary_text = ""
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(
                    f"{self.settings.ollama.base_url.rstrip('/')}/api/chat",
                    json={
                        "model": self.model or self.settings.ollama.default_model,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Сожми историю диалога в краткое резюме (4–6 предложений "
                                    "на русском): сохрани главные темы, имена, принятые решения и "
                                    "незавершённые задачи. Без лишней воды."
                                ),
                            },
                            {"role": "user", "content": transcript},
                        ],
                        "stream": False,
                        "think": False,
                        "options": {"temperature": 0.2, "num_predict": 320},
                    },
                )
                if resp.status_code == 200:
                    summary_text = str(resp.json().get("message", {}).get("content", "")).strip()
        except Exception:
            summary_text = ""

        if not summary_text:
            # Deterministic offline fallback summary
            snippets = [f"{m['role']}: {m['content'][:90]}" for m in older[-6:]]
            summary_text = "Краткий пересказ предыдущих сообщений: " + " | ".join(snippets)

        before_n = len(self.history)
        self.history = [
            {
                "role": "assistant",
                "content": f"🗜️ [Сжатое резюме предыдущей беседы]: {summary_text}",
            },
            *recent,
        ]
        self._persist_history_if_enabled()
        return {
            "ok": True,
            "compressed": True,
            "summary": summary_text,
            "before_messages": before_n,
            "after_messages": len(self.history),
            "message": f"Диалог сжат: {before_n} → {len(self.history)} сообщений.",
        }

    def get_config_dict(self) -> dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "gender": self.gender,
            "verbosity": self.verbosity,
            "temperature": self.temperature,
            "model": self.model,
            "user_name": self.user_name,
            "custom_instructions": self.custom_instructions,
            "web_search_engine": self.web_search_engine,
            "pc_control_enabled": self.pc_control_enabled,
            "confirm_pc_actions": (
                self.pc_executor.confirm_actions if self.pc_executor is not None else True
            ),
            "llm_options": self.llm_options.to_dict(),
        }

    def _load_persona(self) -> str:
        path = self.settings.resolve_path(self.settings.app.persona_path)
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
        return (
            "Ты — локальный голосовой ИИ-ассистент AIFriend. "
            "Отвечай по-русски, кратко, живо и без лишней markdown-разметки."
        )

    def clear_history(self) -> None:
        self.history.clear()
        self.memory_store.clear_history_file()

    def should_use_web(self, query: str, mode: str = "auto") -> bool:
        m = (mode or "auto").strip().lower()
        if m == "always":
            return True
        if m == "off":
            return False
        return bool(_WEB_HINT_RE.search(query))

    async def _fetch_web_context(self, query: str) -> str:
        try:
            res = await asyncio.to_thread(
                JarvisBridge.run_web_search,
                query,
                max_results=4,
                engine=self.web_search_engine,
            )
            if res.get("success") and res.get("content"):
                self.last_web_engine_used = str(res.get("engine_used") or self.web_search_engine)
                return str(res["content"])[:2500]
        except Exception:
            pass
        return ""

    async def _stream_ollama_once(
        self,
        url: str,
        payload: dict[str, Any],
    ) -> AsyncIterator[tuple[str, list[dict[str, Any]]]]:
        """Stream one Ollama /api/chat pass yielding (token, tool_calls_if_any)."""
        tool_calls: list[dict[str, Any]] = []
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code == 400 and "tools" in payload:
                    body = await resp.aread()
                    if b"does not support tools" in body.lower():
                        fallback = dict(payload)
                        fallback.pop("tools", None)
                        async with client.stream("POST", url, json=fallback) as resp2:
                            resp2.raise_for_status()
                            async for line in resp2.aiter_lines():
                                if not line:
                                    continue
                                try:
                                    chunk = json.loads(line)
                                except json.JSONDecodeError:
                                    continue
                                token = str(chunk.get("message", {}).get("content", ""))
                                if token:
                                    yield token, []
                                if chunk.get("done"):
                                    if isinstance(chunk.get("prompt_eval_count"), int):
                                        self.last_prompt_eval_count = int(
                                            chunk["prompt_eval_count"]
                                        )
                                    if isinstance(chunk.get("eval_count"), int):
                                        self.last_eval_count = int(chunk["eval_count"])
                                    break
                        return
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    msg = chunk.get("message") or {}
                    tcs = msg.get("tool_calls")
                    if isinstance(tcs, list) and tcs:
                        tool_calls.extend(tcs)
                    token = str(msg.get("content", ""))
                    if token:
                        yield token, []
                    if chunk.get("done"):
                        if isinstance(chunk.get("prompt_eval_count"), int):
                            self.last_prompt_eval_count = int(chunk["prompt_eval_count"])
                        if isinstance(chunk.get("eval_count"), int):
                            self.last_eval_count = int(chunk["eval_count"])
                        break
        if tool_calls:
            yield "", tool_calls

    async def stream_tokens(
        self,
        query: str,
        *,
        web_mode: str = "auto",
        model: str | None = None,
        image_base64: str | None = None,
        vision_auto: bool = True,
    ) -> AsyncIterator[tuple[str, bool]]:
        """
        Stream reply tokens from local Ollama with Vision & safe PC Control tool calling.
        Yields ``(token_text, used_web_search)`` and records the completed turn in history.
        """
        clean_query = query.strip()
        if not clean_query:
            return
        self.last_screenshot_data_url = ""
        self.last_vision_model = ""
        self.last_web_sources = []

        # 0a. Explicit long-term memory command («Запомни, что ...» / «Забудь про ...»)
        mem_cmd = detect_memory_command(clean_query)
        if mem_cmd is not None:
            action, body = mem_cmd
            if action == "remember":
                fact = self.memory_store.add_fact(body, category="note", source="chat")
                reply = f"Запомнил! Сохранил в долгосрочную память: «{fact.text}»."
            else:
                removed = self.memory_store.forget_matching(body)
                if removed:
                    names = "; ".join(f"«{f.text}»" for f in removed[:3])
                    reply = f"Удалил из долгосрочной памяти ({len(removed)}): {names}."
                else:
                    reply = f"В долгосрочной памяти не нашлось записей про «{body}»."
            self.history.append({"role": "user", "content": clean_query})
            self.history.append({"role": "assistant", "content": reply})
            self._persist_history_if_enabled()
            yield reply, False
            return

        # 0. Check if user is approving/rejecting a pending PC action by voice or chat
        if self.pc_executor is not None:
            pending = self.pc_executor.confirmations.latest_pending()
            if pending is not None:
                verdict = match_voice_confirmation(clean_query)
                if verdict == "approve":
                    done_act = await self.pc_executor.confirmations.approve(pending.id)
                    reply = (
                        f"Готово! {done_act.result_text}"
                        if done_act.status == "executed"
                        else f"Не удалось выполнить действие: {done_act.result_text}"
                    )
                    self.history.append({"role": "user", "content": clean_query})
                    self.history.append({"role": "assistant", "content": reply})
                    yield reply, False
                    return
                if verdict == "reject":
                    await self.pc_executor.confirmations.reject(
                        pending.id, reason="Отменено голосом или в чате."
                    )
                    reply = f"Хорошо, отменил действие «{pending.title_ru}»."
                    self.history.append({"role": "user", "content": clean_query})
                    self.history.append({"role": "assistant", "content": reply})
                    yield reply, False
                    return

        # 0.4. Fast deterministic Studio command router (Music, Cancel, VRAM, Folders, Status)
        if self.studio is not None and not image_base64:
            studio_cmd = detect_explicit_studio_command(clean_query)
            if studio_cmd is not None:
                s_tool, s_args = studio_cmd
                reply = await self.studio.execute_tool(s_tool, s_args)
                self.history.append({"role": "user", "content": clean_query})
                self.history.append({"role": "assistant", "content": reply})
                yield reply, False
                return

        # 0.5. Fast deterministic PC command router for direct commands
        if self.pc_executor is not None and self.pc_control_enabled and not image_base64:
            explicit = detect_explicit_pc_command(clean_query)
            if explicit is not None:
                tool_name, tool_args = explicit
                outcome = await self.pc_executor.execute_tool(
                    tool_name, tool_args, source="assistant"
                )
                reply = (
                    outcome.text
                    if outcome.status in ("pending", "blocked", "error")
                    else f"Готово! {outcome.text}"
                )
                self.history.append({"role": "user", "content": clean_query})
                self.history.append({"role": "assistant", "content": reply})
                yield reply, False
                return

        # 1. Vision auto-capture when asked to look at the screen
        effective_image_b64 = image_base64
        if not effective_image_b64 and vision_auto and is_vision_request(clean_query):
            try:
                shot = await asyncio.to_thread(capture_screen)
                effective_image_b64 = shot.image_base64
                self.last_screenshot_data_url = shot.data_url
            except Exception as exc:
                err_reply = f"Не удалось сделать скриншот экрана: {exc}"
                yield err_reply, False
                return

        target_model = model or self.model or self.settings.ollama.default_model
        if effective_image_b64:
            vision_model, _ = await resolve_vision_model(
                self.settings, preferred_model=target_model
            )
            if not vision_model:
                no_v = (
                    "Сейчас в Ollama нет модели со зрением (Vision). "
                    "Установите модель с поддержкой изображений (gemma4-vision или qwen2.5vl) "
                    "в Мастере настройки."
                )
                yield no_v, False
                return
            target_model = vision_model
            self.last_vision_model = vision_model

        used_web = False
        web_attempted = False
        web_context = ""
        web_sources: list[dict[str, str]] = []
        self.last_web_engine_used = ""
        if not effective_image_b64 and self.should_use_web(clean_query, web_mode):
            web_attempted = True
            web_context = await self._fetch_web_context(clean_query)
            used_web = bool(web_context)
            if used_web:
                if not self.last_web_engine_used:
                    self.last_web_engine_used = self.web_search_engine
                web_sources = extract_web_sources(web_context, max_sources=4)
                self.last_web_sources = web_sources

        sys_prompt = self.build_system_prompt(self.settings.speech_server.tts.default_voice_preset)
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(self.history[-self.max_history :])

        user_content = clean_query
        if web_context:
            eng_lbl = self.last_web_engine_used or self.web_search_engine
            user_content = (
                f"{clean_query}\n\n"
                f"[ТВОЙ ВЕБ-ПОИСК УСПЕШНО ВЫПОЛНЕН через «{eng_lbl}». "
                "Отвечай уверенно на основе этих данных, НИКОГДА не пиши, что ты не умеешь "
                "искать в интернете, и ОБЯЗАТЕЛЬНО вставь прямые ссылки (URL) на источники]:\n"
                f"{web_context}"
            )
        elif web_attempted:
            user_content = (
                f"{clean_query}\n\n"
                f"[Ты выполнил веб-поиск через «{self.web_search_engine}», но поисковик "
                "сейчас не вернул результатов. Честно сообщи пользователю, что поиск по этому "
                "запросу не дал результатов, и предложи переформулировать запрос или выбрать "
                "другую поисковую систему в «⚙️ Настройки → Микрофон, звук и веб-поиск».]"
            )
        user_msg: dict[str, Any] = {"role": "user", "content": user_content}
        if effective_image_b64:
            user_msg["images"] = [effective_image_b64]
        messages.append(user_msg)

        url = f"{self.settings.ollama.base_url.rstrip('/')}/api/chat"
        opts = self.llm_options
        auto_predict = (
            220 if self.verbosity == "short" else (480 if self.verbosity == "medium" else 900)
        )
        num_predict = opts.num_predict if opts.num_predict > 0 else auto_predict
        ollama_opts: dict[str, Any] = {
            "temperature": float(self.temperature),
            "num_predict": int(num_predict),
            "num_ctx": int(opts.num_ctx),
            "top_p": float(opts.top_p),
            "top_k": int(opts.top_k),
            "repeat_penalty": float(opts.repeat_penalty),
        }
        if opts.num_gpu >= 0:
            ollama_opts["num_gpu"] = int(opts.num_gpu)
        if opts.seed is not None:
            ollama_opts["seed"] = int(opts.seed)

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": True,
            "think": bool(opts.think),
            "keep_alive": opts.keep_alive or self.settings.ollama.keep_alive,
            "options": ollama_opts,
        }
        tools_list: list[dict[str, Any]] = []
        if not effective_image_b64:
            if self.pc_executor is not None and self.pc_control_enabled:
                tools_list.extend(self.pc_executor.get_ollama_tools())
            if self.studio is not None:
                tools_list.extend(self.studio.get_ollama_tools())
        if tools_list:
            payload["tools"] = tools_list

        collected: list[str] = []
        called_tools: list[dict[str, Any]] = []
        async for token, tcs in self._stream_ollama_once(url, payload):
            if token:
                collected.append(token)
                yield token, used_web
            if tcs:
                called_tools.extend(tcs)

        # 2. Execute requested Studio & PC tools (with safety & confirmation gating)
        if called_tools and (self.pc_executor is not None or self.studio is not None):
            direct_replies: list[str] = []
            tool_messages: list[dict[str, Any]] = [
                {"role": "assistant", "content": "".join(collected), "tool_calls": called_tools}
            ]
            for tc in called_tools[:3]:
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments") or {}
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        raw_args = {}
                args_dict = raw_args if isinstance(raw_args, dict) else {}

                if self.studio is not None and self.studio.can_handle(t_name):
                    res_text = await self.studio.execute_tool(t_name, args_dict)
                    # Direct Studio responses already use the user's customizable templates
                    if t_name in {
                        "studio_create_music",
                        "studio_cancel_task",
                        "studio_free_vram",
                        "studio_change_settings",
                        "studio_open_folder",
                        "studio_clean_temp",
                        "studio_open_chat",
                        "studio_send_chat",
                    }:
                        direct_replies.append(res_text)
                    tool_messages.append({"role": "tool", "name": t_name, "content": res_text})
                elif self.pc_executor is not None:
                    outcome = await self.pc_executor.execute_tool(
                        t_name, args_dict, source="assistant"
                    )
                    if outcome.status == "pending":
                        direct_replies.append(outcome.text)
                    tool_messages.append({"role": "tool", "name": t_name, "content": outcome.text})

            if direct_replies:
                reply_chunk = " ".join(direct_replies)
                if collected:
                    reply_chunk = " " + reply_chunk
                collected.append(reply_chunk)
                yield reply_chunk, used_web
            else:
                followup_payload = {
                    "model": target_model,
                    "messages": messages + tool_messages,
                    "stream": True,
                    "think": bool(opts.think),
                    "keep_alive": opts.keep_alive or self.settings.ollama.keep_alive,
                    "options": ollama_opts,
                }
                async for token, _ in self._stream_ollama_once(url, followup_payload):
                    if token:
                        collected.append(token)
                        yield token, used_web

        full_reply = "".join(collected).strip()
        if used_web and web_sources and full_reply:
            has_real_source_url = any(src["url"] in full_reply for src in web_sources)
            if not has_real_source_url:
                sources_block = format_web_sources_block(web_sources)
                if sources_block:
                    collected.append(sources_block)
                    yield sources_block, used_web
                    full_reply = "".join(collected).strip()

        if full_reply:
            self.history.append({"role": "user", "content": clean_query})
            self.history.append({"role": "assistant", "content": full_reply})
            cap = max(40, self.max_history * 2)
            if len(self.history) > cap:
                self.history = self.history[-cap:]
            self._persist_history_if_enabled()

    async def stream_sentences(
        self,
        query: str,
        *,
        web_mode: str = "auto",
        model: str | None = None,
        image_base64: str | None = None,
    ) -> AsyncIterator[tuple[str, bool]]:
        """Yield complete spoken sentences as tokens stream in for low-latency TTS."""
        buffer = ""
        used_web = False
        async for token, web_flag in self.stream_tokens(
            query,
            web_mode=web_mode,
            model=model,
            image_base64=image_base64,
        ):
            used_web = web_flag
            if token.lstrip().startswith("🔗 Источники:"):
                prev = buffer.strip()
                if prev:
                    yield prev, used_web
                buffer = ""
                yield token, used_web
                continue
            buffer += token
            parts = _SENTENCE_BREAK_RE.split(buffer)
            if len(parts) > 1:
                for complete in parts[:-1]:
                    sent = complete.strip()
                    if sent:
                        yield sent, used_web
                buffer = parts[-1]
        tail = buffer.strip()
        if tail:
            yield tail, used_web

    async def ask(
        self,
        query: str,
        *,
        web_mode: str = "auto",
        model: str | None = None,
        image_base64: str | None = None,
    ) -> ChatTurnResult:
        """Collect full streaming reply into a single ChatTurnResult."""
        chunks: list[str] = []
        used_web = False
        async for token, web_flag in self.stream_tokens(
            query,
            web_mode=web_mode,
            model=model,
            image_base64=image_base64,
        ):
            chunks.append(token)
            used_web = web_flag
        return ChatTurnResult(
            user_text=query.strip(),
            assistant_text="".join(chunks).strip(),
            used_web_search=used_web,
            model=model or self.settings.ollama.default_model,
            web_sources=list(self.last_web_sources),
        )
