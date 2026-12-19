"""Streaming conversational assistant session (Ollama + OpenJarvis web search + Vision-ready)."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from aifriend.assistant.personas import get_persona, infer_gender_from_voice
from aifriend.config import Settings
from aifriend.jarvis_bridge import JarvisBridge

_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?…])\s+")
_WEB_HINT_RE = re.compile(
    r"\b(погод[аеу]|курс|новост|сегодня|вчера|сейчас|найд[иё]|поищи|загугл"
    r"|сколько стоит|цена|счёт матча|weather|news|price)\b",
    re.IGNORECASE,
)


@dataclass
class ChatTurnResult:
    user_text: str
    assistant_text: str
    used_web_search: bool = False
    model: str = ""


class AssistantSession:
    """
    Stateful Russian/multilingual dialogue session backed by local Ollama streaming
    and OpenJarvis web search. Yields complete sentences as soon as they finish so
    TTS playback can start in ~1-2 seconds instead of waiting for the full reply.
    """

    def __init__(self, settings: Settings, *, max_history: int = 20) -> None:
        self.settings = settings
        self.max_history = max_history
        self.history: list[dict[str, str]] = []
        self.persona_id: str = "friendly_friend"
        self.gender: str = "auto"  # "auto" | "male" | "female"
        self.verbosity: str = "short"  # "short" | "medium" | "detailed"
        self.temperature: float = 0.7
        self.model: str = settings.ollama.default_model
        self.custom_instructions: str = ""
        self.user_name: str = ""
        self._base_persona_text = self._load_persona()

    def build_system_prompt(self, active_voice_id: str = "") -> str:
        """Assemble live system prompt from role, grammatical gender, verbosity & extras."""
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
        if self.custom_instructions.strip():
            parts.append(f"Дополнительные пожелания: {self.custom_instructions.strip()}")
        return "\n".join(parts)

    def get_config_dict(self) -> dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "gender": self.gender,
            "verbosity": self.verbosity,
            "temperature": self.temperature,
            "model": self.model,
            "user_name": self.user_name,
            "custom_instructions": self.custom_instructions,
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

    def should_use_web(self, query: str, mode: str = "auto") -> bool:
        m = (mode or "auto").strip().lower()
        if m == "always":
            return True
        if m == "off":
            return False
        return bool(_WEB_HINT_RE.search(query))

    async def _fetch_web_context(self, query: str) -> str:
        try:
            res = await asyncio.to_thread(JarvisBridge.run_web_search, query, max_results=4)
            if res.get("success") and res.get("content"):
                return str(res["content"])[:2500]
        except Exception:
            pass
        return ""

    async def stream_tokens(
        self,
        query: str,
        *,
        web_mode: str = "auto",
        model: str | None = None,
        image_base64: str | None = None,
    ) -> AsyncIterator[tuple[str, bool]]:
        """
        Stream reply tokens from local Ollama.
        Yields ``(token_text, used_web_search)`` and records the completed turn in history.
        """
        clean_query = query.strip()
        if not clean_query:
            return

        used_web = False
        web_context = ""
        if self.should_use_web(clean_query, web_mode):
            web_context = await self._fetch_web_context(clean_query)
            used_web = bool(web_context)

        sys_prompt = self.build_system_prompt(self.settings.speech_server.tts.default_voice_preset)
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(self.history[-self.max_history :])

        user_content = clean_query
        if web_context:
            user_content = (
                f"{clean_query}\n\n"
                f"[Актуальные результаты веб-поиска для ответа — кратко опирайся на них]:\n"
                f"{web_context}"
            )
        user_msg: dict[str, Any] = {"role": "user", "content": user_content}
        if image_base64:
            user_msg["images"] = [image_base64]
        messages.append(user_msg)

        target_model = model or self.model or self.settings.ollama.default_model
        url = f"{self.settings.ollama.base_url.rstrip('/')}/api/chat"
        num_predict = (
            220 if self.verbosity == "short" else (480 if self.verbosity == "medium" else 900)
        )
        payload = {
            "model": target_model,
            "messages": messages,
            "stream": True,
            "think": False,
            "options": {"temperature": float(self.temperature), "num_predict": num_predict},
        }

        collected: list[str] = []
        async with (
            httpx.AsyncClient(timeout=120.0) as client,
            client.stream("POST", url, json=payload) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                token = str(chunk.get("message", {}).get("content", ""))
                if token:
                    collected.append(token)
                    yield token, used_web
                if chunk.get("done"):
                    break

        full_reply = "".join(collected).strip()
        if full_reply:
            self.history.append({"role": "user", "content": clean_query})
            self.history.append({"role": "assistant", "content": full_reply})
            if len(self.history) > self.max_history * 2:
                self.history = self.history[-self.max_history * 2 :]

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
        )
