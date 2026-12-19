"""Streaming conversational assistant session (Ollama + OpenJarvis web search + Vision-ready)."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx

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
    r"\b(погод[аеу]|курс|новост|сегодня|вчера|сейчас|найд[иё]|поищи|загугл"
    r"|в интернете|в сети|сколько стоит|цена|счёт матча|weather|news|price)\b",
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
class ChatTurnResult:
    user_text: str
    assistant_text: str
    used_web_search: bool = False
    model: str = ""
    web_sources: list[dict[str, str]] = field(default_factory=list)


class AssistantSession:
    """
    Stateful Russian/multilingual dialogue session backed by local Ollama streaming
    and OpenJarvis web search. Yields complete sentences as soon as they finish so
    TTS playback can start in ~1-2 seconds instead of waiting for the full reply.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        max_history: int = 20,
        pc_executor: PCActionExecutor | None = None,
        studio: StudioOrchestrator | None = None,
    ) -> None:
        self.settings = settings
        self.max_history = max_history
        self.pc_executor = pc_executor
        self.studio = studio
        self.pc_control_enabled: bool = settings.mcp.desktop_automation.enabled
        self.history: list[dict[str, str]] = []
        self.persona_id: str = "friendly_friend"
        self.gender: str = "auto"  # "auto" | "male" | "female"
        self.verbosity: str = "short"  # "short" | "medium" | "detailed"
        self.temperature: float = 0.7
        self.model: str = settings.ollama.default_model
        self.custom_instructions: str = ""
        self.user_name: str = ""
        self.last_screenshot_data_url: str = ""
        self.last_vision_model: str = ""
        self.last_web_sources: list[dict[str, str]] = []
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

    def get_config_dict(self) -> dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "gender": self.gender,
            "verbosity": self.verbosity,
            "temperature": self.temperature,
            "model": self.model,
            "user_name": self.user_name,
            "custom_instructions": self.custom_instructions,
            "pc_control_enabled": self.pc_control_enabled,
            "confirm_pc_actions": (
                self.pc_executor.confirm_actions if self.pc_executor is not None else True
            ),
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
        web_context = ""
        web_sources: list[dict[str, str]] = []
        if not effective_image_b64 and self.should_use_web(clean_query, web_mode):
            web_context = await self._fetch_web_context(clean_query)
            used_web = bool(web_context)
            if used_web:
                web_sources = extract_web_sources(web_context, max_sources=4)
                self.last_web_sources = web_sources

        sys_prompt = self.build_system_prompt(self.settings.speech_server.tts.default_voice_preset)
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(self.history[-self.max_history :])

        user_content = clean_query
        if web_context:
            user_content = (
                f"{clean_query}\n\n"
                "[Актуальные результаты веб-поиска — опирайся на них и ОБЯЗАТЕЛЬНО "
                "укажи прямые ссылки (URL) на источники, откуда взята информация]:\n"
                f"{web_context}"
            )
        user_msg: dict[str, Any] = {"role": "user", "content": user_content}
        if effective_image_b64:
            user_msg["images"] = [effective_image_b64]
        messages.append(user_msg)

        url = f"{self.settings.ollama.base_url.rstrip('/')}/api/chat"
        num_predict = (
            220 if self.verbosity == "short" else (480 if self.verbosity == "medium" else 900)
        )
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": True,
            "think": False,
            "options": {"temperature": float(self.temperature), "num_predict": num_predict},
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
                    "think": False,
                    "options": {"temperature": float(self.temperature), "num_predict": num_predict},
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
