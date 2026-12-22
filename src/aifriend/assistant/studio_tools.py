"""Full Studio Orchestrator: gives the AI Assistant live access to every AIFriend service."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aifriend.assistant.personas import list_personas
from aifriend.assistant.templates import AssistantTemplateStore
from aifriend.config import Settings
from aifriend.music import (
    AceStepClient,
    MusicTrackGallery,
    generate_song_lyrics_with_ollama,
    list_music_styles,
)
from aifriend.platform import detect_nvidia_gpu
from aifriend.ui.state_store import ActivityTracker
from aifriend.vram import MemoryGuardian, OllamaVRAMManager

if TYPE_CHECKING:
    from aifriend.chats import ChatAutomationEngine, ChatsService
    from aifriend.speech.stt_engines import STTManager
    from aifriend.speech.tts_engines import TTSManager

_GENRE_FALLBACK_MAP: tuple[tuple[str, str, int], ...] = (
    ("синтвейв", "atmospheric synthwave, neon night, analog synths, punchy drums", 112),
    ("synthwave", "atmospheric synthwave, neon night, analog synths, punchy drums", 112),
    ("пост-панк", "russian post-punk, chorus electric guitar, driving bassline, cold drums", 136),
    ("постпанк", "russian post-punk, chorus electric guitar, driving bassline, cold drums", 136),
    ("рок", "melodic alternative rock, electric guitars, energetic drums, emotional vocals", 124),
    ("метал", "heavy melodic metal, distorted guitars, double kick drums, powerful vocals", 145),
    ("джаз", "warm late-night jazz, expressive saxophone, upright bass, brushed drums", 92),
    ("лоуфай", "chill lo-fi hip-hop beats, warm rhodes piano, vinyl crackle, relaxing", 78),
    ("lo-fi", "chill lo-fi hip-hop beats, warm rhodes piano, vinyl crackle, relaxing", 78),
    ("фонк", "dark drift phonk, cowbell melody, heavy 808 bass, aggressive trap drums", 135),
    ("поп", "modern atmospheric synth-pop, catchy chorus, clean drums, glossy production", 118),
    ("рэп", "modern russian hip-hop, punchy drums, deep 808 bass, moody atmospheric beat", 94),
    ("хип-хоп", "modern hip-hop, punchy drums, deep 808 bass, atmospheric beat", 94),
    ("классик", "cinematic orchestral strings, grand piano, emotional sweeping harmonies", 84),
    ("оркестр", "epic cinematic orchestra, brass, soaring strings, dramatic percussion", 96),
    ("техно", "dark melodic techno, pulsing bassline, hypnotic arpeggios, 4-on-the-floor", 128),
    ("электрон", "melodic electronic dance, lush synth pads, crisp percussion, energetic", 124),
    ("эмбиент", "deep space ambient, lush atmospheric synth pads, ethereal textures, calm", 70),
    ("баллад", "emotional acoustic piano ballad, heartfelt intimate vocals, gentle strings", 76),
    ("фолк", "atmospheric slavic folk acoustic guitar, flute, warm storytelling vocals", 104),
    ("шансон", "warm russian acoustic guitar chanson, soulful storytelling male vocals", 96),
    ("блюз", "smoky slow blues, expressive electric guitar solo, warm organ, groove", 82),
    ("диско", "retro 80s disco funk, groovy bassline, bright synths, dance beat", 122),
)

_MUSIC_CMD_RE = re.compile(
    r"(?:создай|сгенерируй|напиши|сделай|сочини)\s+(?:мне\s+)?(?:новую\s+|новый\s+)?"
    r"(?:музык[уаи]|песн[юяи]|трек|композици[юя]|мелоди[юя])",
    re.IGNORECASE,
)
_CANCEL_CMD_RE = re.compile(
    r"(?:отмени|останови|прерви|сбрось)\s+(?:текущ\w+\s+|фонов\w+\s+|активн\w+\s+)?"
    r"(?:задач\w*|генераци\w*|музык\w*|создани\w*)",
    re.IGNORECASE,
)
_FREE_VRAM_RE = re.compile(
    r"(?:освободи|очисти|выгрузи)\s+(?:видеопамять|память\s+gpu|vram|модели(?:\s+из\s+памяти)?)",
    re.IGNORECASE,
)
_CLEAN_TEMP_RE = re.compile(
    r"(?:очисти|почисти|удали)\s+(?:остаточн\w+\s+|временн\w+\s+)?(?:временные\s+файлы|кэш|мусор|temp)",
    re.IGNORECASE,
)
_STATUS_CMD_RE = re.compile(
    r"(?:что\s+ты\s+сейчас\s+делаешь|статус\s+задач|какие\s+задачи\s+идут|"
    r"сколько\s+(?:свободно\s+)?(?:видеопамяти|vram)|как\s+дела\s+с\s+генерацией)",
    re.IGNORECASE,
)
_OPEN_FOLDER_RE = re.compile(
    r"(?:открой|покажи)\s+(?:папку|каталог)\s+(?:с\s+|для\s+)?(?P<target>музык\w*|трек\w*|голос\w*|модел\w*|кэш\w*|временн\w*|данн\w*)",
    re.IGNORECASE,
)
_OPEN_WEB_CHAT_RE = re.compile(
    r"(?:открой|запусти)\s+(?:веб[- ]?чат\s+|чат\s+)?"
    r"(?P<chat>телеграм\s*веб|telegram\s*web|ватсап\s*веб|вотсап\s*веб|whatsapp\s*web|"
    r"макс|web\.max\.ru|max\s*веб|вк\s*мессенджер|vk\s*мессенджер|дискорд\s*веб|discord\s*web)",
    re.IGNORECASE,
)
_READ_WEB_CHAT_RE = re.compile(
    r"(?:проверь|прочитай|посмотри)\s+(?:что\s+нового\s+в\s+|сообщения\s+в\s+|новые\s+сообщения\s+в\s+)?"
    r"(?P<chat>телеграм\w*|telegram|ватсап\w*|вотсап\w*|whatsapp|макс\w*|max|вк|vk|дискорд\w*|discord)",
    re.IGNORECASE,
)
_DIGEST_CMD_RE = re.compile(
    r"(?:сделай|собери|покажи|прочитай)\s+(?:дневн\w+\s+|свеж\w+\s+)?(?:выжимк\w*|дайджест|сводк\w*)\s+(?:по\s+)?чат\w*",
    re.IGNORECASE,
)
_RUN_ALL_RULES_RE = re.compile(
    r"(?:выполни|запусти|прогони|проверь)\s+(?:все\s+)?(?:активн\w+\s+)?правил\w*",
    re.IGNORECASE,
)
_LIST_RULES_RE = re.compile(
    r"(?:покажи|список|какие)\s+(?:у\s+меня\s+|есть\s+)?правил\w*(?:\s+чат\w*)?",
    re.IGNORECASE,
)
_CREATE_RULE_RE = re.compile(
    r"(?:создай|добавь|настрой)\s+(?:новое\s+)?правил\w*",
    re.IGNORECASE,
)
_ONE_SHOT_DIGEST_RE = re.compile(
    r"(?:сделай|собери|подготовь|дай)\s+(?:мне\s+)?(?:однократн\w+\s+|быстр\w+\s+|разов\w+\s+)?"
    r"(?:выжимк\w*|дайджест|сводк\w*)\s+(?:из|по)\s+(?:чат\w*\s+|канал\w*\s+)?(?P<rest>.+)",
    re.IGNORECASE,
)
_UNLOAD_SINGLE_RE = re.compile(
    r"(?:выгрузи|убери\s+из\s+памяти|освободи)\s+(?:модель\s+)?"
    r"(?P<model>qwen3[\s-]*tts|qwen|silero|силеро|faster[\s-]*whisper|whisper|виспер|"
    r"gigaam|гигаам|ace[\s-]*step|музык\w*|ollama|оллам\w*)",
    re.IGNORECASE,
)
_SCREEN_OCR_RE = re.compile(
    r"(?:распознай|прочитай|скопируй)\s+текст\s+(?:с\s+|на\s+)?(?:област\w*|экран\w*)",
    re.IGNORECASE,
)
_SCREEN_TRANSLATE_RE = re.compile(
    r"(?:переведи)\s+(?:област\w*|текст\s+на\s+экран\w*|фрагмент\s+экран\w*)",
    re.IGNORECASE,
)


def format_duration_ru(sec: float) -> str:
    total = max(1, int(round(sec)))
    mins, rem = divmod(total, 60)
    if mins == 0:
        return f"{rem} сек"
    if rem == 0:
        return f"{mins} мин"
    return f"{mins} мин {rem} сек"


def estimate_music_eta_label(duration_sec: float, *, thinking: bool) -> str:
    if duration_sec <= 45 and not thinking:
        return "25–45 секунд"
    if duration_sec <= 90:
        return "45–90 секунд"
    if duration_sec <= 160:
        return "1.5–2 минуты"
    if duration_sec <= 240:
        return "2–3 минуты"
    return "3–4 минуты"


def parse_duration_from_text(text: str, default_sec: float = 120.0) -> float:
    low = text.lower()
    if "полторы минут" in low or "1.5 мин" in low or "1,5 мин" in low:
        return 90.0
    if "полминут" in low or "пол минут" in low:
        return 30.0
    m_min_sec = re.search(r"(\d+)\s*(?:мин\w*)\s*(\d+)\s*(?:сек\w*)", low)
    if m_min_sec:
        val = int(m_min_sec.group(1)) * 60 + int(m_min_sec.group(2))
        return float(max(15, min(300, val)))
    m_min = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:мин\w*)", low)
    if m_min:
        val = float(m_min.group(1).replace(",", ".")) * 60.0
        return float(max(15, min(300, round(val))))
    m_sec = re.search(r"(\d+)\s*(?:сек\w*)", low)
    if m_sec:
        val = int(m_sec.group(1))
        return float(max(15, min(300, val)))
    return default_sec


def detect_explicit_studio_command(text: str) -> tuple[str, dict[str, Any]] | None:
    """Fast deterministic router for unmistakable Studio voice/chat commands."""
    clean = (text or "").strip()
    if not clean or len(clean) > 260:
        return None
    low = clean.lower()

    if _CANCEL_CMD_RE.search(clean):
        return "studio_cancel_task", {}

    m_unload = _UNLOAD_SINGLE_RE.search(clean)
    if m_unload:
        raw_m = m_unload.group("model").lower()
        target_id = "ollama"
        if "qwen" in raw_m:
            target_id = "qwen3_tts"
        elif "silero" in raw_m or "силеро" in raw_m:
            target_id = "silero_v5"
        elif "whisper" in raw_m or "виспер" in raw_m:
            target_id = "faster_whisper"
        elif "gigaam" in raw_m or "гигаам" in raw_m:
            target_id = "gigaam_v3"
        elif "ace" in raw_m or "музык" in raw_m:
            target_id = "acestep"
        return "studio_unload_model", {"model_id": target_id}

    if _FREE_VRAM_RE.search(clean):
        return "studio_free_vram", {}

    if _CLEAN_TEMP_RE.search(clean):
        return "studio_clean_temp", {}

    if _SCREEN_TRANSLATE_RE.search(clean):
        return "studio_screen_action", {"mode": "translate"}

    if _SCREEN_OCR_RE.search(clean):
        return "studio_screen_action", {"mode": "ocr"}

    if _RUN_ALL_RULES_RE.search(clean):
        return "studio_run_all_chat_rules", {}

    if _LIST_RULES_RE.search(clean) and len(clean) <= 75:
        return "studio_list_chat_rules", {}

    if _CREATE_RULE_RE.search(clean):
        mode = "digest"
        if any(w in low for w in ("следи", "слежен", "отслежив", "сообщения от")):
            mode = "watch_person"
        elif any(w in low for w in ("триггер", "если напиш", "слово", "фраз")):
            mode = "trigger"
        m_time = re.search(r"\bв\s+(\d{1,2}:\d{2})\b", clean)
        daily_time = m_time.group(1) if m_time else ("21:00" if mode == "digest" else "")
        tw = "today"
        if "всё время" in low or "все время" in low:
            tw = "all"
        elif "24 час" in low or "сутк" in low:
            tw = "24h"
        elif "3 дн" in low:
            tw = "3d"
        elif "7 дн" in low or "недел" in low:
            tw = "7d"
        m_dlg = re.search(
            r"(?:для\s+чат\w*|из\s+чат\w*|в\s+чат\w*|канал\w*)\s+[«\"']?([^«\"',.;!?]+?)[»\"']?"
            r"(?:\s+(?:за|в|с|по|—|-|\bдела|\bследи)|\s*$)",
            clean,
            re.IGNORECASE,
        )
        dlg = m_dlg.group(1).strip() if m_dlg else ""
        return "studio_create_chat_rule", {
            "name": f"{'📰 Выжимка' if mode == 'digest' else '⚡ Правило'}: {dlg or clean[:40]}",
            "mode": mode,
            "dialog_filter": dlg,
            "time_window": tw,
            "daily_time": daily_time,
        }

    m_oneshot = _ONE_SHOT_DIGEST_RE.search(clean)
    if m_oneshot and not _DIGEST_CMD_RE.fullmatch(clean):
        rest = m_oneshot.group("rest").strip()
        if not re.match(r"^чат(?:ам|ов|а)?\s*$", rest, re.IGNORECASE):
            tw = "today"
            date_from = ""
            date_to = ""
            import datetime as _dt

            if "вчера" in low:
                yest = (_dt.date.today() - _dt.timedelta(days=1)).isoformat()
                tw = "date_range"
                date_from = yest
                date_to = yest
            elif "всё время" in low or "все время" in low:
                tw = "all"
            elif "24 час" in low or "сутк" in low:
                tw = "24h"
            elif "3 дн" in low:
                tw = "3d"
            elif "7 дн" in low or "недел" in low:
                tw = "7d"
            dlg_clean = re.sub(
                r"\s+(?:за\s+сегодня|за\s+вчера|за\s+24\s+час\w*|за\s+сутк\w*|"
                r"за\s+3\s+дн\w*|за\s+7\s+дн\w*|за\s+недел\w*|за\s+вс[её]\s+время).*$",
                "",
                rest,
                flags=re.IGNORECASE,
            ).strip(" «»\"'.,!?")
            if dlg_clean:
                return "studio_one_shot_digest", {
                    "dialog_name": dlg_clean,
                    "time_window": tw,
                    "date_from": date_from,
                    "date_to": date_to,
                }

    if _STATUS_CMD_RE.search(clean) and len(clean) <= 85:
        return "studio_status", {}

    m_dir = _OPEN_FOLDER_RE.search(clean)
    if m_dir:
        tgt = m_dir.group("target").lower()
        if tgt.startswith(("музык", "трек")):
            return "studio_open_folder", {"folder_id": "music"}
        if tgt.startswith("голос"):
            return "studio_open_folder", {"folder_id": "voices"}
        if tgt.startswith("модел"):
            return "studio_open_folder", {"folder_id": "models"}
        if tgt.startswith("кэш"):
            return "studio_open_folder", {"folder_id": "acestep_outputs"}
        if tgt.startswith("временн"):
            return "studio_open_folder", {"folder_id": "temp_audio"}
        return "studio_open_folder", {"folder_id": "data"}

    m_chat = _OPEN_WEB_CHAT_RE.search(clean)
    if m_chat:
        return "studio_open_chat", {"chat_query": m_chat.group("chat").strip()}

    m_read = _READ_WEB_CHAT_RE.search(clean)
    if m_read:
        return "studio_read_chat", {"chat_query": m_read.group("chat").strip()}

    if _DIGEST_CMD_RE.search(clean):
        return "studio_chat_digest", {}

    if _MUSIC_CMD_RE.search(clean):
        dur = parse_duration_from_text(clean, default_sec=120.0)
        instrumental = any(
            w in low for w in ("инструментал", "без слов", "без вокала", "без голоса", "минус")
        )
        lang = "instrumental" if instrumental else "auto"
        if "на английском" in low or "по-английски" in low:
            lang = "en"
        elif "на русском" in low or "по-русски" in low:
            lang = "ru"
        elif "на японском" in low:
            lang = "ja"

        # Extract style/genre hint
        style_hint = ""
        m_style = re.search(
            r"(?:в\s+стиле|в\s+жанре|жанр[ае]?|стил[ья])\s+([^,.;!?]+)",
            clean,
            re.IGNORECASE,
        )
        if m_style:
            style_hint = re.sub(
                r"\b(?:на\s+\d+.*|длительность.*|продолжительность.*|про\s+.*|о\s+.*)$",
                "",
                m_style.group(1),
                flags=re.IGNORECASE,
            ).strip()
        if not style_hint:
            for kw, _, _ in _GENRE_FALLBACK_MAP:
                if kw in low:
                    style_hint = kw
                    break

        return "studio_create_music", {
            "style_or_genre": style_hint or clean,
            "idea": clean,
            "duration_sec": dur,
            "language": lang,
            "instrumental": instrumental,
        }

    return None


class StudioOrchestrator:
    """Connects the AI Assistant to Music Lab, Voice Lab, STT, VRAM Guardian, and Storage."""

    def __init__(
        self,
        settings: Settings,
        *,
        templates: AssistantTemplateStore,
        activity: ActivityTracker,
        music_client: AceStepClient,
        music_gallery: MusicTrackGallery,
        tts_mgr: TTSManager,
        stt_mgr: STTManager,
        vram_mgr: OllamaVRAMManager,
        memory_guardian: MemoryGuardian,
        watch_music_fn: Callable[[str, str], Awaitable[None]],
        open_folder_fn: Callable[[str], Awaitable[str]],
        clean_temp_fn: Callable[[], Awaitable[dict[str, Any]]],
        apply_settings_fn: Callable[[dict[str, Any]], dict[str, Any]],
        get_live_settings_fn: Callable[[], dict[str, Any]],
        chats_service: ChatsService | None = None,
        chat_automations: ChatAutomationEngine | None = None,
        screen_action_fn: Callable[[str, str], Awaitable[dict[str, Any]]] | None = None,
        publish_rich_fn: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.templates = templates
        self.activity = activity
        self.music_client = music_client
        self.music_gallery = music_gallery
        self.tts_mgr = tts_mgr
        self.stt_mgr = stt_mgr
        self.vram_mgr = vram_mgr
        self.memory_guardian = memory_guardian
        self.watch_music_fn = watch_music_fn
        self.open_folder_fn = open_folder_fn
        self.clean_temp_fn = clean_temp_fn
        self.apply_settings_fn = apply_settings_fn
        self.get_live_settings_fn = get_live_settings_fn
        self.chats_service = chats_service
        self.chat_automations = chat_automations
        self.screen_action_fn = screen_action_fn
        self.publish_rich_fn = publish_rich_fn
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _background_active_tasks(self) -> list[dict[str, Any]]:
        return [t for t in self.activity.active_items() if t.get("kind") != "assistant"]

    def build_live_context_block(self) -> str:
        """Build a concise real-time Studio state snapshot injected into the LLM system prompt."""
        live = self.get_live_settings_fn()
        active = self._background_active_tasks()
        gpu = detect_nvidia_gpu()
        tracks_count = len(self.music_gallery.list_tracks())

        lines = ["[Текущее состояние студии AIFriend в реальном времени]"]
        if active:
            task_desc = "; ".join(
                f"{t['title']} ({t['elapsed_sec']}с"
                + (f", {int(t['progress_pct'])}%" if t.get("progress_pct") else "")
                + ")"
                for t in active[:3]
            )
            lines.append(f"- АКТИВНЫЕ ФОНОВЫЕ ЗАДАЧИ: {task_desc}")
        else:
            lines.append("- Активные фоновые задачи: нет (система свободна)")

        if gpu:
            free_mb = max(0, gpu.total_vram_mb - gpu.used_vram_mb)
            lines.append(
                f"- GPU: {gpu.name}, свободно ~{free_mb} / {gpu.total_vram_mb} МБ VRAM"
            )
        rules_count = 0
        if self.chat_automations is not None:
            rules_count = len(self.chat_automations.get_state().get("rules") or [])
        lines.append(
            f"- Настройки: голос={live.get('voice_id')} ({live.get('tts_engine')}), "
            f"скорость={live.get('speech_speed')}x, роль={live.get('persona_id')}, "
            f"STT={self.settings.speech_server.stt.engine}, "
            f"музыкальная модель={self.music_client.config_path}, треков={tracks_count}, "
            f"правил чатов={rules_count}."
        )
        return "\n".join(lines)

    def get_system_prompt_addition(self) -> str:
        prompt_text = self.templates.get_text("studio_context_prompt")
        return f"{prompt_text}\n{self.build_live_context_block()}"

    def get_ollama_tools(self) -> list[dict[str, Any]]:
        """Return Ollama tool schemas exposing all Studio internal capabilities."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "studio_create_music",
                    "description": (
                        "Запустить создание музыки или песни с вокалом в Music Lab (ACE-Step 1.5). "
                        "Используй, когда просят создать, написать или сгенерировать музыку "
                        "или песню."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "style_or_genre": {
                                "type": "string",
                                "description": (
                                    "Жанр, стиль, настроение (синтвейв, русский пост-панк, "
                                    "джаз с саксофоном, рок, эмбиент)."
                                ),
                            },
                            "idea": {
                                "type": "string",
                                "description": "О чём песня или её идея/сюжет.",
                            },
                            "duration_sec": {
                                "type": "number",
                                "description": "Длительность трека в сек (15..300, по умолч. 120).",
                            },
                            "language": {
                                "type": "string",
                                "description": "Язык вокала: auto, ru, en, ja, instrumental.",
                            },
                            "title": {
                                "type": "string",
                                "description": "Название трека (опционально).",
                            },
                            "instrumental": {
                                "type": "boolean",
                                "description": "True если нужна музыка без слов/вокала.",
                            },
                        },
                        "required": ["style_or_genre"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_status",
                    "description": (
                        "Узнать текущее состояние студии: какие фоновые задачи идут, их прогресс, "
                        "сколько свободно VRAM/RAM и сколько треков в галерее."
                    ),
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_cancel_task",
                    "description": (
                        "Отменить текущую активную фоновую задачу (например генерацию музыки) "
                        "и освободить видеопамять."
                    ),
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_change_settings",
                    "description": (
                        "Изменить настройки ассистента и студии: голос (voice_id), движок TTS, "
                        "роль (persona_id), скорость речи (speech_speed 0.7..1.4), длину ответов "
                        "(short/medium/detailed), звук раздумья (none/chime/filler) или движок STT."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "persona_id": {"type": "string"},
                            "voice_id": {"type": "string"},
                            "tts_engine": {"type": "string"},
                            "speech_speed": {"type": "number"},
                            "verbosity": {"type": "string"},
                            "thinking_cue": {"type": "string"},
                            "stt_engine": {"type": "string"},
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_free_vram",
                    "description": (
                        "Выгрузить тяжёлые нейросети (ACE-Step, Qwen3-TTS, Ollama) из VRAM."
                    ),
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_open_folder",
                    "description": (
                        "Открыть рабочую папку студии в проводнике: music, voices, models, "
                        "acestep_outputs, temp_audio или data."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "folder_id": {
                                "type": "string",
                                "enum": [
                                    "music",
                                    "voices",
                                    "acestep_outputs",
                                    "temp_audio",
                                    "models",
                                    "data",
                                ],
                            }
                        },
                        "required": ["folder_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_clean_temp",
                    "description": "Очистить остаточные временные файлы конвертации и рендеров.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_list_tracks",
                    "description": "Показать список последних сгенерированных треков из Music Lab.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_transcribe_file",
                    "description": "Распознать речь (STT) из указанного локального аудиофайла.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {"type": "string", "description": "Путь к аудиофайлу"},
                            "engine": {
                                "type": "string",
                                "description": "gigaam_v3 или faster_whisper",
                            },
                        },
                        "required": ["file_path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_open_chat",
                    "description": (
                        "Открыть сохранённый веб-чат (Telegram Web, WhatsApp Web, VK, Discord "
                        "или свой URL) в постоянном портативном профиле браузера."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "chat_query": {
                                "type": "string",
                                "description": "Название веб-чата (telegram, whatsapp, vk)",
                            }
                        },
                        "required": ["chat_query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_read_chat",
                    "description": (
                        "Прочитать актуальные сообщения/сводку из веб-чата через Playwright MCP."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "chat_query": {
                                "type": "string",
                                "description": "Название веб-чата (telegram, whatsapp, vk)",
                            }
                        },
                        "required": ["chat_query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_send_chat",
                    "description": (
                        "Отправить сообщение в веб-чат (обязательно создаёт запрос подтверждения "
                        "в HUD/голосом перед реальной отправкой)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "chat_query": {"type": "string", "description": "Название веб-чата"},
                            "recipient": {"type": "string", "description": "Кому отправить"},
                            "text": {"type": "string", "description": "Текст сообщения"},
                        },
                        "required": ["chat_query", "text"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_one_shot_digest",
                    "description": (
                        "Сделать однократную (разовую) выжимку из одного или нескольких чатов "
                        "без создания постоянного правила, с точными датами и временем."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "dialog_name": {
                                "type": "string",
                                "description": (
                                    "Название чата/канала или список через запятую "
                                    "(напр.: 'Defold Chat' или 'Defold Chat, Рабочий чат')."
                                ),
                            },
                            "messenger": {
                                "type": "string",
                                "description": "Мессенджер: telegram_web, max_web, whatsapp_web.",
                            },
                            "time_window": {
                                "type": "string",
                                "enum": ["today", "date_range", "24h", "3d", "7d", "all"],
                                "description": "Период сбора сообщений (по умолч. today).",
                            },
                            "date_from": {
                                "type": "string",
                                "description": "Начальная дата YYYY-MM-DD (для date_range).",
                            },
                            "date_to": {
                                "type": "string",
                                "description": "Конечная дата YYYY-MM-DD (для date_range).",
                            },
                            "style": {
                                "type": "string",
                                "enum": ["blocks", "narrative"],
                                "description": (
                                    "Формат выжимки: 'blocks' (по блокам) или 'narrative' "
                                    "(сплошной связный пересказ-хроника, брифинг + рассказ)."
                                ),
                            },
                            "custom_prompt": {
                                "type": "string",
                                "description": "Особая задача сортировки/поиска в выжимке.",
                            },
                        },
                        "required": ["dialog_name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_create_chat_rule",
                    "description": (
                        "Создать и сохранить постоянное правило для чатов (выжимка, слежение "
                        "за конкретным человеком в общем чате или триггер по словам)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Название правила"},
                            "mode": {
                                "type": "string",
                                "enum": ["digest", "watch_person", "trigger"],
                            },
                            "messenger": {
                                "type": "string",
                                "description": "telegram_web, max_web или whatsapp_web",
                            },
                            "dialog_filter": {
                                "type": "string",
                                "description": "Чаты/каналы через запятую (напр. 'Defold Chat')",
                            },
                            "sender_filter": {
                                "type": "string",
                                "description": "От кого следить (напр. 'Иван, Классный рук.')",
                            },
                            "keywords": {
                                "type": "string",
                                "description": "Ключевые слова/триггеры через запятую",
                            },
                            "time_window": {
                                "type": "string",
                                "enum": ["today", "date_range", "24h", "3d", "7d", "all"],
                            },
                            "daily_time": {
                                "type": "string",
                                "description": "Время ежедневного запуска (напр. '21:00')",
                            },
                            "style": {
                                "type": "string",
                                "enum": ["blocks", "narrative"],
                                "description": (
                                    "Стиль выжимки для режима digest: 'blocks' (по блокам) или "
                                    "'narrative' (сплошной пересказ-хроника / брифинг + рассказ)."
                                ),
                            },
                            "sort_prompt": {
                                "type": "string",
                                "description": "Промпт сортировки выжимки (опционально)",
                            },
                        },
                        "required": ["name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_run_all_chat_rules",
                    "description": (
                        "Выполнить все активные правила чатов по очереди (сверху вниз по "
                        "приоритету) за один проход."
                    ),
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_list_chat_rules",
                    "description": "Показать список всех правил чатов в порядке приоритета.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_unload_model",
                    "description": (
                        "Выгрузить конкретную модель из памяти GPU/ОЗУ: ollama, acestep, "
                        "qwen3_tts, silero_v5, faster_whisper, gigaam_v3."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "model_id": {
                                "type": "string",
                                "description": "ID модели для выгрузки",
                            }
                        },
                        "required": ["model_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "studio_screen_action",
                    "description": (
                        "Распознать текст с области экрана (ocr), перевести область экрана "
                        "(translate) или описать экран (describe)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "mode": {
                                "type": "string",
                                "enum": ["ocr", "translate", "describe"],
                            },
                            "prompt": {"type": "string"},
                        },
                        "required": ["mode"],
                    },
                },
            },
        ]

    def can_handle(self, tool_name: str) -> bool:
        return tool_name.strip().lower().startswith("studio_")

    def _find_matching_style(self, hint: str) -> dict[str, Any] | None:
        clean = (hint or "").strip()
        if not clean:
            return None
        direct = list_music_styles(query=clean)
        if direct:
            return direct[0]
        # Try individual keywords
        for word in re.findall(r"[а-яА-ЯёЁa-zA-Z0-9-]{3,}", clean.lower()):
            hits = list_music_styles(query=word)
            if hits:
                return hits[0]
        return None

    async def _handle_create_music(self, args: dict[str, Any]) -> str:
        # 1. Check if another heavy task is already running
        heavy_active = [
            t for t in self.activity.list_active() if t.get("kind") in {"music", "setup"}
        ]
        if heavy_active:
            cur = heavy_active[0]
            pct = cur.get("progress_pct")
            p_hint = f", ~{int(pct)}%" if isinstance(pct, (int, float)) and pct > 0 else ""
            return self.templates.render(
                "busy_heavy_task",
                current_task=cur.get("title", "генерация"),
                elapsed_sec=int(cur.get("elapsed_sec", 0)),
                progress_hint=p_hint,
            )

        style_raw = str(args.get("style_or_genre") or "").strip()
        idea = str(args.get("idea") or style_raw).strip()
        duration_sec = float(args.get("duration_sec") or 120.0)
        duration_sec = max(15.0, min(300.0, duration_sec))
        instrumental = bool(args.get("instrumental", False))
        language = "instrumental" if instrumental else str(args.get("language") or "auto").strip()
        title = str(args.get("title") or "").strip()

        # Resolve style from curated 32-style library or fallback genre dictionary
        matched = self._find_matching_style(style_raw)
        bpm: int | None = None
        key_scale = ""
        time_sig = ""
        steps = 8
        shift = 3.0
        prompt_en = ""
        if matched:
            prompt_en = str(matched["prompt"])
            bpm = matched.get("bpm")
            key_scale = str(matched.get("key_scale") or "")
            time_sig = str(matched.get("time_signature") or "")
            steps = int(matched.get("inference_steps") or 8)
            shift = float(matched.get("shift") or 3.0)
            if not title:
                title = str(matched.get("title") or style_raw[:36])
        else:
            low = f"{style_raw} {idea}".lower()
            for kw, en_prompt, def_bpm in _GENRE_FALLBACK_MAP:
                if kw in low:
                    prompt_en = en_prompt
                    bpm = def_bpm
                    break
            if not prompt_en:
                prompt_en = (
                    "atmospheric modern melodic music, rich arrangement, crisp drums, "
                    + ("instrumental, no vocals" if instrumental else "expressive vocals")
                )

        if not title:
            title = (style_raw or idea or "Новый трек")[:38].strip()

        # Check ACE-Step server availability
        if not await self.music_client.is_running():
            if not self.music_client.is_installed():
                return (
                    "Музыкальный движок ACE-Step 1.5 ещё не установлен. "
                    "Открой вкладку «🛠️ Настройка» и установи его в 1 клик."
                )
            self.tts_mgr.unload_all()
            await self.vram_mgr.switch_profile("voice_lab")
            self.music_client.start_sidecar()
            return self.templates.render(
                "music_server_starting", title=title, style=style_raw or prompt_en
            )

        # Check VRAM headroom (after accounting for unloadable Ollama/TTS)
        snap = await self.memory_guardian.inspect()
        external_heavy = [
            c for c in snap["consumers"] if c["kind"] == "external_app" and c["vram_mb"] >= 1500
        ]
        # Free Ollama & heavy TTS automatically before music generation
        lyrics = ""
        if not instrumental:
            # Draft quick lyrics with Ollama BEFORE unloading Ollama for ACE-Step!
            try:
                drafted = await generate_song_lyrics_with_ollama(
                    self.settings,
                    idea=idea or title,
                    language=language,
                    style=prompt_en,
                )
                lyrics = str(drafted.get("lyrics") or "").strip()
                if drafted.get("title") and not args.get("title"):
                    title = str(drafted["title"]).strip()[:48]
            except Exception:
                if matched and matched.get("sample_lyrics"):
                    lyrics = str(matched["sample_lyrics"])

        self.tts_mgr.unload_all()
        await self.vram_mgr.unload_all()

        # Re-check VRAM if a heavy game/external app holds GPU memory
        snap2 = await self.memory_guardian.inspect()
        vram2 = snap2["vram"]
        if vram2["total_mb"] > 0 and vram2["free_mb"] < 3000 and external_heavy:
            return self.templates.render(
                "low_vram_warning",
                task_name=f"Музыка «{title}»",
                free_vram_mb=vram2["free_mb"],
                total_vram_mb=vram2["total_mb"],
                top_consumer=external_heavy[0]["label"],
            )

        thinking = duration_sec >= 90.0
        submitted = await self.music_client.submit_task(
            title=title,
            prompt=prompt_en,
            lyrics=lyrics,
            language=language,
            duration_sec=duration_sec,
            bpm=bpm,
            key_scale=key_scale,
            time_signature=time_sig,
            shift=shift,
            thinking=thinking,
            use_cot_caption=False,
            inference_steps=steps,
        )
        task_id = submitted["task_id"]
        used_seed = submitted.get("seed")
        self.activity.start(
            kind="music",
            title=f"Музыка: «{title}» ({language}, {int(duration_sec)}с, seed={used_seed})",
            detail="Запущено голосовым ассистентом в ACE-Step 1.5...",
            task_id=task_id,
        )
        watcher = asyncio.create_task(self.watch_music_fn(task_id, title))
        self._bg_tasks.add(watcher)
        watcher.add_done_callback(self._bg_tasks.discard)

        return self.templates.render(
            "music_started",
            title=title,
            style=style_raw or prompt_en[:60],
            duration_label=format_duration_ru(duration_sec),
            eta_label=estimate_music_eta_label(duration_sec, thinking=thinking),
            seed=used_seed,
        )

    async def _handle_status(self) -> str:
        active = self._background_active_tasks()
        snap = await self.memory_guardian.inspect()
        v = snap["vram"]
        tracks_n = len(self.music_gallery.list_tracks())
        if not active:
            return self.templates.render(
                "no_active_tasks",
                free_vram_mb=v["free_mb"],
                total_vram_mb=v["total_mb"],
                tracks_count=tracks_n,
            )
        cur = active[0]
        pct = cur.get("progress_pct")
        p_txt = f", прогресс {int(pct)}%" if isinstance(pct, (int, float)) and pct > 0 else ""
        return (
            f"Сейчас идёт задача «{cur['title']}» (прошло {int(cur['elapsed_sec'])}с{p_txt}). "
            f"Свободно {v['free_mb']} из {v['total_mb']} МБ VRAM. "
            f"Можешь подождать или сказать «отмени задачу»."
        )

    async def _handle_cancel_task(self) -> str:
        active = self._background_active_tasks()
        if not active:
            snap = await self.memory_guardian.inspect()
            return self.templates.render(
                "no_active_tasks",
                free_vram_mb=snap["vram"]["free_mb"],
                total_vram_mb=snap["vram"]["total_mb"],
                tracks_count=len(self.music_gallery.list_tracks()),
            )
        cur = active[0]
        tid = str(cur["id"])
        title = str(cur["title"])
        self.activity.fail(tid, error="Отменено пользователем через ассистента.")
        if cur.get("kind") == "music":
            await self.music_client.unload_vram()
        return self.templates.render("task_cancelled", cancelled_task=title)

    async def _handle_change_settings(self, args: dict[str, Any]) -> str:
        patch: dict[str, Any] = {}
        changes: list[str] = []

        if args.get("persona_id"):
            req = str(args["persona_id"]).strip().lower()
            all_p = list_personas()
            matched_p = next(
                (p for p in all_p if p["id"] == req or req in p["name"].lower()),
                None,
            )
            if matched_p:
                patch["persona_id"] = matched_p["id"]
                changes.append(f"роль -> {matched_p['name']}")
        if args.get("voice_id"):
            patch["voice_id"] = str(args["voice_id"]).strip()
            changes.append(f"голос -> {patch['voice_id']}")
        if args.get("tts_engine") and str(args["tts_engine"]) in self.tts_mgr.engines:
            patch["tts_engine"] = str(args["tts_engine"])
            changes.append(f"TTS -> {patch['tts_engine']}")
        if isinstance(args.get("speech_speed"), (int, float)):
            spd = max(0.7, min(1.4, float(args["speech_speed"])))
            patch["speech_speed"] = spd
            changes.append(f"скорость -> {spd:.2f}x")
        if args.get("verbosity") in {"short", "medium", "detailed"}:
            patch["verbosity"] = str(args["verbosity"])
            changes.append(f"длина ответов -> {patch['verbosity']}")
        if args.get("thinking_cue") in {"none", "chime", "filler"}:
            patch["thinking_cue"] = str(args["thinking_cue"])
            changes.append(f"звук раздумья -> {patch['thinking_cue']}")
        if args.get("stt_engine") in {"gigaam_v3", "faster_whisper"}:
            self.settings.speech_server.stt.engine = str(args["stt_engine"])  # type: ignore[assignment]
            changes.append(f"STT -> {args['stt_engine']}")

        if not changes:
            return "Не удалось определить, какую именно настройку нужно изменить."
        if patch:
            self.apply_settings_fn(patch)
        return self.templates.render("settings_changed", changes_summary=", ".join(changes))

    async def _handle_free_vram(self) -> str:
        res = await self.memory_guardian.resolve(
            action="unload_all_models", targets=["acestep", "qwen3_tts", "ollama"]
        )
        taken = ", ".join(res.get("actions_taken") or []) or "модели проверены"
        free_mb = res["state"]["vram"]["free_mb"]
        return self.templates.render("vram_freed", freed_summary=taken, free_vram_mb=free_mb)

    async def _handle_list_tracks(self) -> str:
        tracks = self.music_gallery.list_tracks()
        if not tracks:
            return "В галерее пока нет сгенерированных треков. Хочешь, создам первый?"
        top = tracks[:6]
        lines = [
            f"{i + 1}. «{t.title}» ({format_duration_ru(t.duration_sec)}, seed={t.seed})"
            for i, t in enumerate(top)
        ]
        return f"Всего треков в галерее: {len(tracks)}. Последние:\n" + "\n".join(lines)

    async def _handle_transcribe_file(self, args: dict[str, Any]) -> str:
        raw_path = str(args.get("file_path") or "").strip()
        if not raw_path:
            return "Укажи путь к аудиофайлу для распознавания."
        p = Path(raw_path)
        if not p.is_file():
            return f"Файл не найден: {p}"
        eng_id = str(args.get("engine") or self.settings.speech_server.stt.engine)
        eng = self.stt_mgr.get(eng_id)
        res = await asyncio.to_thread(eng.transcribe_file, p, language=self.settings.app.language)
        txt = res.text or "(речь не распознана)"
        return f"Расшифровка ({eng.display_name}, {res.elapsed_sec:.1f}с): {txt}"

    async def execute_tool(self, tool_name: str, args: dict[str, Any] | None = None) -> str:
        name = tool_name.strip().lower()
        clean_args = dict(args or {})
        try:
            if name == "studio_create_music":
                return await self._handle_create_music(clean_args)
            if name == "studio_status":
                return await self._handle_status()
            if name == "studio_cancel_task":
                return await self._handle_cancel_task()
            if name == "studio_change_settings":
                return await self._handle_change_settings(clean_args)
            if name == "studio_free_vram":
                return await self._handle_free_vram()
            if name == "studio_open_folder":
                fid = str(clean_args.get("folder_id") or "music")
                detail = await self.open_folder_fn(fid)
                return self.templates.render("folder_or_cleanup_done", detail=detail)
            if name == "studio_clean_temp":
                res = await self.clean_temp_fn()
                return self.templates.render(
                    "folder_or_cleanup_done", detail=str(res.get("message") or "Очищено.")
                )
            if name == "studio_list_tracks":
                return await self._handle_list_tracks()
            if name == "studio_transcribe_file":
                return await self._handle_transcribe_file(clean_args)
            if name == "studio_open_chat":
                return await self._handle_open_chat(clean_args)
            if name == "studio_read_chat":
                return await self._handle_read_chat(clean_args)
            if name == "studio_send_chat":
                return await self._handle_send_chat(clean_args)
            if name == "studio_chat_digest":
                return await self._handle_chat_digest()
            if name == "studio_one_shot_digest":
                return await self._handle_one_shot_digest(clean_args)
            if name == "studio_create_chat_rule":
                return await self._handle_create_chat_rule(clean_args)
            if name == "studio_run_all_chat_rules":
                return await self._handle_run_all_chat_rules()
            if name == "studio_list_chat_rules":
                return await self._handle_list_chat_rules()
            if name == "studio_unload_model":
                return await self._handle_unload_model(clean_args)
            if name == "studio_screen_action":
                return await self._handle_screen_action(clean_args)
            return f"Неизвестная команда студии: {tool_name}"
        except Exception as exc:
            return f"Ошибка при выполнении команды студии ({name}): {exc}"

    async def _handle_open_chat(self, args: dict[str, Any]) -> str:
        if self.chats_service is None:
            return "Сервис веб-чатов не подключён."
        query = str(args.get("chat_query") or "").strip()
        chat = self.chats_service.registry.find_by_query(query)
        url = chat.url if chat else query
        res = await asyncio.to_thread(self.chats_service.launch_persistent_browser_login, url)
        return str(res.get("message") or f"Открыт веб-чат {url}.")

    async def _handle_read_chat(self, args: dict[str, Any]) -> str:
        if self.chats_service is None:
            return "Сервис веб-чатов не подключён."
        query = str(args.get("chat_query") or "").strip()
        chat = self.chats_service.registry.find_by_query(query)
        if not chat:
            names = ", ".join(c.name for c in self.chats_service.registry.list_chats())
            return f"Веб-чат «{query}» не найден. Доступные чаты: {names}."
        res = await self.chats_service.read_web_chat_via_mcp(chat, summarize=True)
        return str(res.get("summary") or f"Снимок чата «{chat.name}» получен.")

    async def _handle_send_chat(self, args: dict[str, Any]) -> str:
        if self.chats_service is None:
            return "Сервис веб-чатов не подключён."
        query = str(args.get("chat_query") or "").strip()
        chat = self.chats_service.registry.find_by_query(query)
        if not chat:
            names = ", ".join(c.name for c in self.chats_service.registry.list_chats())
            return f"Веб-чат «{query}» не найден. Доступные чаты: {names}."
        recipient = str(args.get("recipient") or "").strip()
        text = str(args.get("text") or "").strip()
        pending = await self.chats_service.queue_send_web_chat_message(
            chat=chat,
            recipient=recipient,
            text=text,
            source="assistant",
        )
        return pending.prompt_ru

    async def _handle_chat_digest(self) -> str:
        if self.chat_automations is None:
            return "Модуль автоматизации чатов не подключён."
        res = await self.chat_automations.run_daily_digest_all()
        if not res.get("ok"):
            return str(res.get("message") or "Нет правил выжимки.")
        events = self.chat_automations.get_state().get("events") or []
        if events:
            latest = events[0]
            return (
                f"📰 {latest.get('rule_name')} ({latest.get('chat_name')}):\n"
                f"{latest.get('summary')}"
            )
        return str(res.get("message") or "Дайджест выполнен.")

    def _resolve_chat_id(self, raw_messenger: str) -> str:
        val = (raw_messenger or "").strip().lower()
        if not val:
            return "telegram_web"
        if val in ("telegram_web", "max_web", "whatsapp_web", "vk_messenger", "discord_web"):
            return val
        if "max" in val or "макс" in val:
            return "max_web"
        if "whats" in val or "ватс" in val or "вотс" in val:
            return "whatsapp_web"
        if "vk" in val or "вк" in val:
            return "vk_messenger"
        if "disc" in val or "диск" in val:
            return "discord_web"
        return "telegram_web"

    async def _handle_one_shot_digest(self, args: dict[str, Any]) -> str:
        if self.chat_automations is None:
            return "Модуль чатов не подключён."
        dialog_name = str(args.get("dialog_name") or "").strip()
        if not dialog_name:
            return (
                "Укажи название чата или канала "
                "(например: «Сделай выжимку из Defold Chat за сегодня»)."
            )
        cid = self._resolve_chat_id(str(args.get("messenger") or ""))
        tw = str(args.get("time_window") or "today").strip().lower()
        date_from = str(args.get("date_from") or "").strip()
        date_to = str(args.get("date_to") or "").strip()
        custom_prompt = str(args.get("custom_prompt") or "").strip()
        style = str(args.get("style") or "").strip().lower()

        from aifriend.chats.automation import DEFAULT_SORT_PROMPT, ChatRule
        from aifriend.chats.presets import NARRATIVE_BRIEFING_PROMPT

        chosen_prompt = custom_prompt or (
            NARRATIVE_BRIEFING_PROMPT if style == "narrative" else DEFAULT_SORT_PROMPT
        )

        temp_id = f"_oneshot_{int(asyncio.get_running_loop().time() * 1000)}"
        temp_rule = ChatRule(
            id=temp_id,
            name=f"📰 Разовая выжимка: {dialog_name}",
            chat_id=cid,
            chat_ids=[cid],
            mode="digest",
            enabled=True,
            dialog_filter=dialog_name,
            time_window=tw,  # type: ignore[arg-type]
            date_from=date_from,
            date_to=date_to,
            action_notify_hud=False,
            action_ai_digest=True,
            sort_prompt=chosen_prompt,
        )
        self.chat_automations._rules.append(temp_rule)
        try:
            res = await self.chat_automations.run_rule(temp_id, force=True)
        finally:
            self.chat_automations._rules = [
                r for r in self.chat_automations._rules if r.id != temp_id
            ]
        if res.get("error"):
            return f"⚠️ {res['error']}"
        if not res.get("matched"):
            fallback_msg = f"В чате «{dialog_name}» сообщений за период не найдено."
            return str(res.get("message") or fallback_msg)
        return str(res.get("summary") or "Выжимка готова.")

    async def _handle_create_chat_rule(self, args: dict[str, Any]) -> str:
        if self.chat_automations is None:
            return "Модуль чатов не подключён."
        cid = self._resolve_chat_id(str(args.get("messenger") or ""))
        mode = str(args.get("mode") or "digest").strip().lower()
        if mode not in ("digest", "watch_person", "trigger"):
            mode = "digest"
        name = str(args.get("name") or "Новое правило чата").strip()
        raw_sort_prompt = str(args.get("sort_prompt") or "").strip()
        style = str(args.get("style") or "").strip().lower()
        if not raw_sort_prompt and style == "narrative":
            from aifriend.chats.presets import NARRATIVE_BRIEFING_PROMPT

            raw_sort_prompt = NARRATIVE_BRIEFING_PROMPT
        payload = {
            "name": name,
            "chat_id": cid,
            "chat_ids": [cid],
            "mode": mode,
            "enabled": True,
            "dialog_filter": str(args.get("dialog_filter") or "").strip(),
            "sender_filter": str(args.get("sender_filter") or "").strip(),
            "keywords": str(args.get("keywords") or "").strip(),
            "time_window": str(args.get("time_window") or "today").strip(),
            "date_from": str(args.get("date_from") or "").strip(),
            "date_to": str(args.get("date_to") or "").strip(),
            "daily_time": str(args.get("daily_time") or "").strip(),
            "interval_minutes": int(args.get("interval_minutes") or 0),
            "action_notify_hud": True,
            "action_ai_digest": mode == "digest",
            "sort_prompt": raw_sort_prompt,
        }
        created = self.chat_automations.upsert_rule(payload)
        details = [f"режим: {created.mode}", f"период: {created.time_window}"]
        if created.dialog_filter:
            details.append(f"чаты: «{created.dialog_filter}»")
        if created.sender_filter:
            details.append(f"от: «{created.sender_filter}»")
        if created.daily_time:
            details.append(f"время: {created.daily_time}")
        return (
            f"✅ Создал и сохранил правило «{created.name}» ({', '.join(details)}).\n"
            "Оно уже доступно во вкладке «💬 Чаты» — скажи «выполни все правила», если хочешь "
            "прогнать его прямо сейчас!"
        )

    async def _handle_run_all_chat_rules(self) -> str:
        if self.chat_automations is None:
            return "Модуль чатов не подключён."
        res = await self.chat_automations.run_rules_batch(only_enabled=True)
        if not res.get("ok"):
            return str(res.get("message") or "Нет правил для выполнения.")
        lines = [f"✅ {res.get('message')}"]
        for r in (res.get("results") or [])[:10]:
            st = "✅" if r.get("ok") else "❌"
            note = (
                r.get("error")
                or r.get("message")
                or ("сработало" if r.get("matched") else "без совпадений")
            )
            lines.append(f"• {st} {r.get('rule')}: {note}")
        return "\n".join(lines)

    async def _handle_list_chat_rules(self) -> str:
        if self.chat_automations is None:
            return "Модуль чатов не подключён."
        rules = self.chat_automations.get_state().get("rules") or []
        if not rules:
            return (
                "Правил чатов пока нет. Скажи, например: "
                "«Создай правило для чата Defold Chat — выжимка за сегодня»."
            )
        lines = [f"Правила чатов по порядку приоритета ({len(rules)} шт.):"]
        for i, r in enumerate(rules, start=1):
            st = "ВКЛ" if r.get("enabled") else "ВЫКЛ"
            dlg = r.get("dialog_filter") or "все чаты"
            tw = r.get("time_window")
            lines.append(f"#{i}. {r.get('name')} [{st}] · {r.get('mode')} · {dlg} ({tw})")
        return "\n".join(lines)

    async def _handle_unload_model(self, args: dict[str, Any]) -> str:
        mid = str(args.get("model_id") or "").strip().lower()
        if not mid or mid == "all":
            return await self._handle_free_vram()
        res = await self.memory_guardian.resolve(action="unload_model", targets=[mid])
        taken = ", ".join(res.get("actions_taken") or []) or f"модель {mid} не была загружена"
        free_mb = res["state"]["vram"]["free_mb"]
        return f"🧹 {taken}. Свободно ~{free_mb} МБ VRAM."

    async def _handle_screen_action(self, args: dict[str, Any]) -> str:
        if self.screen_action_fn is None:
            return "Модуль зрения экрана не подключён."
        mode = str(args.get("mode") or "ocr").strip().lower()
        prompt = str(args.get("prompt") or "").strip()
        res = await self.screen_action_fn(mode, prompt)
        if res.get("cancelled"):
            return "Выделение области экрана отменено."
        return str(res.get("text") or res.get("assistant_text") or "Готово!")
