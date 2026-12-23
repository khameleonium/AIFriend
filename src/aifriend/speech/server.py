"""Local OpenAI-compatible Speech Server (STT/TTS) + Voice Lab REST & Web UI."""

from __future__ import annotations

import asyncio
import base64
import json
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

import httpx
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from aifriend import __version__
from aifriend.assistant import (
    LLM_ENGINE_PRESETS,
    AssistantSession,
    AssistantTemplateStore,
    StudioOrchestrator,
    inspect_ollama_model_specs,
    list_personas,
)
from aifriend.chats import ChatAutomationEngine, ChatsService
from aifriend.config import Settings, load_settings
from aifriend.jarvis_bridge import WEB_SEARCH_ENGINES
from aifriend.music import (
    SUPPORTED_MUSIC_LANGUAGES,
    AceStepClient,
    MusicStyleStore,
    MusicTrackGallery,
    generate_song_lyrics_with_ollama,
    get_style_builder_catalog,
    humanize_acestep_progress,
    list_style_categories,
)
from aifriend.pc_control import (
    MCPToolHub,
    PCActionExecutor,
    PendingAction,
    PendingActionManager,
)
from aifriend.platform import detect_nvidia_gpu
from aifriend.portable import configure_portable_env
from aifriend.setup_center import SetupManager
from aifriend.speech.base import TTSRequest, float_audio_to_wav_bytes
from aifriend.speech.stt_engines import STTManager
from aifriend.speech.tts_engines import TTSManager
from aifriend.speech.voices import VoiceRegistry, persist_active_tts_choice
from aifriend.ui.hud_hub import HUDHub
from aifriend.ui.state_store import ActivityTracker, StudioStateStore
from aifriend.vision import (
    analyze_region_image,
    capture_screen,
    capture_screen_region_interactive,
    resolve_vision_model,
)
from aifriend.vision.screen import inspect_ollama_vision_models
from aifriend.vram import MemoryGuardian, OllamaVRAMManager, VRAMProfile

_VOICE_LAB_HTML = Path(__file__).resolve().parents[1] / "voice_lab" / "static" / "index.html"
_HUD_HTML = Path(__file__).resolve().parents[1] / "ui" / "static" / "hud.html"


class OpenAISpeechPayload(BaseModel):
    model: str | None = None
    input: str = Field(..., min_length=1)
    voice: str = "default"
    response_format: str = "wav"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


class VoiceLabSynthesizePayload(BaseModel):
    text: str = Field(..., min_length=1)
    engine: str | None = None
    voice_id: str = "default"
    language: str = "ru"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    instructions: str = ""
    auto_unload_llm: bool = True


class ActiveVoicePayload(BaseModel):
    engine: str
    voice_id: str = "default"


class VoiceUpdatePayload(BaseModel):
    name: str | None = None
    transcript: str | None = None
    instructions: str | None = None
    language: str | None = None


class VRAMProfilePayload(BaseModel):
    profile: Literal["live_dialogue", "voice_lab"]


class MusicLyricsPayload(BaseModel):
    idea: str = Field(..., min_length=1)
    language: str = "auto"
    style: str = ""


class MusicGeneratePayload(BaseModel):
    title: str = ""
    prompt: str = Field(..., min_length=1)
    lyrics: str = ""
    language: str = "auto"
    duration_sec: float = Field(default=205.0, ge=10.0, le=600.0)
    bpm: int | None = Field(default=None, ge=30, le=300)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    key_scale: str = ""
    time_signature: str = ""
    shift: float = Field(default=3.0, ge=1.0, le=5.0)
    infer_method: Literal["ode", "sde"] = "ode"
    thinking: bool = True
    use_cot_caption: bool = False
    inference_steps: int = Field(default=8, ge=4, le=64)
    guidance_scale: float = Field(default=7.0, ge=1.0, le=15.0)
    batch_size: int = Field(default=1, ge=1, le=2)
    stream_count: int = Field(default=1, ge=1, le=100)
    lm_temperature: float = Field(default=0.85, ge=0.1, le=2.0)
    lm_cfg_scale: float = Field(default=2.0, ge=1.0, le=5.0)
    audio_format: Literal["mp3", "wav", "flac"] = "mp3"
    task_type: Literal["text2music", "repaint", "cover", "cover-nofsq"] = "text2music"
    src_track_id: str = ""
    ref_track_id: str = ""
    repainting_start: float | None = None
    repainting_end: float | None = None
    repaint_mode: Literal["conservative", "balanced", "aggressive"] = "balanced"
    repaint_strength: float = Field(default=0.5, ge=0.0, le=1.0)
    repaint_wav_crossfade_sec: float = Field(default=0.25, ge=0.0, le=5.0)
    repaint_latent_crossfade_frames: int = Field(default=10, ge=0, le=100)
    audio_cover_strength: float = Field(default=0.8, ge=0.0, le=1.0)
    cover_noise_strength: float = Field(default=0.2, ge=0.0, le=1.0)
    auto_unload_vram: bool = True


class StudioPresetPayload(BaseModel):
    name: str = Field(..., min_length=1)
    kind: Literal["voice", "music"]
    config: dict[str, Any]


class TrackFavoritePayload(BaseModel):
    favorite: bool | None = None


class ExportConfigPayload(BaseModel):
    export_dir: str = Field(..., min_length=1)


class ExportActionPayload(BaseModel):
    export_dir: str | None = None


class TrackBulkActionPayload(BaseModel):
    track_ids: list[str] = Field(..., min_length=1)
    favorite: bool | None = None
    export_dir: str | None = None


class MusicStyleUpsertPayload(BaseModel):
    name: str = Field(..., min_length=1)
    category: str = "fusion"
    description: str = ""
    prompt: str = Field(..., min_length=1)
    recommended_language: str = "auto"
    bpm: int = Field(default=120, ge=30, le=300)
    duration_sec: int = Field(default=205, ge=10, le=240)
    inference_steps: int = Field(default=10, ge=4, le=50)
    guidance_scale: float = Field(default=8.0, ge=1.0, le=15.0)
    thinking: bool = True
    tags: list[str] = Field(default_factory=list)
    sample_idea: str = ""
    sample_title: str = ""
    sample_lyrics: str = ""


class SetupInstallPayload(BaseModel):
    component_id: str = Field(..., min_length=1)


class SetupInstallAllPayload(BaseModel):
    include_optional: bool = True


class AssistantChatPayload(BaseModel):
    text: str = Field(..., min_length=1)
    web_mode: Literal["auto", "always", "off"] = "auto"
    speak: bool = True
    speak_target: Literal["browser", "server", "none"] = "browser"
    model: str | None = None
    sequential_mode: bool = False


class VRAMPretlightPayload(BaseModel):
    task_kind: Literal[
        "assistant_chat",
        "live_voice",
        "music_generate",
        "music_lyrics",
        "tts_synthesize",
    ]
    tts_engine: str = ""
    speak: bool = False
    model_label: str = ""


class VRAMResolvePayload(BaseModel):
    action: str = Field(..., min_length=1)
    targets: list[str] = Field(default_factory=list)
    pid: int | None = None


class AssistantVoiceStartPayload(BaseModel):
    require_wake_word: bool = False
    web_mode: Literal["auto", "always", "off"] = "auto"
    speak_replies: bool = True
    input_device: int | None = None
    output_device: int | None = None


class AssistantSettingsPayload(BaseModel):
    tts_engine: str | None = None
    voice_id: str | None = None
    speech_speed: float | None = Field(default=None, ge=0.7, le=1.4)
    voice_instructions: str | None = None
    persona_id: str | None = None
    gender: Literal["auto", "male", "female"] | None = None
    verbosity: Literal["short", "medium", "detailed"] | None = None
    temperature: float | None = Field(default=None, ge=0.1, le=1.5)
    model: str | None = None
    user_name: str | None = None
    custom_instructions: str | None = None
    wake_words: list[str] | None = None
    followup_window_sec: float | None = Field(default=None, ge=3.0, le=60.0)
    web_mode: Literal["auto", "always", "off"] | None = None
    web_search_engine: str | None = None
    require_wake_word: bool | None = None
    speak_replies: bool | None = None
    prefetch_pipeline: bool | None = None
    thinking_cue: Literal["none", "chime", "filler"] | None = None
    pc_control_enabled: bool | None = None
    confirm_pc_actions: bool | None = None


class VisionScreenPayload(BaseModel):
    prompt: str = "Опиши кратко, что сейчас на моём экране, и чем ты можешь помочь."
    speak: bool = True
    speak_target: Literal["browser", "server", "none"] = "browser"
    model: str | None = None
    max_side: int = Field(default=1280, ge=480, le=1920)


class VisionRegionPayload(BaseModel):
    mode: Literal["ocr", "translate", "describe"] = "ocr"
    target_lang: str = "русский"
    copy_to_clipboard: bool = True


class PCActionPayload(BaseModel):
    tool_name: str = Field(..., min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    bypass_confirmation: bool = False


class MCPToolCallPayload(BaseModel):
    tool_name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    bypass_confirmation: bool = False


class OllamaPullPayload(BaseModel):
    model: str = Field(..., min_length=1)


class MusicModelSelectPayload(BaseModel):
    model: str = Field(..., min_length=1)
    restart_server: bool = False


class OpenFolderPayload(BaseModel):
    folder_id: str = Field(..., min_length=1)


class AssistantTemplatesPayload(BaseModel):
    templates: dict[str, str] = Field(default_factory=dict)


class AssistantTemplateResetPayload(BaseModel):
    template_id: str | None = None


class WebChatCreatePayload(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    url: str = Field(..., min_length=3, max_length=500)
    notes: str = ""


class WebChatSendPayload(BaseModel):
    recipient: str = ""
    text: str = Field(..., min_length=1, max_length=2000)


class TelegramChannelPayload(BaseModel):
    bot_token: str = Field(..., min_length=10)
    allowed_chat_ids: list[str] | None = None


class ChatRulePayload(BaseModel):
    id: str | None = None
    name: str = Field(..., min_length=1, max_length=120)
    chat_id: str = ""
    chat_ids: list[str] = Field(default_factory=list)
    mode: Literal["digest", "watch_person", "trigger"] = "digest"
    enabled: bool = True
    dialog_filter: str = ""
    sender_filter: str = ""
    keywords: list[str] | str = Field(default_factory=list)
    use_regex: bool = False
    match_logic: Literal["and", "or"] = "and"
    interval_minutes: int = Field(default=30, ge=0, le=1440)
    daily_time: str = ""
    time_window: Literal[
        "since_last", "today", "date_range", "24h", "3d", "7d", "last_100", "all"
    ] = "today"
    date_from: str = ""
    date_to: str = ""
    action_notify_hud: bool = True
    action_ai_digest: bool = True
    sort_prompt: str = ""
    action_shell_cmd: str = ""
    action_reply_text: str = ""
    require_confirm: bool = True


class ChatRulesReorderPayload(BaseModel):
    rule_ids: list[str] = Field(default_factory=list)


class ChatRulesBulkPayload(BaseModel):
    action: Literal["enable", "disable", "delete", "move_top", "move_bottom"]
    rule_ids: list[str] = Field(default_factory=list)


class ChatRulesBatchRunPayload(BaseModel):
    rule_ids: list[str] | None = None
    only_enabled: bool = True


class ChatDiscoverPayload(BaseModel):
    chat_ids: list[str] = Field(default_factory=list)


class ChatParticipantsDiscoverPayload(BaseModel):
    chat_id: str
    dialog_name: str = ""


class ChatBrowserModePayload(BaseModel):
    show_browser: bool = False


class LLMEnginePayload(BaseModel):
    num_ctx: int | None = Field(default=None, ge=1024, le=131072)
    num_gpu: int | None = Field(default=None, ge=-1, le=256)
    num_predict: int | None = Field(default=None, ge=0, le=16384)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.05, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=200)
    repeat_penalty: float | None = Field(default=None, ge=0.8, le=2.0)
    seed: int | None = None
    clear_seed: bool = False
    keep_alive: str | None = None
    think: bool | None = None
    max_history: int | None = Field(default=None, ge=4, le=100)
    persist_history: bool | None = None
    model: str | None = None


class MemoryFactCreatePayload(BaseModel):
    text: str
    category: Literal["profile", "preference", "project", "note"] = "note"


class MemoryFactUpdatePayload(BaseModel):
    text: str | None = None
    category: Literal["profile", "preference", "project", "note"] | None = None
    enabled: bool | None = None


class ChatSchedulerPayload(BaseModel):
    enabled: bool | None = None
    quiet_start: str | None = None
    quiet_end: str | None = None
    respect_quiet_hours: bool | None = None


class ChatRuleRunPayload(BaseModel):
    sample_text: str | None = None
    force: bool = True


def humanize_server_error(exc: BaseException, context: str = "") -> str:
    """Turn raw Python/CUDA/HTTP tracebacks into clear Russian explanations with hints."""
    raw = str(exc).strip() or type(exc).__name__
    low = raw.lower()
    prefix = f"{context}: " if context else ""

    if isinstance(exc, (asyncio.CancelledError, InterruptedError)):
        return f"⏹ {prefix}Операция остановлена пользователем."
    if "out of memory" in low or "cuda oom" in low:
        return (
            f"{prefix}Не хватило видеопамяти (CUDA Out of Memory). "
            "Нажми на индикатор GPU вверху и выгрузи неиспользуемые модели "
            "(например, Ollama или ACE-Step), затем попробуй снова."
        )
    if "device-side assert" in low or "cuda error" in low:
        return (
            f"{prefix}Ошибка GPU (CUDA): {raw[:180]}. "
            "Попробуй выгрузить эту модель в диспетчере VRAM и запустить снова."
        )
    if (
        isinstance(exc, ConnectionError)
        or "connection refused" in low
        or "connecterror" in low
        or "all connection attempts failed" in low
    ):
        return (
            f"{prefix}Не удалось подключиться к локальному сервису ({raw[:120]}). "
            "Проверь во вкладке «🛠️ Мастер настройки», запущены ли Ollama / ACE-Step."
        )
    if "timeout" in low or "timed out" in low:
        return (
            f"{prefix}Превышено время ожидания ответа ({raw[:120]}). "
            "Возможно, модель ещё загружается с диска или перегружена — повтори запрос."
        )
    if "offline mode" in low or "huggingface" in low and "cannot reach" in low:
        return (
            f"{prefix}Нет доступа к Hugging Face для загрузки файлов модели. "
            "Проверь интернет/VPN или установи модель во вкладке «🛠️ Мастер настройки»."
        )
    return f"{prefix}{raw}"


def create_speech_app(settings: Settings | None = None) -> FastAPI:
    """Create the FastAPI application serving OpenAI-compatible STT/TTS and Voice Lab UI."""
    from aifriend.audio.duplex import list_audio_devices
    from aifriend.audio.voice_loop import VoiceAssistantLoop, VoiceEvent

    cfg = settings or load_settings()
    server_started_at = time.time()
    _watched_music_code = [
        Path(__file__).resolve(),
        Path(__file__).resolve().parents[1] / "music" / "client.py",
        Path(__file__).resolve().parents[1] / "music" / "styles.py",
    ]
    paths = configure_portable_env(cfg)

    stt_mgr = STTManager(cfg)
    tts_mgr = TTSManager(cfg)
    voices = VoiceRegistry(paths["voices_dir"])
    vram_mgr = OllamaVRAMManager(base_url=cfg.ollama.base_url)
    hud_hub = HUDHub()
    data_dir = cfg.resolve_path(cfg.app.data_dir)
    music_dir = data_dir / "music"
    music_gallery = MusicTrackGallery(music_dir)
    style_store = MusicStyleStore(data_dir)
    music_client = AceStepClient(cfg)
    memory_guardian = MemoryGuardian(
        vram_mgr=vram_mgr,
        music_client=music_client,
        tts_mgr=tts_mgr,
        stt_mgr=stt_mgr,
    )
    setup_mgr = SetupManager(cfg)
    setup_errors: dict[str, dict[str, Any]] = {}

    async def _on_pending_action_change(act: PendingAction) -> None:
        hud_hub.pending_actions = [
            a.to_dict() for a in pending_actions_mgr.list_actions(only_pending=True)
        ]
        await hud_hub.broadcast_json(
            {
                "type": "pending_action",
                "action": act.to_dict(),
                "pending_actions": hud_hub.pending_actions,
            }
        )

    pending_actions_mgr = PendingActionManager(on_change=_on_pending_action_change)
    mcp_hub = MCPToolHub(cfg)
    pc_executor = PCActionExecutor(
        cfg, confirmations=pending_actions_mgr, mcp_hub=mcp_hub
    )
    assistant_session = AssistantSession(cfg, pc_executor=pc_executor)
    voice_runtime: dict[str, Any] = {
        "loop": None,
        "task": None,
        "require_wake_word": False,
        "web_mode": "auto",
        "speak_replies": True,
        "prefetch_pipeline": True,
        "thinking_cue": "none",
        "speech_speed": 1.0,
        "voice_instructions": "",
        "input_device": None,
        "output_device": None,
    }
    activity = ActivityTracker()
    studio_store = StudioStateStore(data_dir)
    _saved_templates = studio_store.get_state().get("assistant_templates")
    template_store = AssistantTemplateStore(
        _saved_templates if isinstance(_saved_templates, dict) else None
    )
    _saved_music_model = studio_store.get_state().get("music_active_model")
    if isinstance(_saved_music_model, str) and _saved_music_model.strip():
        music_client.config_path = _saved_music_model.strip()
    _saved_show_browser = studio_store.get_state().get("chats_show_browser")
    if isinstance(_saved_show_browser, bool):
        cfg.mcp.browser_chats.headless = not _saved_show_browser
    _saved_llm_opts = studio_store.get_state().get("llm_options")
    if isinstance(_saved_llm_opts, dict):
        assistant_session.apply_llm_options(_saved_llm_opts)
    assistant_session.restore_persisted_history()
    # Restore persisted Live Assistant settings if saved earlier
    _saved_live = studio_store.get_state().get("live_assistant")
    if isinstance(_saved_live, dict):
        if _saved_live.get("persona_id"):
            assistant_session.persona_id = str(_saved_live["persona_id"])
        if _saved_live.get("gender") in {"auto", "male", "female"}:
            assistant_session.gender = str(_saved_live["gender"])
        if _saved_live.get("verbosity") in {"short", "medium", "detailed"}:
            assistant_session.verbosity = str(_saved_live["verbosity"])
        if isinstance(_saved_live.get("temperature"), (int, float)):
            assistant_session.temperature = float(_saved_live["temperature"])
        if _saved_live.get("model"):
            assistant_session.model = str(_saved_live["model"])
        if _saved_live.get("user_name") is not None:
            assistant_session.user_name = str(_saved_live["user_name"])
        if _saved_live.get("custom_instructions") is not None:
            assistant_session.custom_instructions = str(_saved_live["custom_instructions"])
        if isinstance(_saved_live.get("speech_speed"), (int, float)):
            voice_runtime["speech_speed"] = float(_saved_live["speech_speed"])
        if _saved_live.get("voice_instructions") is not None:
            voice_runtime["voice_instructions"] = str(_saved_live["voice_instructions"])
        if _saved_live.get("tts_engine") in tts_mgr.engines:
            cfg.speech_server.tts.engine = str(_saved_live["tts_engine"])  # type: ignore[assignment]
        if _saved_live.get("voice_id"):
            cfg.speech_server.tts.default_voice_preset = str(_saved_live["voice_id"])
        if isinstance(_saved_live.get("wake_words"), list) and _saved_live["wake_words"]:
            cfg.audio.wake_words = [
                str(w).strip() for w in _saved_live["wake_words"] if str(w).strip()
            ]
        if isinstance(_saved_live.get("followup_window_sec"), (int, float)):
            cfg.audio.followup_window_sec = float(_saved_live["followup_window_sec"])
        if isinstance(_saved_live.get("prefetch_pipeline"), bool):
            voice_runtime["prefetch_pipeline"] = _saved_live["prefetch_pipeline"]
        if _saved_live.get("thinking_cue") in {"none", "chime", "filler"}:
            voice_runtime["thinking_cue"] = str(_saved_live["thinking_cue"])
        if _saved_live.get("web_search_engine"):
            assistant_session.web_search_engine = str(_saved_live["web_search_engine"])
        if isinstance(_saved_live.get("pc_control_enabled"), bool):
            assistant_session.pc_control_enabled = _saved_live["pc_control_enabled"]
        if isinstance(_saved_live.get("confirm_pc_actions"), bool):
            pc_executor.confirm_actions = _saved_live["confirm_pc_actions"]
    bg_tasks: set[asyncio.Task[Any]] = set()

    app = FastAPI(title="AIFriend v2 Audio Studio & Speech Server", version=__version__)
    app.state.settings = cfg
    app.state.stt_mgr = stt_mgr
    app.state.tts_mgr = tts_mgr
    app.state.voices = voices
    app.state.vram_mgr = vram_mgr
    app.state.hud_hub = hud_hub
    app.state.music_gallery = music_gallery
    app.state.style_store = style_store
    app.state.music_client = music_client
    app.state.activity = activity
    app.state.studio_store = studio_store
    app.state.pc_executor = pc_executor
    app.state.pending_actions = pending_actions_mgr
    app.state.mcp_hub = mcp_hub

    @app.exception_handler(Exception)
    async def _global_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": humanize_server_error(exc, "Внутренняя ошибка сервера")},
        )

    @app.get("/", response_class=HTMLResponse)
    async def voice_lab_ui() -> HTMLResponse:
        if not _VOICE_LAB_HTML.exists():
            return HTMLResponse("<h1>Voice Lab UI not found</h1>", status_code=404)
        return HTMLResponse(_VOICE_LAB_HTML.read_text(encoding="utf-8"))

    @app.get("/hud", response_class=HTMLResponse)
    async def live_hud_ui() -> HTMLResponse:
        if not _HUD_HTML.exists():
            return HTMLResponse("<h1>Live HUD UI not found</h1>", status_code=404)
        return HTMLResponse(_HUD_HTML.read_text(encoding="utf-8"))

    @app.websocket("/ws/hud")
    async def hud_websocket(ws: WebSocket) -> None:
        await hud_hub.connect(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            hud_hub.disconnect(ws)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        gpu = detect_nvidia_gpu()
        ollama_ok = await vram_mgr.is_running()
        loaded_models = await vram_mgr.list_loaded_models() if ollama_ok else []
        return {
            "version": __version__,
            "gpu": asdict(gpu) if gpu else None,
            "ollama_running": ollama_ok,
            "ollama_loaded_models": loaded_models,
            "vram_profile": vram_mgr.active_profile,
            "active_stt": cfg.speech_server.stt.engine,
            "active_tts": cfg.speech_server.tts.engine,
            "active_voice": cfg.speech_server.tts.default_voice_preset,
            "voices_dir": str(paths["voices_dir"]),
        }

    @app.get("/api/engines")
    async def list_engines() -> dict[str, Any]:
        return {
            "stt": [asdict(info) for info in stt_mgr.list_infos()],
            "tts": [asdict(info) for info in tts_mgr.list_infos()],
        }

    @app.get("/api/voices")
    async def list_voices() -> dict[str, Any]:
        return {"voices": [v.to_dict() for v in voices.list_voices()]}

    @app.get("/api/voices/{voice_id}/audio")
    async def get_voice_audio(voice_id: str) -> Response:
        preset = voices.get_voice(voice_id)
        if preset is None:
            raise HTTPException(status_code=404, detail=f"Голос '{voice_id}' не найден.")
        audio_path = Path(preset.audio_path)
        if not audio_path.is_file():
            raise HTTPException(status_code=404, detail="Аудиофайл образца голоса не найден.")
        ext_map = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
        }
        media_type = ext_map.get(audio_path.suffix.lower(), "audio/wav")
        return Response(content=audio_path.read_bytes(), media_type=media_type)

    async def _auto_transcribe_voice_file(audio_path: Path, language: str = "ru") -> str:
        for cand_id in ("gigaam_v3", "faster_whisper"):
            eng = stt_mgr.engines.get(cand_id)
            if eng is None:
                continue
            try:
                if not eng.info().installed:
                    continue
                res = await asyncio.to_thread(eng.transcribe_file, audio_path, language=language)
                txt = (res.text or "").strip()
                if txt:
                    return txt
            except Exception:
                continue
        return ""

    @app.post("/api/voices")
    async def upload_voice(
        name: Annotated[str, Form(...)],
        file: Annotated[UploadFile, File(...)],
        transcript: Annotated[str, Form()] = "",
        preferred_engine: Annotated[str, Form()] = "",
        instructions: Annotated[str, Form()] = "",
        language: Annotated[str, Form()] = "ru",
    ) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Пустой аудиофайл.")
        preset = voices.save_voice(
            name=name,
            audio_bytes=raw,
            filename=file.filename or "sample.wav",
            transcript=transcript,
            preferred_engine=preferred_engine,
            instructions=instructions,
            language=language,
        )
        # If user uploaded a file without transcript, auto-transcribe for high-quality ICL cloning
        if not preset.transcript.strip():
            auto_txt = await _auto_transcribe_voice_file(Path(preset.audio_path), language=language)
            if auto_txt:
                updated = voices.update_voice(preset.id, transcript=auto_txt)
                if updated is not None:
                    preset = updated
        return {"voice": preset.to_dict()}

    @app.put("/api/voices/{voice_id}")
    async def update_voice(voice_id: str, payload: VoiceUpdatePayload) -> dict[str, Any]:
        updated = voices.update_voice(
            voice_id,
            name=payload.name,
            transcript=payload.transcript,
            instructions=payload.instructions,
            language=payload.language,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Голос '{voice_id}' не найден.")
        return {"voice": updated.to_dict()}

    @app.post("/api/voices/{voice_id}/transcribe")
    async def transcribe_saved_voice(voice_id: str) -> dict[str, Any]:
        preset = voices.get_voice(voice_id)
        if preset is None:
            raise HTTPException(status_code=404, detail=f"Голос '{voice_id}' не найден.")
        audio_path = Path(preset.audio_path)
        if not audio_path.is_file():
            raise HTTPException(status_code=404, detail="Аудиофайл образца голоса не найден.")
        txt = await _auto_transcribe_voice_file(audio_path, language=preset.language or "ru")
        if not txt:
            raise HTTPException(
                status_code=503,
                detail="Не удалось расшифровать запись (проверь GigaAM v3 / Faster-Whisper).",
            )
        updated = voices.update_voice(voice_id, transcript=txt) or preset
        return {"voice": updated.to_dict(), "transcript": txt}

    @app.delete("/api/voices/{voice_id}")
    async def delete_voice(voice_id: str) -> dict[str, Any]:
        if not voices.delete_voice(voice_id):
            raise HTTPException(status_code=404, detail=f"Голос '{voice_id}' не найден.")
        return {"deleted": voice_id}

    @app.post("/api/vram/profile")
    async def set_vram_profile(payload: VRAMProfilePayload) -> dict[str, Any]:
        profile: VRAMProfile = payload.profile
        if profile == "live_dialogue":
            tts_mgr.unload_all()
        unloaded = await vram_mgr.switch_profile(profile)
        return {"profile": vram_mgr.active_profile, "unloaded_ollama_models": unloaded}

    @app.get("/api/vram/inspect")
    async def vram_inspect() -> dict[str, Any]:
        return await memory_guardian.inspect()

    @app.post("/api/vram/preflight")
    async def vram_preflight(payload: VRAMPretlightPayload) -> dict[str, Any]:
        return await memory_guardian.preflight(
            task_kind=payload.task_kind,
            tts_engine=payload.tts_engine or cfg.speech_server.tts.engine,
            speak=payload.speak,
            model_label=payload.model_label,
        )

    @app.post("/api/vram/resolve")
    async def vram_resolve(payload: VRAMResolvePayload) -> dict[str, Any]:
        try:
            return await memory_guardian.resolve(
                action=payload.action,
                targets=payload.targets or None,
                pid=payload.pid,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/config/active-voice")
    async def set_active_voice(payload: ActiveVoicePayload) -> dict[str, Any]:
        if payload.engine not in tts_mgr.engines:
            raise HTTPException(status_code=400, detail=f"Неизвестный движок TTS: {payload.engine}")
        saved_path = persist_active_tts_choice(
            cfg,
            engine=payload.engine,
            voice_preset=payload.voice_id,
        )
        return {
            "active_tts": cfg.speech_server.tts.engine,
            "active_voice": cfg.speech_server.tts.default_voice_preset,
            "saved_to": str(saved_path),
        }

    async def _run_tts(
        *,
        text: str,
        engine_id: str | None,
        voice_id: str,
        language: str,
        speed: float,
        instructions: str,
        auto_unload_llm: bool,
    ) -> Response:
        try:
            eng = tts_mgr.get(engine_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        info = eng.info()
        if not info.installed:
            raise HTTPException(
                status_code=503,
                detail=f"Движок '{info.name}' не установлен/не запущен. {info.install_hint}",
            )

        if auto_unload_llm and info.requires_llm_unload and cfg.vram.unload_llm_for_voice_lab:
            await vram_mgr.switch_profile("voice_lab")

        preset = voices.get_voice(voice_id)
        ref_audio = Path(preset.audio_path) if preset else None
        ref_text = preset.transcript if preset else None
        eff_instructions = instructions or (preset.instructions if preset else "")

        req = TTSRequest(
            text=text,
            engine=info.id,
            voice=voice_id,
            language=language,
            speed=speed,
            reference_audio=ref_audio,
            reference_text=ref_text,
            instructions=eff_instructions,
        )
        act = activity.start(
            kind="tts",
            title=f"Озвучка ({info.id} / {voice_id})",
            detail=f"Синтез речи: «{text[:45]}...»",
        )
        req_cancel = getattr(eng, "request_cancel", None)
        if callable(req_cancel):
            activity.register_cancel_hook(act.id, req_cancel)
        try:
            result = await asyncio.to_thread(eng.synthesize, req)
            activity.succeed(
                act.id,
                detail=f"Готово: {result.duration_sec}с аудио за {result.elapsed_sec}с",
            )
        except (asyncio.CancelledError, InterruptedError):
            await activity.cancel(act.id, reason="Синтез речи остановлен пользователем")
            return JSONResponse(
                status_code=499,
                content={"detail": "⏹ Синтез речи остановлен пользователем.", "cancelled": True},
            )
        except Exception as exc:
            msg = humanize_server_error(exc, f"Ошибка синтеза ({info.id})")
            activity.fail(act.id, error=msg)
            raise HTTPException(status_code=500, detail=msg) from exc

        if ref_audio and ref_audio.exists() and (ref_text or "").strip():
            clone_mode = "ICL (с расшифровкой)"
        elif ref_audio and ref_audio.exists():
            clone_mode = "x-vector (без расшифровки)"
        else:
            clone_mode = "встроенный"
        return Response(
            content=result.wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Engine": result.engine,
                "X-Voice": quote(result.voice, safe=""),
                "X-Clone-Mode": quote(clone_mode, safe=""),
                "X-Sample-Rate": str(result.sample_rate),
                "X-Duration-Sec": str(result.duration_sec),
                "X-Elapsed-Sec": str(result.elapsed_sec),
                "X-RTF": f"{result.rtf:.3f}",
            },
        )

    @app.post("/api/synthesize")
    async def synthesize_voice_lab(payload: VoiceLabSynthesizePayload) -> Response:
        return await _run_tts(
            text=payload.text,
            engine_id=payload.engine,
            voice_id=payload.voice_id,
            language=payload.language,
            speed=payload.speed,
            instructions=payload.instructions,
            auto_unload_llm=payload.auto_unload_llm,
        )

    @app.post("/v1/audio/speech")
    async def openai_audio_speech(payload: OpenAISpeechPayload) -> Response:
        """OpenAI-compatible TTS endpoint consumed by OpenJarvis and external clients."""
        engine_id = payload.model if payload.model in tts_mgr.engines else None
        return await _run_tts(
            text=payload.input,
            engine_id=engine_id,
            voice_id=payload.voice,
            language=cfg.app.language,
            speed=payload.speed,
            instructions="",
            auto_unload_llm=False,
        )

    async def _run_stt(
        file: UploadFile,
        engine_id: str | None,
        language: str,
        *,
        whisper_model: str | None = None,
        task: str = "transcribe",
        beam_size: int = 5,
        vad_filter: bool = True,
        initial_prompt: str = "",
    ) -> dict[str, Any]:
        try:
            eng = stt_mgr.get(engine_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        info = eng.info()
        if not info.installed:
            raise HTTPException(
                status_code=503,
                detail=f"STT-движок '{info.name}' не установлен. {info.install_hint}",
            )

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Пустой аудиофайл.")

        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)

        is_cold = not (callable(getattr(eng, "is_loaded", None)) and eng.is_loaded())
        cold_note = (
            " (первый запуск: скачивание/загрузка модели может занять 1–3 мин)"
            if is_cold and info.id == "faster_whisper"
            else ""
        )
        act = activity.start(
            kind="stt",
            title=f"Распознавание речи ({info.id})",
            detail=f"Обработка {file.filename or 'audio.wav'}{cold_note}...",
        )
        try:
            if info.id == "faster_whisper":
                res = await asyncio.to_thread(
                    eng.transcribe_file,
                    tmp_path,
                    language=language,
                    model_size=whisper_model or None,
                    task=task,
                    beam_size=beam_size,
                    vad_filter=vad_filter,
                    initial_prompt=initial_prompt,
                )
            else:
                res = await asyncio.to_thread(eng.transcribe_file, tmp_path, language=language)
            activity.succeed(act.id, detail=f"Распознано за {res.elapsed_sec}с: {res.text[:50]}")
        except (asyncio.CancelledError, InterruptedError):
            await activity.cancel(act.id, reason="Распознавание остановлено пользователем")
            return {
                "text": "",
                "language": language,
                "elapsed_sec": 0.0,
                "engine": info.id,
                "cancelled": True,
            }
        except Exception as exc:
            msg = humanize_server_error(exc, f"Ошибка STT ({info.id})")
            activity.fail(act.id, error=msg)
            raise HTTPException(status_code=500, detail=msg) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        return {
            "text": res.text,
            "language": res.language,
            "elapsed_sec": res.elapsed_sec,
            "engine": res.engine,
        }

    @app.post("/api/transcribe")
    async def transcribe_voice_lab(
        file: Annotated[UploadFile, File(...)],
        engine: Annotated[str | None, Form()] = None,
        language: Annotated[str, Form()] = "ru",
        whisper_model: Annotated[str | None, Form()] = None,
        task: Annotated[str, Form()] = "transcribe",
        beam_size: Annotated[int, Form()] = 5,
        vad_filter: Annotated[bool, Form()] = True,
        initial_prompt: Annotated[str, Form()] = "",
    ) -> dict[str, Any]:
        return await _run_stt(
            file,
            engine,
            language,
            whisper_model=whisper_model,
            task=task,
            beam_size=beam_size,
            vad_filter=vad_filter,
            initial_prompt=initial_prompt,
        )

    @app.post("/v1/audio/transcriptions")
    async def openai_audio_transcriptions(
        file: Annotated[UploadFile, File(...)],
        model: Annotated[str | None, Form()] = None,
        language: Annotated[str, Form()] = "ru",
    ) -> dict[str, Any]:
        """OpenAI-compatible STT endpoint."""
        engine_id = model if model in stt_mgr.engines else None
        return await _run_stt(file, engine_id, language)

    # ------------------------------------------------------------------
    # Global Activity, Persistent UI State, and Named Presets
    # ------------------------------------------------------------------
    @app.get("/api/activity")
    async def get_activity() -> dict[str, Any]:
        gpu = detect_nvidia_gpu()
        ollama_ok = await vram_mgr.is_running()
        ollama_ps: list[dict[str, Any]] = []
        if ollama_ok:
            try:
                async with httpx.AsyncClient(timeout=1.5) as _c:
                    _r = await _c.get(f"{vram_mgr.base_url}/api/ps")
                    if _r.status_code == 200:
                        ollama_ps = list(_r.json().get("models", []))
            except Exception:
                ollama_ps = []
        loaded = [str(m.get("name", "")) for m in ollama_ps if m.get("name")]
        ace_running = await music_client.is_running()

        # Lightweight live model_slots for System Tray dynamic submenu (0 extra GPU overhead)
        model_slots: list[dict[str, Any]] = []
        for om in ollama_ps:
            m_name = str(om.get("name") or "").strip()
            if not m_name:
                continue
            m_mb = int(om.get("size_vram", 0) or 0) // (1024 * 1024)
            model_slots.append(
                {
                    "id": f"ollama:{m_name}",
                    "label": f"🧠 Ollama: {m_name}",
                    "loaded": True,
                    "vram_mb": m_mb,
                }
            )
        if ace_running:
            model_slots.append(
                {
                    "id": "acestep",
                    "label": "🎵 ACE-Step 1.5 (Музыка)",
                    "loaded": True,
                    "vram_mb": 4200,
                }
            )
        for eid, lbl, est_mb, mgr in (
            ("qwen3_tts", "🧬 Qwen3-TTS (Голос)", 2100, tts_mgr),
            ("silero_v5", "🗣️ Silero TTS v5 (CPU)", 0, tts_mgr),
            ("faster_whisper", "🎧 Faster-Whisper (STT)", 1600, stt_mgr),
            ("gigaam_v3", "🎧 GigaAM v3 (STT CPU)", 0, stt_mgr),
        ):
            eng = mgr.engines.get(eid)
            is_l = bool(
                eng is not None
                and (
                    (callable(getattr(eng, "is_loaded", None)) and eng.is_loaded())
                    or getattr(eng, "_model", None) is not None
                )
            )
            model_slots.append(
                {
                    "id": eid,
                    "label": lbl,
                    "loaded": is_l,
                    "vram_mb": est_mb if is_l else 0,
                }
            )

        return {
            "active": activity.active_items(),
            "recent": activity.list_items()[:10],
            "gpu": asdict(gpu) if gpu else None,
            "ollama_running": ollama_ok,
            "ollama_loaded_models": loaded,
            "acestep_running": ace_running,
            "vram_profile": vram_mgr.active_profile,
            "model_slots": model_slots,
        }

    async def _post_cancel_side_effects(items: list[dict[str, Any]]) -> None:
        kinds = {str(it.get("kind") or "") for it in items}
        if "chats" in kinds:
            try:
                await mcp_hub.close_server("playwright")
            except Exception:
                pass
        if "tts" in kinds:
            try:
                tts_mgr.request_cancel_all()
            except Exception:
                pass
        if "assistant" in kinds:
            loop_inst = voice_runtime.get("loop")
            if loop_inst is not None:
                try:
                    loop_inst.interrupt_speech()
                except Exception:
                    pass

    @app.post("/api/activity/cancel-all")
    async def cancel_all_activities() -> dict[str, Any]:
        cancelled = await activity.cancel_all(reason="Остановлено пользователем (Стоп)")
        await _post_cancel_side_effects(cancelled)
        return {
            "ok": True,
            "cancelled": cancelled,
            "count": len(cancelled),
            "message": (
                f"Остановлено задач: {len(cancelled)}"
                if cancelled
                else "Активных задач сейчас нет."
            ),
        }

    @app.post("/api/activity/{task_id}/cancel")
    async def cancel_activity(task_id: str) -> dict[str, Any]:
        cancelled = await activity.cancel(task_id, reason="Остановлено пользователем (Стоп)")
        if cancelled is None:
            raise HTTPException(status_code=404, detail="Задача не найдена.")
        await _post_cancel_side_effects([cancelled])
        return {
            "ok": True,
            "item": cancelled,
            "message": f"Задача «{cancelled['title']}» остановлена.",
        }

    @app.get("/api/studio/state")
    async def get_studio_state() -> dict[str, Any]:
        return {"state": studio_store.get_state()}

    @app.put("/api/studio/state")
    async def put_studio_state(patch: dict[str, Any]) -> dict[str, Any]:
        saved = studio_store.save_state(patch)
        return {"state": saved}

    @app.get("/api/studio/presets")
    async def list_studio_presets(kind: str | None = None) -> dict[str, Any]:
        return {"presets": studio_store.list_presets(kind=kind)}

    @app.post("/api/studio/presets")
    async def save_studio_preset(payload: StudioPresetPayload) -> dict[str, Any]:
        preset = studio_store.save_preset(
            name=payload.name,
            kind=payload.kind,
            config=payload.config,
        )
        return {"preset": preset}

    @app.delete("/api/studio/presets/{preset_id}")
    async def delete_studio_preset(preset_id: str) -> dict[str, str]:
        if not studio_store.delete_preset(preset_id):
            raise HTTPException(status_code=404, detail="Пресет не найден.")
        return {"deleted": preset_id}

    # ------------------------------------------------------------------
    # Beginner-Friendly Setup, Diagnostics & 1-Click Auto-Installer
    # ------------------------------------------------------------------
    @app.get("/api/setup/status")
    async def setup_status() -> dict[str, Any]:
        report = await setup_mgr.inspect_all()
        for item in report["items"]:
            cid = item["id"]
            if item["status"] == "ready":
                setup_errors.pop(cid, None)
            elif cid in setup_errors:
                item["last_diagnosis"] = setup_errors[cid]
        return report

    async def _run_setup_job(task_id: str, component_ids: list[str]) -> None:
        total = max(1, len(component_ids))
        failed_any: list[str] = []
        for idx, cid in enumerate(component_ids):
            base_pct = (idx / total) * 100.0

            def _progress(msg: str, pct: float | None, _base: float = base_pct) -> None:
                scaled = (
                    round(_base + (pct / total), 1)
                    if isinstance(pct, (int, float))
                    else round(_base, 1)
                )
                activity.update(task_id, detail=msg, progress_pct=scaled)

            result = await setup_mgr.run_install_action(cid, on_progress=_progress)
            if result.get("ok"):
                setup_errors.pop(cid, None)
            else:
                diag = result.get("diagnosis") or {}
                setup_errors[cid] = diag
                failed_any.append(f"{cid}: {diag.get('summary', 'Ошибка установки')}")

        if failed_any:
            activity.fail(task_id, error=" · ".join(failed_any))
        else:
            activity.succeed(
                task_id,
                detail="Установка и настройка выбранных компонентов успешно завершена!",
            )

    @app.post("/api/setup/install")
    async def setup_install_one(payload: SetupInstallPayload) -> dict[str, Any]:
        cid = payload.component_id.strip()
        setup_errors.pop(cid, None)
        act = activity.start(
            kind="setup",
            title=f"Установка компонента: {cid}",
            detail="Запускаю автоматическую установку...",
        )
        task_id = act.id
        job = asyncio.create_task(_run_setup_job(task_id, [cid]))
        bg_tasks.add(job)
        job.add_done_callback(bg_tasks.discard)
        return {"task_id": task_id, "component_id": cid}

    @app.post("/api/setup/install-all")
    async def setup_install_all(payload: SetupInstallAllPayload) -> dict[str, Any]:
        report = await setup_mgr.inspect_all()
        targets = [
            it["id"]
            for it in report["items"]
            if it["can_auto_install"]
            and it["status"] != "ready"
            and (payload.include_optional or it["required"])
        ]
        if not targets:
            return {"task_id": "", "targets": [], "message": "Все выбранные компоненты уже готовы!"}
        for cid in targets:
            setup_errors.pop(cid, None)
        act = activity.start(
            kind="setup",
            title=f"Автоустановка ({len(targets)} комп.)",
            detail=f"В очереди: {', '.join(targets)}",
        )
        task_id = act.id
        job = asyncio.create_task(_run_setup_job(task_id, targets))
        bg_tasks.add(job)
        job.add_done_callback(bg_tasks.discard)
        return {"task_id": task_id, "targets": targets}

    # ------------------------------------------------------------------
    # Live Voice & Text Assistant (Streaming Ollama + Silero/Qwen TTS + Mic)
    # ------------------------------------------------------------------
    def _publish_hud_event(ev: VoiceEvent) -> None:
        try:
            task = asyncio.get_running_loop().create_task(hud_hub.publish(ev))
            bg_tasks.add(task)
            task.add_done_callback(bg_tasks.discard)
        except RuntimeError:
            pass

    async def _local_transcribe_f32(audio_f32: Any) -> str:
        wav_bytes, _ = float_audio_to_wav_bytes(audio_f32, cfg.audio.sample_rate)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav_bytes)
            tmp_path = Path(tmp.name)
        try:
            stt = stt_mgr.get(cfg.speech_server.stt.engine)
            res = await asyncio.to_thread(
                stt.transcribe_file, tmp_path, language=cfg.app.language
            )
            return res.text
        finally:
            tmp_path.unlink(missing_ok=True)

    async def _local_synthesize_wav(sentence: str) -> bytes:
        eng = tts_mgr.get(cfg.speech_server.tts.engine)
        voice_id = cfg.speech_server.tts.default_voice_preset
        preset = voices.get_voice(voice_id)
        ref_audio = voices.get_audio_path(voice_id) if preset else None
        req = TTSRequest(
            text=sentence,
            engine=cfg.speech_server.tts.engine,
            voice=voice_id,
            language=cfg.app.language,
            speed=float(voice_runtime.get("speech_speed") or 1.0),
            reference_audio=ref_audio,
            reference_text=preset.transcript if preset else None,
            instructions=str(voice_runtime.get("voice_instructions") or "") or None,
        )
        res = await asyncio.to_thread(eng.synthesize, req)
        return res.wav_bytes

    def _is_voice_running() -> bool:
        t = voice_runtime.get("task")
        return t is not None and not t.done()

    def _current_live_settings() -> dict[str, Any]:
        return {
            "tts_engine": cfg.speech_server.tts.engine,
            "voice_id": cfg.speech_server.tts.default_voice_preset,
            "speech_speed": float(voice_runtime.get("speech_speed") or 1.0),
            "voice_instructions": str(voice_runtime.get("voice_instructions") or ""),
            "wake_words": list(cfg.audio.wake_words),
            "followup_window_sec": float(cfg.audio.followup_window_sec),
            "web_mode": voice_runtime["web_mode"],
            "require_wake_word": bool(voice_runtime["require_wake_word"]),
            "speak_replies": bool(voice_runtime["speak_replies"]),
            "prefetch_pipeline": bool(voice_runtime.get("prefetch_pipeline", True)),
            "thinking_cue": str(voice_runtime.get("thinking_cue") or "none"),
            **assistant_session.get_config_dict(),
        }

    @app.get("/api/assistant/personas")
    async def assistant_personas() -> dict[str, Any]:
        return {"personas": list_personas(), "settings": _current_live_settings()}

    @app.put("/api/assistant/settings")
    async def update_assistant_settings(payload: AssistantSettingsPayload) -> dict[str, Any]:
        if payload.tts_engine is not None and payload.tts_engine in tts_mgr.engines:
            cfg.speech_server.tts.engine = payload.tts_engine  # type: ignore[assignment]
        if payload.voice_id is not None and payload.voice_id.strip():
            cfg.speech_server.tts.default_voice_preset = payload.voice_id.strip()
        if payload.tts_engine is not None or payload.voice_id is not None:
            persist_active_tts_choice(
                cfg,
                engine=cfg.speech_server.tts.engine,
                voice_preset=cfg.speech_server.tts.default_voice_preset,
            )
        if payload.speech_speed is not None:
            voice_runtime["speech_speed"] = float(payload.speech_speed)
        if payload.voice_instructions is not None:
            voice_runtime["voice_instructions"] = payload.voice_instructions.strip()
        if payload.persona_id is not None:
            assistant_session.persona_id = payload.persona_id
        if payload.gender is not None:
            assistant_session.gender = payload.gender
        if payload.verbosity is not None:
            assistant_session.verbosity = payload.verbosity
        if payload.temperature is not None:
            assistant_session.temperature = float(payload.temperature)
        if payload.model is not None and payload.model.strip():
            assistant_session.model = payload.model.strip()
        if payload.user_name is not None:
            assistant_session.user_name = payload.user_name.strip()
        if payload.custom_instructions is not None:
            assistant_session.custom_instructions = payload.custom_instructions.strip()
        if payload.wake_words is not None:
            cleaned = [w.strip() for w in payload.wake_words if w.strip()]
            if cleaned:
                cfg.audio.wake_words = cleaned
        if payload.followup_window_sec is not None:
            cfg.audio.followup_window_sec = float(payload.followup_window_sec)
        if payload.web_mode is not None:
            voice_runtime["web_mode"] = payload.web_mode
        if payload.web_search_engine is not None:
            clean_eng = payload.web_search_engine.strip().lower() or "auto"
            assistant_session.web_search_engine = clean_eng
        if payload.require_wake_word is not None:
            voice_runtime["require_wake_word"] = payload.require_wake_word
        if payload.speak_replies is not None:
            voice_runtime["speak_replies"] = payload.speak_replies
        if payload.prefetch_pipeline is not None:
            voice_runtime["prefetch_pipeline"] = payload.prefetch_pipeline
        if payload.thinking_cue is not None:
            voice_runtime["thinking_cue"] = payload.thinking_cue
        if payload.pc_control_enabled is not None:
            assistant_session.pc_control_enabled = payload.pc_control_enabled
        if payload.confirm_pc_actions is not None:
            pc_executor.confirm_actions = payload.confirm_pc_actions

        # Hot-apply to running voice loop immediately (no mic restart needed!)
        loop_obj: VoiceAssistantLoop | None = voice_runtime.get("loop")
        if loop_obj is not None:
            loop_obj.web_mode = voice_runtime["web_mode"]
            loop_obj.speak_replies = bool(voice_runtime["speak_replies"])
            loop_obj.prefetch_pipeline = bool(voice_runtime["prefetch_pipeline"])
            loop_obj.thinking_cue = voice_runtime["thinking_cue"]
            loop_obj.matcher.wake_words = [w.lower() for w in cfg.audio.wake_words]

        saved = _current_live_settings()
        studio_store.save_state({"live_assistant": saved})
        return {"settings": saved}

    @app.get("/api/assistant/status")
    async def assistant_status() -> dict[str, Any]:
        running = _is_voice_running()
        loop_obj: VoiceAssistantLoop | None = voice_runtime.get("loop")
        _, ollama_models = await setup_mgr._check_ollama()
        return {
            "running": running,
            "state": loop_obj.state if (running and loop_obj) else "IDLE",
            "require_wake_word": voice_runtime["require_wake_word"],
            "web_mode": voice_runtime["web_mode"],
            "speak_replies": voice_runtime["speak_replies"],
            "input_device": voice_runtime["input_device"],
            "output_device": voice_runtime["output_device"],
            "wake_words": cfg.audio.wake_words,
            "stop_words": cfg.audio.stop_words,
            "model": assistant_session.model,
            "available_ollama_models": ollama_models,
            "personas": list_personas(),
            "web_search_engines": list(WEB_SEARCH_ENGINES),
            "settings": _current_live_settings(),
            "history": assistant_session.history,
            "pending_actions": [
                a.to_dict() for a in pending_actions_mgr.list_actions(only_pending=True)
            ],
            "devices": list_audio_devices(),
        }

    @app.post("/api/assistant/voice/start")
    async def assistant_voice_start(payload: AssistantVoiceStartPayload) -> dict[str, Any]:
        if _is_voice_running():
            return {"running": True, "message": "Голосовой ассистент уже слушает."}

        await vram_mgr.switch_profile("live_dialogue")
        voice_runtime.update(
            {
                "require_wake_word": payload.require_wake_word,
                "web_mode": payload.web_mode,
                "speak_replies": payload.speak_replies,
                "input_device": payload.input_device,
                "output_device": payload.output_device,
            }
        )
        loop_obj = VoiceAssistantLoop(
            cfg,
            on_event=_publish_hud_event,
            load_neural_vad=True,
            session=assistant_session,
            transcribe_fn=_local_transcribe_f32,
            synthesize_fn=_local_synthesize_wav,
            input_device=payload.input_device,
            output_device=payload.output_device,
            web_mode=payload.web_mode,
            speak_replies=payload.speak_replies,
            prefetch_pipeline=bool(voice_runtime.get("prefetch_pipeline", True)),
            thinking_cue=voice_runtime.get("thinking_cue", "none"),
        )

        async def _runner() -> None:
            try:
                await loop_obj.run_forever(require_wake_word=payload.require_wake_word)
            except Exception as exc:
                _publish_hud_event(VoiceEvent(state="IDLE", detail=f"Ошибка микрофона: {exc}"))

        task = asyncio.create_task(_runner())
        voice_runtime["loop"] = loop_obj
        voice_runtime["task"] = task
        return {"running": True, "message": "Живой голосовой диалог запущен!"}

    @app.post("/api/assistant/voice/stop")
    async def assistant_voice_stop() -> dict[str, Any]:
        loop_obj: VoiceAssistantLoop | None = voice_runtime.get("loop")
        task: asyncio.Task[Any] | None = voice_runtime.get("task")
        if loop_obj is not None:
            loop_obj.stop()
        if task is not None and not task.done():
            task.cancel()
        voice_runtime["loop"] = None
        voice_runtime["task"] = None
        await hud_hub.publish(VoiceEvent(state="IDLE", detail="Остановлено пользователем"))
        return {"running": False, "message": "Голосовой цикл остановлен."}

    @app.post("/api/assistant/voice/interrupt")
    async def assistant_voice_interrupt() -> dict[str, Any]:
        loop_obj: VoiceAssistantLoop | None = voice_runtime.get("loop")
        if loop_obj is not None:
            loop_obj.cancel_active_turn()
        return {"interrupted": True}

    @app.get("/api/assistant/thinking-chime")
    async def assistant_thinking_chime() -> Response:
        from aifriend.audio.thinking_sounds import generate_thinking_chime_wav

        return Response(content=generate_thinking_chime_wav(), media_type="audio/wav")

    @app.post("/api/assistant/clear")
    async def assistant_clear_history() -> dict[str, Any]:
        assistant_session.clear_history()
        hud_hub.history.clear()
        return {"cleared": True}

    @app.post("/api/assistant/chat")
    async def assistant_chat(payload: AssistantChatPayload) -> dict[str, Any]:
        act = activity.start(
            kind="assistant",
            title=f"Ассистент: «{payload.text[:36].strip()}»",
            detail="Отвечает локальная LLM (Ollama)...",
        )
        act_id = act.id
        await hud_hub.publish(
            VoiceEvent(state="THINKING", detail="Думаю...", user_text=payload.text)
        )
        try:
            if payload.speak and payload.speak_target == "server":
                # Low-latency sentence-by-sentence streaming playback on system speakers
                loop_obj: VoiceAssistantLoop | None = voice_runtime.get("loop")
                temp_loop = loop_obj or VoiceAssistantLoop(
                    cfg,
                    on_event=_publish_hud_event,
                    load_neural_vad=False,
                    session=assistant_session,
                    synthesize_fn=_local_synthesize_wav,
                    output_device=voice_runtime.get("output_device"),
                    web_mode=payload.web_mode,
                    speak_replies=True,
                    prefetch_pipeline=bool(voice_runtime.get("prefetch_pipeline", True)),
                    thinking_cue=voice_runtime.get("thinking_cue", "none"),
                )
                temp_loop.web_mode = payload.web_mode
                reply_text = await temp_loop.process_user_text(payload.text)
                activity.succeed(act_id, detail="Ответ озвучен через колонки ПК")
                return {
                    "user_text": payload.text,
                    "assistant_text": reply_text,
                    "used_web_search": bool(assistant_session.last_web_sources),
                    "web_sources": list(assistant_session.last_web_sources),
                    "audio_base64": None,
                    "screenshot_data_url": assistant_session.last_screenshot_data_url or None,
                    "pending_actions": [
                        a.to_dict() for a in pending_actions_mgr.list_actions(only_pending=True)
                    ],
                }

            turn = await assistant_session.ask(
                payload.text,
                web_mode=payload.web_mode,
                model=payload.model,
            )
            # Publish assistant text to HUD FIRST so user reads it BEFORE voice plays!
            will_speak = payload.speak and payload.speak_target != "none"
            await hud_hub.publish(
                VoiceEvent(
                    state="SPEAKING" if will_speak else "IDLE",
                    detail=(
                        "Озвучиваю ответ..."
                        if will_speak
                        else ("Ответил (с веб-поиском)" if turn.used_web_search else "Ответил")
                    ),
                    assistant_text=turn.assistant_text,
                    assistant_partial=False,
                )
            )
            audio_b64: str | None = None
            if payload.speak and payload.speak_target == "browser" and turn.assistant_text:
                if payload.sequential_mode:
                    activity.update(
                        act_id,
                        detail="Пошаговый режим: выгружаю Ollama перед синтезом голоса...",
                        progress_pct=55.0,
                    )
                    await vram_mgr.unload_all()
                activity.update(act_id, detail="Озвучиваю ответ голосом...", progress_pct=75.0)
                wav_bytes = await _local_synthesize_wav(turn.assistant_text)
                audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
                if payload.sequential_mode:
                    tts_mgr.unload_all()

            await hud_hub.publish(
                VoiceEvent(
                    state="IDLE",
                    detail="Ответил (с веб-поиском)" if turn.used_web_search else "Ответил",
                )
            )
            activity.succeed(act_id, detail="Ответ готов")
            return {
                "user_text": turn.user_text,
                "assistant_text": turn.assistant_text,
                "used_web_search": turn.used_web_search,
                "web_engine_used": assistant_session.last_web_engine_used,
                "web_sources": turn.web_sources,
                "model": assistant_session.last_vision_model or turn.model,
                "audio_base64": audio_b64,
                "screenshot_data_url": assistant_session.last_screenshot_data_url or None,
                "pending_actions": [
                    a.to_dict() for a in pending_actions_mgr.list_actions(only_pending=True)
                ],
            }
        except Exception as exc:
            activity.fail(act_id, error=str(exc))
            await hud_hub.publish(VoiceEvent(state="IDLE", detail=f"Ошибка: {exc}"))
            raise HTTPException(status_code=500, detail=f"Ошибка ассистента: {exc}") from exc

    # ------------------------------------------------------------------
    # Vision («👁️ Посмотри на экран») & PC Control / MCP Confirmation Hub
    # ------------------------------------------------------------------
    @app.get("/api/vision/status")
    async def vision_status() -> dict[str, Any]:
        inspected = await inspect_ollama_vision_models(cfg.ollama.base_url)
        selected, vision_models = await resolve_vision_model(
            cfg, preferred_model=assistant_session.model
        )
        return {
            "ready": selected is not None,
            "selected_model": selected,
            "configured_vision_model": cfg.ollama.vision_model,
            "vision_models": vision_models,
            "all_models": inspected,
        }

    @app.post("/api/vision/screen")
    async def vision_look_at_screen(payload: VisionScreenPayload) -> dict[str, Any]:
        act = activity.start(
            kind="vision",
            title="👁️ Зрение: анализ экрана",
            detail="Делаю снимок экрана...",
        )
        act_id = act.id
        prompt_text = payload.prompt.strip() or "Опиши кратко, что сейчас на моём экране."
        try:
            shot = await asyncio.to_thread(capture_screen, max_side=payload.max_side)
            shot_meta = shot.to_meta_dict()
            await hud_hub.publish_rich_message(
                role="user",
                text=f"👁️ [Экран] {prompt_text}",
                detail=f"Смотрю на экран ({shot.width}×{shot.height})...",
                attachments=[
                    {
                        "kind": "image",
                        "url": shot_meta.get("data_url") or "",
                        "title": f"👁️ Скриншот экрана ({shot.width}×{shot.height})",
                    }
                ],
            )
            activity.update(
                act_id,
                detail=f"Скриншот {shot.width}×{shot.height} готов — анализ Vision LLM...",
                progress_pct=35.0,
            )
            turn = await assistant_session.ask(
                prompt_text,
                web_mode="off",
                model=payload.model,
                image_base64=shot.image_base64,
            )
            will_speak = payload.speak and payload.speak_target != "none"
            await hud_hub.publish(
                VoiceEvent(
                    state="SPEAKING" if will_speak else "IDLE",
                    detail=(
                        "Озвучиваю описание экрана..." if will_speak else "Экран проанализирован"
                    ),
                    assistant_text=turn.assistant_text,
                    assistant_partial=False,
                )
            )
            audio_b64: str | None = None
            if payload.speak and payload.speak_target == "browser" and turn.assistant_text:
                activity.update(act_id, detail="Озвучиваю ответ голосом...", progress_pct=80.0)
                wav_bytes = await _local_synthesize_wav(turn.assistant_text)
                audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
            elif payload.speak and payload.speak_target == "server" and turn.assistant_text:
                from aifriend.audio.duplex import play_wav_bytes

                wav_bytes = await _local_synthesize_wav(turn.assistant_text)
                await asyncio.to_thread(
                    play_wav_bytes, wav_bytes, device=voice_runtime.get("output_device")
                )

            await hud_hub.publish(VoiceEvent(state="IDLE", detail="Экран проанализирован"))
            activity.succeed(act_id, detail="Анализ экрана завершён")
            return {
                "prompt": prompt_text,
                "assistant_text": turn.assistant_text,
                "model": assistant_session.last_vision_model or turn.model,
                "screenshot": shot.to_meta_dict(),
                "audio_base64": audio_b64,
            }
        except Exception as exc:
            activity.fail(act_id, error=str(exc))
            await hud_hub.publish(VoiceEvent(state="IDLE", detail=f"Ошибка зрения: {exc}"))
            raise HTTPException(status_code=500, detail=f"Ошибка анализа экрана: {exc}") from exc

    @app.get("/api/pc/status")
    async def pc_control_status() -> dict[str, Any]:
        return {
            "enabled": assistant_session.pc_control_enabled,
            "confirm_actions": pc_executor.confirm_actions,
            "platform": pc_executor.platform.os_name,
            "desktop_mcp_hint": pc_executor.platform.desktop_mcp_hint,
            "tools": [t["function"]["name"] for t in pc_executor.get_ollama_tools()],
            "pending_actions": [
                a.to_dict() for a in pending_actions_mgr.list_actions(only_pending=True)
            ],
            "recent_actions": [a.to_dict() for a in pending_actions_mgr.list_actions()[:12]],
            "mcp_servers": mcp_hub.status_snapshot(),
        }

    @app.post("/api/pc/action")
    async def pc_run_action(payload: PCActionPayload) -> dict[str, Any]:
        outcome = await pc_executor.execute_tool(
            payload.tool_name,
            payload.args,
            source="ui",
            bypass_confirmation=payload.bypass_confirmation,
        )
        return outcome.to_dict()

    @app.post("/api/pc/confirm/{action_id}")
    async def pc_confirm_action(action_id: str) -> dict[str, Any]:
        try:
            act = await pending_actions_mgr.approve(action_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        msg = (
            f"✅ Выполнено ({act.title_ru}): {act.result_text}"
            if act.status == "executed"
            else f"⚠️ {act.title_ru}: {act.result_text}"
        )
        await hud_hub.publish(
            VoiceEvent(state="IDLE", detail=msg[:120], assistant_text=msg, assistant_partial=False)
        )
        return {"action": act.to_dict()}

    @app.post("/api/pc/reject/{action_id}")
    async def pc_reject_action(action_id: str) -> dict[str, Any]:
        try:
            act = await pending_actions_mgr.reject(action_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        msg = f"❌ Отменено: {act.title_ru}"
        await hud_hub.publish(
            VoiceEvent(state="IDLE", detail=msg, assistant_text=msg, assistant_partial=False)
        )
        return {"action": act.to_dict()}

    @app.get("/api/mcp/servers/{server_id}/tools")
    async def mcp_list_tools(server_id: str) -> dict[str, Any]:
        try:
            tools = await mcp_hub.list_server_tools(server_id)
            return {"server_id": server_id, "tools": tools}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ошибка MCP ({server_id}): {exc}") from exc

    @app.post("/api/mcp/servers/{server_id}/call")
    async def mcp_call_tool(server_id: str, payload: MCPToolCallPayload) -> dict[str, Any]:
        outcome = await pc_executor.execute_tool(
            "mcp_call",
            {
                "server_id": server_id,
                "tool_name": payload.tool_name,
                "arguments": payload.arguments,
            },
            source="mcp_ui",
            bypass_confirmation=payload.bypass_confirmation,
        )
        return outcome.to_dict()

    # ------------------------------------------------------------------
    # Music Lab (ACE-Step 1.5 + Ollama AI Lyricist + Track Gallery)
    # ------------------------------------------------------------------
    async def _watch_music_task(task_id: str, title: str) -> None:
        try:
            while True:
                await asyncio.sleep(2.0)
                res = await music_client.poll_task(task_id, music_gallery)
                st = res.get("status")
                if st == "running":
                    stage = str(res.get("stage") or "").strip()
                    progress_text = str(res.get("progress_text") or "").strip()
                    progress_pct = res.get("progress_pct")
                    pct_val = (
                        float(progress_pct)
                        if isinstance(progress_pct, (int, float))
                        else None
                    )
                    nice_stage = humanize_acestep_progress(
                        stage=stage,
                        progress_text=progress_text,
                        progress_pct=pct_val,
                    )
                    activity.update(
                        task_id,
                        detail=f"«{title}» · {nice_stage}",
                        progress_pct=pct_val,
                    )
                    continue
                if st == "succeeded":
                    tracks = res.get("tracks") or []
                    track = res.get("track") or (tracks[0] if tracks else {})
                    detail_msg = (
                        f"Готово {len(tracks)} варианта трека «{title}» — сохранены в галерее!"
                        if len(tracks) > 1
                        else f"Трек «{track.get('title', title)}» готов и сохранён в галерее!"
                    )
                    activity.succeed(
                        task_id,
                        detail=detail_msg,
                        result_ref=str(track.get("id") or ""),
                    )
                    music_attachments: list[dict[str, Any]] = []
                    for tr_item in (tracks if tracks else ([track] if track else [])):
                        tid = str(tr_item.get("id") or "")
                        if not tid:
                            continue
                        t_title = str(tr_item.get("title") or title)
                        dur_s = int(round(float(tr_item.get("duration_sec") or 0)))
                        seed_v = tr_item.get("seed")
                        meta_parts = [f"{dur_s // 60}:{dur_s % 60:02d}" if dur_s else ""]
                        if seed_v is not None:
                            meta_parts.append(f"seed={seed_v}")
                        if tr_item.get("bpm"):
                            meta_parts.append(f"{tr_item['bpm']} BPM")
                        music_attachments.append(
                            {
                                "kind": "audio",
                                "url": f"/api/music/tracks/{tid}/audio",
                                "title": f"🎵 {t_title}",
                                "meta": " · ".join(p for p in meta_parts if p),
                            }
                        )
                    if music_attachments:
                        await hud_hub.publish_rich_message(
                            role="assistant",
                            text=f"🎵 {detail_msg}",
                            detail=detail_msg,
                            attachments=music_attachments,
                        )
                    return
                activity.fail(
                    task_id,
                    error=str(res.get("error") or "Ошибка генерации музыки"),
                )
                return
        except Exception as exc:
            activity.fail(task_id, error=str(exc))

    async def _run_music_stream(
        stream_id: str,
        payload: MusicGeneratePayload,
        *,
        src_audio_bytes: bytes | None,
        src_audio_filename: str,
        ref_audio_bytes: bytes | None,
        ref_audio_filename: str,
        label: str,
        mode_tag: str,
    ) -> None:
        total = max(1, int(payload.stream_count))
        base_title = payload.title.strip() or label
        saved_count = 0
        failed_count = 0
        last_error = ""
        last_tid = ""
        try:
            for idx in range(1, total + 1):
                if activity.is_cancelled(stream_id):
                    return
                track_seed: int | None = (
                    (int(payload.seed) + (idx - 1)) % 2_147_483_647
                    if payload.seed is not None
                    else None
                )
                track_title = f"{base_title} #{idx}"
                base_pct = ((idx - 1) / total) * 100.0
                try:
                    if idx > 1 and not await music_client.is_running():
                        activity.update(
                            stream_id,
                            title=f"🔁 Поток ({idx}/{total}): перезапуск ACE-Step...",
                            detail=f"Подготовка трека {idx} из {total}...",
                            progress_pct=round(base_pct, 1),
                        )
                        if not await music_client.ensure_running(timeout_sec=60.0):
                            raise RuntimeError("ACE-Step 1.5 не ответил при перезапуске.")
                    submitted = await music_client.submit_task(
                        title=track_title,
                        prompt=payload.prompt,
                        lyrics=payload.lyrics,
                        language=payload.language,
                        duration_sec=payload.duration_sec,
                        bpm=payload.bpm,
                        seed=track_seed,
                        key_scale=payload.key_scale,
                        time_signature=payload.time_signature,
                        shift=payload.shift,
                        infer_method=payload.infer_method,
                        thinking=payload.thinking,
                        use_cot_caption=payload.use_cot_caption,
                        inference_steps=payload.inference_steps,
                        guidance_scale=payload.guidance_scale,
                        batch_size=payload.batch_size,
                        lm_temperature=payload.lm_temperature,
                        lm_cfg_scale=payload.lm_cfg_scale,
                        audio_format=payload.audio_format,
                        task_type=payload.task_type,
                        repainting_start=payload.repainting_start,
                        repainting_end=payload.repainting_end,
                        repaint_mode=payload.repaint_mode,
                        repaint_strength=payload.repaint_strength,
                        repaint_wav_crossfade_sec=payload.repaint_wav_crossfade_sec,
                        repaint_latent_crossfade_frames=payload.repaint_latent_crossfade_frames,
                        audio_cover_strength=payload.audio_cover_strength,
                        cover_noise_strength=payload.cover_noise_strength,
                        src_audio_bytes=src_audio_bytes,
                        src_audio_filename=src_audio_filename,
                        ref_audio_bytes=ref_audio_bytes,
                        ref_audio_filename=ref_audio_filename,
                    )
                    ace_tid = str(submitted["task_id"])
                    used_seed = submitted.get("seed")
                    activity.update(
                        stream_id,
                        title=f"🔁 Поток ({idx}/{total}): «{label}» (seed={used_seed})",
                        detail=(
                            f"Трек {idx} из {total} · отправлен на GPU "
                            f"(готово: {saved_count})..."
                        ),
                        progress_pct=round(base_pct, 1),
                    )
                    poll_errors = 0
                    track_started = time.monotonic()
                    while True:
                        await asyncio.sleep(2.0)
                        if activity.is_cancelled(stream_id):
                            return
                        if time.monotonic() - track_started > 1800.0:
                            failed_count += 1
                            last_error = "Таймаут ожидания трека (>30 мин)"
                            activity.update(
                                stream_id,
                                detail=(
                                    f"⚠️ Трек {idx}/{total}: таймаут (>30 мин) — "
                                    "перехожу к следующему..."
                                ),
                                progress_pct=round((idx / total) * 100.0, 1),
                            )
                            break
                        try:
                            res = await music_client.poll_task(ace_tid, music_gallery)
                            poll_errors = 0
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            poll_errors += 1
                            if poll_errors <= 6:
                                activity.update(
                                    stream_id,
                                    detail=(
                                        f"⚠️ Трек {idx}/{total}: временный сбой опроса "
                                        f"({poll_errors}/6), повторяю..."
                                    ),
                                )
                                await asyncio.sleep(3.0)
                                continue
                            raise
                        st = res.get("status")
                        if st == "running":
                            prog = res.get("progress_pct")
                            sub_frac = (
                                max(0.0, min(1.0, float(prog) / 100.0))
                                if isinstance(prog, (int, float))
                                else 0.35
                            )
                            overall_pct = round((((idx - 1) + sub_frac) / total) * 100.0, 1)
                            nice_stage = humanize_acestep_progress(
                                stage=str(res.get("stage") or ""),
                                progress_text=str(res.get("progress_text") or ""),
                                progress_pct=prog if isinstance(prog, (int, float)) else None,
                            )
                            activity.update(
                                stream_id,
                                detail=f"Трек {idx}/{total} (seed={used_seed}) · {nice_stage}",
                                progress_pct=overall_pct,
                            )
                            continue
                        if st == "succeeded":
                            tracks = res.get("tracks") or []
                            track = res.get("track") or (tracks[0] if tracks else {})
                            saved_count += 1
                            last_tid = str(track.get("id") or "")
                            t_title = str(track.get("title") or track_title)
                            t_seed = track.get("seed", used_seed)
                            activity.update(
                                stream_id,
                                detail=(
                                    f"✅ Готово {saved_count} из {total}: "
                                    f"«{t_title}» (seed={t_seed})"
                                ),
                                progress_pct=round((idx / total) * 100.0, 1),
                                result_ref=last_tid,
                            )
                            break
                        err_msg = str(res.get("error") or "Ошибка генерации музыки")
                        failed_count += 1
                        last_error = err_msg
                        short_err = err_msg.replace("\n", " ").strip()[:120]
                        activity.update(
                            stream_id,
                            detail=(
                                f"⚠️ Трек {idx}/{total} не удался ({short_err}) — "
                                "перехожу к следующему..."
                            ),
                            progress_pct=round((idx / total) * 100.0, 1),
                        )
                        break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    failed_count += 1
                    last_error = str(exc)
                    short_err = str(exc).replace("\n", " ").strip()[:120]
                    activity.update(
                        stream_id,
                        detail=(
                            f"⚠️ Ошибка на треке {idx}/{total} ({short_err}) — "
                            "продолжаю поток..."
                        ),
                        progress_pct=round((idx / total) * 100.0, 1),
                    )
                    if idx < total:
                        await asyncio.sleep(2.0)

            if activity.is_cancelled(stream_id):
                return
            if saved_count > 0:
                err_suffix = f" (ошибок: {failed_count})" if failed_count else ""
                summary = (
                    f"{mode_tag}: поток завершён — готово {saved_count} из {total}{err_suffix}"
                )
                activity.succeed(stream_id, detail=summary, result_ref=last_tid)
                await hud_hub.publish_rich_message(
                    role="assistant",
                    text=f"🔁 {summary} (все треки сохранены в галерее).",
                    detail=summary,
                    attachments=(
                        [
                            {
                                "kind": "audio",
                                "url": f"/api/music/tracks/{last_tid}/audio",
                                "title": f"🎵 Последний трек потока «{label}»",
                                "meta": f"готово {saved_count} из {total}",
                            }
                        ]
                        if last_tid
                        else []
                    ),
                )
            else:
                activity.fail(stream_id, error=last_error or "Поток завершился с ошибкой.")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            activity.fail(stream_id, error=str(exc))

    @app.get("/api/music/styles")
    async def music_styles(
        category: str | None = None,
        q: str | None = None,
    ) -> dict[str, Any]:
        return {
            "categories": list_style_categories(),
            "styles": style_store.list_styles(category=category, query=q),
        }

    @app.post("/api/music/styles")
    async def music_create_style(payload: MusicStyleUpsertPayload) -> dict[str, Any]:
        created = style_store.create_style(payload.model_dump())
        return {"ok": True, "style": created}

    @app.put("/api/music/styles/{style_id}")
    async def music_update_style(
        style_id: str, payload: MusicStyleUpsertPayload
    ) -> dict[str, Any]:
        updated = style_store.update_style(style_id, payload.model_dump())
        if updated is None:
            raise HTTPException(status_code=404, detail="Шаблон стиля не найден.")
        return {"ok": True, "style": updated}

    @app.delete("/api/music/styles/{style_id}")
    async def music_delete_style(style_id: str) -> dict[str, Any]:
        res = style_store.delete_or_reset_style(style_id)
        if res is None:
            raise HTTPException(
                status_code=404, detail="Нельзя удалить исходный неизменённый шаблон."
            )
        action, restored = res
        return {"ok": True, "action": action, "id": style_id, "style": restored}

    @app.get("/api/music/builder-options")
    async def music_builder_options() -> dict[str, Any]:
        return get_style_builder_catalog()

    @app.get("/api/music/status")
    async def music_status() -> dict[str, Any]:
        running = await music_client.is_running()
        return {
            "engine": "ACE-Step 1.5",
            "active_model": music_client.config_path,
            "installed": music_client.is_installed(),
            "venv_ready": music_client.has_venv(),
            "running": running,
            "starting": (not running) and music_client.is_starting(),
            "base_url": music_client.base_url,
            "install_dir": str(music_client.install_dir),
            "checkpoints_dir": str(music_client.checkpoints_dir),
            "languages": [{"id": k, "label": v} for k, v in SUPPORTED_MUSIC_LANGUAGES],
            "features": [
                "stream_generation",
                "favorites",
                "send_export",
                "bulk_actions",
                "style_editor",
            ],
            "backend_outdated": any(
                p.is_file() and p.stat().st_mtime > server_started_at + 1.0
                for p in _watched_music_code
            ),
        }

    @app.post("/api/music/server/start")
    async def music_start_server() -> dict[str, Any]:
        if await music_client.is_running():
            return {"running": True, "message": "ACE-Step 1.5 API уже запущен."}
        if not music_client.is_installed():
            raise HTTPException(
                status_code=503,
                detail="ACE-Step 1.5 не установлен в data/ace-step/.",
            )
        tts_mgr.unload_all()
        await vram_mgr.switch_profile("voice_lab")
        started = music_client.start_sidecar()
        return {
            "started": started,
            "message": (
                "Сервер ACE-Step 1.5 запускается "
                f"(веса сохранятся в {music_client.checkpoints_dir})."
            ),
        }

    @app.post("/api/music/lyrics")
    async def music_generate_lyrics(payload: MusicLyricsPayload) -> dict[str, str]:
        try:
            return await generate_song_lyrics_with_ollama(
                cfg,
                idea=payload.idea,
                language=payload.language,
                style=payload.style,
            )
        except Exception as exc:
            msg = f"Ошибка Ollama (текст песни): {exc}"
            raise HTTPException(status_code=500, detail=msg) from exc

    @app.post("/api/music/generate")
    async def music_generate(request: Request) -> dict[str, Any]:
        ctype = (request.headers.get("content-type") or "").lower()
        src_audio_bytes: bytes | None = None
        src_audio_filename = "src.mp3"
        ref_audio_bytes: bytes | None = None
        ref_audio_filename = "ref.mp3"

        try:
            if ctype.startswith("multipart/form-data"):
                form = await request.form()
                raw_json = str(form.get("payload_json") or "{}")
                payload = MusicGeneratePayload.model_validate(json.loads(raw_json))
                src_up = form.get("src_audio_file")
                if src_up is not None and hasattr(src_up, "read"):
                    data_bytes = await src_up.read()
                    if data_bytes:
                        src_audio_bytes = data_bytes
                        src_audio_filename = getattr(src_up, "filename", None) or "src.mp3"
                ref_up = form.get("ref_audio_file")
                if ref_up is not None and hasattr(ref_up, "read"):
                    data_bytes = await ref_up.read()
                    if data_bytes:
                        ref_audio_bytes = data_bytes
                        ref_audio_filename = getattr(ref_up, "filename", None) or "ref.mp3"
            else:
                payload = MusicGeneratePayload.model_validate(await request.json())
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Некорректные параметры: {exc}") from exc

        # Auto-start ACE-Step 1.5 on demand if installed so users never hit a manual-start wall
        if not await music_client.is_running():
            if not music_client.is_installed():
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "ACE-Step 1.5 ещё не установлен. "
                        "Открой вкладку «🛠️ Настройка» и установи музыкальный движок."
                    ),
                )
            if payload.auto_unload_vram:
                tts_mgr.unload_all()
                await vram_mgr.switch_profile("voice_lab")
            boot_act = activity.start(
                kind="music",
                title="🚀 Запуск сервера ACE-Step 1.5...",
                detail="Ожидание готовности API (обычно 10–25 сек)...",
            )
            try:
                ready = await music_client.ensure_running(timeout_sec=90.0)
            except Exception as exc:
                activity.fail(boot_act.id, error=str(exc))
                raise HTTPException(
                    status_code=503,
                    detail=f"Не удалось запустить сервер ACE-Step 1.5: {exc}",
                ) from exc
            if not ready:
                err_msg = (
                    "Сервер ACE-Step 1.5 не успел запуститься за 90 сек. "
                    "Проверь вкладку «🛠️ Настройка» или консоль сервера."
                )
                activity.fail(boot_act.id, error=err_msg)
                raise HTTPException(status_code=503, detail=err_msg)
            activity.succeed(boot_act.id, detail="Сервер ACE-Step 1.5 запущен и готов.")

        # Resolve gallery track IDs if user selected existing tracks instead of uploading files
        if src_audio_bytes is None and payload.src_track_id.strip():
            src_path = music_gallery.get_audio_path(payload.src_track_id.strip())
            if src_path is None:
                raise HTTPException(status_code=404, detail="Исходный трек из галереи не найден.")
            src_audio_bytes = src_path.read_bytes()
            src_audio_filename = src_path.name

        if ref_audio_bytes is None and payload.ref_track_id.strip():
            ref_path = music_gallery.get_audio_path(payload.ref_track_id.strip())
            if ref_path is None:
                raise HTTPException(status_code=404, detail="Референсный трек не найден.")
            ref_audio_bytes = ref_path.read_bytes()
            ref_audio_filename = ref_path.name

        if payload.task_type in {"repaint", "cover", "cover-nofsq"} and not src_audio_bytes:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Для режимов «Продолжить трек», «Перерисовать участок» и «Кавер/Ремикс» "
                    "выбери исходный трек из галереи или загрузи аудиофайл."
                ),
            )

        if payload.auto_unload_vram:
            tts_mgr.unload_all()
            await vram_mgr.switch_profile("voice_lab")

        mode_labels = {
            "text2music": "Музыка",
            "repaint": "Продолжение/Перерисовка",
            "cover": "Кавер/Ремикс",
            "cover-nofsq": "Точный Кавер",
        }
        mode_tag = mode_labels.get(payload.task_type, "Музыка")
        label = payload.title.strip() or payload.prompt[:40].strip()

        if payload.stream_count > 1:
            stream_id = f"stream_{uuid.uuid4().hex[:10]}"
            activity.start(
                kind="music",
                title=f"🔁 Поток (1/{payload.stream_count}): «{label}»",
                detail=f"Запуск потоковой генерации ({payload.stream_count} треков подряд)...",
                task_id=stream_id,
                attach_current_task=False,
            )
            watcher = asyncio.create_task(
                _run_music_stream(
                    stream_id,
                    payload,
                    src_audio_bytes=src_audio_bytes,
                    src_audio_filename=src_audio_filename,
                    ref_audio_bytes=ref_audio_bytes,
                    ref_audio_filename=ref_audio_filename,
                    label=label,
                    mode_tag=mode_tag,
                )
            )
            activity.register_task(stream_id, watcher)
            activity.register_cancel_hook(stream_id, lambda: music_client.unload_vram())
            bg_tasks.add(watcher)
            watcher.add_done_callback(bg_tasks.discard)
            return {
                "task_id": stream_id,
                "status": "running",
                "seed": payload.seed,
                "stream_count": payload.stream_count,
                "task_type": payload.task_type,
            }

        try:
            submitted = await music_client.submit_task(
                title=payload.title,
                prompt=payload.prompt,
                lyrics=payload.lyrics,
                language=payload.language,
                duration_sec=payload.duration_sec,
                bpm=payload.bpm,
                seed=payload.seed,
                key_scale=payload.key_scale,
                time_signature=payload.time_signature,
                shift=payload.shift,
                infer_method=payload.infer_method,
                thinking=payload.thinking,
                use_cot_caption=payload.use_cot_caption,
                inference_steps=payload.inference_steps,
                guidance_scale=payload.guidance_scale,
                batch_size=payload.batch_size,
                lm_temperature=payload.lm_temperature,
                lm_cfg_scale=payload.lm_cfg_scale,
                audio_format=payload.audio_format,
                task_type=payload.task_type,
                repainting_start=payload.repainting_start,
                repainting_end=payload.repainting_end,
                repaint_mode=payload.repaint_mode,
                repaint_strength=payload.repaint_strength,
                repaint_wav_crossfade_sec=payload.repaint_wav_crossfade_sec,
                repaint_latent_crossfade_frames=payload.repaint_latent_crossfade_frames,
                audio_cover_strength=payload.audio_cover_strength,
                cover_noise_strength=payload.cover_noise_strength,
                src_audio_bytes=src_audio_bytes,
                src_audio_filename=src_audio_filename,
                ref_audio_bytes=ref_audio_bytes,
                ref_audio_filename=ref_audio_filename,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ошибка запуска ACE-Step: {exc}") from exc

        task_id = submitted["task_id"]
        used_seed = submitted.get("seed")
        activity.start(
            kind="music",
            title=(
                f"{mode_tag}: «{label}» "
                f"({payload.language}, {int(payload.duration_sec)}с, seed={used_seed})"
            ),
            detail="Задача отправлена в ACE-Step 1.5 (работает в фоне даже при смене вкладки)...",
            task_id=task_id,
            attach_current_task=False,
        )
        watcher = asyncio.create_task(_watch_music_task(task_id, label))
        activity.register_task(task_id, watcher)
        bg_tasks.add(watcher)
        watcher.add_done_callback(bg_tasks.discard)
        return submitted

    @app.get("/api/music/task/{task_id}")
    async def music_poll_task(task_id: str) -> dict[str, Any]:
        for item in activity.list_items():
            if item["id"] == task_id:
                st = item["status"]
                if st == "succeeded" and item.get("result_ref"):
                    tr = music_gallery.get_track(item["result_ref"])
                    return {
                        "task_id": task_id,
                        "status": "succeeded",
                        "track": tr.to_dict() if tr else None,
                    }
                if st == "failed":
                    return {"task_id": task_id, "status": "failed", "error": item.get("error")}
                if st == "cancelled":
                    return {
                        "task_id": task_id,
                        "status": "cancelled",
                        "detail": item.get("detail") or "Остановлено пользователем",
                    }
                return {"task_id": task_id, "status": "running", "detail": item.get("detail")}
        try:
            return await music_client.poll_task(task_id, music_gallery)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ошибка опроса ACE-Step: {exc}") from exc

    def _get_music_export_dir() -> Path:
        raw = str(studio_store.get_state().get("music_export_dir") or "").strip()
        if raw:
            p = Path(raw).expanduser()
            return p.resolve() if p.is_absolute() else (cfg.project_root / p).resolve()
        return (data_dir / "favorites_export").resolve()

    def _resolve_music_export_dir(raw: str | None) -> Path:
        clean = (raw or "").strip()
        if clean:
            p = Path(clean).expanduser()
            return p.resolve() if p.is_absolute() else (cfg.project_root / p).resolve()
        return _get_music_export_dir()

    @app.get("/api/music/tracks")
    async def music_list_tracks() -> dict[str, Any]:
        items = []
        for t in music_gallery.list_tracks():
            d = t.to_dict()
            d["recipe"] = t.recipe_dict()
            d["download_filename"] = t.friendly_filename()
            audio_p = music_gallery.get_audio_path(t.id)
            fallback_p = music_gallery.music_dir / t.audio_filename
            d["audio_path"] = str((audio_p or fallback_p).resolve())
            items.append(d)
        return {"tracks": items}

    @app.post("/api/music/tracks/bulk-delete")
    async def music_bulk_delete_tracks(payload: TrackBulkActionPayload) -> dict[str, Any]:
        deleted: list[str] = []
        seen: set[str] = set()
        for raw_id in payload.track_ids:
            tid = str(raw_id).strip()
            if not tid or tid in seen:
                continue
            seen.add(tid)
            if music_gallery.delete_track(tid):
                deleted.append(tid)
        return {"ok": True, "deleted": deleted, "count": len(deleted)}

    @app.post("/api/music/tracks/bulk-favorite")
    async def music_bulk_favorite_tracks(payload: TrackBulkActionPayload) -> dict[str, Any]:
        flag = True if payload.favorite is None else bool(payload.favorite)
        updated: list[str] = []
        seen: set[str] = set()
        for raw_id in payload.track_ids:
            tid = str(raw_id).strip()
            if not tid or tid in seen:
                continue
            seen.add(tid)
            if music_gallery.set_favorite(tid, flag) is not None:
                updated.append(tid)
        return {"ok": True, "updated": updated, "count": len(updated), "favorite": flag}

    @app.post("/api/music/tracks/bulk-export")
    async def music_bulk_export_tracks(payload: TrackBulkActionPayload) -> dict[str, Any]:
        target = _resolve_music_export_dir(payload.export_dir)
        exported: list[str] = []
        seen: set[str] = set()
        try:
            for raw_id in payload.track_ids:
                tid = str(raw_id).strip()
                if not tid or tid in seen:
                    continue
                seen.add(tid)
                dest = await asyncio.to_thread(
                    music_gallery.export_track_to_dir, tid, target
                )
                if dest:
                    exported.append(dest.name)
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Ошибка пакетного экспорта: {exc}"
            ) from exc
        if payload.export_dir and payload.export_dir.strip():
            studio_store.save_state({"music_export_dir": str(target)})
        return {
            "ok": True,
            "files": exported,
            "count": len(exported),
            "export_dir": str(target),
        }

    @app.post("/api/music/tracks/{track_id}/favorite")
    async def music_toggle_favorite(
        track_id: str, payload: TrackFavoritePayload | None = None
    ) -> dict[str, Any]:
        desired = payload.favorite if payload is not None else None
        updated = music_gallery.set_favorite(track_id, desired)
        if not updated:
            raise HTTPException(status_code=404, detail="Трек не найден.")
        return {
            "ok": True,
            "id": updated.id,
            "favorite": updated.favorite,
            "download_filename": updated.friendly_filename(),
        }

    @app.post("/api/music/tracks/{track_id}/copy-file")
    async def music_copy_track_file(track_id: str) -> dict[str, Any]:
        stage_dir = data_dir / "clipboard_share"
        staged = await asyncio.to_thread(
            music_gallery.stage_for_clipboard, track_id, stage_dir
        )
        if not staged:
            raise HTTPException(status_code=404, detail="Аудиофайл трека не найден.")
        try:
            msg = await asyncio.to_thread(
                pc_executor.platform.copy_file_to_clipboard, staged
            )
            return {
                "ok": True,
                "path": str(staged),
                "filename": staged.name,
                "message": msg,
            }
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось скопировать файл: {exc}"
            ) from exc

    @app.get("/api/music/export/config")
    async def music_get_export_config() -> dict[str, Any]:
        target = _get_music_export_dir()
        return {
            "export_dir": str(target),
            "default_dir": str((data_dir / "favorites_export").resolve()),
            "exists": target.exists(),
        }

    @app.put("/api/music/export/config")
    async def music_set_export_config(payload: ExportConfigPayload) -> dict[str, Any]:
        target = _resolve_music_export_dir(payload.export_dir)
        try:
            target.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Не удалось создать папку экспорта: {exc}"
            ) from exc
        studio_store.save_state({"music_export_dir": str(target)})
        return {"ok": True, "export_dir": str(target)}

    @app.post("/api/music/export/pick-folder")
    async def music_pick_export_folder() -> dict[str, Any]:
        current = _get_music_export_dir()
        chosen = await asyncio.to_thread(
            pc_executor.platform.pick_folder_dialog,
            current,
            "Выберите папку для экспорта треков",
        )
        if not chosen:
            return {"ok": False, "cancelled": True, "export_dir": str(current)}
        target = Path(chosen).resolve()
        target.mkdir(parents=True, exist_ok=True)
        studio_store.save_state({"music_export_dir": str(target)})
        return {"ok": True, "cancelled": False, "export_dir": str(target)}

    @app.post("/api/music/export/open")
    async def music_open_export_folder(
        payload: ExportActionPayload | None = None,
    ) -> dict[str, Any]:
        target = _resolve_music_export_dir(payload.export_dir if payload else None)
        target.mkdir(parents=True, exist_ok=True)
        try:
            msg = await asyncio.to_thread(pc_executor.platform.open_folder, target)
            return {"ok": True, "export_dir": str(target), "message": msg}
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось открыть папку: {exc}"
            ) from exc

    @app.post("/api/music/tracks/{track_id}/export")
    async def music_export_single_track(
        track_id: str, payload: ExportActionPayload | None = None
    ) -> dict[str, Any]:
        target = _resolve_music_export_dir(payload.export_dir if payload else None)
        try:
            dest = await asyncio.to_thread(
                music_gallery.export_track_to_dir, track_id, target
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Не удалось скопировать трек: {exc}"
            ) from exc
        if not dest:
            raise HTTPException(status_code=404, detail="Аудиофайл трека не найден.")
        if payload and payload.export_dir and payload.export_dir.strip():
            studio_store.save_state({"music_export_dir": str(target)})
        return {
            "ok": True,
            "path": str(dest),
            "filename": dest.name,
            "export_dir": str(target),
        }

    @app.post("/api/music/export/favorites")
    async def music_export_favorites(
        payload: ExportActionPayload | None = None,
    ) -> dict[str, Any]:
        target = _resolve_music_export_dir(payload.export_dir if payload else None)
        favs = [t for t in music_gallery.list_tracks() if t.favorite]
        if not favs:
            return {
                "ok": True,
                "count": 0,
                "files": [],
                "export_dir": str(target),
                "message": "Нет избранных треков (отметь сердечком ❤️).",
            }
        exported: list[str] = []
        try:
            for t in favs:
                dest = await asyncio.to_thread(
                    music_gallery.export_track_to_dir, t.id, target
                )
                if dest:
                    exported.append(dest.name)
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Ошибка экспорта избранных: {exc}"
            ) from exc
        if payload and payload.export_dir and payload.export_dir.strip():
            studio_store.save_state({"music_export_dir": str(target)})
        return {
            "ok": True,
            "count": len(exported),
            "files": exported,
            "export_dir": str(target),
        }

    @app.post("/api/music/tracks/{track_id}/reveal")
    async def music_reveal_track(track_id: str) -> dict[str, Any]:
        audio_path = music_gallery.get_audio_path(track_id)
        if not audio_path:
            raise HTTPException(status_code=404, detail="Аудиофайл трека не найден.")
        try:
            msg = await asyncio.to_thread(pc_executor.platform.reveal_file, audio_path)
            return {"ok": True, "path": str(audio_path.resolve()), "message": msg}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Не удалось открыть папку: {exc}") from exc

    @app.get("/api/music/tracks/{track_id}/audio")
    async def music_get_track_audio(track_id: str) -> FileResponse:
        track = music_gallery.get_track(track_id)
        audio_path = music_gallery.get_audio_path(track_id)
        if not track or not audio_path:
            raise HTTPException(status_code=404, detail="Трек не найден.")
        mime_map = {
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
        }
        media = mime_map.get(audio_path.suffix.lower(), "audio/wav")
        return FileResponse(audio_path, media_type=media, filename=track.friendly_filename())

    @app.delete("/api/music/tracks/{track_id}")
    async def music_delete_track(track_id: str) -> dict[str, str]:
        if not music_gallery.delete_track(track_id):
            raise HTTPException(status_code=404, detail="Трек не найден.")
        return {"deleted": track_id}

    @app.get("/api/models/catalog")
    async def models_catalog() -> dict[str, Any]:
        return await setup_mgr.list_model_catalog(active_music_model=music_client.config_path)

    @app.post("/api/models/ollama/pull")
    async def models_pull_ollama(payload: OllamaPullPayload) -> dict[str, Any]:
        model_name = payload.model.strip()
        act = activity.start(
            kind="setup",
            title=f"⬇️ Ollama: загрузка/обновление «{model_name}»",
            detail="Запускаю ollama pull...",
        )
        act_id = act.id

        async def _runner() -> None:
            try:
                res = await setup_mgr.pull_ollama_model_by_name(
                    model_name,
                    report=lambda m, p: activity.update(act_id, detail=m, progress_pct=p),
                )
                activity.succeed(act_id, detail=str(res.get("message") or "Готово"))
            except Exception as exc:
                activity.fail(act_id, error=str(exc))

        t = asyncio.create_task(_runner())
        bg_tasks.add(t)
        t.add_done_callback(bg_tasks.discard)
        return {"started": True, "task_id": act_id, "model": model_name}

    @app.post("/api/models/music/select")
    async def models_select_music(payload: MusicModelSelectPayload) -> dict[str, Any]:
        selected = payload.model.strip()
        music_client.config_path = selected
        studio_store.save_state({"music_active_model": selected})
        restarted = False
        if payload.restart_server:
            await music_client.unload_vram()
            music_client.stop_sidecar()
            restarted = music_client.start_sidecar()
        return {
            "ok": True,
            "active_model": selected,
            "restarted": restarted,
            "message": (
                f"Выбрана музыкальная модель «{selected}». "
                + (
                    "Сервер ACE-Step перезапускается с новой моделью "
                    "(при первом запуске веса догрузятся автоматически)."
                    if restarted
                    else (
                        "Перезапустите сервер ACE-Step (или нажмите «Применить и перезапустить»), "
                        "чтобы активировать её."
                    )
                )
            ),
        }

    @app.post("/api/models/music/update")
    async def models_update_music() -> dict[str, Any]:
        act = activity.start(
            kind="setup",
            title="🔄 Обновление ACE-Step 1.5",
            detail="Выполняю git pull...",
        )
        act_id = act.id
        try:
            res = await setup_mgr.update_acestep_engine(
                report=lambda m, p: activity.update(act_id, detail=m, progress_pct=p)
            )
            activity.succeed(act_id, detail=str(res.get("message") or "Обновлено"))
            return res
        except Exception as exc:
            activity.fail(act_id, error=str(exc))
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Storage Folders & Residual / Temp File Cleanup (Windows + Linux)
    # ------------------------------------------------------------------
    def _storage_registry() -> list[dict[str, Any]]:
        acestep_out = music_client.install_dir / "gradio_outputs"
        acestep_cache = music_client.install_dir / ".cache"
        sys_temp = Path(tempfile.gettempdir())
        return [
            {
                "id": "music",
                "title": "📀 Сгенерированная музыка",
                "description": "Готовые треки (.mp3/.wav/.flac) и JSON-рецепты из Music Lab.",
                "path": music_dir,
            },
            {
                "id": "voices",
                "title": "🧬 Образцы голосов",
                "description": "Загруженные и записанные образцы голоса для клонирования.",
                "path": paths["voices_dir"],
            },
            {
                "id": "acestep_outputs",
                "title": "🧹 Остаточные файлы ACE-Step",
                "description": "Промежуточные рендеры и кэш ACE-Step (gradio_outputs / .cache).",
                "path": acestep_out if acestep_out.exists() else acestep_cache,
            },
            {
                "id": "temp_audio",
                "title": "🗑️ Временная папка ОС (конвертация)",
                "description": (
                    "Системная временная папка, куда ACE-Step и конвертер пишут temp-файлы."
                ),
                "path": sys_temp,
                "temp_only": True,
            },
            {
                "id": "models",
                "title": "🧠 Папка моделей (LLM / TTS / Music)",
                "description": "Веса Ollama, HuggingFace, PyTorch и ACE-Step 1.5.",
                "path": cfg.resolve_path(cfg.app.models_dir),
            },
            {
                "id": "data",
                "title": "🗂️ Данные, конфиги и профиль браузера",
                "description": "Вся портативная папка data/ (история, пресеты, OpenJarvis, MCP).",
                "path": data_dir,
            },
        ]

    def _quick_folder_stats(path: Path, *, temp_only: bool = False) -> tuple[int, float]:
        if not path.exists():
            return 0, 0.0
        count = 0
        total_bytes = 0
        if temp_only:
            prefixes = ("ctx_audio", "acestep", "aifriend_")
            try:
                for entry in path.iterdir():
                    if entry.is_file() and entry.name.lower().startswith(prefixes):
                        count += 1
                        total_bytes += entry.stat().st_size
            except OSError:
                pass
            return count, round(total_bytes / (1024 * 1024), 2)

        stack = [path]
        visited = 0
        while stack and visited < 3000:
            cur = stack.pop()
            try:
                for entry in cur.iterdir():
                    visited += 1
                    if entry.is_file():
                        count += 1
                        total_bytes += entry.stat().st_size
                    elif entry.is_dir() and not entry.is_symlink():
                        if entry.name not in {".venv", ".git", "__pycache__", "node_modules"}:
                            stack.append(entry)
            except OSError:
                continue
        return count, round(total_bytes / (1024 * 1024), 2)

    @app.get("/api/storage/folders")
    async def storage_list_folders() -> dict[str, Any]:
        def _collect() -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for item in _storage_registry():
                p: Path = item["path"]
                is_tmp = bool(item.get("temp_only"))
                f_count, size_mb = _quick_folder_stats(p, temp_only=is_tmp)
                out.append(
                    {
                        "id": item["id"],
                        "title": item["title"],
                        "description": item["description"],
                        "path": str(p),
                        "exists": p.exists(),
                        "file_count": f_count,
                        "size_mb": size_mb,
                    }
                )
            return out

        return {"folders": await asyncio.to_thread(_collect)}

    @app.post("/api/storage/open")
    async def storage_open_folder(payload: OpenFolderPayload) -> dict[str, Any]:
        lookup = {item["id"]: item for item in _storage_registry()}
        item = lookup.get(payload.folder_id.strip())
        if not item:
            raise HTTPException(
                status_code=404, detail=f"Неизвестный каталог: {payload.folder_id}"
            )
        target: Path = item["path"]
        try:
            msg = await asyncio.to_thread(pc_executor.platform.open_folder, target)
            return {"ok": True, "folder_id": item["id"], "path": str(target), "message": msg}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Не удалось открыть папку: {exc}") from exc

    @app.post("/api/storage/clean-temp")
    async def storage_clean_temp() -> dict[str, Any]:
        import time as _time

        def _cleanup() -> tuple[int, float]:
            removed = 0
            freed_bytes = 0
            now = _time.time()
            # 1. Remove stale temp audio files in OS temp dir (older than 60s)
            sys_temp = Path(tempfile.gettempdir())
            prefixes = ("ctx_audio", "acestep", "aifriend_")
            try:
                for entry in sys_temp.iterdir():
                    if not entry.is_file():
                        continue
                    if not entry.name.lower().startswith(prefixes):
                        continue
                    st = entry.stat()
                    if now - st.st_mtime < 60:
                        continue
                    size = st.st_size
                    try:
                        entry.unlink()
                        removed += 1
                        freed_bytes += size
                    except OSError:
                        pass
            except OSError:
                pass
            # 2. Clean residual ACE-Step gradio_outputs files (older than 60s)
            gradio_out = music_client.install_dir / "gradio_outputs"
            if gradio_out.is_dir():
                for f in gradio_out.rglob("*"):
                    if not f.is_file():
                        continue
                    try:
                        st = f.stat()
                        if now - st.st_mtime < 60:
                            continue
                        size = st.st_size
                        f.unlink()
                        removed += 1
                        freed_bytes += size
                    except OSError:
                        pass
            return removed, round(freed_bytes / (1024 * 1024), 2)

        count, freed_mb = await asyncio.to_thread(_cleanup)
        return {
            "ok": True,
            "removed_files": count,
            "freed_mb": freed_mb,
            "message": (
                f"Удалено временных файлов: {count} (освобождено {freed_mb} МБ)."
                if count
                else "Остаточных временных файлов не найдено — всё чисто!"
            ),
        }

    # ------------------------------------------------------------------
    # Assistant Templates / Mini-Prompts & Full Studio Orchestrator Wire
    # ------------------------------------------------------------------
    def _apply_live_settings_dict(patch: dict[str, Any]) -> dict[str, Any]:
        if patch.get("tts_engine") in tts_mgr.engines:
            cfg.speech_server.tts.engine = str(patch["tts_engine"])  # type: ignore[assignment]
        if patch.get("voice_id") and str(patch["voice_id"]).strip():
            cfg.speech_server.tts.default_voice_preset = str(patch["voice_id"]).strip()
        if patch.get("tts_engine") or patch.get("voice_id"):
            persist_active_tts_choice(
                cfg,
                engine=cfg.speech_server.tts.engine,
                voice_preset=cfg.speech_server.tts.default_voice_preset,
            )
        if isinstance(patch.get("speech_speed"), (int, float)):
            voice_runtime["speech_speed"] = float(patch["speech_speed"])
        if patch.get("persona_id"):
            assistant_session.persona_id = str(patch["persona_id"])
        if patch.get("verbosity") in {"short", "medium", "detailed"}:
            assistant_session.verbosity = str(patch["verbosity"])
        if patch.get("thinking_cue") in {"none", "chime", "filler"}:
            voice_runtime["thinking_cue"] = str(patch["thinking_cue"])

        loop_obj: VoiceAssistantLoop | None = voice_runtime.get("loop")
        if loop_obj is not None:
            loop_obj.thinking_cue = voice_runtime["thinking_cue"]
        saved = _current_live_settings()
        studio_store.save_state({"live_assistant": saved})
        return saved

    async def _open_folder_by_id(folder_id: str) -> str:
        lookup = {item["id"]: item for item in _storage_registry()}
        item = lookup.get(folder_id.strip())
        if not item:
            raise ValueError(f"Неизвестный каталог: {folder_id}")
        return await asyncio.to_thread(pc_executor.platform.open_folder, item["path"])

    chats_service = ChatsService(
        cfg,
        mcp_hub=mcp_hub,
        confirmations=pending_actions_mgr,
    )

    async def _on_chat_hud_alert(title: str, body: str) -> None:
        await hud_hub.publish_rich_message(
            role="assistant",
            text="",
            detail=title,
            attachments=[
                {
                    "kind": "card",
                    "badge": "📰 Чаты",
                    "title": title,
                    "body": body,
                }
            ],
        )

    async def _studio_screen_action(mode: str, prompt: str) -> dict[str, Any]:
        clean_mode = (mode or "ocr").strip().lower()
        if clean_mode == "describe" and prompt:
            return await vision_look_at_screen(
                VisionScreenPayload(prompt=prompt, speak=False, speak_target="none")
            )
        reg_mode: Literal["ocr", "translate", "describe"] = (
            clean_mode if clean_mode in ("ocr", "translate", "describe") else "ocr"
        )
        return await vision_region_capture(
            VisionRegionPayload(mode=reg_mode, target_lang="русский", copy_to_clipboard=True)
        )

    chat_automations = ChatAutomationEngine(
        cfg,
        chats_service=chats_service,
        pc_executor=pc_executor,
        on_hud_alert=_on_chat_hud_alert,
    )
    studio_orchestrator = StudioOrchestrator(
        cfg,
        templates=template_store,
        activity=activity,
        music_client=music_client,
        music_gallery=music_gallery,
        tts_mgr=tts_mgr,
        stt_mgr=stt_mgr,
        vram_mgr=vram_mgr,
        memory_guardian=memory_guardian,
        watch_music_fn=_watch_music_task,
        open_folder_fn=_open_folder_by_id,
        clean_temp_fn=storage_clean_temp,
        apply_settings_fn=_apply_live_settings_dict,
        get_live_settings_fn=_current_live_settings,
        chats_service=chats_service,
        chat_automations=chat_automations,
        screen_action_fn=_studio_screen_action,
        publish_rich_fn=hud_hub.publish_rich_message,
    )
    assistant_session.studio = studio_orchestrator
    app.state.template_store = template_store
    app.state.studio_orchestrator = studio_orchestrator
    app.state.chats_service = chats_service
    app.state.chat_automations = chat_automations

    @app.on_event("startup")
    async def _start_chat_scheduler_on_boot() -> None:
        if chat_automations.scheduler_enabled:
            chat_automations.ensure_scheduler_started()

    async def _shutdown_all_resources() -> dict[str, Any]:
        """
        Cleanly tear down EVERY active task, browser engine, MCP subprocess tree,
        sidecar, and GPU neural model WITHOUT ever waking or loading GPU models on exit!
        """
        import gc
        import sys

        report: dict[str, Any] = {"cleaned": []}

        # 0. Immediately cancel ALL running activities & signal Qwen3-TTS to stop generating
        try:
            tts_mgr.request_cancel_all()
            await asyncio.wait_for(
                activity.cancel_all(reason="Выход из программы"), timeout=2.5
            )
            report["cleaned"].append("active_tasks")
        except Exception:
            pass

        # 1. Stop live voice mic loop
        try:
            if _is_voice_running():
                await asyncio.wait_for(assistant_voice_stop(), timeout=3.0)
                report["cleaned"].append("voice_loop")
        except Exception:
            pass

        # 2. Stop background chat scheduler
        try:
            await asyncio.wait_for(chat_automations.stop_scheduler(), timeout=2.0)
            report["cleaned"].append("chat_scheduler")
        except Exception:
            pass

        # 3. Terminate all MCP server process trees (Playwright + headless Chromium + desktop MCP)
        try:
            await asyncio.wait_for(mcp_hub.close_all(), timeout=5.0)
            report["cleaned"].append("mcp_servers")
        except Exception:
            pass

        # 4. Close any standalone persistent-profile login browser windows launched by AIFriend
        try:
            closed_browsers = await asyncio.to_thread(chats_service.close_login_browsers)
            if closed_browsers:
                report["cleaned"].append(f"login_browsers:{closed_browsers}")
        except Exception:
            pass

        # 5. Unload ACE-Step 1.5 VRAM ONLY if running, & stop music sidecar process tree
        try:
            if await asyncio.wait_for(music_client.is_running(), timeout=1.5):
                await asyncio.wait_for(music_client.unload_vram(), timeout=3.0)
        except Exception:
            pass
        try:
            await asyncio.to_thread(music_client.stop_sidecar)
            report["cleaned"].append("music_sidecar")
        except Exception:
            pass

        # 6. Unload local STT & TTS models WITHOUT initializing CUDA if torch wasn't loaded
        try:
            tts_mgr.unload_all()
            stt_mgr.unload_all()
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_initialized():
                torch_mod.cuda.empty_cache()
            report["cleaned"].append("stt_tts_cuda")
        except Exception:
            pass

        # 7. Unload ONLY currently resident Ollama models (never loads anything!)
        try:
            if await asyncio.wait_for(vram_mgr.is_running(), timeout=1.5):
                loaded = await asyncio.wait_for(vram_mgr.list_loaded_models(), timeout=2.0)
                if loaded:
                    unloaded = await asyncio.wait_for(vram_mgr.unload_all(), timeout=4.0)
                    if unloaded:
                        report["cleaned"].append(f"ollama_vram:{','.join(unloaded)}")
        except Exception:
            pass

        # 8. Close open HUD WebSockets so Uvicorn exits immediately without hanging
        try:
            await asyncio.wait_for(hud_hub.close_all(), timeout=2.0)
            report["cleaned"].append("hud_websockets")
        except Exception:
            pass

        return report

    app.state.shutdown_all_resources = _shutdown_all_resources

    @app.on_event("shutdown")
    async def _on_server_shutdown() -> None:
        await _shutdown_all_resources()

    @app.post("/api/system/cleanup")
    async def system_cleanup_all() -> dict[str, Any]:
        """Manually trigger full cleanup of models, MCP browsers, and background tasks."""
        res = await _shutdown_all_resources()
        return {"ok": True, **res}

    # ------------------------------------------------------------------
    # LM-Studio-style LLM Engine Controls & Transparent 2-Tier Memory
    # ------------------------------------------------------------------
    @app.get("/api/llm/engine")
    async def llm_engine_get() -> dict[str, Any]:
        active_model = assistant_session.model or cfg.ollama.default_model
        specs = await inspect_ollama_model_specs(
            cfg.ollama.base_url,
            active_model,
            configured_num_ctx=assistant_session.llm_options.num_ctx,
        )
        breakdown = assistant_session.get_context_breakdown(
            cfg.speech_server.tts.default_voice_preset
        )
        return {
            "model": active_model,
            "options": assistant_session.llm_options.to_dict(),
            "specs": specs,
            "presets": list(LLM_ENGINE_PRESETS),
            "context": breakdown,
        }

    @app.put("/api/llm/engine")
    async def llm_engine_update(payload: LLMEnginePayload) -> dict[str, Any]:
        patch = {
            k: v
            for k, v in payload.model_dump(exclude={"clear_seed", "model"}).items()
            if v is not None
        }
        if payload.clear_seed:
            patch["seed"] = None
        if payload.model and payload.model.strip():
            assistant_session.model = payload.model.strip()
        opts = assistant_session.apply_llm_options(patch)
        if not opts.persist_history:
            assistant_session.memory_store.clear_history_file()
        else:
            assistant_session._persist_history_if_enabled()
        studio_store.save_state({"llm_options": opts.to_dict()})
        active_model = assistant_session.model or cfg.ollama.default_model
        specs = await inspect_ollama_model_specs(
            cfg.ollama.base_url,
            active_model,
            configured_num_ctx=opts.num_ctx,
        )
        breakdown = assistant_session.get_context_breakdown(
            cfg.speech_server.tts.default_voice_preset
        )
        return {
            "ok": True,
            "model": active_model,
            "options": opts.to_dict(),
            "specs": specs,
            "context": breakdown,
        }

    @app.get("/api/memory/facts")
    async def memory_facts_list() -> dict[str, Any]:
        facts = [f.to_dict() for f in assistant_session.memory_store.list_facts()]
        breakdown = assistant_session.get_context_breakdown(
            cfg.speech_server.tts.default_voice_preset
        )
        return {
            "facts": facts,
            "count": len(facts),
            "context": breakdown,
            "options": assistant_session.llm_options.to_dict(),
        }

    @app.post("/api/memory/facts")
    async def memory_facts_add(payload: MemoryFactCreatePayload) -> dict[str, Any]:
        try:
            fact = assistant_session.memory_store.add_fact(
                payload.text, category=payload.category, source="manual"
            )
            return {
                "ok": True,
                "fact": fact.to_dict(),
                "context": assistant_session.get_context_breakdown(
                    cfg.speech_server.tts.default_voice_preset
                ),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/memory/facts/{fact_id}")
    async def memory_facts_update(
        fact_id: str, payload: MemoryFactUpdatePayload
    ) -> dict[str, Any]:
        fact = assistant_session.memory_store.update_fact(
            fact_id,
            text=payload.text,
            category=payload.category,
            enabled=payload.enabled,
        )
        if fact is None:
            raise HTTPException(status_code=404, detail="Факт памяти не найден.")
        return {
            "ok": True,
            "fact": fact.to_dict(),
            "context": assistant_session.get_context_breakdown(
                cfg.speech_server.tts.default_voice_preset
            ),
        }

    @app.delete("/api/memory/facts/{fact_id}")
    async def memory_facts_delete(fact_id: str) -> dict[str, Any]:
        if not assistant_session.memory_store.delete_fact(fact_id):
            raise HTTPException(status_code=404, detail="Факт памяти не найден.")
        return {
            "ok": True,
            "deleted": fact_id,
            "context": assistant_session.get_context_breakdown(
                cfg.speech_server.tts.default_voice_preset
            ),
        }

    @app.post("/api/memory/compress")
    async def memory_compress_history() -> dict[str, Any]:
        act = activity.start(
            kind="assistant",
            title="🗜️ Сжатие истории диалога",
            detail="Делаю краткую выжимку старых сообщений для освобождения контекста...",
        )
        act_id = act.id
        try:
            res = await assistant_session.compress_history()
            activity.succeed(act_id, detail=res["message"])
            res["context"] = assistant_session.get_context_breakdown(
                cfg.speech_server.tts.default_voice_preset
            )
            return res
        except Exception as exc:
            activity.fail(act_id, error=str(exc))
            raise HTTPException(status_code=500, detail=f"Ошибка сжатия: {exc}") from exc

    # ------------------------------------------------------------------
    # Stage C: Web Chats (Playwright MCP + Persistent Profile) & Channels
    # ------------------------------------------------------------------
    @app.get("/api/chats/status")
    async def chats_status() -> dict[str, Any]:
        snap = await asyncio.to_thread(chats_service.status_snapshot)
        snap["show_browser"] = not cfg.mcp.browser_chats.headless
        return snap

    @app.get("/api/chats/browser-mode")
    async def chats_get_browser_mode() -> dict[str, Any]:
        return {
            "show_browser": not cfg.mcp.browser_chats.headless,
            "headless": bool(cfg.mcp.browser_chats.headless),
        }

    @app.post("/api/chats/browser-mode")
    async def chats_set_browser_mode(payload: ChatBrowserModePayload) -> dict[str, Any]:
        cfg.mcp.browser_chats.headless = not bool(payload.show_browser)
        studio_store.save_state({"chats_show_browser": bool(payload.show_browser)})
        # Restart Playwright MCP on next call so headless/headed flag applies immediately
        await mcp_hub.close_server("playwright")
        return {
            "ok": True,
            "show_browser": bool(payload.show_browser),
            "headless": bool(cfg.mcp.browser_chats.headless),
        }

    @app.post("/api/chats/web")
    async def chats_add_web(payload: WebChatCreatePayload) -> dict[str, Any]:
        try:
            entry = chats_service.registry.add(
                name=payload.name, url=payload.url, notes=payload.notes
            )
            return {"ok": True, "chat": entry.to_dict()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/chats/web/{chat_id}")
    async def chats_delete_web(chat_id: str) -> dict[str, Any]:
        if not chats_service.registry.delete(chat_id):
            raise HTTPException(status_code=404, detail="Веб-чат не найден.")
        return {"ok": True, "deleted": chat_id}

    @app.post("/api/chats/web/{chat_id}/login")
    async def chats_login_web(chat_id: str) -> dict[str, Any]:
        entry = chats_service.registry.get(chat_id)
        if not entry:
            raise HTTPException(status_code=404, detail="Веб-чат не найден.")
        try:
            return await asyncio.to_thread(chats_service.launch_persistent_browser_login, entry.url)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/chats/web/{chat_id}/read")
    async def chats_read_web(chat_id: str) -> dict[str, Any]:
        entry = chats_service.registry.get(chat_id)
        if not entry:
            raise HTTPException(status_code=404, detail="Веб-чат не найден.")
        act = activity.start(
            kind="chats",
            title=f"💬 Чтение веб-чата: {entry.name}",
            detail="Открываю страницу через Playwright MCP в постоянном профиле...",
        )
        act_id = act.id
        try:
            res = await chats_service.read_web_chat_via_mcp(entry, summarize=True)
            activity.succeed(act_id, detail=f"Чат «{entry.name}» прочитан")
            return res
        except Exception as exc:
            activity.fail(act_id, error=str(exc))
            raise HTTPException(
                status_code=500,
                detail=f"Не удалось прочитать веб-чат «{entry.name}» через Playwright MCP: {exc}",
            ) from exc

    @app.post("/api/chats/web/{chat_id}/send")
    async def chats_send_web(chat_id: str, payload: WebChatSendPayload) -> dict[str, Any]:
        entry = chats_service.registry.get(chat_id)
        if not entry:
            raise HTTPException(status_code=404, detail="Веб-чат не найден.")
        try:
            pending = await chats_service.queue_send_web_chat_message(
                chat=entry,
                recipient=payload.recipient,
                text=payload.text,
                source="chats_ui",
            )
            return {
                "status": "pending",
                "message": pending.prompt_ru,
                "pending_action": pending.to_dict(),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/chats/channels/telegram")
    async def chats_setup_telegram(payload: TelegramChannelPayload) -> dict[str, Any]:
        try:
            return chats_service.setup_openjarvis_telegram(
                bot_token=payload.bot_token,
                allowed_chat_ids=payload.allowed_chat_ids,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/chats/channels/whatsapp")
    async def chats_setup_whatsapp() -> dict[str, Any]:
        return chats_service.setup_openjarvis_whatsapp()

    @app.get("/api/chats/rules")
    async def chats_list_rules() -> dict[str, Any]:
        return chat_automations.get_state()

    @app.post("/api/chats/rules")
    async def chats_upsert_rule(payload: ChatRulePayload) -> dict[str, Any]:
        rule = chat_automations.upsert_rule(payload.model_dump())
        return {"ok": True, "rule": rule.to_dict(), "state": chat_automations.get_state()}

    @app.delete("/api/chats/rules/{rule_id}")
    async def chats_delete_rule(rule_id: str) -> dict[str, Any]:
        if not chat_automations.delete_rule(rule_id):
            raise HTTPException(status_code=404, detail="Правило не найдено.")
        return {"ok": True, "deleted": rule_id}

    @app.post("/api/chats/rules/reorder")
    async def chats_reorder_rules(payload: ChatRulesReorderPayload) -> dict[str, Any]:
        ordered = chat_automations.reorder_rules(payload.rule_ids)
        return {
            "ok": True,
            "order": [r.id for r in ordered],
            "state": chat_automations.get_state(),
        }

    @app.post("/api/chats/rules/bulk")
    async def chats_bulk_rules(payload: ChatRulesBulkPayload) -> dict[str, Any]:
        try:
            return chat_automations.bulk_update_rules(payload.action, payload.rule_ids)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/chats/rules/run-all")
    async def chats_run_all_rules(
        payload: ChatRulesBatchRunPayload | None = None,
    ) -> dict[str, Any]:
        rule_ids = payload.rule_ids if payload else None
        only_enabled = payload.only_enabled if payload else True
        title = (
            f"▶ Выполнение выбранных правил ({len(rule_ids)})"
            if rule_ids
            else "▶ Последовательное выполнение всех правил"
        )
        act = activity.start(
            kind="chats",
            title=title,
            detail="Запуск правил по очереди (сверху вниз по приоритету)...",
            progress_pct=2.0,
        )
        act_id = act.id
        activity.register_cancel_hook(act_id, lambda: mcp_hub.close_server("playwright"))

        def _on_prog(idx: int, total: int, rule_obj: Any) -> None:
            pct = max(5.0, min(95.0, round(((idx - 1) / max(1, total)) * 100.0, 1)))
            activity.update(
                act_id,
                detail=f"Шаг {idx} из {total}: {rule_obj.name}",
                progress_pct=pct,
            )

        try:
            res = await chat_automations.run_rules_batch(
                rule_ids=rule_ids,
                only_enabled=only_enabled,
                on_progress=_on_prog,
            )
            activity.succeed(act_id, detail=str(res.get("message") or "Все правила выполнены!"))
            return res
        except asyncio.CancelledError:
            await activity.cancel(act_id, reason="Выполнение правил остановлено пользователем")
            return {
                "ok": False,
                "cancelled": True,
                "count": 0,
                "message": "⏹ Выполнение правил остановлено пользователем.",
                "results": [],
            }
        except Exception as exc:
            msg = humanize_server_error(exc, "Ошибка выполнения правил")
            activity.fail(act_id, error=msg)
            raise HTTPException(status_code=500, detail=msg) from exc

    @app.put("/api/chats/scheduler")
    async def chats_update_scheduler(payload: ChatSchedulerPayload) -> dict[str, Any]:
        sched = chat_automations.update_scheduler(
            enabled=payload.enabled,
            quiet_start=payload.quiet_start,
            quiet_end=payload.quiet_end,
            respect_quiet_hours=payload.respect_quiet_hours,
        )
        return {"ok": True, "scheduler": sched}

    @app.post("/api/chats/rules/{rule_id}/run")
    async def chats_run_rule(
        rule_id: str, payload: ChatRuleRunPayload | None = None
    ) -> dict[str, Any]:
        sample = payload.sample_text if payload else None
        force = payload.force if payload else True
        if sample is not None:
            try:
                return await chat_automations.run_rule(rule_id, sample_text=sample, force=force)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Ошибка правила: {exc}") from exc

        rule_obj = chat_automations.get_rule(rule_id)
        if rule_obj is None:
            raise HTTPException(status_code=404, detail=f"Правило «{rule_id}» не найдено.")
        scope_lbl = rule_obj.dialog_filter or ", ".join(rule_obj.effective_chat_ids())
        act = activity.start(
            kind="chats",
            title=f"⚡ Правило: {rule_obj.name}",
            detail=f"Открываю чат ({scope_lbl}) и выполняю анализ...",
        )
        act_id = act.id
        activity.register_cancel_hook(act_id, lambda: mcp_hub.close_server("playwright"))
        try:
            res = await chat_automations.run_rule(rule_id, sample_text=None, force=force)
            if res.get("matched"):
                activity.succeed(act_id, detail="Правило выполнено — результат в ленте событий!")
            else:
                activity.succeed(
                    act_id,
                    detail=str(res.get("message") or "Проверка завершена (совпадений нет)"),
                )
            return res
        except asyncio.CancelledError:
            await activity.cancel(act_id, reason="Выполнение правила остановлено пользователем")
            return {"ok": False, "cancelled": True, "matched": False, "message": "Остановлено"}
        except KeyError as exc:
            activity.fail(act_id, error=str(exc))
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            activity.fail(act_id, error=str(exc))
            raise HTTPException(status_code=500, detail=f"Ошибка правила: {exc}") from exc

    @app.post("/api/chats/digest/now")
    async def chats_digest_now() -> dict[str, Any]:
        act = activity.start(
            kind="chats",
            title="📰 Сборка дневной выжимки по чатам",
            detail="Опрашиваю выбранные чаты и сортирую сообщения...",
        )
        act_id = act.id
        activity.register_cancel_hook(act_id, lambda: mcp_hub.close_server("playwright"))
        try:
            res = await chat_automations.run_daily_digest_all()
            activity.succeed(act_id, detail="Дневная выжимка готова!")
            return res
        except asyncio.CancelledError:
            await activity.cancel(act_id, reason="Сборка выжимки остановлена пользователем")
            return {"ok": False, "cancelled": True, "ran": 0, "results": []}
        except Exception as exc:
            activity.fail(act_id, error=str(exc))
            raise HTTPException(status_code=500, detail=f"Ошибка дайджеста: {exc}") from exc

    @app.delete("/api/chats/events")
    async def chats_clear_events() -> dict[str, Any]:
        chat_automations.clear_events()
        return {"ok": True}

    @app.get("/api/chats/cdp/status")
    async def chats_cdp_status() -> dict[str, Any]:
        return await chats_service.inspect_cdp_status()

    @app.post("/api/chats/cdp/launch")
    async def chats_cdp_launch() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(chats_service.launch_cdp_browser)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/chats/dialogs")
    async def chats_cached_dialogs() -> dict[str, Any]:
        cached = chats_service.get_cached_dialogs()
        flat: list[dict[str, str]] = []
        messengers: list[dict[str, Any]] = []
        for entry in chats_service.registry.list_chats():
            names = cached.get(entry.id, [])
            messengers.append(
                {
                    "chat_id": entry.id,
                    "chat_name": entry.name,
                    "url": entry.url,
                    "source": "cache" if names else "none",
                    "status": "ok" if names else "empty",
                    "message": (
                        f"В кэше: {len(names)} чатов."
                        if names
                        else "Ещё не сканировался — нажми «🔄 Пересканировать»."
                    ),
                    "dialogs": names,
                }
            )
            for n in names:
                flat.append({"chat_id": entry.id, "chat_name": entry.name, "title": n})
        return {
            "dialogs": flat,
            "messengers": messengers,
            "by_chat": cached,
            "count": len(flat),
        }

    @app.post("/api/chats/discover")
    async def chats_discover_dialogs(payload: ChatDiscoverPayload) -> dict[str, Any]:
        target_ids = payload.chat_ids or [c.id for c in chats_service.registry.list_chats()]
        act = activity.start(
            kind="chats",
            title="🔍 Поиск диалогов в браузере",
            detail="Считываю список чатов и контактов (CDP / Playwright)...",
        )
        act_id = act.id
        activity.register_cancel_hook(act_id, lambda: mcp_hub.close_server("playwright"))
        try:
            res = await chats_service.discover_chat_dialogs(target_ids)
            activity.succeed(act_id, detail=f"Найдено диалогов: {res['count']}")
            return res
        except asyncio.CancelledError:
            await activity.cancel(act_id, reason="Сканирование остановлено пользователем")
            return {"ok": False, "cancelled": True, "dialogs": [], "messengers": [], "count": 0}
        except Exception as exc:
            activity.fail(act_id, error=str(exc))
            raise HTTPException(
                status_code=500,
                detail=f"Ошибка сканирования чатов: {exc}",
            ) from exc

    @app.get("/api/chats/participants")
    async def chats_cached_participants(
        chat_id: str | None = None, dialog: str | None = None
    ) -> dict[str, Any]:
        cached = chats_service.get_cached_participants(chat_id, dialog)
        if chat_id and dialog:
            key = f"{chat_id}::{dialog.strip().lower()}"
            items = cached.get(key, [])
            return {"participants": items, "count": len(items)}
        return {"by_dialog": cached}

    @app.post("/api/chats/participants/discover")
    async def chats_discover_participants(
        payload: ChatParticipantsDiscoverPayload,
    ) -> dict[str, Any]:
        act = activity.start(
            kind="chats",
            title=f"👥 Участники чата: {payload.dialog_name or payload.chat_id}",
            detail="Открываю выбранный общий чат и собираю имена авторов/участников...",
        )
        act_id = act.id
        activity.register_cancel_hook(act_id, lambda: mcp_hub.close_server("playwright"))
        try:
            res = await chats_service.discover_dialog_participants(
                payload.chat_id, payload.dialog_name
            )
            activity.succeed(act_id, detail=f"Найдено участников: {res['count']}")
            return res
        except asyncio.CancelledError:
            await activity.cancel(act_id, reason="Сбор участников остановлен пользователем")
            return {"ok": False, "cancelled": True, "participants": [], "count": 0}
        except ValueError as exc:
            activity.fail(act_id, error=str(exc))
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            activity.fail(act_id, error=str(exc))
            raise HTTPException(
                status_code=500,
                detail=f"Ошибка сканирования участников чата: {exc}",
            ) from exc

    @app.post("/api/vision/region")
    async def vision_region_capture(payload: VisionRegionPayload) -> dict[str, Any]:
        mode_hints = {
            "ocr": "AIFriend OCR: выделите область с текстом мышкой (Esc / ПКМ — отмена)",
            "translate": (
                f"AIFriend Перевод ({payload.target_lang}): выделите область мышкой (Esc — отмена)"
            ),
            "describe": "AIFriend Зрение: выделите фрагмент экрана мышкой (Esc — отмена)",
        }
        shot = await asyncio.to_thread(
            capture_screen_region_interactive,
            prompt_hint=mode_hints.get(payload.mode, mode_hints["ocr"]),
        )
        if shot is None:
            return {"ok": True, "cancelled": True, "text": ""}

        title_map = {
            "ocr": "✂️ OCR: распознавание области экрана",
            "translate": f"🌍 Перевод области ({payload.target_lang})",
            "describe": "👁️ Анализ выделенной области",
        }
        act = activity.start(
            kind="vision",
            title=title_map.get(payload.mode, "✂️ Область экрана"),
            detail=f"Фрагмент {shot.width}×{shot.height} — обрабатываю через Vision LLM...",
        )
        act_id = act.id
        try:
            shot_meta = shot.to_meta_dict()
            await hud_hub.publish_rich_message(
                role="user",
                text=title_map.get(payload.mode, "✂️ Область экрана"),
                detail=f"Фрагмент {shot.width}×{shot.height}...",
                attachments=[
                    {
                        "kind": "image",
                        "url": shot_meta.get("data_url") or "",
                        "title": f"✂️ Выделенная область ({shot.width}×{shot.height})",
                    }
                ],
            )
            res = await analyze_region_image(
                cfg,
                image_base64=shot.image_base64,
                mode=payload.mode,
                target_lang=payload.target_lang,
            )
            text = res["text"]
            copied = False
            if payload.copy_to_clipboard and text:
                copied = await asyncio.to_thread(pc_executor.platform.write_clipboard, text)
            prefix = (
                "✂️ Распознанный текст"
                if payload.mode == "ocr"
                else (
                    f"🌍 Перевод ({payload.target_lang})"
                    if payload.mode == "translate"
                    else "👁️ Область"
                )
            )
            suffix = " (скопировано в буфер обмена)" if copied else ""
            await hud_hub.publish_rich_message(
                role="assistant",
                text="",
                detail=f"{prefix}{suffix}",
                attachments=[
                    {
                        "kind": "card",
                        "badge": prefix,
                        "title": f"{prefix}{suffix}",
                        "body": text,
                    }
                ],
            )
            activity.succeed(act_id, detail=f"{prefix} готов{suffix}")
            return {
                "ok": True,
                "cancelled": False,
                "mode": payload.mode,
                "model": res["model"],
                "text": text,
                "copied_to_clipboard": copied,
                "screenshot": shot.to_meta_dict(),
            }
        except Exception as exc:
            activity.fail(act_id, error=str(exc))
            raise HTTPException(status_code=500, detail=f"Ошибка анализа области: {exc}") from exc

    system_pause_state: dict[str, Any] = {
        "paused": False,
        "was_voice_running": False,
        "was_sched_enabled": False,
    }

    @app.post("/api/system/pause-toggle")
    async def system_pause_toggle() -> dict[str, Any]:
        if not system_pause_state["paused"]:
            system_pause_state["was_voice_running"] = _is_voice_running()
            system_pause_state["was_sched_enabled"] = chat_automations.scheduler_enabled
            if _is_voice_running():
                await assistant_voice_stop()
            if chat_automations.scheduler_enabled:
                chat_automations.update_scheduler(enabled=False)
            system_pause_state["paused"] = True
            return {
                "paused": True,
                "message": "Работа приостановлена (микрофон и автопроверка чатов на паузе).",
            }

        system_pause_state["paused"] = False
        if system_pause_state["was_sched_enabled"]:
            chat_automations.update_scheduler(enabled=True)
        return {
            "paused": False,
            "message": "Работа возобновлена!",
        }

    @app.get("/api/assistant/templates")
    async def assistant_list_templates() -> dict[str, Any]:
        return {"templates": template_store.list_all()}

    @app.put("/api/assistant/templates")
    async def assistant_update_templates(payload: AssistantTemplatesPayload) -> dict[str, Any]:
        updated = template_store.update(payload.templates)
        studio_store.save_state({"assistant_templates": template_store.export_overrides()})
        return {"templates": updated}

    @app.post("/api/assistant/templates/reset")
    async def assistant_reset_templates(
        payload: AssistantTemplateResetPayload | None = None,
    ) -> dict[str, Any]:
        tid = payload.template_id if payload else None
        updated = template_store.reset(tid)
        studio_store.save_state({"assistant_templates": template_store.export_overrides()})
        return {"templates": updated}

    return app
