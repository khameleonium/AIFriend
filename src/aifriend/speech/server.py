"""Local OpenAI-compatible Speech Server (STT/TTS) + Voice Lab REST & Web UI."""

from __future__ import annotations

import asyncio
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from aifriend import __version__
from aifriend.config import Settings, load_settings
from aifriend.platform import detect_nvidia_gpu
from aifriend.portable import configure_portable_env
from aifriend.speech.base import TTSRequest
from aifriend.speech.stt_engines import STTManager
from aifriend.speech.tts_engines import TTSManager
from aifriend.speech.voices import VoiceRegistry, persist_active_tts_choice
from aifriend.ui.hud_hub import HUDHub
from aifriend.vram import OllamaVRAMManager, VRAMProfile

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


class VRAMProfilePayload(BaseModel):
    profile: Literal["live_dialogue", "voice_lab"]


def create_speech_app(settings: Settings | None = None) -> FastAPI:
    """Create the FastAPI application serving OpenAI-compatible STT/TTS and Voice Lab UI."""
    cfg = settings or load_settings()
    paths = configure_portable_env(cfg)

    stt_mgr = STTManager(cfg)
    tts_mgr = TTSManager(cfg)
    voices = VoiceRegistry(paths["voices_dir"])
    vram_mgr = OllamaVRAMManager(base_url=cfg.ollama.base_url)
    hud_hub = HUDHub()

    app = FastAPI(title="AIFriend v2 Speech Server & Voice Lab", version=__version__)
    app.state.settings = cfg
    app.state.stt_mgr = stt_mgr
    app.state.tts_mgr = tts_mgr
    app.state.voices = voices
    app.state.vram_mgr = vram_mgr
    app.state.hud_hub = hud_hub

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
        return {"voice": preset.to_dict()}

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
        try:
            result = await asyncio.to_thread(eng.synthesize, req)
        except Exception as exc:
            msg = f"Ошибка синтеза ({info.id}): {exc}"
            raise HTTPException(status_code=500, detail=msg) from exc

        return Response(
            content=result.wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Engine": result.engine,
                "X-Voice": quote(result.voice, safe=""),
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

        try:
            res = await asyncio.to_thread(eng.transcribe_file, tmp_path, language=language)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ошибка STT ({info.id}): {exc}") from exc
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
    ) -> dict[str, Any]:
        return await _run_stt(file, engine, language)

    @app.post("/v1/audio/transcriptions")
    async def openai_audio_transcriptions(
        file: Annotated[UploadFile, File(...)],
        model: Annotated[str | None, Form()] = None,
        language: Annotated[str, Form()] = "ru",
    ) -> dict[str, Any]:
        """OpenAI-compatible STT endpoint."""
        engine_id = model if model in stt_mgr.engines else None
        return await _run_stt(file, engine_id, language)

    return app
