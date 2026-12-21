"""Tests for AIFriend v2 Speech Server, Voice Lab API, normalizer, and voice registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from aifriend.config import Settings
from aifriend.speech.base import (
    BaseSTTEngine,
    BaseTTSEngine,
    EngineInfo,
    SynthesisResult,
    TranscriptionResult,
    TTSRequest,
    float_audio_to_wav_bytes,
)
from aifriend.speech.server import create_speech_app
from aifriend.speech.text_normalizer import clean_text_for_speech, split_sentences


class _DummyTTS(BaseTTSEngine):
    engine_id = "dummy_tts"

    def info(self) -> EngineInfo:
        return EngineInfo(
            id=self.engine_id,
            name="Dummy TTS",
            kind="tts",
            installed=True,
            supports_russian=True,
            supports_cloning=True,
            vram_gb=0.0,
            requires_llm_unload=False,
            install_hint="",
            notes="Test engine",
        )

    def synthesize(self, request: TTSRequest) -> SynthesisResult:
        wav, dur = float_audio_to_wav_bytes(np.zeros(1600, dtype=np.float32), 16000)
        return SynthesisResult(
            wav_bytes=wav,
            sample_rate=16000,
            duration_sec=dur,
            elapsed_sec=0.01,
            engine=self.engine_id,
            voice=request.voice,
        )


class _DummySTT(BaseSTTEngine):
    engine_id = "dummy_stt"

    def info(self) -> EngineInfo:
        return EngineInfo(
            id=self.engine_id,
            name="Dummy STT",
            kind="stt",
            installed=True,
            supports_russian=True,
            supports_cloning=False,
            vram_gb=0.0,
            requires_llm_unload=False,
            install_hint="",
            notes="Test engine",
        )

    def transcribe_file(self, audio_path: Path, *, language: str = "ru") -> TranscriptionResult:
        assert audio_path.exists()
        return TranscriptionResult(
            text="Привет из теста",
            language=language,
            elapsed_sec=0.02,
            engine=self.engine_id,
        )


def test_text_normalizer_and_splitter() -> None:
    raw = "## Привет! **Смотри** [сюда](https://example.com) — скидка 25% и т.д. ```print(1)```"
    cleaned = clean_text_for_speech(raw)
    assert "**" not in cleaned
    assert "https://" not in cleaned
    assert "процентов" in cleaned
    assert "так далее" in cleaned
    sentences = split_sentences("Первое предложение! Второе предложение? Третье.")
    assert len(sentences) == 3


def test_speech_server_endpoints_and_voice_lab_ui(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    app.state.tts_mgr.engines["dummy_tts"] = _DummyTTS()
    app.state.stt_mgr.engines["dummy_stt"] = _DummySTT()
    client = TestClient(app)

    # Voice Lab UI & health
    assert client.get("/health").status_code == 200
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "Voice Lab" in ui_resp.text

    # Engines & status
    engines = client.get("/api/engines").json()
    assert any(e["id"] == "gigaam_v3" for e in engines["stt"])
    assert any(e["id"] == "qwen3_tts" for e in engines["tts"])
    assert any(e["id"] == "chatterbox" for e in engines["tts"])
    assert any(e["id"] == "fish_speech" for e in engines["tts"])
    assert any(e["id"] == "f5_tts" for e in engines["tts"])

    # Upload, list, synthesize, delete voice preset
    sample_wav, _ = float_audio_to_wav_bytes(np.zeros(800, dtype=np.float32), 16000)
    up = client.post(
        "/api/voices",
        data={"name": "Мой Голос", "transcript": "Тестовая запись"},
        files={"file": ("my.wav", sample_wav, "audio/wav")},
    )
    assert up.status_code == 200
    voice_id = up.json()["voice"]["id"]

    listed = client.get("/api/voices").json()["voices"]
    assert any(v["id"] == voice_id for v in listed)

    # Voice audio playback & transcript update endpoints
    audio_resp = client.get(f"/api/voices/{voice_id}/audio")
    assert audio_resp.status_code == 200
    assert audio_resp.headers["content-type"] == "audio/wav"
    assert audio_resp.content.startswith(b"RIFF")

    upd_resp = client.put(
        f"/api/voices/{voice_id}",
        json={"transcript": "Обновлённая расшифровка для ICL"},
    )
    assert upd_resp.status_code == 200
    assert upd_resp.json()["voice"]["transcript"] == "Обновлённая расшифровка для ICL"

    # Voice Lab synthesize & OpenAI-compat /v1/audio/speech
    synth = client.post(
        "/api/synthesize",
        json={"text": "Привет мир!", "engine": "dummy_tts", "voice_id": voice_id},
    )
    assert synth.status_code == 200
    assert synth.headers["content-type"] == "audio/wav"
    assert synth.content.startswith(b"RIFF")
    assert "ICL" in synth.headers.get("X-Clone-Mode", "")

    act_resp = client.get("/api/activity")
    assert act_resp.status_code == 200
    assert isinstance(act_resp.json().get("model_slots"), list)

    oai_tts = client.post(
        "/v1/audio/speech",
        json={"model": "dummy_tts", "input": "Проверка API", "voice": voice_id},
    )
    assert oai_tts.status_code == 200
    assert oai_tts.content.startswith(b"RIFF")

    # OpenAI-compat /v1/audio/transcriptions
    stt_resp = client.post(
        "/v1/audio/transcriptions",
        data={"model": "dummy_stt", "language": "ru"},
        files={"file": ("test.wav", sample_wav, "audio/wav")},
    )
    assert stt_resp.status_code == 200
    assert stt_resp.json()["text"] == "Привет из теста"

    # Extended /api/transcribe form fields (language, whisper_model, task, beam_size, VAD, prompt)
    stt_ext = client.post(
        "/api/transcribe",
        data={
            "engine": "dummy_stt",
            "language": "auto",
            "whisper_model": "small",
            "task": "transcribe",
            "beam_size": "3",
            "vad_filter": "true",
            "initial_prompt": "Найт-сити, Defold",
        },
        files={"file": ("test.wav", sample_wav, "audio/wav")},
    )
    assert stt_ext.status_code == 200
    assert stt_ext.json()["text"] == "Привет из теста"

    assert client.delete(f"/api/voices/{voice_id}").status_code == 200


def test_humanize_server_error_and_qwen3_bounds() -> None:
    import asyncio

    from aifriend.speech.server import humanize_server_error
    from aifriend.speech.tts_engines import Qwen3TTSEngine

    assert "остановлена" in humanize_server_error(asyncio.CancelledError(), "тест").lower()
    oom_msg = humanize_server_error(RuntimeError("CUDA out of memory"), "озвучка").lower()
    assert "видеопамяти" in oom_msg
    conn_msg = humanize_server_error(ConnectionRefusedError("refused"), "Ollama").lower()
    assert "подключиться" in conn_msg
    timeout_msg = humanize_server_error(TimeoutError("timed out"), "музыка").lower()
    assert "время ожидания" in timeout_msg
    assert "boom" in humanize_server_error(ValueError("boom"), "тест").lower()

    # Dynamic token bounds prevent Qwen3-TTS 1295s runaway loops
    short_lim = Qwen3TTSEngine._calc_max_new_tokens("Привет!")
    long_lim = Qwen3TTSEngine._calc_max_new_tokens("Это длинное предложение " * 12)
    assert 72 <= short_lim <= 160
    assert 160 <= long_lim <= 420

    chunks = Qwen3TTSEngine._split_chunks("Первое предложение. " * 25, max_chars=120)
    assert len(chunks) >= 3
    assert all(len(c) <= 130 for c in chunks)

    eng = Qwen3TTSEngine()
    eng.request_cancel()
    assert eng._cancel_event.is_set()
