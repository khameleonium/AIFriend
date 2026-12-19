"""Tests for streaming AssistantSession, audio device discovery, and Live Assistant API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from aifriend.assistant import AssistantSession
from aifriend.audio import list_audio_devices
from aifriend.config import Settings
from aifriend.speech import create_speech_app


def test_assistant_session_web_detection_and_history_clear() -> None:
    session = AssistantSession(Settings())
    assert session.should_use_web("Какая сегодня погода в Москве?", "auto") is True
    assert session.should_use_web("Расскажи анекдот про кота", "auto") is False
    assert session.should_use_web("Расскажи анекдот", "always") is True
    assert session.should_use_web("Какая сегодня погода?", "off") is False

    session.history.append({"role": "user", "content": "привет"})
    session.clear_history()
    assert session.history == []


def test_list_audio_devices_returns_clean_structure() -> None:
    devices = list_audio_devices()
    assert "inputs" in devices and "outputs" in devices
    assert isinstance(devices["inputs"], list)
    assert isinstance(devices["outputs"], list)


def test_assistant_status_and_clear_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    monkeypatch.setattr(
        "aifriend.speech.server.persist_active_tts_choice",
        lambda *a, **kw: tmp_path / "local.yaml",
    )
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    client = TestClient(app)

    st = client.get("/api/assistant/status")
    assert st.status_code == 200
    body = st.json()
    assert body["running"] is False
    assert body["state"] == "IDLE"
    assert "devices" in body and "inputs" in body["devices"]

    clr = client.post("/api/assistant/clear")
    assert clr.status_code == 200
    assert clr.json()["cleared"] is True

    # Personas & live settings endpoints
    p_resp = client.get("/api/assistant/personas")
    assert p_resp.status_code == 200
    personas = p_resp.json()["personas"]
    assert len(personas) == 10

    upd = client.put(
        "/api/assistant/settings",
        json={
            "persona_id": "jarvis_pro",
            "gender": "female",
            "voice_id": "xenia",
            "speech_speed": 1.15,
            "verbosity": "medium",
            "user_name": "Алексей",
        },
    )
    assert upd.status_code == 200
    saved = upd.json()["settings"]
    assert saved["persona_id"] == "jarvis_pro"
    assert saved["gender"] == "female"
    assert saved["voice_id"] == "xenia"
    assert saved["speech_speed"] == 1.15
    assert saved["user_name"] == "Алексей"


async def test_voice_loop_emits_text_before_synthesizing_speech() -> None:
    from aifriend.assistant import infer_gender_from_voice
    from aifriend.audio import VoiceAssistantLoop

    assert infer_gender_from_voice("xenia_warm") == "female"
    assert infer_gender_from_voice("aidar_deep") == "male"

    settings = Settings()
    session = AssistantSession(settings)
    session.gender = "auto"
    assert "женском роде" in session.build_system_prompt("xenia")
    assert "мужском роде" in session.build_system_prompt("aidar")

    order: list[str] = []

    class _FakeSession:
        async def stream_sentences(self, query: str, *, web_mode: str = "auto"):
            del query, web_mode
            yield "Первое предложение.", False
            yield "Второе предложение.", False

    def _on_event(ev) -> None:
        if ev.assistant_text and ev.assistant_partial:
            order.append(f"text:{ev.assistant_text}")

    async def _fake_synth(sent: str) -> bytes:
        order.append(f"tts:{sent}")
        return b"RIFF"

    loop = VoiceAssistantLoop(
        settings,
        on_event=_on_event,
        load_neural_vad=False,
        session=_FakeSession(),  # type: ignore[arg-type]
        synthesize_fn=_fake_synth,
        speak_replies=True,
    )

    async def _fake_play(wav: bytes) -> bool:
        del wav
        order.append("play")
        return True

    loop.player.play_wav = _fake_play  # type: ignore[method-assign]
    reply = await loop.process_user_text("Привет")
    assert "Первое предложение." in reply
    # Text MUST appear before TTS and playback for every sentence!
    assert order.index("text:Первое предложение.") < order.index("tts:Первое предложение.")
    assert order.index("tts:Первое предложение.") < order.index("play")


async def test_prefetch_pipeline_synthesizes_next_sentence_during_playback() -> None:
    import asyncio

    from aifriend.audio import VoiceAssistantLoop
    from aifriend.audio.thinking_sounds import generate_thinking_chime_wav

    chime = generate_thinking_chime_wav()
    assert chime.startswith(b"RIFF") and len(chime) > 1000

    events: list[str] = []

    class _FakeSession:
        async def stream_sentences(self, query: str, *, web_mode: str = "auto"):
            del query, web_mode
            yield "Фраза один.", False
            yield "Фраза два.", False

    async def _fake_synth(sent: str) -> bytes:
        events.append(f"synth:{sent}")
        await asyncio.sleep(0.01)
        return sent.encode("utf-8")

    loop = VoiceAssistantLoop(
        Settings(),
        load_neural_vad=False,
        session=_FakeSession(),  # type: ignore[arg-type]
        synthesize_fn=_fake_synth,
        speak_replies=True,
        prefetch_pipeline=True,
        thinking_cue="none",
    )

    async def _fake_play(wav: bytes) -> bool:
        label = wav.decode("utf-8")
        events.append(f"play_start:{label}")
        await asyncio.sleep(0.06)
        events.append(f"play_end:{label}")
        return True

    loop.player.play_wav = _fake_play  # type: ignore[method-assign]
    await loop.process_user_text("Тест конвейера")

    # Sentence #2 MUST be synthesized BEFORE sentence #1 finishes playing!
    assert events.index("synth:Фраза два.") < events.index("play_end:Фраза один.")


async def test_web_search_always_appends_source_links_and_skips_tts_footer() -> None:
    from aifriend.assistant.session import extract_web_sources
    from aifriend.speech.text_normalizer import clean_text_for_speech

    sample_search = (
        "### Python 3.12 Release | Python.org\n"
        "Source: https://www.python.org/downloads/release/python-3120/\n"
        "Summary: Python 3.12 was released in October 2023.\n"
        "---\n"
        "### PEP 693 – Schedule\n"
        "Source: https://peps.python.org/pep-0693/\n"
        "Summary: Security updates until 2028.\n"
    )
    sources = extract_web_sources(sample_search)
    assert len(sources) == 2
    assert sources[0]["url"] == "https://www.python.org/downloads/release/python-3120/"
    assert sources[1]["title"] == "PEP 693 – Schedule"

    session = AssistantSession(Settings())

    async def _fake_fetch(_q: str) -> str:
        return sample_search

    async def _fake_stream_no_links(_url: str, _payload: dict):
        yield "Python 3.12 вышел в октябре 2023 года.", []

    session._fetch_web_context = _fake_fetch  # type: ignore[method-assign]
    session._stream_ollama_once = _fake_stream_no_links  # type: ignore[method-assign]

    turn = await session.ask("новости про Python 3.12", web_mode="always")
    assert turn.used_web_search is True
    assert len(turn.web_sources) == 2
    assert "🔗 Источники:" in turn.assistant_text
    assert "https://www.python.org/downloads/release/python-3120/" in turn.assistant_text
    assert "https://peps.python.org/pep-0693/" in turn.assistant_text

    # TTS normalizer MUST strip the sources block so voice doesn't read URLs aloud
    spoken = clean_text_for_speech(turn.assistant_text)
    assert "Python 3.12 вышел" in spoken
    assert "http" not in spoken and "Источники" not in spoken

    # If the model already included a real source URL, don't duplicate the footer
    async def _fake_stream_with_link(_url: str, _payload: dict):
        yield (
            "По данным https://www.python.org/downloads/release/python-3120/ "
            "релиз вышел в октябре 2023 года."
        ), []

    session._stream_ollama_once = _fake_stream_with_link  # type: ignore[method-assign]
    turn2 = await session.ask("ещё про Python 3.12", web_mode="always")
    assert "https://www.python.org/downloads/release/python-3120/" in turn2.assistant_text
    assert "🔗 Источники:" not in turn2.assistant_text
