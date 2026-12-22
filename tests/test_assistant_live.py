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


async def test_web_search_always_appends_source_links_and_skips_tts_footer(
    tmp_path: Path,
) -> None:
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

    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    session = AssistantSession(settings)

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


async def test_llm_engine_options_and_two_tier_memory_api(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from aifriend.assistant.memory import detect_memory_command

    assert detect_memory_command("Запомни, что у меня RTX 2080 Ti") == (
        "remember",
        "у меня RTX 2080 Ti",
    )
    assert detect_memory_command("Забудь про RTX 2080") == ("forget", "RTX 2080")

    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")

    app = create_speech_app(settings)
    client = TestClient(app)

    # 1. Inspect & update LM-Studio-style engine options
    eng0 = client.get("/api/llm/engine")
    assert eng0.status_code == 200
    assert len(eng0.json()["presets"]) == 3
    assert eng0.json()["options"]["num_ctx"] == 8192

    upd = client.put(
        "/api/llm/engine",
        json={
            "num_ctx": 16384,
            "num_gpu": 24,
            "num_predict": 512,
            "temperature": 0.55,
            "top_p": 0.88,
            "top_k": 50,
            "repeat_penalty": 1.12,
            "seed": 42,
            "keep_alive": "15m",
            "think": True,
            "max_history": 40,
            "persist_history": True,
        },
    )
    assert upd.status_code == 200
    assert upd.json()["options"]["num_ctx"] == 16384
    assert upd.json()["options"]["num_gpu"] == 24
    assert upd.json()["options"]["seed"] == 42

    # 2. Long-term memory facts CRUD + prompt injection + context breakdown
    add = client.post(
        "/api/memory/facts",
        json={"text": "У меня RTX 2080 Ti 11 ГБ", "category": "profile"},
    )
    assert add.status_code == 200
    fid = add.json()["fact"]["id"]
    assert add.json()["context"]["active_facts_count"] == 1
    assert add.json()["context"]["memory_facts_tokens"] > 0

    toggled = client.put(f"/api/memory/facts/{fid}", json={"enabled": False})
    assert toggled.status_code == 200
    assert toggled.json()["context"]["active_facts_count"] == 0

    re_on = client.put(f"/api/memory/facts/{fid}", json={"enabled": True})
    assert re_on.status_code == 200
    assert re_on.json()["context"]["active_facts_count"] == 1

    # Voice/chat "Запомни, что..." command works directly inside session
    session = AssistantSession(settings)
    r1 = await session.ask("Запомни, что я люблю synthwave", web_mode="off")
    assert "Запомнил" in r1.assistant_text
    assert "synthwave" in session.build_system_prompt()
    r2 = await session.ask("Забудь про synthwave", web_mode="off")
    assert "Удалил" in r2.assistant_text

    # Delete fact cleanly
    assert client.delete(f"/api/memory/facts/{fid}").status_code == 200

    # Compression handles short history gracefully
    comp = client.post("/api/memory/compress")
    assert comp.status_code == 200 and comp.json()["ok"] is True

    # Persisted LLM options survive app restart
    app2 = create_speech_app(settings)
    client2 = TestClient(app2)
    eng2 = client2.get("/api/llm/engine").json()
    assert eng2["options"]["num_ctx"] == 16384
    assert eng2["options"]["num_gpu"] == 24

    # Search engine selection persists & system prompt explicitly confirms web search capability
    st_res = client2.get("/api/assistant/status").json()
    eng_ids = [e["id"] for e in st_res.get("web_search_engines", [])]
    assert {"auto", "yahoo", "duckduckgo", "startpage", "wikipedia"} <= set(eng_ids)

    upd_w = client2.put("/api/assistant/settings", json={"web_search_engine": "yahoo"})
    assert upd_w.status_code == 200
    assert upd_w.json()["settings"]["web_search_engine"] == "yahoo"
    assert "ЕСТЬ встроенный рабочий доступ к поиску" in session.build_system_prompt()
