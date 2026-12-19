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
