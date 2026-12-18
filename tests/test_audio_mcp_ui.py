"""CPU-only tests for audio pipeline, MCP hub, safety policy, channels, and Live HUD."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aifriend.audio import (
    AcousticEchoGate,
    SpeechSegmenter,
    VADConfig,
    VoiceAssistantLoop,
    VoiceEvent,
    WakeWordMatcher,
)
from aifriend.config import Settings
from aifriend.mcp_hub import (
    ActionSafetyPolicy,
    build_mcp_servers,
    configure_telegram_channel,
    configure_whatsapp_baileys_channel,
    get_configured_channels,
    sync_mcp_configuration,
)
from aifriend.speech import create_speech_app


def test_speech_segmenter_emits_utterance_after_silence() -> None:
    seg = SpeechSegmenter(
        VADConfig(
            engine="rms",
            sample_rate=16000,
            rms_fallback_threshold=0.05,
            min_speech_ms=200,
            min_silence_ms=200,
            pre_roll_ms=100,
        ),
        load_neural=False,
    )
    silence = np.zeros(1600, dtype=np.float32)  # 100 ms
    speech = np.full(1600, 0.25, dtype=np.float32)  # 100 ms

    assert seg.push_chunk(silence) is None
    assert seg.push_chunk(speech) is None
    assert seg.is_speaking
    assert seg.push_chunk(speech) is None
    assert seg.push_chunk(silence) is None
    utterance = seg.push_chunk(silence)
    assert utterance is not None
    assert len(utterance) >= 1600 * 4
    assert not seg.is_speaking


def test_wake_word_and_stop_word_matcher() -> None:
    matcher = WakeWordMatcher(
        wake_words=["джарвис", "альберт"],
        stop_words=["стоп", "хватит"],
    )
    m1 = matcher.analyze_transcript("Джарвис, какая сегодня погода?")
    assert not m1.is_stop
    assert m1.wake_word == "джарвис"
    assert m1.cleaned_query == "какая сегодня погода?"

    m2 = matcher.analyze_transcript("Стоп хватит")
    assert m2.is_stop

    m3 = matcher.analyze_transcript("Просто разговор в комнате")
    assert not m3.is_stop
    assert m3.wake_word is None


def test_acoustic_echo_gate_suppresses_echo_and_allows_barge_in() -> None:
    gate = AcousticEchoGate(enabled=True, barge_in_ratio=1.5)
    quiet = np.full(512, 0.02, dtype=np.float32)
    loud = np.full(512, 0.4, dtype=np.float32)

    assert not gate.should_suppress(quiet)
    gate.set_playback_state(True, rms=0.1)
    assert gate.should_suppress(quiet)
    assert not gate.should_suppress(loud)


@pytest.mark.asyncio
async def test_voice_assistant_loop_wake_and_followup(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    events: list[VoiceEvent] = []

    loop = VoiceAssistantLoop(settings, on_event=events.append, load_neural_vad=False)
    bridge = MagicMock()
    bridge.ask.return_value = {"content": "Готово! Запускаю проверку."}

    dummy_audio = np.zeros(1600, dtype=np.float32)
    with (
        patch.object(loop, "transcribe_utterance", new=AsyncMock(return_value="Джарвис, привет")),
        patch.object(loop, "synthesize_sentence", new=AsyncMock(return_value=b"RIFF....")),
        patch.object(loop.player, "play_wav", new=AsyncMock(return_value=True)),
    ):
        reply = await loop.handle_utterance(dummy_audio, bridge, require_wake_word=True)
        assert reply == "Готово! Запускаю проверку."
        assert any(e.state == "FOLLOWUP" for e in events)


def test_mcp_servers_windows_and_linux_and_sync(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    win_srvs = build_mcp_servers(settings, platform_override="windows")
    lin_srvs = build_mcp_servers(settings, platform_override="linux")
    assert {s.id for s in win_srvs} == {"playwright", "windows-mcp"}
    assert {s.id for s in lin_srvs} == {"playwright", "linux-desktop"}

    manifest_path, _ = sync_mcp_configuration(settings, platform_override="windows")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "playwright" in manifest["mcpServers"]
    assert "windows-mcp" in manifest["mcpServers"]


def test_action_safety_policy_and_channels(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    policy = ActionSafetyPolicy(confirm_destructive=True, confirm_sending=True)
    assert policy.evaluate("web_search", {"query": "погода"}).risk == "safe"
    send_decision = policy.evaluate("channel_send", {"target": "Telegram", "text": "Привет"})
    assert send_decision.risk == "confirm"
    assert policy.evaluate("shell_exec", {"command": "rm -rf /"}).risk == "blocked"

    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    configure_telegram_channel(settings, bot_token="123:abc", allowed_chat_ids=["42"])
    configure_whatsapp_baileys_channel(settings)
    channels = get_configured_channels(settings)
    assert channels["telegram"]["enabled"] is True
    assert channels["whatsapp_baileys"]["enabled"] is True


def test_live_hud_page_and_websocket(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    client = TestClient(app)

    hud_resp = client.get("/hud")
    assert hud_resp.status_code == 200
    assert "Live HUD" in hud_resp.text

    with client.websocket_connect("/ws/hud") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["event"]["state"] == "IDLE"
