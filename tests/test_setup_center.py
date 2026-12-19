"""Tests for Setup & Diagnostics Center and beginner-friendly error diagnosis."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from aifriend.config import Settings
from aifriend.setup_center import SetupManager, diagnose_setup_error
from aifriend.speech import create_speech_app


def test_diagnose_setup_error_covers_common_failure_modes() -> None:
    vpn = diagnose_setup_error(
        "connectex: An attempt was made to access a socket "
        "in a way forbidden by its access permissions"
    )
    assert "VPN" in vpn.summary or any("VPN" in c for c in vpn.causes)
    assert len(vpn.steps) >= 2

    ssl = diagnose_setup_error("SSLError: UNEXPECTED_EOF_WHILE_READING")
    assert "SSL" in ssl.summary or "HTTPS" in ssl.summary

    disk = diagnose_setup_error("OSError: [Errno 28] No space left on device")
    assert "место" in disk.summary.lower()

    vram = diagnose_setup_error("torch.OutOfMemoryError: CUDA out of memory")
    assert "видеопамяти" in vram.summary.lower() or "vram" in vram.summary.lower()


async def test_setup_manager_inspect_returns_structured_items(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    mgr = SetupManager(settings)
    report = await mgr.inspect_all()
    assert report["total_count"] >= 9
    ids = {it["id"] for it in report["items"]}
    assert {"core_env", "ollama_app", "stt_gigaam", "tts_silero", "music_acestep_env"} <= ids
    for it in report["items"]:
        assert it["why_needed"]
        assert it["manual_guide"]
        assert it["status"] in {"ready", "missing", "stopped", "warning"}


def test_setup_api_status_endpoint(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    client = TestClient(app)
    resp = client.get("/api/setup/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data and data["total_count"] >= 9
