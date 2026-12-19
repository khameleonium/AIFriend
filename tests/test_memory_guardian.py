"""Tests for Smart Memory Guardian (VRAM + RAM inspector, preflight warnings & recovery)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from aifriend.config import Settings
from aifriend.speech import create_speech_app
from aifriend.vram import MemoryGuardian, get_system_ram_mb


def test_get_system_ram_mb_returns_positive_memory() -> None:
    ram = get_system_ram_mb()
    assert ram["total_mb"] > 512
    assert ram["free_mb"] >= 0
    assert ram["used_mb"] >= 0


async def test_preflight_warns_and_offers_unload_sequential_close_and_swap(monkeypatch) -> None:
    class _DummyMgr:
        base_url = "http://127.0.0.1:11434"

    class _DummyMusic:
        async def get_vram_stats(self):
            return {"pid": 9001, "models_loaded": True, "allocated_mb": 4600, "reserved_mb": 5200}

        async def is_running(self):
            return True

    class _DummyTTS:
        engines = {}

    guardian = MemoryGuardian(
        vram_mgr=_DummyMgr(),  # type: ignore[arg-type]
        music_client=_DummyMusic(),  # type: ignore[arg-type]
        tts_mgr=_DummyTTS(),
    )

    async def _fake_inspect():
        return {
            "gpu_name": "RTX 2080 Ti",
            "vram": {"total_mb": 11264, "used_mb": 9800, "free_mb": 1464, "pct": 87.0},
            "ram": {"total_mb": 32768, "used_mb": 18000, "free_mb": 14768, "pct": 54.9},
            "loaded_models": ["acestep"],
            "consumers": [
                {
                    "pid": 9001,
                    "name": "python.exe",
                    "label": "🎵 ACE-Step 1.5 (музыкальная модель)",
                    "vram_mb": 5200,
                    "kind": "model",
                    "model_id": "acestep",
                    "protected": False,
                    "is_browser": False,
                },
                {
                    "pid": 4321,
                    "name": "CyberGame.exe",
                    "label": "🎮 Программа/Игра (CyberGame.exe)",
                    "vram_mb": 4100,
                    "kind": "external_app",
                    "model_id": None,
                    "protected": False,
                    "is_browser": False,
                },
            ],
        }

    monkeypatch.setattr(guardian, "inspect", _fake_inspect)
    pf = await guardian.preflight(
        task_kind="assistant_chat", tts_engine="qwen3_tts", speak=True
    )
    assert pf["needs_confirmation"] is True
    assert "1464 МБ VRAM" in pf["warning_message"]
    assert "ACE-Step 1.5" in pf["warning_message"]
    opt_ids = [o["id"] for o in pf["options"]]
    assert "unload_unused" in opt_ids
    assert "sequential" in opt_ids
    assert "close_app:4321" in opt_ids
    assert "force_overflow" in opt_ids


def test_vram_inspect_and_preflight_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    client = TestClient(app)

    insp = client.get("/api/vram/inspect")
    assert insp.status_code == 200
    body = insp.json()
    assert "vram" in body and "ram" in body and "consumers" in body

    pf = client.post(
        "/api/vram/preflight",
        json={"task_kind": "tts_synthesize", "tts_engine": "silero_v5", "speak": True},
    )
    assert pf.status_code == 200
    assert pf.json()["needs_confirmation"] is False
