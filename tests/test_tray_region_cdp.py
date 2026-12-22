"""Tests for System Tray icons, Region OCR cropping, CDP open-tab matching, and pause toggle."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from aifriend.chats.browser_cdp import OpenBrowserTab, find_matching_open_tab
from aifriend.config import Settings
from aifriend.speech.server import create_speech_app
from aifriend.ui.tray import build_tray_icon_image, tray_available
from aifriend.vision.region_picker import crop_image_bytes


def test_tray_icon_renders_for_all_states() -> None:
    assert isinstance(tray_available(), bool)
    for st in ("idle", "busy", "pending", "paused", "error"):
        img = build_tray_icon_image(st)
        assert img.size == (64, 64)
        assert img.mode == "RGBA"


def test_region_crop_helper() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (400, 300), color=(40, 80, 120)).save(buf, format="PNG")
    res = crop_image_bytes(buf.getvalue(), x=50, y=40, width=200, height=120)
    assert res.width == 200
    assert res.height == 120
    assert res.data_url.startswith("data:image/jpeg;base64,")


def test_cdp_open_tab_matching() -> None:
    tabs = [
        OpenBrowserTab(
            id="1",
            title="(3) Telegram",
            url="https://web.telegram.org/a/#-100123",
            ws_url="ws://127.0.0.1:9222/devtools/page/1",
        ),
        OpenBrowserTab(
            id="2",
            title="MAX — Сообщения",
            url="https://web.max.ru/chats",
            ws_url="ws://127.0.0.1:9222/devtools/page/2",
        ),
    ]
    tg = find_matching_open_tab(tabs, "https://web.telegram.org/a/")
    mx = find_matching_open_tab(tabs, "https://web.max.ru")
    wa = find_matching_open_tab(tabs, "https://web.whatsapp.com/")
    assert tg is not None and tg.id == "1"
    assert mx is not None and mx.id == "2"
    assert wa is None


def test_pause_toggle_and_cdp_status_api(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    client = TestClient(app)

    cdp = client.get("/api/chats/cdp/status")
    assert cdp.status_code == 200
    assert "connected" in cdp.json() and "hint" in cdp.json()

    p1 = client.post("/api/system/pause-toggle")
    assert p1.status_code == 200
    assert p1.json()["paused"] is True

    p2 = client.post("/api/system/pause-toggle")
    assert p2.status_code == 200
    assert p2.json()["paused"] is False

    # Full cleanup hook runs cleanly and reports cleaned subsystems
    cl = client.post("/api/system/cleanup")
    assert cl.status_code == 200
    cleaned = cl.json()["cleaned"]
    assert "chat_scheduler" in cleaned
    assert "mcp_servers" in cleaned
    assert "music_sidecar" in cleaned
    assert "stt_tts_cuda" in cleaned
    assert "hud_websockets" in cleaned

    # Universal STOP / activity cancellation endpoints
    c_empty = client.post("/api/activity/cancel-all")
    assert c_empty.status_code == 200 and c_empty.json()["count"] == 0
    c_404 = client.post("/api/activity/nonexistent_id/cancel")
    assert c_404.status_code == 404

    # Tray loaded-model filtering only surfaces models currently in memory
    from aifriend.ui.tray import AIFriendTray

    tray = AIFriendTray("http://127.0.0.1:8765")
    tray._model_slots = [
        {
            "id": "ollama:gemma4-local",
            "label": "Ollama: gemma4-local",
            "loaded": True,
            "vram_mb": 4200,
        },
        {"id": "qwen3_tts", "label": "Qwen3-TTS", "loaded": False, "vram_mb": 0},
        {"id": "faster_whisper", "label": "Faster-Whisper", "loaded": True, "vram_mb": 1600},
    ]
    loaded_ids = [s["id"] for s in tray._loaded_model_slots()]
    assert loaded_ids == ["ollama:gemma4-local", "faster_whisper"]


def test_tray_menu_builds_with_empty_and_loaded_models() -> None:
    """Regression test: dynamic unload submenu callbacks must pass pystray._assert_action."""
    import sys

    from aifriend.ui.tray import AIFriendTray, tray_available

    if not tray_available():
        return

    tray = AIFriendTray("http://127.0.0.1:8765")
    menu = tray._build_menu()
    icon = tray._create_icon(menu)

    # 1) Empty model list (initial state)
    unload_items_empty = list(tray._build_unload_menu_items())
    assert len(unload_items_empty) == 1
    assert unload_items_empty[0].enabled is False

    # 2) Loaded models (previously raised ValueError due to 4-arg lambda in pystray)
    tray._model_slots = [
        {
            "id": "ollama:gemma4-local",
            "label": "Ollama: gemma4-local",
            "loaded": True,
            "vram_mb": 4200,
        },
        {"id": "faster_whisper", "label": "Faster-Whisper", "loaded": True, "vram_mb": 1600},
    ]
    unload_items_loaded = list(tray._build_unload_menu_items())
    assert len(unload_items_loaded) == 4  # 2 models + separator + unload-all

    # 3) On Windows, verify native HMENU builds cleanly both before and after models load
    if sys.platform.startswith("win"):
        icon._update_menu()
        h1 = getattr(icon, "_menu_handle", None)
        assert h1 is not None and h1[0]
        tray._model_slots = []
        icon._update_menu()
        h2 = getattr(icon, "_menu_handle", None)
        assert h2 is not None and h2[0]
        # Clean up the native HMENU created outside run()
        from pystray._util import win32

        win32.DestroyMenu(h2[0])


async def test_activity_tracker_cancel_and_hooks() -> None:
    import asyncio

    from aifriend.ui.state_store import ActivityTracker

    tracker = ActivityTracker()
    hook_fired = False

    def _on_cancel() -> None:
        nonlocal hook_fired
        hook_fired = True

    async def _slow() -> None:
        await asyncio.sleep(30)

    bg = asyncio.create_task(_slow())
    item = tracker.start(
        kind="chats",
        title="Дайджест чатов",
        detail="Работает...",
        attach_current_task=False,
    )
    tracker.register_task(item.id, bg)
    tracker.register_cancel_hook(item.id, _on_cancel)
    assert len(tracker.active_items()) == 1

    cancelled = await tracker.cancel(item.id, reason="Остановлено кнопкой Стоп")
    assert cancelled is not None and cancelled["status"] == "cancelled"
    assert hook_fired is True
    assert tracker.active_items() == []
    # Cancelled status must not be overwritten by late succeed/fail
    tracker.fail(item.id, error="late error")
    assert tracker.list_items()[0]["status"] == "cancelled"
    await asyncio.sleep(0)
    assert bg.cancelled() is True
