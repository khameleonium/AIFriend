"""Tests for Stage C: Web Chats registry, Playwright MCP send confirmations, OpenJarvis channels."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from aifriend.assistant import detect_explicit_studio_command
from aifriend.chats import WebChatRegistry
from aifriend.config import Settings
from aifriend.speech.server import create_speech_app


def test_web_chat_registry_defaults_add_search_delete(tmp_path: Path) -> None:
    reg = WebChatRegistry(tmp_path / "data")
    defaults = reg.list_chats()
    assert len(defaults) == 4
    assert reg.find_by_query("телеграм") is not None
    assert reg.find_by_query("ватсап") is not None

    added = reg.add(name="Рабочий чат", url="chat.example.org/room", notes="Команда")
    assert added.url == "https://chat.example.org/room"
    assert reg.find_by_query("рабочий") is not None
    assert reg.delete(added.id) is True
    assert reg.get(added.id) is None


def test_explicit_chat_voice_commands() -> None:
    assert detect_explicit_studio_command("Открой телеграм веб") == (
        "studio_open_chat",
        {"chat_query": "телеграм веб"},
    )
    assert detect_explicit_studio_command("Проверь сообщения в ватсапе") == (
        "studio_read_chat",
        {"chat_query": "ватсапе"},
    )


def test_chats_api_web_send_confirmation_and_channels(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    client = TestClient(app)

    # 1. Status snapshot
    st = client.get("/api/chats/status")
    assert st.status_code == 200
    body = st.json()
    assert len(body["web_chats"]) == 4
    assert body["confirm_before_sending"] is True

    # 2. Add & delete arbitrary custom web chat URL
    created = client.post(
        "/api/chats/web",
        json={"name": "Mattermost", "url": "mm.internal.local", "notes": "Work"},
    )
    assert created.status_code == 200
    cid = created.json()["chat"]["id"]
    assert created.json()["chat"]["url"] == "https://mm.internal.local"

    # 3. Sending a message ALWAYS queues a confirmation action (never sends silently)
    send_res = client.post(
        f"/api/chats/web/{cid}/send",
        json={"recipient": "Иван", "text": "Привет, созвон в 15:00"},
    )
    assert send_res.status_code == 200
    s_body = send_res.json()
    assert s_body["status"] == "pending"
    aid = s_body["pending_action"]["id"]

    # Rejecting cancels without sending
    rej = client.post(f"/api/pc/reject/{aid}")
    assert rej.status_code == 200
    assert rej.json()["action"]["status"] == "rejected"

    assert client.delete(f"/api/chats/web/{cid}").status_code == 200

    # 4. OpenJarvis native channels setup (stored in portable tmp data/openjarvis/config.toml)
    bad_tg = client.post("/api/chats/channels/telegram", json={"bot_token": "invalid-token"})
    assert bad_tg.status_code == 400

    ok_tg = client.post(
        "/api/chats/channels/telegram",
        json={"bot_token": "123456:TEST_TOKEN_VALUE", "allowed_chat_ids": ["999001"]},
    )
    assert ok_tg.status_code == 200

    ok_wa = client.post("/api/chats/channels/whatsapp")
    assert ok_wa.status_code == 200

    st2 = client.get("/api/chats/status").json()
    assert st2["openjarvis_channels"]["telegram"]["enabled"] is True
    assert st2["openjarvis_channels"]["whatsapp_baileys"]["enabled"] is True

    # UI renders the new Chats tab cleanly
    html = client.get("/").text
    assert 'id="tab-chats"' in html
    assert 'id="webChatsList"' in html
