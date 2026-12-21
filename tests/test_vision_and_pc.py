"""Tests for Stage B: Vision screen capture, PC Control safety, confirmations, and REST API."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aifriend.assistant.session import AssistantSession
from aifriend.config import Settings, load_settings
from aifriend.pc_control import (
    PCActionExecutor,
    PendingActionManager,
    match_voice_confirmation,
)
from aifriend.speech.server import create_speech_app
from aifriend.vision import is_vision_request


def test_vision_intent_detection() -> None:
    assert is_vision_request("Посмотри на экран, что там за ошибка?")
    assert is_vision_request("Что у меня на экране сейчас?")
    assert is_vision_request("Глянь на экран и помоги")
    assert is_vision_request("Look at my screen please")
    assert not is_vision_request("Какая сегодня погода в Москве?")
    assert not is_vision_request("Расскажи анекдот")


def test_voice_confirmation_matcher() -> None:
    assert match_voice_confirmation("Да") == "approve"
    assert match_voice_confirmation("Да, разрешить.") == "approve"
    assert match_voice_confirmation("Да, разрешаю!") == "approve"
    assert match_voice_confirmation("разрешаю!") == "approve"
    assert match_voice_confirmation("Подтверждаю.") == "approve"
    assert match_voice_confirmation("Нет") == "reject"
    assert match_voice_confirmation("Нет, отмена.") == "reject"
    assert match_voice_confirmation("отмена!") == "reject"
    assert match_voice_confirmation("не надо") == "reject"
    assert match_voice_confirmation("Расскажи про погоду на завтра") is None


def test_explicit_pc_command_router_and_voice_approve_flow(monkeypatch) -> None:
    from aifriend.pc_control import detect_explicit_pc_command

    assert detect_explicit_pc_command("Запусти калькулятор.") == (
        "pc_launch_app",
        {"app_name": "калькулятор"},
    )
    assert detect_explicit_pc_command("Открой ютуб") == (
        "pc_open_url",
        {"url": "https://www.youtube.com"},
    )
    assert detect_explicit_pc_command("Сделай потише") == (
        "pc_media_control",
        {"action": "volume_down"},
    )
    assert detect_explicit_pc_command("Как устроен калькулятор?") is None

    settings = load_settings()
    mgr = PendingActionManager()
    executor = PCActionExecutor(settings, confirmations=mgr)
    launched: list[str] = []

    async def _fake_perform(tool_name: str, args: dict) -> str:
        launched.append(f"{tool_name}:{args}")
        return "Запущено приложение: Калькулятор"

    monkeypatch.setattr(executor, "_perform", _fake_perform)
    session = AssistantSession(settings, pc_executor=executor)

    async def _run() -> None:
        t1 = await session.ask("Запусти калькулятор.", web_mode="off")
        assert "калькулятор" in t1.assistant_text.lower()
        assert mgr.latest_pending() is not None
        assert not launched

        t2 = await session.ask("Да, разрешить.", web_mode="off")
        assert "готово" in t2.assistant_text.lower()
        assert len(launched) == 1
        assert mgr.latest_pending() is None

    asyncio.run(_run())


def test_pc_executor_safety_and_confirmation_flow() -> None:
    settings = load_settings()
    mgr = PendingActionManager()
    executor = PCActionExecutor(settings, confirmations=mgr)

    async def _run() -> None:
        # 1. Read-only tool executes immediately without confirmation
        info = await executor.execute_tool("pc_system_info", {})
        assert info.status == "executed"
        assert "CPU:" in info.text and "RAM:" in info.text

        # 2. Dangerous shell command is strictly blocked
        blocked = await executor.execute_tool("pc_run_shell", {"command": "rm -rf /"})
        assert blocked.status == "blocked"

        # 3. State-changing tool queues a pending confirmation action
        queued = await executor.execute_tool("pc_open_url", {"url": "https://example.com"})
        assert queued.status == "pending"
        assert queued.pending_action is not None
        act_id = queued.pending_action.id
        assert len(mgr.list_actions(only_pending=True)) == 1

        # 4. Rejecting clears it without executing
        rejected = await mgr.reject(act_id)
        assert rejected.status == "rejected"
        assert len(mgr.list_actions(only_pending=True)) == 0

    asyncio.run(_run())


def test_assistant_session_voice_rejects_pending_action() -> None:
    settings = load_settings()
    mgr = PendingActionManager()
    executor = PCActionExecutor(settings, confirmations=mgr)
    session = AssistantSession(settings, pc_executor=executor)

    async def _run() -> None:
        queued = await executor.execute_tool("pc_launch_app", {"app_name": "калькулятор"})
        assert queued.status == "pending"
        turn = await session.ask("Отмена", web_mode="off")
        assert "отменил" in turn.assistant_text.lower()
        assert mgr.latest_pending() is None

    asyncio.run(_run())


def test_pc_and_vision_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")
    app = create_speech_app(settings)
    client = TestClient(app)

    res = client.get("/api/pc/status")
    assert res.status_code == 200
    data = res.json()
    assert "tools" in data and "pc_system_info" in data["tools"]
    assert isinstance(data["mcp_servers"], list)

    # Read-only action executes immediately
    act_res = client.post("/api/pc/action", json={"tool_name": "pc_system_info", "args": {}})
    assert act_res.status_code == 200
    assert act_res.json()["status"] == "executed"

    # Sensitive action creates pending confirmation and can be rejected via API
    q_res = client.post(
        "/api/pc/action",
        json={"tool_name": "pc_launch_app", "args": {"app_name": "калькулятор"}},
    )
    assert q_res.status_code == 200
    q_body = q_res.json()
    assert q_body["status"] == "pending"
    act_id = q_body["pending_action"]["id"]

    rej_res = client.post(f"/api/pc/reject/{act_id}")
    assert rej_res.status_code == 200
    assert rej_res.json()["action"]["status"] == "rejected"

    # Settings toggle for PC Control persists cleanly
    upd = client.put(
        "/api/assistant/settings",
        json={"pc_control_enabled": True, "confirm_pc_actions": True},
    )
    assert upd.status_code == 200
    assert upd.json()["settings"]["pc_control_enabled"] is True
    assert upd.json()["settings"]["confirm_pc_actions"] is True


@pytest.mark.parametrize("bad_cmd", ["format C:", "shutdown /s /t 0", "reboot"])
def test_blocked_shell_commands(bad_cmd: str) -> None:
    settings = load_settings()
    executor = PCActionExecutor(settings, confirmations=PendingActionManager())
    out = asyncio.run(executor.execute_tool("pc_run_shell", {"command": bad_cmd}))
    assert out.status == "blocked"
