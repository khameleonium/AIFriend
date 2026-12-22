"""Tests for StudioOrchestrator, AssistantTemplateStore, busy/VRAM reactions, and REST API."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from aifriend.assistant import (
    AssistantTemplateStore,
    detect_explicit_studio_command,
)
from aifriend.assistant.studio_tools import (
    estimate_music_eta_label,
    format_duration_ru,
    parse_duration_from_text,
)
from aifriend.config import Settings
from aifriend.speech.server import create_speech_app


def test_template_store_customization_safe_render_and_reset() -> None:
    store = AssistantTemplateStore()
    rendered = store.render(
        "music_started",
        title="Неоновый дождь",
        style="synthwave",
        duration_label="2 мин",
        eta_label="1.5–2 минуты",
        seed=12345,
    )
    assert "Неоновый дождь" in rendered
    assert "1.5–2 минуты" in rendered

    # Safe against unknown placeholders written by user
    store.update({"music_started": "Поехали! {title} — {unknown_var}"})
    custom = store.render("music_started", title="Трек 1")
    assert custom == "Поехали! Трек 1 — {unknown_var}"
    assert "music_started" in store.export_overrides()

    store.reset("music_started")
    assert "music_started" not in store.export_overrides()


def test_explicit_studio_command_and_duration_parsing() -> None:
    assert parse_duration_from_text("создай музыку на 2 минуты") == 120.0
    assert parse_duration_from_text("песня на полторы минуты") == 90.0
    assert parse_duration_from_text("трек на 45 секунд") == 45.0
    assert format_duration_ru(195) == "3 мин 15 сек"
    assert "минут" in estimate_music_eta_label(200, thinking=True)

    cmd = detect_explicit_studio_command("Создай мне музыку в стиле синтвейв на 2 минуты")
    assert cmd is not None
    assert cmd[0] == "studio_create_music"
    assert cmd[1]["duration_sec"] == 120.0
    assert "синтвейв" in cmd[1]["style_or_genre"].lower()

    inst = detect_explicit_studio_command("Сгенерируй трек в жанре джаз на 40 секунд без слов")
    assert inst is not None and inst[0] == "studio_create_music"
    assert inst[1]["instrumental"] is True
    assert inst[1]["duration_sec"] == 40.0

    assert detect_explicit_studio_command("Отмени текущую задачу") == ("studio_cancel_task", {})
    assert detect_explicit_studio_command("Освободи видеопамять") == ("studio_free_vram", {})
    assert detect_explicit_studio_command("Почисти временные файлы") == ("studio_clean_temp", {})
    assert detect_explicit_studio_command("Открой папку с музыкой") == (
        "studio_open_folder",
        {"folder_id": "music"},
    )
    assert detect_explicit_studio_command("Что ты сейчас делаешь?") == ("studio_status", {})


def test_templates_api_and_busy_task_context_reaction(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    client = TestClient(app)

    # 1. Templates CRUD API
    listed = client.get("/api/assistant/templates")
    assert listed.status_code == 200
    tpls = listed.json()["templates"]
    assert len(tpls) >= 10

    upd = client.put(
        "/api/assistant/templates",
        json={"templates": {"busy_heavy_task": "Я занят задачей {current_task}! Подожди немного."}},
    )
    assert upd.status_code == 200

    # 2. Simulate an active heavy music generation task
    act = app.state.activity.start(
        kind="music",
        title="Музыка: «Ночной неон» (ru, 180с)",
        detail="Рендеринг на GPU...",
    )
    orch = app.state.studio_orchestrator

    # Live context reflects active task
    ctx_block = orch.build_live_context_block()
    assert "Ночной неон" in ctx_block

    # Asking to create another song while busy uses customized busy_heavy_task template!
    busy_reply = asyncio.run(
        orch.execute_tool("studio_create_music", {"style_or_genre": "рок", "duration_sec": 60})
    )
    assert "Я занят задачей Музыка: «Ночной неон»" in busy_reply

    # Cancelling via assistant stops the active task cleanly
    cancel_reply = asyncio.run(orch.execute_tool("studio_cancel_task", {}))
    assert "остановил" in cancel_reply.lower() or "ночной неон" in cancel_reply.lower()
    assert not app.state.activity.list_active()
    assert act.status == "failed"

    # Status when idle returns VRAM and tracks count via no_active_tasks template
    status_reply = asyncio.run(orch.execute_tool("studio_status", {}))
    assert "vram" in status_reply.lower() or "задач" in status_reply.lower()

    # Reset templates works
    rst = client.post("/api/assistant/templates/reset", json={"template_id": "busy_heavy_task"})
    assert rst.status_code == 200
    busy_tpl = next(t for t in rst.json()["templates"] if t["id"] == "busy_heavy_task")
    assert busy_tpl["customized"] is False

    # 3. Full assistant knowledge & tools: create rule, list rules, one-shot digest, unload model
    tool_names = {t["function"]["name"] for t in orch.get_ollama_tools()}
    assert {
        "studio_one_shot_digest",
        "studio_create_chat_rule",
        "studio_run_all_chat_rules",
        "studio_list_chat_rules",
        "studio_unload_model",
        "studio_screen_action",
    } <= tool_names

    # Explicit command router recognizes new chat, screen, and unload commands
    assert detect_explicit_studio_command("Выполни все правила чатов") == (
        "studio_run_all_chat_rules",
        {},
    )
    assert detect_explicit_studio_command("Выгрузи Qwen3-TTS") == (
        "studio_unload_model",
        {"model_id": "qwen3_tts"},
    )
    assert detect_explicit_studio_command("Распознай текст с области экрана") == (
        "studio_screen_action",
        {"mode": "ocr"},
    )
    os_cmd = detect_explicit_studio_command("Сделай однократную выжимку из Defold Chat за сегодня")
    assert os_cmd is not None and os_cmd[0] == "studio_one_shot_digest"
    assert os_cmd[1]["dialog_name"] == "Defold Chat" and os_cmd[1]["time_window"] == "today"

    # Creating a rule from dialogue persists it and lists it in priority order
    cr_reply = asyncio.run(
        orch.execute_tool(
            "studio_create_chat_rule",
            {
                "name": "Вечерний Defold",
                "mode": "digest",
                "dialog_filter": "Defold Chat",
                "time_window": "today",
                "daily_time": "21:00",
            },
        )
    )
    assert "Вечерний Defold" in cr_reply
    ls_reply = asyncio.run(orch.execute_tool("studio_list_chat_rules", {}))
    assert "Вечерний Defold" in ls_reply

    # Rich attachments persist in HUDHub history and separate PC tab renders cleanly
    asyncio.run(
        app.state.hud_hub.publish_rich_message(
            role="assistant",
            text="🎵 Трек готов!",
            attachments=[{"kind": "audio", "url": "/api/music/tracks/t1/audio", "title": "Neon"}],
        )
    )
    assert app.state.hud_hub.history[-1]["attachments"][0]["kind"] == "audio"

    html = client.get("/").text
    assert 'id="tab-pc"' in html and 'id="assistantChatShell"' in html
    assert 'id="drawerAssistantHub"' in html
