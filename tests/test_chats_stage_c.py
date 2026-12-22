"""Tests for Stage C: Web Chats registry, Playwright MCP send confirmations, OpenJarvis channels."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from aifriend.assistant import detect_explicit_studio_command
from aifriend.chats import (
    CHAT_RULE_PRESETS,
    REGEX_HELPER_SNIPPETS,
    ChatRule,
    WebChatRegistry,
    evaluate_filter_expression,
    evaluate_text_against_rule,
)
from aifriend.config import Settings
from aifriend.speech.server import create_speech_app


def test_web_chat_registry_defaults_add_search_delete(tmp_path: Path) -> None:
    reg = WebChatRegistry(tmp_path / "data")
    defaults = reg.list_chats()
    assert len(defaults) == 5
    assert reg.find_by_query("телеграм") is not None
    assert reg.find_by_query("ватсап") is not None
    max_chat = reg.find_by_query("макс")
    assert max_chat is not None and "web.max.ru" in max_chat.url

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
    assert detect_explicit_studio_command("Открой макс") == (
        "studio_open_chat",
        {"chat_query": "макс"},
    )
    assert detect_explicit_studio_command("Проверь сообщения в ватсапе") == (
        "studio_read_chat",
        {"chat_query": "ватсапе"},
    )
    assert detect_explicit_studio_command("Сделай дневную выжимку по чатам") == (
        "studio_chat_digest",
        {},
    )


def test_rule_condition_matcher_for_watch_trigger_and_digest() -> None:
    watch = ChatRule(
        id="r1",
        name="Слежение за Иваном",
        chat_id="max_web",
        mode="watch_person",
        sender_filter="Иван",
    )
    ok1, _ = evaluate_text_against_rule(watch, "Иван: привет, выезжаю!")
    ok2, _ = evaluate_text_against_rule(watch, "Мария: всё готово.")
    assert ok1 is True and ok2 is False

    trig = ChatRule(
        id="r2",
        name="Триггер срочно",
        chat_id="telegram_web",
        mode="trigger",
        keywords=["срочно", "дедлайн"],
    )
    ok3, snip3 = evaluate_text_against_rule(trig, "Команда: сегодня дедлайн по релизу!")
    ok4, _ = evaluate_text_against_rule(trig, "Команда: всем доброе утро.")
    assert ok3 is True and "дедлайн" in snip3.lower()
    assert ok4 is False


def test_one_line_and_or_not_and_regexp_expressions() -> None:
    # One-line OR list
    assert evaluate_filter_expression("Жена, Мама, Иван", "Мама: купи хлеб")[0] is True
    assert evaluate_filter_expression("Жена, Мама, Иван", "Коллега: привет")[0] is False

    # One-line AND (+ / И)
    assert evaluate_filter_expression("Иван + срочно", "Иван: это срочно!")[0] is True
    assert evaluate_filter_expression("Иван + срочно", "Иван: просто привет")[0] is False
    assert evaluate_filter_expression("работ И дедлайн", "По работе завтра дедлайн")[0] is True

    # Combined OR + AND
    assert evaluate_filter_expression("Жена, Мама, Иван + срочно", "Жена: привет")[0] is True
    assert evaluate_filter_expression("Жена, Мама, Иван + срочно", "Иван: привет")[0] is False
    assert evaluate_filter_expression("Жена, Мама, Иван + срочно", "Иван: срочно!")[0] is True

    # Negation (!)
    assert evaluate_filter_expression("скидка + !реклама", "Скидка от друга")[0] is True
    assert evaluate_filter_expression("скидка + !реклама", "Реклама: скидка 50%")[0] is False

    # RegExp prefix (^Жен.* / \bЖен\w*) and complex regex with groups/classes/quantifiers
    assert evaluate_filter_expression(r"^Жен.*", "Женя: я дома", use_regex=True)[0] is True
    assert evaluate_filter_expression(r"^Жен.*", "Жена: позвони", use_regex=True)[0] is True
    assert evaluate_filter_expression(r"^Жен.*", "Иван: я дома", use_regex=True)[0] is False
    fin_expr = r"\b\d+[\s,.]?\d*\s?(?:руб|₽|р\.|\$|€), перевод"
    assert evaluate_filter_expression(
        fin_expr, "Оплатил 1 500 руб сегодня", use_regex=True
    )[0] is True
    assert evaluate_filter_expression(
        fin_expr, "Просто текст без суммы", use_regex=True
    )[0] is False
    assert evaluate_filter_expression(
        r"https?://\S+, релиз", "Глянь https://example.com/a", use_regex=True
    )[0] is True

    # Curated presets & RegExp helper snippets coverage
    assert len(CHAT_RULE_PRESETS) >= 14
    assert CHAT_RULE_PRESETS[0]["preset_id"] == "digest_general"
    assert any(p["preset_id"] == "watch_group_specific_people" for p in CHAT_RULE_PRESETS)
    assert len(REGEX_HELPER_SNIPPETS) >= 8
    cats = {p["category"] for p in CHAT_RULE_PRESETS}
    assert {"digest", "watch_person", "trigger"} <= cats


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
    assert len(body["web_chats"]) == 5
    assert any("web.max.ru" in c["url"] for c in body["web_chats"])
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
    assert 'id="drawerChatRule"' in html

    # 5. Chat Automation Rules API, scheduler interval/quiet-hours & dry-run test
    rules_st = client.get("/api/chats/rules")
    assert rules_st.status_code == 200
    assert len(rules_st.json()["rules"]) >= 3

    sched_res = client.put(
        "/api/chats/scheduler",
        json={"enabled": False, "quiet_start": "23:00", "quiet_end": "08:00"},
    )
    assert sched_res.status_code == 200
    assert sched_res.json()["scheduler"]["enabled"] is False

    new_rule = client.post(
        "/api/chats/rules",
        json={
            "name": "MAX триггер на скрипт",
            "chat_id": "max_web",
            "mode": "trigger",
            "enabled": True,
            "sender_filter": "Иван",
            "keywords": ["бэкап"],
            "interval_minutes": 15,
            "action_notify_hud": True,
            "action_ai_digest": False,
            "action_shell_cmd": "echo backup-ok",
            "require_confirm": True,
        },
    )
    assert new_rule.status_code == 200
    rid = new_rule.json()["rule"]["id"]

    # Dry-run on non-matching text does not fire
    miss = client.post(
        f"/api/chats/rules/{rid}/run",
        json={"sample_text": "Мария: просто привет"},
    )
    assert miss.status_code == 200
    assert miss.json()["matched"] is False

    # Dry-run on matching text fires alert + queues shell command for confirmation!
    hit = client.post(
        f"/api/chats/rules/{rid}/run",
        json={"sample_text": "Иван: Сделай срочно бэкап базы!"},
    )
    assert hit.status_code == 200
    hit_body = hit.json()
    assert hit_body["matched"] is True
    assert any("pending" in a for a in hit_body["actions_taken"])
    assert len(client.get("/api/chats/rules").json()["events"]) >= 1

    assert client.delete(f"/api/chats/rules/{rid}").status_code == 200

    # 6. Multi-messenger + RegExp + Cached dialogs endpoints
    r_state = client.get("/api/chats/rules").json()
    assert len(r_state["presets"]) >= 13
    assert len(r_state["regex_helpers"]) >= 8

    dlgs = client.get("/api/chats/dialogs")
    assert dlgs.status_code == 200
    dlgs_body = dlgs.json()
    assert isinstance(dlgs_body["dialogs"], list)
    assert isinstance(dlgs_body["messengers"], list)
    assert any(m["chat_id"] == "max_web" for m in dlgs_body["messengers"])

    multi = client.post(
        "/api/chats/rules",
        json={
            "name": "Семья и Жен.*",
            "chat_ids": ["max_web", "telegram_web", "whatsapp_web"],
            "mode": "watch_person",
            "sender_filter": r"^Жен.*, Мама, Иван",
            "use_regex": True,
            "match_logic": "or",
            "interval_minutes": 15,
            "time_window": "24h",
            "action_notify_hud": True,
            "action_ai_digest": False,
        },
    )
    assert multi.status_code == 200
    mid = multi.json()["rule"]["id"]
    assert multi.json()["rule"]["chat_ids"] == ["max_web", "telegram_web", "whatsapp_web"]
    assert multi.json()["rule"]["time_window"] == "24h"
    h_re = client.post(
        f"/api/chats/rules/{mid}/run",
        json={"sample_text": "Женя: привет, я скоро буду!"},
    )
    assert h_re.status_code == 200 and h_re.json()["matched"] is True
    assert client.delete(f"/api/chats/rules/{mid}").status_code == 200

    # 7. Headless (background) vs optional visible browser toggle
    bm0 = client.get("/api/chats/browser-mode")
    assert bm0.status_code == 200
    assert bm0.json()["headless"] is True and bm0.json()["show_browser"] is False
    bm1 = client.post("/api/chats/browser-mode", json={"show_browser": True})
    assert bm1.status_code == 200
    assert bm1.json()["headless"] is False and bm1.json()["show_browser"] is True
    bm2 = client.post("/api/chats/browser-mode", json={"show_browser": False})
    assert bm2.status_code == 200 and bm2.json()["headless"] is True

    # 8. Priority reorder, bulk actions (move_top/move_bottom/enable/disable/delete), & batch run
    r1 = client.post(
        "/api/chats/rules",
        json={"name": "Правило A", "chat_id": "telegram_web", "enabled": False},
    ).json()["rule"]["id"]
    r2 = client.post(
        "/api/chats/rules",
        json={"name": "Правило B", "chat_id": "telegram_web", "enabled": False},
    ).json()["rule"]["id"]
    r3 = client.post(
        "/api/chats/rules",
        json={"name": "Правило C", "chat_id": "telegram_web", "enabled": False},
    ).json()["rule"]["id"]

    # Reorder explicitly: r3, r1, r2
    reord = client.post("/api/chats/rules/reorder", json={"rule_ids": [r3, r1, r2]})
    assert reord.status_code == 200
    assert reord.json()["order"][:3] == [r3, r1, r2]

    # Bulk move_top brings r2 to #1, move_bottom sends r3 to end
    mt = client.post("/api/chats/rules/bulk", json={"action": "move_top", "rule_ids": [r2]})
    assert mt.status_code == 200 and mt.json()["state"]["rules"][0]["id"] == r2
    mb = client.post("/api/chats/rules/bulk", json={"action": "move_bottom", "rule_ids": [r3]})
    assert mb.status_code == 200 and mb.json()["state"]["rules"][-1]["id"] == r3

    # Bulk enable & disable
    en = client.post("/api/chats/rules/bulk", json={"action": "enable", "rule_ids": [r1, r2]})
    assert en.status_code == 200 and en.json()["affected"] == 2
    by_id = {x["id"]: x for x in en.json()["state"]["rules"]}
    assert by_id[r1]["enabled"] is True and by_id[r2]["enabled"] is True
    dis = client.post("/api/chats/rules/bulk", json={"action": "disable", "rule_ids": [r1]})
    assert dis.status_code == 200 and dis.json()["affected"] == 1

    # Sequential batch run respects exact priority order (r2 before r3)
    run_order: list[str] = []

    async def _fake_run_rule(rule_id: str, *, sample_text=None, force: bool = True):
        run_order.append(rule_id)
        return {"matched": True, "summary": f"ok:{rule_id}", "error": ""}

    monkeypatch.setattr(app.state.chat_automations, "run_rule", _fake_run_rule)
    batch = client.post(
        "/api/chats/rules/run-all",
        json={"rule_ids": [r3, r2], "only_enabled": False},
    )
    assert batch.status_code == 200
    assert batch.json()["ok"] is True and batch.json()["count"] == 2
    assert run_order == [r2, r3]

    # Bulk delete removes all 3 test rules cleanly
    bdel = client.post(
        "/api/chats/rules/bulk",
        json={"action": "delete", "rule_ids": [r1, r2, r3]},
    )
    assert bdel.status_code == 200 and bdel.json()["affected"] == 3


def test_multichat_digest_separates_each_chat_sequentially(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import datetime

    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")

    app = create_speech_app(settings)
    eng = app.state.chat_automations
    today_str = datetime.date.today().strftime("%d.%m.%Y")
    rule = eng.upsert_rule(
        {
            "name": "Мульти-выжимка",
            "chat_id": "telegram_web",
            "chat_ids": ["telegram_web"],
            "mode": "digest",
            "enabled": True,
            "dialog_filter": "Defold Chat, Рабочий чат",
            "time_window": "24h",
            "action_ai_digest": True,
            "action_notify_hud": False,
        }
    )

    async def _fake_discover(
        chat_id: str,
        dlg: str,
        *,
        time_window: str = "today",
        since_ts=0.0,
        date_from: str = "",
        date_to: str = "",
    ):
        return {
            "dialog_name": dlg,
            "collected_count": 2,
            "total_seen_count": 10,
            "latest_msg_date": today_str,
            "messages_excerpt": f"[{today_str}] Иван: Сообщение из {dlg} в 14:30",
        }

    sort_calls: list[str] = []

    async def _fake_ai_sort(_rule, section_title: str, text: str, *, meta=None):
        sort_calls.append(section_title)
        assert f"[{today_str}]" in text
        assert meta is not None and meta["period_label"]
        return f"Сводка по {section_title} ({today_str} 14:30)", ""

    monkeypatch.setattr(eng.chats_service, "discover_dialog_participants", _fake_discover)
    monkeypatch.setattr(eng, "_run_ai_sort", _fake_ai_sort)

    res = asyncio.run(eng.run_rule(rule.id, force=True))
    assert res["matched"] is True
    assert len(sort_calls) == 2
    assert "Defold Chat" in sort_calls[0]
    assert "Рабочий чат" in sort_calls[1]
    assert "💬 Чат 1/2:" in res["summary"]
    assert "💬 Чат 2/2:" in res["summary"]
    assert today_str in res["summary"]

    # Strict date filter with 0 messages today MUST NOT call Ollama (0 tokens spent!)
    quiet_rule = eng.upsert_rule(
        {
            "name": "Тихий чат за сегодня",
            "chat_id": "telegram_web",
            "chat_ids": ["telegram_web"],
            "mode": "digest",
            "enabled": True,
            "dialog_filter": "Тихий чат",
            "time_window": "date_range",
            "date_from": "2026-12-22",
            "date_to": "2026-12-22",
            "action_ai_digest": True,
            "action_notify_hud": False,
        }
    )
    assert quiet_rule.date_from == "2026-12-22" and quiet_rule.date_to == "2026-12-22"

    async def _fake_empty_today(*_args, **_kwargs):
        return {
            "dialog_name": "Тихий чат",
            "collected_count": 0,
            "total_seen_count": 15,
            "latest_msg_date": "21.12.2026",
            "messages_excerpt": "",
        }

    sort_calls.clear()
    monkeypatch.setattr(eng.chats_service, "discover_dialog_participants", _fake_empty_today)
    res_empty = asyncio.run(eng.run_rule(quiet_rule.id, force=True))
    assert res_empty["matched"] is False
    assert sort_calls == []
    assert "0 токенов" in res_empty["message"]
    assert "21.12.2026" in res_empty["message"]


def test_playwright_markdown_eval_and_snapshot_dialog_extraction() -> None:
    from aifriend.chats.browser_cdp import parse_discover_payload
    from aifriend.chats.service import extract_dialogs_from_snapshot

    # Double-encoded JSON string wrapped in @playwright/mcp Markdown output
    pw_md = (
        "### Result\n"
        '"{\\"dialogs\\":[\\"Женя\\",\\"Рабочий чат\\",\\"Мама\\"],'
        '\\"needs_login\\":false,\\"page_title\\":\\"Telegram\\"}"\n'
        "### Ran Playwright code\n"
        "```js\nawait page.evaluate(...);\n```"
    )
    parsed = parse_discover_payload(pw_md)
    assert parsed["dialogs"] == ["Женя", "Рабочий чат", "Мама"]
    assert parsed["needs_login"] is False

    # Accessibility snapshot fallback extraction
    snap = (
        '- listitem "Женя"\n'
        '- listitem "Рабочий чат"\n'
        '- button "Поиск"\n'
        '- link "Новости ИИ"\n'
    )
    items, needs_login = extract_dialogs_from_snapshot(snap)
    assert items == ["Женя", "Рабочий чат", "Новости ИИ"]
    assert needs_login is False

    # Login/QR screen detection
    qr_snap = 'heading "Войти по QR-коду"\nbutton "Вход по номеру телефона"'
    qr_items, qr_login = extract_dialogs_from_snapshot(qr_snap)
    assert qr_items == []
    assert qr_login is True

    # Group chat participants extraction (e.g. School chat -> Homeroom teacher)
    from aifriend.chats.browser_cdp import parse_participants_payload

    part_md = (
        "### Result\n"
        '"{\\"opened_dialog\\":\\"Школьный чат 5Б\\",'
        '\\"participants\\":[\\"Классный руководитель\\",\\"Мария Ивановна\\"],'
        '\\"messages_excerpt\\":\\"Классный руководитель: Завтра экскурсия в 9:00\\"}"\n'
        "### Ran Playwright code"
    )
    p_res = parse_participants_payload(part_md)
    assert p_res["opened_dialog"] == "Школьный чат 5Б"
    assert p_res["participants"] == ["Классный руководитель", "Мария Ивановна"]
    assert "экскурсия" in p_res["messages_excerpt"]


def test_strict_date_filter_blocks_old_days_from_max_and_generic_chats(
    tmp_path: Path, monkeypatch
) -> None:
    """Regression test: raw MAX web.max.ru innerText must never leak earlier days under 'today'."""
    import asyncio
    import datetime

    from aifriend.chats.browser_cdp import build_discover_participants_js
    from aifriend.chats.date_filter import filter_chat_text_by_date, parse_date_header

    ref_today = datetime.date(2026, 12, 22)

    # 1. Date header parser handles Russian/English dates and ignores normal sentences
    assert parse_date_header("17 августа", today=ref_today) == datetime.date(2026, 8, 17)
    assert parse_date_header("14 сентября 2026 г.", today=ref_today) == datetime.date(2026, 9, 14)
    assert parse_date_header("Понедельник, 14 сентября", today=ref_today) == datetime.date(
        2026, 9, 14
    )
    assert parse_date_header("Сегодня", today=ref_today) == ref_today
    assert parse_date_header("Вчера", today=ref_today) == datetime.date(2026, 12, 21)
    assert parse_date_header("14 сентября будет родительское собрание", today=ref_today) is None

    # 2. Exact MAX school chat transcript with ONLY older days -> filtered out completely for today
    max_raw_old_only = (
        "Окно чата с 5Б Родительский чат\n"
        "5Б Родительский чат\n"
        "17 августа\n"
        "Алла\n"
        "Дети на технологии тоже разделены по группам?\n"
        "17:08\n"
        "14 сентября\n"
        "RX\n"
        "Подскажите пожалуйста по математике нужно было таблицу нарисовать?\n"
        "14:39\n"
        "Анастасия Серебриян\n"
        "А летним детям давали?\n"
        "16:02\n"
        "20 сентября\n"
        "Анна Мандрова\n"
        "Добрый вечер! Подскажите что на изо брать?\n"
        "20:19\n"
    )
    res_today_empty = filter_chat_text_by_date(
        max_raw_old_only, time_window="today", today=ref_today
    )
    assert res_today_empty["filtered_out_all"] is True
    assert res_today_empty["text"] == ""
    assert res_today_empty["latest_date"] == "20.09.2026"

    # 3. Specific date_range keeps ONLY that exact day (14.09.2026) and excludes Aug 17 & Sep 20
    res_sep14 = filter_chat_text_by_date(
        max_raw_old_only,
        time_window="date_range",
        date_from="2026-09-14",
        date_to="2026-09-14",
        today=ref_today,
    )
    assert res_sep14["filtered_out_all"] is False
    assert "RX" in res_sep14["text"] and "Анастасия Серебриян" in res_sep14["text"]
    assert "Алла" not in res_sep14["text"]
    assert "Анна Мандрова" not in res_sep14["text"]

    # 4. When today HAS messages, keep ONLY today (sentences mentioning dates stay in today)
    max_raw_with_today = (
        max_raw_old_only
        + "Сегодня\n"
        + "Классный руководитель\n"
        + "14 сентября будет перенесена экскурсия, приходите к 10:00.\n"
        + "09:15\n"
    )
    res_today_hit = filter_chat_text_by_date(
        max_raw_with_today, time_window="today", today=ref_today
    )
    assert res_today_hit["filtered_out_all"] is False
    assert "[22.12.2026]" in res_today_hit["text"]
    assert "Классный руководитель" in res_today_hit["text"]
    assert "экскурсия" in res_today_hit["text"]
    assert "Алла" not in res_today_hit["text"]
    assert "Анна Мандрова" not in res_today_hit["text"]

    # 5. JS generator no longer falls back to raw innerText when strictDateFilter is true
    js_code = build_discover_participants_js("5Б Родительский чат", time_window="today")
    assert "else if (!strictDateFilter || collectedMsgs.size === 0)" not in js_code
    assert "else if (!strictDateFilter)" in js_code

    # 6. End-to-end automation engine rejects leaked old MAX text & skips Ollama (0 tokens)
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")
    app = create_speech_app(settings)
    eng = app.state.chat_automations
    rule = eng.upsert_rule(
        {
            "name": "5Б",
            "chat_id": "max_web",
            "chat_ids": ["max_web"],
            "mode": "digest",
            "enabled": True,
            "dialog_filter": "5Б Родительский чат",
            "time_window": "today",
            "action_ai_digest": True,
            "action_notify_hud": False,
        }
    )

    async def _fake_leaked_max(*_args, **_kwargs):
        return {
            "dialog_name": "5Б Родительский чат",
            "collected_count": 0,
            "total_seen_count": 0,
            "latest_msg_date": "",
            "messages_excerpt": max_raw_old_only,
        }

    ai_called = False

    async def _fail_if_called(*_args, **_kwargs):
        nonlocal ai_called
        ai_called = True
        return "SHOULD NOT RUN", ""

    monkeypatch.setattr(eng.chats_service, "discover_dialog_participants", _fake_leaked_max)
    monkeypatch.setattr(eng, "_run_ai_sort", _fail_if_called)

    out = asyncio.run(eng.run_rule(rule.id, force=True))
    assert out["matched"] is False
    assert ai_called is False
    assert "0 токенов" in out["message"]
    assert "20.09.2026" in out["message"]


def test_narrative_briefing_preset_and_script_computed_metadata() -> None:
    import datetime

    from aifriend.chats.date_filter import extract_chat_metadata, render_prompt_with_metadata
    from aifriend.chats.presets import CHAT_RULE_PRESETS, NARRATIVE_BRIEFING_PROMPT

    preset = next(
        (p for p in CHAT_RULE_PRESETS if p["preset_id"] == "digest_narrative_briefing"),
        None,
    )
    assert preset is not None
    assert preset["category"] == "digest"
    assert preset["rule"]["sort_prompt"] == NARRATIVE_BRIEFING_PROMPT
    assert "{period_label}" in NARRATIVE_BRIEFING_PROMPT

    # Presets must ONLY define processing settings — never messengers (chat_ids) or dialog_filter
    for p in CHAT_RULE_PRESETS:
        rule_cfg = p.get("rule") or {}
        assert "chat_ids" not in rule_cfg and "chat_id" not in rule_cfg
        assert "dialog_filter" not in rule_cfg

    sample = (
        "[12.12.2026]\n"
        "Анна\nЗадавали ли домашнее задание?\n11:30\n"
        "Денис\nЗаданий нет.\n11:35\n"
        "Алёна\nЗачем спрашивать так поздно?\n11:48\n"
    )
    meta = extract_chat_metadata(
        sample,
        chat_name="MAX (web.max.ru) — 5Б Родительский чат",
        time_window="date_range",
        date_from="2026-12-12",
        date_to="2026-12-12",
        collected_count=3,
        participants=["Анна", "Денис", "Алёна"],
        today=datetime.date(2026, 12, 22),
    )
    assert meta["period_label"] == "12.12.2026"
    assert meta["date_span"] == "12.12.2026"
    assert meta["time_span"] == "11:30 — 11:48"
    assert meta["message_count"] == 3
    assert "Анна, Денис, Алёна" in meta["tech_header_for_llm"]
    assert "📊 Скрипт:" in meta["tech_banner_for_user"]
    assert "11:30 — 11:48" in meta["tech_banner_for_user"]

    rendered = render_prompt_with_metadata(NARRATIVE_BRIEFING_PROMPT, meta)
    assert "За период 12.12.2026 в чате произошла" in rendered
    assert "{period_label}" not in rendered
