"""AND/OR/NOT + RegExp expression matcher, RegExp helper snippets, and 12 curated rule presets."""

from __future__ import annotations

import re
from typing import Any

# Hint for auto-detecting RegExp syntax inside plain filter inputs
_REGEX_HINT_RE = re.compile(r"(?:\.\*|\.\+|\\d|\\w|\\s|\\b|\^|\$|\[[^\]]+\]|\([^)]+\))")

NARRATIVE_BRIEFING_PROMPT = (
    "Составь краткий, связный, последовательный пересказ событий в чате — "
    "нечто среднее между чётким брифингом и живым рассказом (сплошным текстом "
    "по абзацам, без сухих шаблонных списков).\n\n"
    "Правила отчёта:\n"
    "1) Начни прямо с фразы: «За период {period_label} в чате произошла "
    "следующая цепочка событий:» — используй ТОЧНУЮ дату/период из служебного блока "
    "«ТЕХНИЧЕСКИЕ ДАННЫЕ ОТ СКРИПТА».\n"
    "2) Пересказывай события строго в хронологическом порядке, показывая "
    "причинно-следственную связь: кто задал вопрос или поднял тему, кто и как ответил, "
    "во что переросло обсуждение (договорённость, спор, перепалка, шутка, выход участника "
    "и т.д.) и чем ситуация завершилась.\n"
    "3) Возле ключевых реплик и поворотов указывай автора, дату и время прямо в тексте "
    "в скобках, например: Анна (12.12.2026 11:30), Денис (12.12.2026 11:35). "
    "Бери даты, время, количество и имена ИСКЛЮЧИТЕЛЬНО из данных скрипта — "
    "никогда не додумывай год, дату или время самостоятельно.\n"
    "4) Если в переписке была ключевая реплика, резкая фраза, важное решение или "
    "показательная цитата, передающая суть или накал разговора — приводи её дословно "
    "в кавычках (без цензуры исходного смысла).\n"
    "5) Если обсуждались несколько отдельных тем — разделяй их короткими абзацами "
    "с плавными переходами («Позже…», «Параллельно…», «Ближе к вечеру…»).\n"
    "6) В конце добавь 1–2 предложения итога («Итог: …») — какие вопросы решены, "
    "что осталось открытым и к чему пришли участники.\n"
    "Пиши живо, ясно, по-русски и строго по фактам из переписки."
)


def _split_top_level(expr: str, *, mode: str) -> list[str]:
    """
    Split a one-line expression on top-level OR or AND operators while keeping
    RegExp groups ``(...)``, character classes ``[...]``, quantifiers ``{...}``,
    and escaped characters intact.
    """
    parts: list[str] = []
    buf: list[str] = []
    paren = 0
    bracket = 0
    brace = 0
    i = 0
    n = len(expr)

    def _flush() -> None:
        chunk = "".join(buf).strip()
        if chunk:
            parts.append(chunk)
        buf.clear()

    while i < n:
        ch = expr[i]
        # Preserve escape sequences (\+, \, \|, \d, \S, etc.)
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(expr[i + 1])
            i += 2
            continue

        if bracket == 0:
            if ch == "(":
                paren += 1
            elif ch == ")" and paren > 0:
                paren -= 1
            elif ch == "{":
                brace += 1
            elif ch == "}" and brace > 0:
                brace -= 1

        if ch == "[" and bracket == 0:
            bracket = 1
            buf.append(ch)
            i += 1
            continue
        if ch == "]" and bracket > 0:
            bracket = 0
            buf.append(ch)
            i += 1
            continue

        at_top = paren == 0 and bracket == 0 and brace == 0
        if at_top:
            rest = expr[i:]
            if mode == "or":
                if ch in (",", "|"):
                    _flush()
                    i += 1
                    continue
                m_kw = re.match(r"\s+(?:ИЛИ|OR)\s+", rest, re.IGNORECASE)
                if m_kw:
                    _flush()
                    i += m_kw.end()
                    continue
            elif mode == "and":
                m_sym = re.match(r"\s+(?:\+|&)\s+", rest)
                if m_sym:
                    _flush()
                    i += m_sym.end()
                    continue
                if ch == "&":
                    _flush()
                    i += 1
                    continue
                m_kw = re.match(r"\s+(?:И|AND)\s+", rest, re.IGNORECASE)
                if m_kw:
                    _flush()
                    i += m_kw.end()
                    continue

        buf.append(ch)
        i += 1

    _flush()
    return parts


def _atom_matches(atom: str, text: str, *, force_regex: bool = False) -> tuple[bool, str]:
    """Match a single positive/negative atom (supports substring, `/regex/`, or RegExp syntax)."""
    raw = atom.strip()
    if not raw:
        return True, ""

    negate = False
    if raw.startswith(("!", "-")) and len(raw) > 1:
        negate = True
        raw = raw[1:].strip()

    is_regex = force_regex
    if len(raw) >= 2 and raw.startswith("/") and raw.endswith("/"):
        raw = raw[1:-1]
        is_regex = True
    elif not is_regex and _REGEX_HINT_RE.search(raw):
        is_regex = True

    matched = False
    matched_text = raw
    if is_regex:
        try:
            m = re.search(raw, text, re.IGNORECASE | re.MULTILINE)
            if m:
                matched = True
                matched_text = m.group(0)
        except re.error:
            # Graceful fallback to plain substring if user's regex is incomplete
            matched = raw.lower() in text.lower()
    else:
        matched = raw.lower() in text.lower()

    if negate:
        return (not matched), (f"!{raw}" if not matched else "")
    return matched, (matched_text if matched else "")


def evaluate_filter_expression(
    expr: str | list[str],
    text: str,
    *,
    use_regex: bool = False,
) -> tuple[bool, list[str]]:
    """
    Evaluate a one-line AND / OR / NOT / RegExp expression against ``text``.

    Examples:
      - ``"Жена, Мама, Иван"`` -> OR (any matches)
      - ``"Иван + срочно"`` -> AND (both must match)
      - ``"Жена, Мама, Иван + срочно"`` -> (Жена) OR (Мама) OR (Иван AND срочно)
      - ``"работа + !реклама"`` -> contains "работа" AND does NOT contain "реклама"
      - ``"Жен.*"`` (with regex or auto-detected) -> matches "Женя", "Жена", "Женский чат"
    """
    if isinstance(expr, list):
        clean_expr = ", ".join(str(x).strip() for x in expr if str(x).strip())
    else:
        clean_expr = (expr or "").strip()

    if not clean_expr:
        return True, []

    or_branches = _split_top_level(clean_expr, mode="or")
    if not or_branches:
        return True, []

    for branch in or_branches:
        and_atoms = _split_top_level(branch, mode="and")
        if not and_atoms:
            continue
        branch_ok = True
        branch_hits: list[str] = []
        for atom in and_atoms:
            ok, hit = _atom_matches(atom, text, force_regex=use_regex)
            if not ok:
                branch_ok = False
                break
            if hit:
                branch_hits.append(hit)
        if branch_ok:
            return True, branch_hits

    return False, []


REGEX_HELPER_SNIPPETS: tuple[dict[str, str], ...] = (
    {
        "id": "or_list",
        "label": "Любой из (ИЛИ)",
        "pattern": "Жена, Мама, Иван",
        "use_regex": "0",
        "hint": "Сработает, если встретится хотя бы одно имя из списка через запятую.",
    },
    {
        "id": "and_pair",
        "label": "Оба вместе (И)",
        "pattern": "Иван + срочно",
        "use_regex": "0",
        "hint": "Сработает, только если присутствуют ОБА слова (знак + или слово И).",
    },
    {
        "id": "prefix_regex",
        "label": "Начинается с «Жен...»",
        "pattern": r"\bЖен\w*",
        "use_regex": "1",
        "hint": "RegExp: найдёт «Женя», «Жена», «Женский чат» и любые слова на «Жен».",
    },
    {
        "id": "line_start_regex",
        "label": "Имя строки «^Жен.*»",
        "pattern": r"^Жен.*",
        "use_regex": "1",
        "hint": "RegExp: выбирает все чаты/строки, которые начинаются с «Жен».",
    },
    {
        "id": "urls_regex",
        "label": "Ссылки (URL)",
        "pattern": r"https?://\S+",
        "use_regex": "1",
        "hint": "RegExp: ловит любые сообщения со ссылками http:// или https://.",
    },
    {
        "id": "time_date_regex",
        "label": "Время / встречи",
        "pattern": r"\b\d{1,2}[:.]\d{2}\b, созвон, встреча, дедлайн",
        "use_regex": "1",
        "hint": "Находит указания времени (15:00) или слова про встречи и дедлайны.",
    },
    {
        "id": "money_regex",
        "label": "Суммы / деньги",
        "pattern": r"\b\d+[\s,.]?\d*\s?(?:руб|₽|р\.|\$|€)",
        "use_regex": "1",
        "hint": "Находит упоминания сумм, оплат, чеков и переводов.",
    },
    {
        "id": "not_spam",
        "label": "Без рекламы (НЕ)",
        "pattern": "важно + !реклама + !акция + !скидка",
        "use_regex": "0",
        "hint": "Знак «!» исключает нежелательные слова (спам, акции, рекламу).",
    },
)


CHAT_RULE_PRESETS: tuple[dict[str, Any], ...] = (
    # --- 1. DIGEST & SORTING ---
    {
        "preset_id": "digest_general",
        "category": "digest",
        "badge": "📰 Базовая",
        "title": "Общая выжимка и сортировка (универсальный шаблон)",
        "summary": (
            "Изначальный универсальный промпт для любых чатов и каналов: "
            "Срочное / Задачи / Полезные ссылки / Краткое резюме."
        ),
        "rule": {
            "name": "📰 Общая выжимка и сортировка",
            "mode": "digest",
            "chat_ids": ["telegram_web"],
            "dialog_filter": "",
            "sender_filter": "",
            "keywords": "",
            "use_regex": False,
            "match_logic": "and",
            "interval_minutes": 0,
            "daily_time": "21:00",
            "time_window": "today",
            "action_notify_hud": True,
            "action_ai_digest": True,
            "sort_prompt": (
                "Разбери сообщения из чата и рассортируй их чётко по блокам:\n"
                "1) Срочное (где нужен ответ или действие);\n"
                "2) Задачи и договорённости (с датами/временем, если есть);\n"
                "3) Полезные ссылки, контакты или файлы;\n"
                "4) Краткое резюме дня в 2–3 фразах.\n"
                "Возле каждого упоминаемого сообщения ОБЯЗАТЕЛЬНО указывай автора, дату и время "
                "(ДД.ММ.ГГГГ ЧЧ:ММ), если они есть в тексте. "
                "Если в каком-то блоке ничего нет — пропусти его. Пиши кратко и по-русски."
            ),
        },
    },
    {
        "preset_id": "digest_narrative_briefing",
        "category": "digest",
        "badge": "📖 Рассказ-сводка",
        "title": "Сплошной пересказ-хроника (брифинг + рассказ)",
        "summary": (
            "Превращает переписку за период в связный, последовательный рассказ-брифинг: "
            "цепочка событий с точными датами и временем от скрипта, ключевыми цитатами "
            "и коротким итогом в конце."
        ),
        "rule": {
            "name": "📖 Пересказ-хроника событий чата",
            "mode": "digest",
            "chat_ids": ["telegram_web", "max_web"],
            "dialog_filter": "",
            "sender_filter": "",
            "keywords": "",
            "use_regex": False,
            "match_logic": "and",
            "interval_minutes": 0,
            "daily_time": "21:00",
            "time_window": "today",
            "action_notify_hud": True,
            "action_ai_digest": True,
            "sort_prompt": NARRATIVE_BRIEFING_PROMPT,
        },
    },
    {
        "preset_id": "digest_work_evening",
        "category": "digest",
        "badge": "📰 Выжимка",
        "title": "Вечерняя выжимка рабочих чатов (21:00)",
        "summary": (
            "Собирает сообщения из выбранных чатов и раскладывает по полочкам: "
            "Срочное / Задачи / Ссылки / Резюме."
        ),
        "rule": {
            "name": "📰 Вечерняя выжимка рабочих чатов",
            "mode": "digest",
            "chat_ids": ["telegram_web", "max_web"],
            "dialog_filter": "",
            "sender_filter": "",
            "keywords": "",
            "use_regex": False,
            "match_logic": "and",
            "interval_minutes": 0,
            "daily_time": "21:00",
            "action_notify_hud": True,
            "action_ai_digest": True,
            "sort_prompt": (
                "Рассортируй сообщения по 4 блокам (возле каждого пункта указывай автора, "
                "дату ДД.ММ.ГГГГ и время ЧЧ:ММ):\n"
                "1) 🔴 Срочное (требует ответа);\n"
                "2) 📌 Задачи и дедлайны;\n"
                "3) 🔗 Ссылки и файлы;\n"
                "4) 📝 Краткое резюме дня (2–3 предложения)."
            ),
        },
    },
    {
        "preset_id": "digest_news_links",
        "category": "digest",
        "badge": "📰 Выжимка",
        "title": "Дайджест новостей и ссылок без воды",
        "summary": (
            "Выбирает сообщения со ссылками (RegExp) или новостями и делает "
            "короткий список фактов."
        ),
        "rule": {
            "name": "🔗 Дайджест ссылок и новостей",
            "mode": "digest",
            "chat_ids": ["telegram_web"],
            "keywords": r"https?://\S+, релиз, вышло, анонс",
            "use_regex": True,
            "match_logic": "and",
            "interval_minutes": 180,
            "daily_time": "",
            "action_notify_hud": True,
            "action_ai_digest": True,
            "sort_prompt": (
                "Выпиши только полезные новости, релизы и ссылки списком по 1 строчке. "
                "Игнорируй болтовню и рекламу."
            ),
        },
    },
    {
        "preset_id": "digest_finance",
        "category": "digest",
        "badge": "📰 Выжимка",
        "title": "Финансовый трекер (оплаты, чеки, суммы)",
        "summary": (
            "RegExp ловит суммы в рублях/долларах и группирует все финансовые "
            "сообщения дня."
        ),
        "rule": {
            "name": "💳 Финансовая сводка по чатам",
            "mode": "digest",
            "chat_ids": ["telegram_web", "max_web", "whatsapp_web"],
            "keywords": r"\b\d+[\s,.]?\d*\s?(?:руб|₽|р\.|\$|€), перевод, оплат\w*, счёт",
            "use_regex": True,
            "match_logic": "and",
            "interval_minutes": 0,
            "daily_time": "20:30",
            "action_notify_hud": True,
            "action_ai_digest": True,
            "sort_prompt": (
                "Выпиши все упоминания сумм, оплат, счетов и переводов: кто, сколько и за что. "
                "В конце подведи краткий итог."
            ),
        },
    },
    # --- 2. WATCH PERSON / CONTACTS ---
    {
        "preset_id": "watch_group_specific_people",
        "category": "watch_person",
        "badge": "🏫 В группе",
        "title": "Общий чат → конкретные люди (Школа → Классный руководитель)",
        "summary": (
            "Следит внутри выбранного общего чата (например, школьного или домового) "
            "ТОЛЬКО за сообщениями конкретных участников."
        ),
        "rule": {
            "name": "🏫 Школьный чат → Классный руководитель",
            "mode": "watch_person",
            "chat_ids": ["max_web", "telegram_web", "whatsapp_web"],
            "dialog_filter": "Школьный чат",
            "sender_filter": "Классный руководитель, Мария Ивановна",
            "keywords": "",
            "use_regex": False,
            "match_logic": "and",
            "interval_minutes": 15,
            "action_notify_hud": True,
            "action_ai_digest": True,
            "sort_prompt": (
                "Выпиши только важные сообщения от указанных участников в общем чате "
                "(объявления, расписание, задания, сборы, просьбы) и проигнорируй общий флуд."
            ),
        },
    },
    {
        "preset_id": "watch_family_or",
        "category": "watch_person",
        "badge": "👤 Слежение",
        "title": "Близкие и семья (ИЛИ в 1 строку)",
        "summary": (
            "Одно правило сразу на нескольких близких (Жена, Мама, Иван) в "
            "MAX, Telegram и WhatsApp."
        ),
        "rule": {
            "name": "❤️ Сообщения от близких (Жена, Мама, Иван)",
            "mode": "watch_person",
            "chat_ids": ["max_web", "telegram_web", "whatsapp_web"],
            "sender_filter": "Жена, Мама, Иван",
            "keywords": "",
            "use_regex": False,
            "match_logic": "and",
            "interval_minutes": 10,
            "action_notify_hud": True,
            "action_ai_digest": False,
        },
    },
    {
        "preset_id": "watch_prefix_regex",
        "category": "watch_person",
        "badge": "👤 Слежение",
        "title": "Все чаты/люди на «Жен.*» (RegExp)",
        "summary": (
            "Готовый шаблон RegExp: находит «Женя», «Жена», «Женский чат» и "
            "любые совпадения по префиксу."
        ),
        "rule": {
            "name": "🔎 Слежение по RegExp: Жен.*",
            "mode": "watch_person",
            "chat_ids": ["telegram_web", "max_web"],
            "dialog_filter": r"\bЖен\w*",
            "sender_filter": r"\bЖен\w*",
            "use_regex": True,
            "match_logic": "or",
            "interval_minutes": 15,
            "action_notify_hud": True,
            "action_ai_digest": False,
        },
    },
    {
        "preset_id": "watch_vip_urgent",
        "category": "watch_person",
        "badge": "👤 Слежение",
        "title": "VIP-контакт + срочная тема (И)",
        "summary": (
            "Уведомляет, когда конкретные люди пишут про что-то важное "
            "(Иван, Директор И срочно/вопрос)."
        ),
        "rule": {
            "name": "⭐ VIP-контакты (важное)",
            "mode": "watch_person",
            "chat_ids": ["telegram_web", "max_web"],
            "sender_filter": "Директор, Начальник, Иван",
            "keywords": "срочно, вопрос, позвони, нужно, проект",
            "use_regex": False,
            "match_logic": "and",
            "interval_minutes": 10,
            "action_notify_hud": True,
            "action_ai_digest": True,
        },
    },
    # --- 3. TRIGGERS & SCRIPTS ---
    {
        "preset_id": "trigger_emergency",
        "category": "trigger",
        "badge": "⚡ Триггер",
        "title": "Срочный алерт (сервер / дедлайн / ЧП)",
        "summary": "Срабатывает на тревожные фразы и сразу выводит разбор и алерт в Live HUD.",
        "rule": {
            "name": "🚨 Срочный алерт (дедлайн / авария)",
            "mode": "trigger",
            "chat_ids": ["telegram_web", "max_web"],
            "keywords": "срочно, дедлайн, сервер упал, ошибка + прод, помоги",
            "use_regex": False,
            "match_logic": "and",
            "interval_minutes": 5,
            "action_notify_hud": True,
            "action_ai_digest": True,
            "require_confirm": True,
        },
    },
    {
        "preset_id": "trigger_run_script",
        "category": "trigger",
        "badge": "⚡ Триггер",
        "title": "Фраза в чате → запуск скрипта / команды ПК",
        "summary": (
            "По кодовой фразе ставит на выполнение команду ПК (с подтверждением "
            "в HUD и защитой от опасных команд)."
        ),
        "rule": {
            "name": "🖥️ Кодовая фраза → команда ПК",
            "mode": "trigger",
            "chat_ids": ["telegram_web"],
            "keywords": "запусти бэкап, собери отчёт, проверь сервер",
            "use_regex": False,
            "match_logic": "and",
            "interval_minutes": 10,
            "action_notify_hud": True,
            "action_ai_digest": False,
            "action_shell_cmd": "echo Triggered by AIFriend chat rule",
            "require_confirm": True,
        },
    },
    {
        "preset_id": "trigger_meetings_regex",
        "category": "trigger",
        "badge": "⚡ Триггер",
        "title": "Детектор встреч и созвонов (RegExp времени)",
        "summary": (
            "Ловит сообщения со временем (14:30) или ссылками Zoom/Meet и "
            "выносит расписание в ленту."
        ),
        "rule": {
            "name": "📅 Встречи и созвоны",
            "mode": "trigger",
            "chat_ids": ["telegram_web", "max_web", "whatsapp_web"],
            "keywords": (
                r"\b\d{1,2}[:.]\d{2}\b + созвон, "
                r"\b\d{1,2}[:.]\d{2}\b + встреча, zoom\.us, meet\.google"
            ),
            "use_regex": True,
            "match_logic": "and",
            "interval_minutes": 15,
            "action_notify_hud": True,
            "action_ai_digest": True,
            "sort_prompt": (
                "Выдели дату, время, участников и ссылку на встречу/созвон "
                "в 2 строчках."
            ),
        },
    },
    # --- 4. AUTO-REPLY & SECRETARY ---
    {
        "preset_id": "reply_busy_secretary",
        "category": "trigger",
        "badge": "✉️ Ответ",
        "title": "Вежливый секретарь «Сейчас занят»",
        "summary": (
            "Когда пишут близкие или коллеги, готовит вежливый ответ "
            "(отправляется только после твоего подтверждения!)."
        ),
        "rule": {
            "name": "✉️ Авто-черновик «Сейчас занят»",
            "mode": "trigger",
            "chat_ids": ["max_web", "telegram_web"],
            "sender_filter": "Жена, Мама, Иван",
            "keywords": "где ты, ты тут, ответь, позвони",
            "use_regex": False,
            "match_logic": "and",
            "interval_minutes": 10,
            "action_notify_hud": True,
            "action_ai_digest": False,
            "action_reply_text": "Привет! Я сейчас немного занят, освобожусь и сразу отвечу.",
            "require_confirm": True,
        },
    },
    {
        "preset_id": "trigger_questions_only",
        "category": "trigger",
        "badge": "⚡ Триггер",
        "title": "Только вопросы «?» без спама (НЕ)",
        "summary": "Отбирает сообщения с вопросительным знаком, исключая рекламу и акции.",
        "rule": {
            "name": "❓ Важные вопросы (без рекламы)",
            "mode": "trigger",
            "chat_ids": ["telegram_web", "max_web"],
            "keywords": r"\? + !реклама + !скидка + !акция",
            "use_regex": True,
            "match_logic": "and",
            "interval_minutes": 30,
            "action_notify_hud": True,
            "action_ai_digest": True,
            "sort_prompt": (
                "Выпиши только вопросы, которые задали пользователю, и "
                "предложи короткий ответ на каждый."
            ),
        },
    },
    {
        "preset_id": "digest_custom_topic",
        "category": "digest",
        "badge": "📰 Выжимка",
        "title": "Мониторинг темы (И + ИЛИ в одну строку)",
        "summary": "Пример комбинированной выборки: «нейросети + локально, ИИ + видеокарта, RTX».",
        "rule": {
            "name": "🎯 Мониторинг темы (И + ИЛИ)",
            "mode": "digest",
            "chat_ids": ["telegram_web"],
            "keywords": "нейросет + локальн, ИИ + видеокарт, RTX 2080, Ollama",
            "use_regex": False,
            "match_logic": "and",
            "interval_minutes": 60,
            "action_notify_hud": True,
            "action_ai_digest": True,
            "sort_prompt": "Сделай краткую подборку найденных сообщений по теме без повторов.",
        },
    },
)
