"""Universal date-header parser and strict period filter for web chat transcripts.

Acts as a deterministic Python safeguard (independent of each messenger's DOM structure)
so Telegram Web, MAX (web.max.ru), WhatsApp Web, VK, Discord, and custom chats NEVER
leak messages from earlier days into LLM context when a strict period (`today`,
`date_range`, `24h`, `3d`, `7d`, `since_last`) is selected.
"""

from __future__ import annotations

import datetime
import re
from typing import Any

_RU_EN_MONTHS: dict[str, int] = {
    # Russian (nominative, genitive, common abbreviations)
    "январь": 1,
    "января": 1,
    "янв": 1,
    "февраль": 2,
    "февраля": 2,
    "фев": 2,
    "февр": 2,
    "март": 3,
    "марта": 3,
    "мар": 3,
    "апрель": 4,
    "апреля": 4,
    "апр": 4,
    "май": 5,
    "мая": 5,
    "июнь": 6,
    "июня": 6,
    "июн": 6,
    "июль": 7,
    "июля": 7,
    "июл": 7,
    "август": 8,
    "августа": 8,
    "авг": 8,
    "сентябрь": 9,
    "сентября": 9,
    "сен": 9,
    "сент": 9,
    "октябрь": 10,
    "октября": 10,
    "окт": 10,
    "ноябрь": 11,
    "ноября": 11,
    "ноя": 11,
    "нояб": 11,
    "декабрь": 12,
    "декабря": 12,
    "дек": 12,
    # English
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

# Python datetime.weekday(): Monday=0 .. Sunday=6
_WEEKDAYS: dict[str, int] = {
    "понедельник": 0,
    "пн": 0,
    "monday": 0,
    "mon": 0,
    "вторник": 1,
    "вт": 1,
    "tuesday": 1,
    "tue": 1,
    "среда": 2,
    "ср": 2,
    "wednesday": 2,
    "wed": 2,
    "четверг": 3,
    "чт": 3,
    "thursday": 3,
    "thu": 3,
    "пятница": 4,
    "пт": 4,
    "friday": 4,
    "fri": 4,
    "суббота": 5,
    "сб": 5,
    "saturday": 5,
    "sat": 5,
    "воскресенье": 6,
    "вс": 6,
    "sunday": 6,
    "sun": 6,
}

_WEEKDAY_PREFIX_RE = re.compile(
    r"^(?:понедельник|вторник|среда|четверг|пятница|суббота|воскресенье|"
    r"пн|вт|ср|чт|пт|сб|вс|"
    r"mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)"
    r"[,.\s]+",
    re.IGNORECASE,
)
_WEEKDAY_SUFFIX_RE = re.compile(
    r"[,.\s]+(?:понедельник|вторник|среда|четверг|пятница|суббота|воскресенье|"
    r"пн|вт|ср|чт|пт|сб|вс|"
    r"mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)$",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_DOT_DATE_RE = re.compile(r"^(\d{1,2})[./](\d{1,2})[./](\d{2,4})$")
_DAY_MONTH_RE = re.compile(
    r"^(\d{1,2})\s+([а-яёa-z]+)\.?(?:\s+(\d{4}))?(?:\s*(?:г\.?|года?))?$",
    re.IGNORECASE,
)
_MONTH_DAY_RE = re.compile(
    r"^([a-z]+)\.?\s+(\d{1,2})(?:,?\s+(\d{4}))?$",
    re.IGNORECASE,
)
_BRACKET_DATE_PREFIX_RE = re.compile(
    r"^\[(\d{1,2})[./](\d{1,2})[./](\d{2,4})\]\s*(.*)$",
    re.DOTALL,
)
_INLINE_DATE_PREFIX_RE = re.compile(
    r"^(?:(сегодня|вчера|позавчера|today|yesterday)|(\d{1,2})[./](\d{1,2})[./](\d{2,4}))"
    r"(?:,?\s+(?:в\s+)?\d{1,2}[:.]\d{2})\b",
    re.IGNORECASE,
)
_TRAILING_DATE_TIME_RE = re.compile(
    r"(?:[\s(—–\-|,]+)(\d{1,2})[./](\d{1,2})[./](\d{2,4})(?:,?\s+\d{1,2}[:.]\d{2})\)?$",
)


def _safe_date(year: int, month: int, day: int) -> datetime.date | None:
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def _resolve_yearless_date(month: int, day: int, today: datetime.date) -> datetime.date | None:
    d = _safe_date(today.year, month, day)
    if d is None:
        # Handle Feb 29 in non-leap year fallback
        if month == 2 and day == 29:
            return _safe_date(today.year - 1, month, day)
        return None
    if d > today + datetime.timedelta(days=1):
        prev = _safe_date(today.year - 1, month, day)
        return prev if prev is not None else d
    return d


def parse_date_header(line: str, *, today: datetime.date | None = None) -> datetime.date | None:
    """
    Parse a standalone chat date divider line (e.g. ``17 августа``, ``14 сентября 2026 г.``,
    ``20.09.2026``, ``Сегодня``, ``Вчера``, ``Понедельник, 14 сентября``, ``August 17``).
    Returns ``None`` for ordinary chat sentences so message content is never misclassified.
    """
    ref = today or datetime.date.today()
    raw = (line or "").strip()
    if not raw or len(raw) > 56:
        return None

    # Strip decorative separators / brackets often used in date pills
    s = raw.strip("[]()—–-·• \t").strip().lower()
    if not s:
        return None

    if s in ("сегодня", "today"):
        return ref
    if s in ("вчера", "yesterday"):
        return ref - datetime.timedelta(days=1)
    if s == "позавчера":
        return ref - datetime.timedelta(days=2)
    if s in _WEEKDAYS:
        want = _WEEKDAYS[s]
        diff = (ref.weekday() - want) % 7
        if diff == 0:
            diff = 7
        return ref - datetime.timedelta(days=diff)

    # Strip optional leading/trailing weekday around a full date (e.g. "понедельник, 14 сентября")
    s_clean = _WEEKDAY_PREFIX_RE.sub("", s).strip()
    s_clean = _WEEKDAY_SUFFIX_RE.sub("", s_clean).strip()

    m_iso = _ISO_DATE_RE.match(s_clean)
    if m_iso:
        return _safe_date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))

    m_dot = _DOT_DATE_RE.match(s_clean)
    if m_dot:
        y = int(m_dot.group(3))
        if y < 100:
            y += 2000
        return _safe_date(y, int(m_dot.group(2)), int(m_dot.group(1)))

    m_dm = _DAY_MONTH_RE.match(s_clean)
    if m_dm:
        day = int(m_dm.group(1))
        month_tok = m_dm.group(2).rstrip(".")
        month = _RU_EN_MONTHS.get(month_tok)
        if month is not None:
            if m_dm.group(3):
                return _safe_date(int(m_dm.group(3)), month, day)
            return _resolve_yearless_date(month, day, ref)

    m_md = _MONTH_DAY_RE.match(s_clean)
    if m_md:
        month_tok = m_md.group(1).rstrip(".")
        month = _RU_EN_MONTHS.get(month_tok)
        if month is not None:
            day = int(m_md.group(2))
            if m_md.group(3):
                return _safe_date(int(m_md.group(3)), month, day)
            return _resolve_yearless_date(month, day, ref)

    return None


def _parse_inline_date_prefix(line: str, ref: datetime.date) -> datetime.date | None:
    s = (line or "").strip()
    if not s:
        return None
    m_br = _BRACKET_DATE_PREFIX_RE.match(s)
    if m_br:
        y = int(m_br.group(3))
        if y < 100:
            y += 2000
        return _safe_date(y, int(m_br.group(2)), int(m_br.group(1)))
    m_in = _INLINE_DATE_PREFIX_RE.match(s)
    if m_in:
        rel = (m_in.group(1) or "").lower()
        if rel in ("сегодня", "today"):
            return ref
        if rel in ("вчера", "yesterday"):
            return ref - datetime.timedelta(days=1)
        if rel == "позавчера":
            return ref - datetime.timedelta(days=2)
        if m_in.group(2):
            y = int(m_in.group(4))
            if y < 100:
                y += 2000
            return _safe_date(y, int(m_in.group(3)), int(m_in.group(2)))
    if len(s) <= 84:
        m_tr = _TRAILING_DATE_TIME_RE.search(s)
        if m_tr:
            y = int(m_tr.group(3))
            if y < 100:
                y += 2000
            return _safe_date(y, int(m_tr.group(2)), int(m_tr.group(1)))
    return None


def resolve_date_bounds(
    time_window: str,
    *,
    date_from: str = "",
    date_to: str = "",
    since_ts: float = 0.0,
    today: datetime.date | None = None,
) -> tuple[datetime.date | None, datetime.date | None, bool]:
    """Return ``(start_date, end_date, strict)`` for a chat rule's ``time_window``."""
    ref = today or datetime.date.today()
    tw = (time_window or "today").strip().lower()

    if tw == "today":
        return ref, ref, True
    if tw == "date_range":
        s_d = parse_date_header(date_from, today=ref) if date_from.strip() else ref
        e_d = parse_date_header(date_to, today=ref) if date_to.strip() else ref
        start_d = s_d or ref
        end_d = e_d or ref
        if end_d < start_d:
            start_d, end_d = end_d, start_d
        return start_d, end_d, True
    if tw == "24h":
        return ref - datetime.timedelta(days=1), ref, True
    if tw == "3d":
        return ref - datetime.timedelta(days=2), ref, True
    if tw == "7d":
        return ref - datetime.timedelta(days=6), ref, True
    if tw == "since_last":
        if since_ts > 0:
            start_d = datetime.date.fromtimestamp(since_ts)
        else:
            start_d = ref - datetime.timedelta(days=1)
        return start_d, ref, True
    return None, None, False


def _fmt_date(d: datetime.date) -> str:
    return d.strftime("%d.%m.%Y")


def filter_chat_text_by_date(
    text: str,
    *,
    time_window: str = "today",
    date_from: str = "",
    date_to: str = "",
    since_ts: float = 0.0,
    today: datetime.date | None = None,
) -> dict[str, Any]:
    """
    Strictly filter a chat excerpt (either ``[DD.MM.YYYY]``-tagged ``---`` blocks or raw
    messenger ``innerText`` with standalone date headers) to keep ONLY messages within the
    requested ``time_window``.
    """
    raw = (text or "").strip()
    ref = today or datetime.date.today()
    start_d, end_d, strict = resolve_date_bounds(
        time_window,
        date_from=date_from,
        date_to=date_to,
        since_ts=since_ts,
        today=ref,
    )
    if not raw or not strict or start_d is None or end_d is None:
        return {
            "text": raw,
            "kept_count": 1 if raw else 0,
            "seen_dates_count": 0,
            "latest_date": "",
            "filtered_out_all": False,
        }

    # Case 1: Structured blocks already delimited by "\n---\n" with [DD.MM.YYYY] tags
    blocks = [b.strip() for b in raw.split("\n---\n") if b.strip()]
    tagged_blocks = [
        (_parse_inline_date_prefix(b.splitlines()[0], ref), b) for b in blocks if b.splitlines()
    ]
    if blocks and any(d is not None for d, _ in tagged_blocks):
        seen_dates: set[datetime.date] = set()
        kept_blocks: list[str] = []
        for blk_date, blk in tagged_blocks:
            if blk_date is not None:
                seen_dates.add(blk_date)
                if start_d <= blk_date <= end_d:
                    kept_blocks.append(blk)
        latest = _fmt_date(max(seen_dates)) if seen_dates else ""
        return {
            "text": "\n---\n".join(kept_blocks),
            "kept_count": len(kept_blocks),
            "seen_dates_count": len(seen_dates),
            "latest_date": latest,
            "filtered_out_all": bool(seen_dates and not kept_blocks),
        }

    # Case 2: Raw messenger innerText (e.g. MAX web.max.ru, WhatsApp, VK, Discord)
    seen_dates = set()
    sections: list[tuple[datetime.date, list[str]]] = []
    cur_date: datetime.date | None = None
    cur_lines: list[str] = []

    def _flush() -> None:
        nonlocal cur_lines
        if cur_date is not None and cur_lines:
            sections.append((cur_date, cur_lines))
        cur_lines = []

    for raw_line in raw.splitlines():
        ln = raw_line.strip()
        if not ln:
            continue
        hdr_date = parse_date_header(ln, today=ref)
        if hdr_date is not None:
            _flush()
            cur_date = hdr_date
            seen_dates.add(hdr_date)
            continue
        inline_d = _parse_inline_date_prefix(ln, ref)
        if inline_d is not None:
            if cur_date != inline_d:
                _flush()
                cur_date = inline_d
            seen_dates.add(inline_d)
        if cur_date is not None:
            cur_lines.append(ln)
    _flush()

    if not seen_dates:
        # No date dividers recognized anywhere in raw text — do not silently discard
        # already-filtered content, report 0 seen dates so caller can decide.
        return {
            "text": raw,
            "kept_count": 1,
            "seen_dates_count": 0,
            "latest_date": "",
            "filtered_out_all": False,
        }

    kept_sections: list[str] = []
    for sec_date, sec_lines in sections:
        if start_d <= sec_date <= end_d:
            tag = _fmt_date(sec_date)
            body = "\n".join(sec_lines)
            if not body.startswith(f"[{tag}]"):
                body = f"[{tag}]\n{body}"
            kept_sections.append(body)

    latest = _fmt_date(max(seen_dates))
    return {
        "text": "\n---\n".join(kept_sections),
        "kept_count": len(kept_sections),
        "seen_dates_count": len(seen_dates),
        "latest_date": latest,
        "filtered_out_all": len(kept_sections) == 0,
    }


_TIME_HHMM_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_BRACKET_DATES_ALL_RE = re.compile(r"\[(\d{2})\.(\d{2})\.(\d{4})\]")


def format_period_label(
    time_window: str,
    *,
    date_from: str = "",
    date_to: str = "",
    since_ts: float = 0.0,
    actual_date_span: str = "",
    today: datetime.date | None = None,
) -> str:
    """Build an exact, human-readable Russian period string computed by the script."""
    ref = today or datetime.date.today()
    tw = (time_window or "today").strip().lower()
    if tw == "today":
        return f"{_fmt_date(ref)} (за сегодня)"
    if tw == "date_range":
        s_d, e_d, _ = resolve_date_bounds(
            tw, date_from=date_from, date_to=date_to, since_ts=since_ts, today=ref
        )
        if s_d and e_d:
            if s_d == e_d:
                return _fmt_date(s_d)
            return f"{_fmt_date(s_d)} — {_fmt_date(e_d)}"
        return f"{date_from or '...'} — {date_to or '...'}"
    if tw == "24h":
        return f"{_fmt_date(ref - datetime.timedelta(days=1))} — {_fmt_date(ref)} (последние 24 ч)"
    if tw == "3d":
        return f"{_fmt_date(ref - datetime.timedelta(days=2))} — {_fmt_date(ref)} (последние 3 дня)"
    if tw == "7d":
        start_7d = _fmt_date(ref - datetime.timedelta(days=6))
        return f"{start_7d} — {_fmt_date(ref)} (последние 7 дней)"
    if tw == "since_last":
        if since_ts > 0:
            s_d = datetime.date.fromtimestamp(since_ts)
            if s_d == ref:
                return f"{_fmt_date(ref)} (с прошлой проверки)"
            return f"{_fmt_date(s_d)} — {_fmt_date(ref)} (с прошлой проверки)"
        return f"{_fmt_date(ref)} (с прошлой проверки)"
    if actual_date_span:
        return f"{actual_date_span} (за доступную историю)"
    return "за всё доступное время"


def extract_chat_metadata(
    text: str,
    *,
    chat_name: str = "",
    time_window: str = "today",
    date_from: str = "",
    date_to: str = "",
    since_ts: float = 0.0,
    collected_count: int = 0,
    participants: list[str] | None = None,
    today: datetime.date | None = None,
) -> dict[str, Any]:
    """
    Deterministically compute all technical metadata (period, actual dates, time span,
    message count, participants) in Python so the LLM never guesses or invents dates/stats.
    """
    ref = today or datetime.date.today()
    raw = (text or "").strip()

    # 1. Extract all dates present in the filtered text (from [DD.MM.YYYY] tags & headers)
    found_dates: set[datetime.date] = set()
    for m in _BRACKET_DATES_ALL_RE.finditer(raw):
        d = _safe_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        if d is not None:
            found_dates.add(d)
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            continue
        hd = parse_date_header(s, today=ref)
        if hd is not None:
            found_dates.add(hd)
            continue
        ind = _parse_inline_date_prefix(s, ref)
        if ind is not None:
            found_dates.add(ind)

    sorted_dates = sorted(found_dates)
    dates_formatted = [_fmt_date(d) for d in sorted_dates]
    if not sorted_dates:
        date_span = ""
    elif len(sorted_dates) == 1:
        date_span = dates_formatted[0]
    else:
        date_span = f"{dates_formatted[0]} — {dates_formatted[-1]}"

    # 2. Extract first & last HH:MM timestamps in chronological order of appearance
    times_found = [f"{int(m.group(1)):02d}:{m.group(2)}" for m in _TIME_HHMM_RE.finditer(raw)]
    if not times_found:
        time_span = ""
    elif len(times_found) == 1 or times_found[0] == times_found[-1]:
        time_span = times_found[0]
    else:
        time_span = f"{times_found[0]} — {times_found[-1]}"

    # 3. Deterministic message count
    msg_count = int(collected_count or 0)
    if msg_count <= 0 and raw:
        blocks = [b.strip() for b in raw.split("\n---\n") if b.strip()]
        msg_count = len(blocks) if len(blocks) > 1 else max(1, len(times_found))

    # 4. Clean deduplicated participants list
    clean_parts: list[str] = []
    seen_p: set[str] = set()
    for p in participants or []:
        cp = str(p).strip()
        if cp and cp.lower() not in seen_p:
            seen_p.add(cp.lower())
            clean_parts.append(cp)
        if len(clean_parts) >= 15:
            break

    period_label = format_period_label(
        time_window,
        date_from=date_from,
        date_to=date_to,
        since_ts=since_ts,
        actual_date_span=date_span,
        today=ref,
    )

    header_lines = [
        "=== ТЕХНИЧЕСКИЕ ДАННЫЕ ОТ СКРИПТА (точные факты, не меняй и не выдумывай) ===",
    ]
    if chat_name:
        header_lines.append(f"Чат: {chat_name}")
    header_lines.append(f"Период: {period_label}")
    if date_span:
        header_lines.append(f"Фактические даты сообщений: {date_span}")
    if time_span:
        header_lines.append(f"Время сообщений: {time_span}")
    if msg_count > 0:
        header_lines.append(f"Количество сообщений/блоков: {msg_count}")
    if clean_parts:
        header_lines.append(f"Участники в выборке: {', '.join(clean_parts)}")
    header_lines.append("=============================================================================")

    banner_bits = [f"период {period_label}"]
    if date_span and date_span not in period_label:
        banner_bits.append(f"даты {date_span}")
    if time_span:
        banner_bits.append(f"время {time_span}")
    if msg_count > 0:
        banner_bits.append(f"сообщ.: {msg_count}")
    tech_banner = "📊 Скрипт: " + " · ".join(banner_bits)

    return {
        "chat_name": chat_name,
        "period_label": period_label,
        "dates_found": dates_formatted,
        "date_span": date_span or period_label,
        "time_span": time_span or "время не указано",
        "message_count": msg_count,
        "participants": clean_parts,
        "participants_str": ", ".join(clean_parts) if clean_parts else "не определены",
        "tech_header_for_llm": "\n".join(header_lines),
        "tech_banner_for_user": tech_banner,
    }


def render_prompt_with_metadata(prompt_template: str, meta: dict[str, Any]) -> str:
    """Safely substitute known script-computed placeholders in a user/preset sort_prompt."""
    out = prompt_template or ""
    replacements = {
        "{period_label}": str(meta.get("period_label") or ""),
        "{date_span}": str(meta.get("date_span") or ""),
        "{time_span}": str(meta.get("time_span") or ""),
        "{message_count}": str(meta.get("message_count") or ""),
        "{chat_name}": str(meta.get("chat_name") or ""),
        "{participants}": str(meta.get("participants_str") or ""),
    }
    for token, val in replacements.items():
        if token in out:
            out = out.replace(token, val)
    return out
