"""Chat Automations: Daily Digests, Smart Sorting, Contact Watch, Trigger Scenarios & Scheduler."""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import httpx

from aifriend.chats.date_filter import (
    extract_chat_metadata,
    filter_chat_text_by_date,
    format_period_label,
    render_prompt_with_metadata,
)
from aifriend.chats.presets import (
    CHAT_RULE_PRESETS,
    REGEX_HELPER_SNIPPETS,
    evaluate_filter_expression,
)
from aifriend.config import Settings

if TYPE_CHECKING:
    from aifriend.chats.service import ChatsService
    from aifriend.pc_control.executor import PCActionExecutor

RuleMode = Literal["digest", "watch_person", "trigger"]

DEFAULT_SORT_PROMPT = (
    "Разбери сообщения из чата и рассортируй их чётко по блокам:\n"
    "1) Срочное (где нужен ответ или действие);\n"
    "2) Задачи и договорённости (с датами/временем, если есть);\n"
    "3) Полезные ссылки, контакты или файлы;\n"
    "4) Краткое резюме дня в 2–3 фразах.\n"
    "Возле каждого упоминаемого сообщения ОБЯЗАТЕЛЬНО указывай автора, дату и время "
    "(ДД.ММ.ГГГГ ЧЧ:ММ), если они есть в тексте. "
    "Если в каком-то блоке ничего нет — пропусти его. Пиши кратко и по-русски."
)


@dataclass
class ChatRule:
    id: str
    name: str
    chat_id: str
    chat_ids: list[str] = field(default_factory=list)
    mode: RuleMode = "digest"  # digest | watch_person | trigger
    enabled: bool = False
    dialog_filter: str = ""
    sender_filter: str = ""
    keywords: list[str] = field(default_factory=list)
    use_regex: bool = False
    match_logic: Literal["and", "or"] = "and"
    interval_minutes: int = 30  # 0 = manual/daily only; >=5 = periodic check
    daily_time: str = ""  # e.g. "21:00"
    time_window: Literal[
        "since_last", "today", "date_range", "24h", "3d", "7d", "last_100", "all"
    ] = "today"
    date_from: str = ""  # YYYY-MM-DD (used when time_window == "date_range")
    date_to: str = ""  # YYYY-MM-DD (used when time_window == "date_range")
    action_notify_hud: bool = True
    action_ai_digest: bool = True
    sort_prompt: str = DEFAULT_SORT_PROMPT
    action_shell_cmd: str = ""
    action_reply_text: str = ""
    require_confirm: bool = True
    last_checked_at: float = 0.0
    last_triggered_at: float = 0.0
    last_daily_date: str = ""
    last_snapshot_hash: str = ""

    def effective_chat_ids(self) -> list[str]:
        ids = [c.strip() for c in (self.chat_ids or []) if c.strip()]
        if not ids and self.chat_id:
            ids = [self.chat_id]
        return list(dict.fromkeys(ids))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["chat_ids"] = self.effective_chat_ids()
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ChatRule:
        mode = str(raw.get("mode") or "digest")
        if mode not in ("digest", "watch_person", "trigger"):
            mode = "digest"
        kws = raw.get("keywords") or []
        if isinstance(kws, str):
            kws = [k.strip() for k in kws.split(",") if k.strip()]
        else:
            kws = [str(k).strip() for k in kws if str(k).strip()]
        interval = int(raw.get("interval_minutes") or 0)
        if interval > 0:
            interval = max(5, min(1440, interval))
        raw_cids = raw.get("chat_ids") or []
        if isinstance(raw_cids, str):
            cids = [c.strip() for c in raw_cids.split(",") if c.strip()]
        else:
            cids = [str(c).strip() for c in raw_cids if str(c).strip()]
        primary_cid = str(raw.get("chat_id") or (cids[0] if cids else "telegram_web")).strip()
        if not cids:
            cids = [primary_cid]
        logic = str(raw.get("match_logic") or "and").strip().lower()
        if logic not in ("and", "or"):
            logic = "and"
        default_tw = "today" if mode == "digest" else "since_last"
        tw = str(raw.get("time_window") or default_tw).strip().lower()
        if tw not in ("since_last", "today", "date_range", "24h", "3d", "7d", "last_100", "all"):
            tw = default_tw
        return cls(
            id=str(raw.get("id") or f"rule_{uuid.uuid4().hex[:8]}"),
            name=str(raw.get("name") or "Новое правило").strip(),
            chat_id=primary_cid,
            chat_ids=cids,
            mode=mode,  # type: ignore[arg-type]
            enabled=bool(raw.get("enabled", False)),
            dialog_filter=str(raw.get("dialog_filter") or "").strip(),
            sender_filter=str(raw.get("sender_filter") or "").strip(),
            keywords=kws,
            use_regex=bool(raw.get("use_regex", False)),
            match_logic=logic,  # type: ignore[arg-type]
            interval_minutes=interval,
            daily_time=str(raw.get("daily_time") or "").strip(),
            time_window=tw,  # type: ignore[arg-type]
            date_from=str(raw.get("date_from") or "").strip(),
            date_to=str(raw.get("date_to") or "").strip(),
            action_notify_hud=bool(raw.get("action_notify_hud", True)),
            action_ai_digest=bool(raw.get("action_ai_digest", True)),
            sort_prompt=str(raw.get("sort_prompt") or DEFAULT_SORT_PROMPT).strip(),
            action_shell_cmd=str(raw.get("action_shell_cmd") or "").strip(),
            action_reply_text=str(raw.get("action_reply_text") or "").strip(),
            require_confirm=bool(raw.get("require_confirm", True)),
            last_checked_at=float(raw.get("last_checked_at") or 0.0),
            last_triggered_at=float(raw.get("last_triggered_at") or 0.0),
            last_daily_date=str(raw.get("last_daily_date") or ""),
            last_snapshot_hash=str(raw.get("last_snapshot_hash") or ""),
        )


@dataclass
class ChatEvent:
    id: str
    rule_id: str
    rule_name: str
    chat_name: str
    kind: Literal["digest", "alert", "trigger", "error"]
    summary: str
    matched_snippet: str = ""
    actions_taken: list[str] = field(default_factory=list)
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_text_against_rule(rule: ChatRule, text: str) -> tuple[bool, str]:
    """
    Match chat text against a ChatRule supporting one-line AND / OR / NOT & RegExp expressions
    across dialog_filter, sender_filter, and keywords.
    """
    body = (text or "").strip()
    if not body:
        return False, "Текст чата пуст."

    checks: list[tuple[str, bool, list[str]]] = []
    if rule.dialog_filter:
        ok, hits = evaluate_filter_expression(rule.dialog_filter, body, use_regex=rule.use_regex)
        checks.append(("диалог", ok, hits))
    if rule.sender_filter:
        ok, hits = evaluate_filter_expression(rule.sender_filter, body, use_regex=rule.use_regex)
        checks.append(("отправитель", ok, hits))
    if rule.keywords:
        ok, hits = evaluate_filter_expression(rule.keywords, body, use_regex=rule.use_regex)
        checks.append(("фразы", ok, hits))

    if not checks:
        return True, body[:450]

    if rule.match_logic == "or":
        overall = any(ok for _, ok, _ in checks)
    else:
        overall = all(ok for _, ok, _ in checks)

    if not overall:
        failed = [name for name, ok, _ in checks if not ok]
        return False, f"Условие не совпало ({', '.join(failed)})."

    all_hits: list[str] = []
    for _, ok, hits in checks:
        if ok:
            all_hits.extend(h for h in hits if h and not h.startswith("!"))

    matched_lines = [
        ln.strip()
        for ln in body.splitlines()
        if any(h.lower() in ln.lower() for h in all_hits)
    ]
    snippet = "\n".join(matched_lines[:8]) if matched_lines else body[:400]
    tag = ", ".join(dict.fromkeys(all_hits[:6]))
    return True, (f"Совпадение ({tag}):\n{snippet}" if tag else snippet)


def _default_seed_rules() -> list[ChatRule]:
    return [
        ChatRule(
            id="rule_daily_digest_tg",
            name="📰 Дневная выжимка и сортировка (Telegram)",
            chat_id="telegram_web",
            mode="digest",
            enabled=False,
            interval_minutes=0,
            daily_time="21:00",
            action_notify_hud=True,
            action_ai_digest=True,
            sort_prompt=DEFAULT_SORT_PROMPT,
        ),
        ChatRule(
            id="rule_watch_person_max",
            name="👤 Слежение за важным контактом (MAX)",
            chat_id="max_web",
            mode="watch_person",
            enabled=False,
            sender_filter="Иван",
            interval_minutes=15,
            action_notify_hud=True,
            action_ai_digest=False,
        ),
        ChatRule(
            id="rule_trigger_urgent",
            name="⚡ Триггер: срочное слово → алерт и сценарий",
            chat_id="telegram_web",
            mode="trigger",
            enabled=False,
            keywords=["срочно", "дедлайн", "сервер упал"],
            interval_minutes=10,
            action_notify_hud=True,
            action_ai_digest=True,
            require_confirm=True,
        ),
    ]


class ChatAutomationEngine:
    """Stores chat rules, executes digests/watches/triggers, and runs an eco-friendly scheduler."""

    def __init__(
        self,
        settings: Settings,
        *,
        chats_service: ChatsService,
        pc_executor: PCActionExecutor,
        on_hud_alert: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> None:
        self.settings = settings
        self.chats_service = chats_service
        self.pc_executor = pc_executor
        self.on_hud_alert = on_hud_alert
        self.data_dir = settings.resolve_path(settings.app.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.rules_path = self.data_dir / "chat_rules.json"
        self.events_path = self.data_dir / "chat_events.json"

        self.scheduler_enabled: bool = False
        self.quiet_start: str = "23:00"
        self.quiet_end: str = "08:00"
        self.respect_quiet_hours: bool = True
        self._rules: list[ChatRule] = []
        self._events: list[dict[str, Any]] = []
        self._scheduler_task: asyncio.Task[Any] | None = None
        self._load()

    def _load(self) -> None:
        if self.rules_path.is_file():
            try:
                raw = json.loads(self.rules_path.read_text(encoding="utf-8"))
                self.scheduler_enabled = bool(raw.get("scheduler_enabled", False))
                self.quiet_start = str(raw.get("quiet_start") or "23:00")
                self.quiet_end = str(raw.get("quiet_end") or "08:00")
                self.respect_quiet_hours = bool(raw.get("respect_quiet_hours", True))
                self._rules = [
                    ChatRule.from_dict(r)
                    for r in (raw.get("rules") or [])
                    if isinstance(r, dict)
                ]
            except Exception:
                self._rules = _default_seed_rules()
        else:
            self._rules = _default_seed_rules()
            self._save_rules()

        if self.events_path.is_file():
            try:
                ev = json.loads(self.events_path.read_text(encoding="utf-8"))
                if isinstance(ev, list):
                    self._events = [x for x in ev if isinstance(x, dict)][-50:]
            except Exception:
                self._events = []

    def _save_rules(self) -> None:
        payload = {
            "scheduler_enabled": self.scheduler_enabled,
            "quiet_start": self.quiet_start,
            "quiet_end": self.quiet_end,
            "respect_quiet_hours": self.respect_quiet_hours,
            "rules": [r.to_dict() for r in self._rules],
        }
        self.rules_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _save_events(self) -> None:
        self.events_path.write_text(
            json.dumps(self._events[-50:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _record_event(self, event: ChatEvent) -> dict[str, Any]:
        d = event.to_dict()
        self._events.insert(0, d)
        self._events = self._events[:50]
        self._save_events()
        return d

    def get_state(self) -> dict[str, Any]:
        return {
            "scheduler": {
                "enabled": self.scheduler_enabled,
                "quiet_start": self.quiet_start,
                "quiet_end": self.quiet_end,
                "respect_quiet_hours": self.respect_quiet_hours,
                "running": bool(self._scheduler_task and not self._scheduler_task.done()),
            },
            "rules": [r.to_dict() for r in self._rules],
            "events": list(self._events[:30]),
            "presets": list(CHAT_RULE_PRESETS),
            "regex_helpers": list(REGEX_HELPER_SNIPPETS),
            "default_sort_prompt": DEFAULT_SORT_PROMPT,
        }

    def update_scheduler(
        self,
        *,
        enabled: bool | None = None,
        quiet_start: str | None = None,
        quiet_end: str | None = None,
        respect_quiet_hours: bool | None = None,
    ) -> dict[str, Any]:
        if enabled is not None:
            self.scheduler_enabled = bool(enabled)
        if quiet_start is not None:
            self.quiet_start = quiet_start.strip()
        if quiet_end is not None:
            self.quiet_end = quiet_end.strip()
        if respect_quiet_hours is not None:
            self.respect_quiet_hours = bool(respect_quiet_hours)
        self._save_rules()
        if self.scheduler_enabled:
            self.ensure_scheduler_started()
        return self.get_state()["scheduler"]

    def upsert_rule(self, data: dict[str, Any]) -> ChatRule:
        rule = ChatRule.from_dict(data)
        for i, existing in enumerate(self._rules):
            if existing.id == rule.id:
                rule.last_checked_at = existing.last_checked_at
                rule.last_triggered_at = existing.last_triggered_at
                rule.last_daily_date = existing.last_daily_date
                rule.last_snapshot_hash = existing.last_snapshot_hash
                self._rules[i] = rule
                self._save_rules()
                return rule
        self._rules.append(rule)
        self._save_rules()
        return rule

    def delete_rule(self, rule_id: str) -> bool:
        before = len(self._rules)
        self._rules = [r for r in self._rules if r.id != rule_id]
        if len(self._rules) != before:
            self._save_rules()
            return True
        return False

    def reorder_rules(self, rule_ids: list[str]) -> list[ChatRule]:
        """Persist exact top-to-bottom priority order of rules."""
        by_id = {r.id: r for r in self._rules}
        ordered: list[ChatRule] = []
        seen: set[str] = set()
        for rid in rule_ids:
            if rid in by_id and rid not in seen:
                ordered.append(by_id[rid])
                seen.add(rid)
        for r in self._rules:
            if r.id not in seen:
                ordered.append(r)
        self._rules = ordered
        self._save_rules()
        return list(self._rules)

    def bulk_update_rules(self, action: str, rule_ids: list[str]) -> dict[str, Any]:
        """Apply a bulk action (enable/disable/delete/move_top/move_bottom) to selected rules."""
        selected_set = {str(x).strip() for x in rule_ids if str(x).strip()}
        if not selected_set:
            return {"ok": False, "affected": 0, "message": "Не выбрано ни одного правила."}

        act = action.strip().lower()
        affected = 0
        if act == "enable":
            for r in self._rules:
                if r.id in selected_set:
                    r.enabled = True
                    affected += 1
            msg = f"Включено правил: {affected}."
        elif act == "disable":
            for r in self._rules:
                if r.id in selected_set:
                    r.enabled = False
                    affected += 1
            msg = f"Отключено правил: {affected}."
        elif act == "delete":
            before = len(self._rules)
            self._rules = [r for r in self._rules if r.id not in selected_set]
            affected = before - len(self._rules)
            msg = f"Удалено правил: {affected}."
        elif act == "move_top":
            top = [r for r in self._rules if r.id in selected_set]
            rest = [r for r in self._rules if r.id not in selected_set]
            affected = len(top)
            self._rules = top + rest
            msg = f"Перемещено в начало списка: {affected}."
        elif act == "move_bottom":
            rest = [r for r in self._rules if r.id not in selected_set]
            bottom = [r for r in self._rules if r.id in selected_set]
            affected = len(bottom)
            self._rules = rest + bottom
            msg = f"Перемещено в конец списка: {affected}."
        else:
            raise ValueError(f"Неизвестное массовое действие: {action}")

        self._save_rules()
        return {"ok": True, "affected": affected, "message": msg, "state": self.get_state()}

    def clear_events(self) -> None:
        self._events.clear()
        self._save_events()

    def get_rule(self, rule_id: str) -> ChatRule | None:
        return next((r for r in self._rules if r.id == rule_id), None)

    async def _resolve_ollama_model(self, client: httpx.AsyncClient, base_url: str) -> str:
        desired = (self.settings.ollama.default_model or "").strip()
        try:
            tags_resp = await client.get(f"{base_url}/api/tags", timeout=5.0)
            if tags_resp.status_code == 200:
                names = [
                    str(m.get("name") or "").strip()
                    for m in (tags_resp.json().get("models") or [])
                    if m.get("name")
                ]
                if desired and any(
                    n == desired or n == f"{desired}:latest" or n.split(":")[0] == desired
                    for n in names
                ):
                    return desired
                if names:
                    # Prefer a non-vision chat model if available
                    non_vis = [
                        n for n in names if "vision" not in n.lower() and "vl" not in n.lower()
                    ]
                    return non_vis[0] if non_vis else names[0]
        except Exception:
            pass
        return desired or "gemma4-local"

    async def _run_ai_sort(
        self,
        rule: ChatRule,
        chat_name: str,
        text: str,
        *,
        meta: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Return ``(summary_text, error_text)`` from Ollama chat sorting/digest."""
        script_meta = meta or extract_chat_metadata(
            text,
            chat_name=chat_name,
            time_window=rule.time_window,
            date_from=rule.date_from,
            date_to=rule.date_to,
            since_ts=rule.last_checked_at,
        )
        raw_prompt = rule.sort_prompt.strip() or DEFAULT_SORT_PROMPT
        base_prompt = render_prompt_with_metadata(raw_prompt, script_meta)
        date_rule = (
            "\n\nОБЯЗАТЕЛЬНОЕ ТРЕБОВАНИЕ ФОРМАТА: все даты, период, время и количества "
            "уже вычислены скриптом и указаны в блоке «ТЕХНИЧЕСКИЕ ДАННЫЕ ОТ СКРИПТА» "
            "и в квадратных скобках [ДД.ММ.ГГГГ] — копируй их точно, никогда не выдумывай "
            "дату, год или время самостоятельно. Возле каждого упоминаемого сообщения "
            "указывай автора, дату (ДД.ММ.ГГГГ) и время (ЧЧ:ММ), если они есть."
        )
        prompt = base_prompt + (
            "" if "ТЕХНИЧЕСКИЕ ДАННЫЕ ОТ СКРИПТА" in base_prompt else date_rule
        )
        base_url = self.settings.ollama.base_url.rstrip("/")
        tech_hdr = str(script_meta.get("tech_header_for_llm") or "")
        user_payload = (
            f"{tech_hdr}\n"
            f"Правило: {rule.name}\n\n"
            f"ТЕКСТ ПЕРЕПИСКИ (отфильтрован скриптом):\n{text[:9500]}"
        )
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                model_name = await self._resolve_ollama_model(client, base_url)
                resp = await client.post(
                    f"{base_url}/api/chat",
                    json={
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": user_payload},
                        ],
                        "think": False,
                        "stream": False,
                        "options": {
                            "num_ctx": 8192,
                            "temperature": 0.35,
                            "num_predict": 1100,
                        },
                    },
                )
                if resp.status_code == 200:
                    content = str(resp.json().get("message", {}).get("content", "")).strip()
                    if content:
                        return content, ""
                    return "", f"Ollama ({model_name}) вернула пустой ответ."
                detail = resp.text[:220].strip()
                return (
                    "",
                    f"Ollama ({model_name}) ответила ошибкой HTTP {resp.status_code}: {detail}",
                )
        except httpx.TimeoutException:
            return (
                "",
                "Превышено время ожидания ответа Ollama (180с). "
                "Возможно, видеопамять занята другой моделью (проверь «📊 Память»).",
            )
        except httpx.ConnectError:
            return (
                "",
                "Не удалось подключиться к Ollama (127.0.0.1:11434). "
                "Проверь, что сервер Ollama запущен (вкладка «🛠️ Настройка»).",
            )
        except Exception as exc:
            err_desc = str(exc).strip() or type(exc).__name__
            return "", f"Ошибка Ollama при составлении выжимки ({type(exc).__name__}): {err_desc}"

    async def run_rule(
        self,
        rule_id: str,
        *,
        sample_text: str | None = None,
        force: bool = True,
    ) -> dict[str, Any]:
        """Execute a rule against live Playwright MCP chat snapshot or a test `sample_text`."""
        rule = self.get_rule(rule_id)
        if not rule:
            raise KeyError(f"Правило «{rule_id}» не найдено.")

        target_cids = rule.effective_chat_ids()
        resolved_chats = [
            c for cid in target_cids if (c := self.chats_service.registry.get(cid)) is not None
        ]
        chat = resolved_chats[0] if resolved_chats else None
        chat_name = (
            ", ".join(c.name for c in resolved_chats) if resolved_chats else ", ".join(target_cids)
        )
        is_dry_test = sample_text is not None

        collected_chunks: list[tuple[str, str, dict[str, Any]]] = []
        empty_period_notes: list[str] = []
        period_desc = format_period_label(
            rule.time_window,
            date_from=rule.date_from,
            date_to=rule.date_to,
            since_ts=rule.last_checked_at,
        )
        if is_dry_test:
            raw_text = str(sample_text or "")
            dry_meta = extract_chat_metadata(
                raw_text,
                chat_name=chat_name,
                time_window=rule.time_window,
                date_from=rule.date_from,
                date_to=rule.date_to,
                since_ts=rule.last_checked_at,
            )
            collected_chunks.append((chat_name, raw_text, dry_meta))
        else:
            if not resolved_chats:
                raise ValueError(f"Связанные веб-чаты ({', '.join(target_cids)}) не найдены.")
            parts: list[str] = []
            diag_notes: list[str] = []
            # If rule targets specific chat(s)/group(s) (e.g. "Defold Chat"), open each
            # target dialog directly to read its real messages (digest, watch & trigger).
            target_dialogs = [
                d.strip()
                for d in rule.dialog_filter.split(",")
                if d.strip() and not any(ch in d for ch in ("*", "\\", "^", "$", "[", "("))
            ]
            cached_map = self.chats_service.get_cached_dialogs()
            for ch_entry in resolved_chats:
                if target_dialogs:
                    for dlg_name in target_dialogs[:10]:
                        # Skip a messenger if another messenger in this rule already has this
                        # dialog cached AND this messenger's cached list does not contain it.
                        ch_cache = [x.lower() for x in cached_map.get(ch_entry.id, [])]
                        if ch_cache and not any(dlg_name.lower() in x for x in ch_cache):
                            low_dlg = dlg_name.lower()
                            other_has = any(
                                any(low_dlg in x.lower() for x in cached_map.get(oc.id, []))
                                for oc in resolved_chats
                                if oc.id != ch_entry.id
                            )
                            if other_has:
                                continue
                        try:
                            p_res = await self.chats_service.discover_dialog_participants(
                                ch_entry.id,
                                dlg_name,
                                time_window=rule.time_window,
                                since_ts=rule.last_checked_at,
                                date_from=rule.date_from,
                                date_to=rule.date_to,
                            )
                            excerpt = str(p_res.get("messages_excerpt") or "").strip()
                            d_title = str(p_res.get("dialog_name") or dlg_name).strip()
                            cnt = int(p_res.get("collected_count") or 0)
                            total_seen = int(p_res.get("total_seen_count") or 0)
                            latest_d = str(p_res.get("latest_msg_date") or "").strip()
                            if excerpt and rule.time_window not in ("all", "last_100"):
                                py_filt = filter_chat_text_by_date(
                                    excerpt,
                                    time_window=rule.time_window,
                                    date_from=rule.date_from,
                                    date_to=rule.date_to,
                                    since_ts=rule.last_checked_at,
                                )
                                if py_filt["latest_date"] and not latest_d:
                                    latest_d = py_filt["latest_date"]
                                if py_filt["seen_dates_count"] > 0:
                                    total_seen = max(total_seen, int(py_filt["seen_dates_count"]))
                                if py_filt["filtered_out_all"]:
                                    excerpt = ""
                                    cnt = 0
                                else:
                                    excerpt = str(py_filt["text"] or "").strip()
                                    if cnt == 0 and py_filt["kept_count"] > 0:
                                        cnt = int(py_filt["kept_count"])
                            cnt_tag = f" · {cnt} сообщ." if cnt > 0 else ""
                            if excerpt and d_title:
                                section_title = (
                                    f"{ch_entry.name} — {d_title} ({period_desc}{cnt_tag})"
                                )
                                section_body = f"=== {section_title} ===\n{excerpt}"
                                sec_meta = extract_chat_metadata(
                                    excerpt,
                                    chat_name=f"{ch_entry.name} — {d_title}",
                                    time_window=rule.time_window,
                                    date_from=rule.date_from,
                                    date_to=rule.date_to,
                                    since_ts=rule.last_checked_at,
                                    collected_count=cnt,
                                    participants=list(p_res.get("participants") or []),
                                )
                                parts.append(section_body)
                                collected_chunks.append((section_title, section_body, sec_meta))
                            elif (
                                (total_seen > 0 or bool(p_res.get("status") == "ok"))
                                and cnt == 0
                                and rule.time_window not in ("all", "last_100")
                            ):
                                last_hint = (
                                    f" (последнее сообщение: {latest_d})" if latest_d else ""
                                )
                                empty_period_notes.append(
                                    f"ℹ️ {ch_entry.name} — {d_title}: за период «{period_desc}» "
                                    f"сообщений нет{last_hint}. ИИ не вызывался (0 токенов)."
                                )
                            elif p_res.get("message"):
                                diag_notes.append(f"{ch_entry.name}: {p_res['message']}")
                        except Exception as exc:
                            diag_notes.append(f"{ch_entry.name} / {dlg_name}: {exc}")
                else:
                    try:
                        read_res = await self.chats_service.read_web_chat_via_mcp(
                            ch_entry, summarize=False
                        )
                        chunk = str(read_res.get("snapshot_preview") or "").strip()
                        if chunk and rule.time_window not in ("all", "last_100"):
                            py_filt = filter_chat_text_by_date(
                                chunk,
                                time_window=rule.time_window,
                                date_from=rule.date_from,
                                date_to=rule.date_to,
                                since_ts=rule.last_checked_at,
                            )
                            if py_filt["filtered_out_all"]:
                                last_hint = (
                                    f" (последнее сообщение: {py_filt['latest_date']})"
                                    if py_filt["latest_date"]
                                    else ""
                                )
                                empty_period_notes.append(
                                    f"ℹ️ {ch_entry.name}: за период «{period_desc}» "
                                    f"сообщений нет{last_hint}. ИИ не вызывался (0 токенов)."
                                )
                                chunk = ""
                            else:
                                chunk = str(py_filt["text"] or "").strip()
                        if chunk:
                            section_title = ch_entry.name
                            section_body = f"=== {section_title} ===\n{chunk}"
                            sec_meta = extract_chat_metadata(
                                chunk,
                                chat_name=ch_entry.name,
                                time_window=rule.time_window,
                                date_from=rule.date_from,
                                date_to=rule.date_to,
                                since_ts=rule.last_checked_at,
                            )
                            parts.append(section_body)
                            collected_chunks.append((section_title, section_body, sec_meta))
                    except Exception as exc:
                        diag_notes.append(f"{ch_entry.name}: {exc}")
            raw_text = "\n\n".join(parts)
            if not raw_text and (empty_period_notes or diag_notes):
                rule.last_checked_at = time.time()
                self._save_rules()
                msg_summary = "\n".join(empty_period_notes) if empty_period_notes else " | ".join(
                    diag_notes
                )
                if force and empty_period_notes:
                    self._record_event(
                        ChatEvent(
                            id=f"ev_{uuid.uuid4().hex[:8]}",
                            rule_id=rule.id,
                            rule_name=rule.name,
                            chat_name=chat_name,
                            kind="digest",
                            summary=msg_summary,
                            matched_snippet="",
                            actions_taken=["⏭️ 0 токенов — сообщений за выбранный период нет"],
                            created_at=time.time(),
                        )
                    )
                return {
                    "matched": False,
                    "message": " | ".join(empty_period_notes or diag_notes),
                    "rule": rule.to_dict(),
                }
            snap_hash = hashlib.sha256(raw_text.encode("utf-8", errors="ignore")).hexdigest()[:16]
            rule.last_checked_at = time.time()
            if not force and snap_hash == rule.last_snapshot_hash:
                self._save_rules()
                return {
                    "matched": False,
                    "skipped_unchanged": True,
                    "message": f"В чатах «{chat_name}» новых изменений нет.",
                }
            rule.last_snapshot_hash = snap_hash

        matched, snippet = evaluate_text_against_rule(rule, raw_text)
        if not matched:
            if not is_dry_test:
                self._save_rules()
            return {
                "matched": False,
                "message": snippet,
                "rule": rule.to_dict(),
            }

        actions_taken: list[str] = []
        summary = snippet
        ai_error = ""
        no_dialog_tip = (
            "\n\n💡 Подсказка: в правиле не указан конкретный чат в поле «Диалоги» "
            "(например, Defold Chat), поэтому проанализирована общая открытая страница мессенджера."
            if not is_dry_test and not rule.dialog_filter.strip()
            else ""
        )

        if rule.action_ai_digest:
            # Summarize ONE chat at a time so every chat has a clear header & full context!
            chunks_to_sort = collected_chunks or [
                (
                    chat_name,
                    raw_text,
                    extract_chat_metadata(
                        raw_text,
                        chat_name=chat_name,
                        time_window=rule.time_window,
                        date_from=rule.date_from,
                        date_to=rule.date_to,
                        since_ts=rule.last_checked_at,
                    ),
                )
            ]
            empty_tail = ("\n\n" + "\n".join(empty_period_notes)) if empty_period_notes else ""
            if len(chunks_to_sort) > 1:
                section_outputs: list[str] = []
                section_errors: list[str] = []
                total_ch = len(chunks_to_sort)
                for idx, (sec_title, sec_body, sec_meta) in enumerate(chunks_to_sort, start=1):
                    sec_matched, _ = evaluate_text_against_rule(rule, sec_body)
                    if not sec_matched:
                        continue
                    sorted_one, err_one = await self._run_ai_sort(
                        rule, sec_title, sec_body, meta=sec_meta
                    )
                    banner = str(sec_meta.get("tech_banner_for_user") or "")
                    header = (
                        f"════════════════════════════\n"
                        f"💬 Чат {idx}/{total_ch}: {sec_title}\n"
                        + (f"{banner}\n" if banner else "")
                        + "════════════════════════════"
                    )
                    if sorted_one:
                        section_outputs.append(f"{header}\n{sorted_one}")
                    elif err_one:
                        section_errors.append(f"{sec_title}: {err_one}")
                        section_outputs.append(f"{header}\n❌ {err_one}")
                if section_outputs:
                    summary = "\n\n".join(section_outputs) + empty_tail + no_dialog_tip
                    actions_taken.append(
                        f"🧠 ИИ-сортировка / выжимка (чатов по очереди: {len(section_outputs)})"
                    )
                if section_errors and len(section_errors) == len(section_outputs):
                    ai_error = " | ".join(section_errors)
            else:
                sec_title, sec_body, sec_meta = chunks_to_sort[0]
                sorted_text, ai_error = await self._run_ai_sort(
                    rule, sec_title, sec_body, meta=sec_meta
                )
                if sorted_text:
                    banner = str(sec_meta.get("tech_banner_for_user") or "")
                    if not is_dry_test:
                        prefix_hdr = f"💬 Чат: {sec_title}\n" + (
                            f"{banner}\n\n" if banner else "\n"
                        )
                    else:
                        prefix_hdr = f"{banner}\n\n" if banner else ""
                    summary = prefix_hdr + sorted_text + empty_tail + no_dialog_tip
                    actions_taken.append("🧠 ИИ-сортировка / выжимка")
                elif ai_error:
                    summary = f"❌ {ai_error}\n\nФрагмент собранных сообщений:\n{snippet[:600]}"
                    actions_taken.append("⚠️ Ошибка ИИ-выжимки (Ollama)")

        if rule.action_shell_cmd:
            outcome = await self.pc_executor.execute_tool(
                "pc_run_shell",
                {"command": rule.action_shell_cmd},
                source=f"chat_rule:{rule.id}",
                bypass_confirmation=not rule.require_confirm,
            )
            actions_taken.append(f"🖥️ Команда ПК ({outcome.status}): {outcome.text[:100]}")

        if rule.action_reply_text and chat is not None:
            pending = await self.chats_service.queue_send_web_chat_message(
                chat=chat,
                recipient=rule.sender_filter or rule.dialog_filter or "активный диалог",
                text=rule.action_reply_text,
                source=f"chat_rule:{rule.id}",
            )
            actions_taken.append(f"✉️ Ответ поставлен на подтверждение ({pending.id})")

        if rule.action_notify_hud and self.on_hud_alert is not None:
            prefix = "🧪 [Тест правила] " if is_dry_test else "🔔 "
            alert_msg = f"{prefix}{rule.name} ({chat_name}):\n{summary}"
            await self.on_hud_alert(f"Чат-событие: {chat_name}", alert_msg)
            actions_taken.append("🔔 Алерт отправлен в Live HUD")

        kind_map: dict[str, Literal["digest", "alert", "trigger"]] = {
            "digest": "digest",
            "watch_person": "alert",
            "trigger": "trigger",
        }
        ev_kind: Literal["digest", "alert", "trigger", "error"] = (
            "error" if ai_error else kind_map.get(rule.mode, "trigger")
        )
        ev = self._record_event(
            ChatEvent(
                id=f"ev_{uuid.uuid4().hex[:8]}",
                rule_id=rule.id,
                rule_name=("🧪 " + rule.name) if is_dry_test else rule.name,
                chat_name=chat_name,
                kind=ev_kind,
                summary=summary,
                matched_snippet=snippet[:600],
                actions_taken=actions_taken,
                created_at=time.time(),
            )
        )
        if not is_dry_test:
            rule.last_triggered_at = time.time()
            if rule.daily_time:
                rule.last_daily_date = datetime.date.today().isoformat()
            self._save_rules()

        return {
            "matched": True,
            "event": ev,
            "summary": summary,
            "error": ai_error,
            "actions_taken": actions_taken,
        }

    async def run_rules_batch(
        self,
        *,
        rule_ids: list[str] | None = None,
        only_enabled: bool = True,
        on_progress: Callable[[int, int, ChatRule], None] | None = None,
    ) -> dict[str, Any]:
        """
        Execute rules sequentially in exact top-to-bottom priority order.
        If ``rule_ids`` is given, runs only those selected rules (in their priority order).
        Otherwise runs all enabled rules (falling back to all rules if none are enabled).
        """
        if rule_ids is not None:
            wanted = {str(x).strip() for x in rule_ids if str(x).strip()}
            targets = [r for r in self._rules if r.id in wanted]
        elif only_enabled:
            targets = [r for r in self._rules if r.enabled]
            if not targets:
                targets = list(self._rules)
        else:
            targets = list(self._rules)

        if not targets:
            return {
                "ok": False,
                "count": 0,
                "matched_count": 0,
                "error_count": 0,
                "message": "Нет правил для выполнения.",
                "results": [],
            }

        results: list[dict[str, Any]] = []
        matched_count = 0
        error_count = 0
        total = len(targets)
        for idx, rule in enumerate(targets, start=1):
            if on_progress is not None:
                try:
                    on_progress(idx, total, rule)
                except Exception:
                    pass
            try:
                res = await self.run_rule(rule.id, force=True)
                has_err = bool(res.get("error"))
                if res.get("matched"):
                    matched_count += 1
                if has_err:
                    error_count += 1
                results.append(
                    {
                        "rule_id": rule.id,
                        "rule": rule.name,
                        "ok": not has_err,
                        "matched": bool(res.get("matched")),
                        "error": res.get("error") or "",
                        "message": res.get("message") or "",
                    }
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error_count += 1
                results.append(
                    {
                        "rule_id": rule.id,
                        "rule": rule.name,
                        "ok": False,
                        "matched": False,
                        "error": str(exc),
                    }
                )

        summary_msg = (
            f"Выполнено правил по очереди: {len(results)} из {total} "
            f"(сработало: {matched_count}"
            + (f", ошибок: {error_count}" if error_count else "")
            + ")."
        )
        return {
            "ok": True,
            "count": len(results),
            "total": total,
            "matched_count": matched_count,
            "error_count": error_count,
            "message": summary_msg,
            "results": results,
        }

    async def run_daily_digest_all(self) -> dict[str, Any]:
        """Run all enabled (or all digest-mode) rules right now and produce a report."""
        targets = [r for r in self._rules if r.mode == "digest" and r.enabled]
        if not targets:
            targets = [r for r in self._rules if r.mode == "digest"]
        if not targets:
            return {"ok": False, "message": "Нет ни одного правила в режиме «Дневная выжимка»."}

        results: list[dict[str, Any]] = []
        for rule in targets:
            try:
                res = await self.run_rule(rule.id, force=True)
                results.append({"rule": rule.name, "ok": True, "result": res})
            except Exception as exc:
                results.append({"rule": rule.name, "ok": False, "error": str(exc)})
        return {"ok": True, "count": len(results), "results": results}

    def _in_quiet_hours(self, now_dt: datetime.datetime) -> bool:
        if not self.respect_quiet_hours or not self.quiet_start or not self.quiet_end:
            return False
        try:
            sh, sm = (int(x) for x in self.quiet_start.split(":"))
            eh, em = (int(x) for x in self.quiet_end.split(":"))
            cur = now_dt.hour * 60 + now_dt.minute
            start = sh * 60 + sm
            end = eh * 60 + em
            if start <= end:
                return start <= cur < end
            return cur >= start or cur < end
        except Exception:
            return False

    def is_rule_due(self, rule: ChatRule, now_dt: datetime.datetime | None = None) -> bool:
        if not rule.enabled:
            return False
        dt = now_dt or datetime.datetime.now()
        if self._in_quiet_hours(dt):
            return False
        if rule.daily_time:
            today = dt.date().isoformat()
            if rule.last_daily_date != today:
                try:
                    th, tm = (int(x) for x in rule.daily_time.split(":"))
                    if (dt.hour, dt.minute) >= (th, tm):
                        return True
                except Exception:
                    pass
        if rule.interval_minutes >= 5:
            elapsed_min = (time.time() - rule.last_checked_at) / 60.0
            if elapsed_min >= rule.interval_minutes:
                return True
        return False

    async def scheduler_tick(self) -> list[str]:
        if not self.scheduler_enabled:
            return []
        ran: list[str] = []
        for rule in list(self._rules):
            if self.is_rule_due(rule):
                try:
                    await self.run_rule(rule.id, force=False)
                    ran.append(rule.id)
                except Exception:
                    rule.last_checked_at = time.time()
                    self._save_rules()
        return ran

    def ensure_scheduler_started(self) -> None:
        if self._scheduler_task is not None and not self._scheduler_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _loop() -> None:
            while True:
                await asyncio.sleep(30.0)
                if self.scheduler_enabled:
                    await self.scheduler_tick()

        self._scheduler_task = loop.create_task(_loop())

    async def stop_scheduler(self) -> None:
        """Stop the background chat automation loop cleanly on exit."""
        task = self._scheduler_task
        self._scheduler_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
