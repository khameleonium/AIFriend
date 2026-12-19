"""Interactive confirmation queue for sensitive PC/MCP/Chat actions (HUD + Voice)."""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

ActionStatus = Literal["pending", "approved", "rejected", "expired", "executed", "failed"]

_VOICE_APPROVE_RE = re.compile(
    r"^\s*(?:"
    r"(?:да|ага|угу|ок|окей|хорошо|конечно|ладно)(?:[\s,!.:]+(?:разреш\w*|подтверд\w*|подтверж\w*|давай|делай|выполн\w*|запуск\w*|откры\w*|можно))?|"
    r"разреш\w*|подтверд\w*|подтверж\w*|выполн\w*|давай|делай|запускай|можно|согласен|согласна|"
    r"yes|ok|confirm|approve|allow"
    r")\s*[.!?,]*\s*$",
    re.IGNORECASE,
)
_VOICE_REJECT_RE = re.compile(
    r"^\s*(?:"
    r"(?:нет|неа|не\s+надо|не\s+нужно)(?:[\s,!.:]+(?:отмен\w*|отклон\w*|стой|стоп|запрещ\w*))?|"
    r"отмен\w*|отклон\w*|запрещ\w*|стой|стоп|no|cancel|reject|deny"
    r")\s*[.!?,]*\s*$",
    re.IGNORECASE,
)


def match_voice_confirmation(text: str) -> Literal["approve", "reject"] | None:
    """Detect short spoken confirmation or cancellation for an active pending action."""
    clean = (text or "").strip()
    if not clean or len(clean) > 48:
        return None
    if _VOICE_APPROVE_RE.match(clean):
        return "approve"
    if _VOICE_REJECT_RE.match(clean):
        return "reject"
    return None


@dataclass
class PendingAction:
    id: str
    tool_name: str
    title_ru: str
    prompt_ru: str
    args: dict[str, Any]
    risk: str
    reason: str
    created_at: float
    expires_at: float
    status: ActionStatus = "pending"
    result_text: str = ""
    source: str = "assistant"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PendingActionManager:
    """Stores pending actions awaiting explicit user approval in Live HUD or by voice."""

    def __init__(
        self,
        *,
        ttl_sec: float = 180.0,
        on_change: Callable[[PendingAction], Awaitable[None] | None] | None = None,
    ) -> None:
        self.ttl_sec = ttl_sec
        self.on_change = on_change
        self._actions: dict[str, PendingAction] = {}
        self._executors: dict[str, Callable[[], Awaitable[str]]] = {}

    def _prune_expired(self) -> None:
        now = time.time()
        for act in self._actions.values():
            if act.status == "pending" and now >= act.expires_at:
                act.status = "expired"
                act.result_text = "Время ожидания подтверждения истекло."
                self._executors.pop(act.id, None)

    async def _notify(self, act: PendingAction) -> None:
        if not self.on_change:
            return
        res = self.on_change(act)
        if res is not None:
            await res

    async def create(
        self,
        *,
        tool_name: str,
        title_ru: str,
        prompt_ru: str,
        args: dict[str, Any],
        risk: str,
        reason: str,
        executor: Callable[[], Awaitable[str]],
        source: str = "assistant",
    ) -> PendingAction:
        self._prune_expired()
        now = time.time()
        action = PendingAction(
            id=f"act_{uuid.uuid4().hex[:8]}",
            tool_name=tool_name,
            title_ru=title_ru,
            prompt_ru=prompt_ru,
            args=dict(args),
            risk=risk,
            reason=reason,
            created_at=now,
            expires_at=now + self.ttl_sec,
            status="pending",
            source=source,
        )
        self._actions[action.id] = action
        self._executors[action.id] = executor
        # Keep only the latest 30 history items
        if len(self._actions) > 30:
            oldest = sorted(self._actions.values(), key=lambda x: x.created_at)[:-30]
            for old in oldest:
                if old.status != "pending":
                    self._actions.pop(old.id, None)
                    self._executors.pop(old.id, None)
        await self._notify(action)
        return action

    def list_actions(self, *, only_pending: bool = False) -> list[PendingAction]:
        self._prune_expired()
        items = sorted(self._actions.values(), key=lambda x: x.created_at, reverse=True)
        if only_pending:
            return [a for a in items if a.status == "pending"]
        return items

    def latest_pending(self) -> PendingAction | None:
        pending = self.list_actions(only_pending=True)
        return pending[0] if pending else None

    async def approve(self, action_id: str) -> PendingAction:
        self._prune_expired()
        action = self._actions.get(action_id)
        if not action:
            raise KeyError(f"Действие {action_id} не найдено.")
        if action.status != "pending":
            return action
        executor = self._executors.pop(action_id, None)
        action.status = "approved"
        await self._notify(action)
        if executor is None:
            action.status = "failed"
            action.result_text = "Исполнитель действия недоступен."
            await self._notify(action)
            return action
        try:
            action.result_text = await executor()
            action.status = "executed"
        except Exception as exc:
            action.status = "failed"
            action.result_text = f"Ошибка выполнения: {exc}"
        await self._notify(action)
        return action

    async def reject(
        self, action_id: str, reason: str = "Отклонено пользователем."
    ) -> PendingAction:
        self._prune_expired()
        action = self._actions.get(action_id)
        if not action:
            raise KeyError(f"Действие {action_id} не найдено.")
        if action.status != "pending":
            return action
        self._executors.pop(action_id, None)
        action.status = "rejected"
        action.result_text = reason
        await self._notify(action)
        return action
