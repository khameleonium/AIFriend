"""Server-side activity tracker, persistent UI settings, and named presets store."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

TaskStatus = Literal["running", "succeeded", "failed", "cancelled"]


@dataclass
class ActivityItem:
    id: str
    kind: str  # music | tts | stt | download | system | chats | assistant | vision
    title: str
    status: TaskStatus = "running"
    detail: str = ""
    progress_pct: int | None = None
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    result_ref: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        now = self.finished_at or time.time()
        data = asdict(self)
        data["elapsed_sec"] = round(max(0.0, now - self.started_at), 1)
        return data


class ActivityTracker:
    """Tracks live background operations with real per-task cancellation support."""

    def __init__(self, max_items: int = 25) -> None:
        self._items: dict[str, ActivityItem] = {}
        self._order: list[str] = []
        self._max_items = max_items
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._cancel_hooks: dict[str, list[Callable[[], Any]]] = {}

    def start(
        self,
        *,
        kind: str,
        title: str,
        detail: str = "",
        progress_pct: int | None = None,
        task_id: str | None = None,
        attach_current_task: bool = True,
    ) -> ActivityItem:
        item_id = task_id or f"act_{uuid.uuid4().hex[:8]}"
        item = ActivityItem(
            id=item_id,
            kind=kind,
            title=title,
            status="running",
            detail=detail,
            progress_pct=progress_pct,
        )
        self._items[item_id] = item
        if item_id in self._order:
            self._order.remove(item_id)
        self._order.insert(0, item_id)
        if attach_current_task:
            try:
                cur = asyncio.current_task()
                if cur is not None:
                    self._tasks[item_id] = cur
            except RuntimeError:
                pass
        self._trim()
        return item

    def register_task(self, item_id: str, task: asyncio.Task[Any]) -> None:
        self._tasks[item_id] = task

    def register_cancel_hook(self, item_id: str, hook: Callable[[], Any]) -> None:
        self._cancel_hooks.setdefault(item_id, []).append(hook)

    def is_cancelled(self, item_id: str) -> bool:
        item = self._items.get(item_id)
        return bool(item and item.status == "cancelled")

    def update(
        self,
        item_id: str,
        *,
        title: str | None = None,
        detail: str | None = None,
        progress_pct: int | float | None = None,
        result_ref: str | None = None,
    ) -> None:
        item = self._items.get(item_id)
        if not item or item.status != "running":
            return
        if title is not None:
            item.title = title
        if detail is not None:
            item.detail = detail
        if progress_pct is not None:
            item.progress_pct = int(round(max(0.0, min(100.0, float(progress_pct)))))
        if result_ref is not None:
            item.result_ref = result_ref
        item.updated_at = time.time()

    def succeed(
        self,
        item_id: str,
        *,
        detail: str = "Готово",
        result_ref: str | None = None,
    ) -> None:
        item = self._items.get(item_id)
        if not item or item.status == "cancelled":
            return
        now = time.time()
        item.status = "succeeded"
        item.detail = detail
        item.progress_pct = 100
        item.result_ref = result_ref
        item.updated_at = now
        item.finished_at = now
        self._tasks.pop(item_id, None)
        self._cancel_hooks.pop(item_id, None)

    def fail(self, item_id: str, *, error: str) -> None:
        item = self._items.get(item_id)
        if not item or item.status == "cancelled":
            return
        now = time.time()
        item.status = "failed"
        item.detail = error
        item.error = error
        item.updated_at = now
        item.finished_at = now
        self._tasks.pop(item_id, None)
        self._cancel_hooks.pop(item_id, None)

    async def cancel(
        self,
        item_id: str,
        *,
        reason: str = "Остановлено пользователем",
    ) -> dict[str, Any] | None:
        item = self._items.get(item_id)
        if not item:
            return None
        if item.status == "running":
            now = time.time()
            item.status = "cancelled"
            item.detail = reason
            item.error = None
            item.updated_at = now
            item.finished_at = now

        hooks = self._cancel_hooks.pop(item_id, [])
        for hook in hooks:
            try:
                res = hook()
                if inspect.isawaitable(res):
                    await res
            except Exception:
                pass

        task = self._tasks.pop(item_id, None)
        if task is not None and not task.done():
            try:
                cur = asyncio.current_task()
            except RuntimeError:
                cur = None
            if task is not cur:
                task.cancel()

        return item.to_dict()

    async def cancel_all(
        self,
        *,
        reason: str = "Остановлено пользователем",
    ) -> list[dict[str, Any]]:
        cancelled: list[dict[str, Any]] = []
        for item_id in list(self._order):
            item = self._items.get(item_id)
            if item and item.status == "running":
                res = await self.cancel(item_id, reason=reason)
                if res is not None:
                    cancelled.append(res)
        return cancelled

    def list_items(self) -> list[dict[str, Any]]:
        return [self._items[i].to_dict() for i in self._order if i in self._items]

    def active_items(self) -> list[dict[str, Any]]:
        return [
            self._items[i].to_dict()
            for i in self._order
            if i in self._items and self._items[i].status == "running"
        ]

    def list_active(self) -> list[dict[str, Any]]:
        return self.active_items()

    def _trim(self) -> None:
        while len(self._order) > self._max_items:
            old_id = self._order.pop()
            self._items.pop(old_id, None)
            self._tasks.pop(old_id, None)
            self._cancel_hooks.pop(old_id, None)


class StudioStateStore:
    """Persists UI form selections and named Voice/Music presets in portable `data/`."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.data_dir / "studio_state.json"
        self.presets_path = self.data_dir / "studio_presets.json"

    def get_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def save_state(self, patch: dict[str, Any]) -> dict[str, Any]:
        current = self.get_state()
        current.update(patch)
        self.state_path.write_text(
            json.dumps(current, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return current

    def list_presets(self, kind: str | None = None) -> list[dict[str, Any]]:
        presets = self._read_presets()
        if kind:
            return [p for p in presets if p.get("kind") == kind]
        return presets

    def save_preset(
        self,
        *,
        name: str,
        kind: Literal["voice", "music"],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        presets = self._read_presets()
        clean_name = name.strip() or "Пресет"
        preset_id = f"{kind}_{uuid.uuid4().hex[:8]}"
        # Replace existing preset with the same kind & name if present
        for existing in presets:
            same_kind = existing.get("kind") == kind
            if same_kind and existing.get("name", "").lower() == clean_name.lower():
                existing["config"] = config
                existing["updated_at"] = time.time()
                self._write_presets(presets)
                return existing

        entry = {
            "id": preset_id,
            "kind": kind,
            "name": clean_name,
            "config": config,
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        presets.insert(0, entry)
        self._write_presets(presets)
        return entry

    def delete_preset(self, preset_id: str) -> bool:
        presets = self._read_presets()
        kept = [p for p in presets if p.get("id") != preset_id]
        if len(kept) == len(presets):
            return False
        self._write_presets(kept)
        return True

    def _read_presets(self) -> list[dict[str, Any]]:
        if not self.presets_path.exists():
            return []
        try:
            data = json.loads(self.presets_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_presets(self, presets: list[dict[str, Any]]) -> None:
        self.presets_path.write_text(
            json.dumps(presets, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
