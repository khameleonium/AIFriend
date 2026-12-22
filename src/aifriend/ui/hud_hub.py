"""WebSocket broadcast hub for the cross-platform AIFriend v2 HUD."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from fastapi import WebSocket

if TYPE_CHECKING:
    from aifriend.audio.voice_loop import VoiceEvent


class HUDHub:
    """Tracks connected HUD WebSocket clients and broadcasts live assistant state."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self.last_event: dict[str, Any] = {
            "state": "IDLE",
            "detail": "Готов к запуску",
            "user_text": None,
            "assistant_text": None,
            "mic_level": 0.0,
        }
        self.history: list[dict[str, Any]] = []
        self.pending_actions: list[dict[str, Any]] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)
        await ws.send_json(
            {
                "type": "snapshot",
                "event": self.last_event,
                "history": self.history,
                "pending_actions": self.pending_actions,
            }
        )

    async def broadcast_json(self, payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def close_all(self) -> None:
        """Close all connected HUD WebSockets so server shutdown never hangs."""
        for ws in list(self._clients):
            try:
                await ws.close(code=1001, reason="AIFriend shutting down")
            except Exception:
                pass
        self._clients.clear()

    async def publish(self, event: VoiceEvent) -> None:
        payload = asdict(event)
        self.last_event = payload
        if event.user_text:
            self.history.append({"role": "user", "text": event.user_text})
        if event.assistant_text:
            is_partial = bool(getattr(event, "assistant_partial", False))
            if (
                self.history
                and self.history[-1].get("role") == "assistant"
                and self.history[-1].get("partial")
            ):
                self.history[-1]["text"] = event.assistant_text
                self.history[-1]["partial"] = is_partial
            else:
                self.history.append(
                    {"role": "assistant", "text": event.assistant_text, "partial": is_partial}
                )
        self.history = self.history[-40:]

        await self.broadcast_json({"type": "event", "event": payload})

    async def publish_rich_message(
        self,
        *,
        role: str = "assistant",
        text: str = "",
        detail: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Publish and persist a rich chat message (audio players, screenshots, digest cards)."""
        entry: dict[str, Any] = {
            "role": role,
            "text": text,
            "partial": False,
            "attachments": list(attachments or []),
        }
        self.history.append(entry)
        self.history = self.history[-40:]
        if detail is not None:
            self.last_event = {
                **self.last_event,
                "state": "IDLE",
                "detail": detail,
                "user_text": None,
                "assistant_text": None,
            }
        await self.broadcast_json(
            {"type": "rich_message", "message": entry, "event": self.last_event}
        )
        return entry
