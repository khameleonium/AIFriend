"""Portable persistent registry for user's arbitrary Web Chats (Telegram, WhatsApp, custom URLs)."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class WebChatEntry:
    id: str
    name: str
    url: str
    kind: str = "custom"  # telegram | whatsapp | vk | discord | custom
    notes: str = ""
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_WEB_CHATS: tuple[dict[str, str], ...] = (
    {
        "id": "telegram_web",
        "name": "Telegram Web",
        "url": "https://web.telegram.org/a/",
        "kind": "telegram",
        "notes": "Личные чаты и каналы Telegram в постоянном браузерном профиле.",
    },
    {
        "id": "whatsapp_web",
        "name": "WhatsApp Web",
        "url": "https://web.whatsapp.com/",
        "kind": "whatsapp",
        "notes": "Чаты WhatsApp (один раз отсканируйте QR-код в портативном браузере).",
    },
    {
        "id": "max_web",
        "name": "MAX (web.max.ru)",
        "url": "https://web.max.ru",
        "kind": "max",
        "notes": "Мессенджер MAX в постоянном браузерном профиле.",
    },
    {
        "id": "vk_messenger",
        "name": "VK Мессенджер",
        "url": "https://web.vk.me/",
        "kind": "vk",
        "notes": "Сообщения ВКонтакте.",
    },
    {
        "id": "discord_web",
        "name": "Discord Web",
        "url": "https://discord.com/app",
        "kind": "discord",
        "notes": "Серверы и личные сообщения Discord.",
    },
)


def _normalize_url(raw_url: str) -> str:
    clean = raw_url.strip()
    if not clean:
        raise ValueError("Укажите URL веб-чата, например https://web.telegram.org/a/")
    if not clean.startswith(("http://", "https://")):
        clean = "https://" + clean
    return clean


def _infer_kind(url: str, name: str) -> str:
    low = f"{url} {name}".lower()
    if "telegram" in low or "t.me" in low:
        return "telegram"
    if "whatsapp" in low:
        return "whatsapp"
    if "web.max.ru" in low or "max.ru" in low:
        return "max"
    if "vk.com" in low or "vk.me" in low:
        return "vk"
    if "discord" in low:
        return "discord"
    return "custom"


class WebChatRegistry:
    """Stores configured web chat bookmarks in portable `data/web_chats.json`."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = self.data_dir / "web_chats.json"
        if not self.store_path.exists():
            now = time.time()
            seed = [
                WebChatEntry(
                    id=item["id"],
                    name=item["name"],
                    url=item["url"],
                    kind=item["kind"],
                    notes=item["notes"],
                    created_at=now,
                ).to_dict()
                for item in DEFAULT_WEB_CHATS
            ]
            self._write(seed)
        else:
            # Ensure newly added built-in defaults (e.g. MAX web.max.ru) are present once
            existing = self._read()
            existing_ids = {str(x.get("id") or "") for x in existing}
            if "max_web" not in existing_ids and not any(
                "web.max.ru" in str(x.get("url") or "").lower() for x in existing
            ):
                max_seed = next(d for d in DEFAULT_WEB_CHATS if d["id"] == "max_web")
                existing.append(
                    WebChatEntry(
                        id=max_seed["id"],
                        name=max_seed["name"],
                        url=max_seed["url"],
                        kind=max_seed["kind"],
                        notes=max_seed["notes"],
                        created_at=time.time(),
                    ).to_dict()
                )
                self._write(existing)

    def _read(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [x for x in raw if isinstance(x, dict)]
        except Exception:
            pass
        return []

    def _write(self, items: list[dict[str, Any]]) -> None:
        self.store_path.write_text(
            json.dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_chats(self) -> list[WebChatEntry]:
        return [
            WebChatEntry(
                id=str(it.get("id") or ""),
                name=str(it.get("name") or ""),
                url=str(it.get("url") or ""),
                kind=str(it.get("kind") or "custom"),
                notes=str(it.get("notes") or ""),
                created_at=float(it.get("created_at") or 0.0),
            )
            for it in self._read()
            if it.get("id") and it.get("url")
        ]

    def get(self, chat_id: str) -> WebChatEntry | None:
        for ch in self.list_chats():
            if ch.id == chat_id:
                return ch
        return None

    def find_by_query(self, query: str) -> WebChatEntry | None:
        q = (query or "").strip().lower()
        if not q:
            return None
        chats = self.list_chats()
        for ch in chats:
            if ch.id.lower() == q or ch.name.lower() == q or ch.kind.lower() == q:
                return ch
        for ch in chats:
            if q in ch.name.lower() or q in ch.url.lower() or q in ch.kind.lower():
                return ch
        # Russian aliases
        ru_map = {
            "телеграм": "telegram",
            "телега": "telegram",
            "тг": "telegram",
            "ватсап": "whatsapp",
            "вотсап": "whatsapp",
            "макс": "max",
            "max": "max",
            "вк": "vk",
            "вконтакте": "vk",
            "дискорд": "discord",
        }
        for ru_kw, kind_key in ru_map.items():
            if ru_kw in q:
                for ch in chats:
                    if ch.kind == kind_key:
                        return ch
        return None

    def add(self, *, name: str, url: str, notes: str = "") -> WebChatEntry:
        clean_url = _normalize_url(url)
        clean_name = name.strip() or clean_url.replace("https://", "").replace("http://", "")[:32]
        entry = WebChatEntry(
            id=f"chat_{uuid.uuid4().hex[:8]}",
            name=clean_name,
            url=clean_url,
            kind=_infer_kind(clean_url, clean_name),
            notes=notes.strip(),
            created_at=time.time(),
        )
        items = self._read()
        items.append(entry.to_dict())
        self._write(items)
        return entry

    def delete(self, chat_id: str) -> bool:
        items = self._read()
        kept = [it for it in items if it.get("id") != chat_id]
        if len(kept) == len(items):
            return False
        self._write(kept)
        return True
