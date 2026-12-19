"""Zero-relogin, zero-vision-token reader for already-open browser tabs via CDP."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import websockets


@dataclass(frozen=True)
class OpenBrowserTab:
    id: str
    title: str
    url: str
    ws_url: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def list_open_browser_tabs(cdp_port: int = 9222) -> list[OpenBrowserTab]:
    """Query a local Chromium/Chrome/Edge browser running with --remote-debugging-port."""
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(f"http://127.0.0.1:{cdp_port}/json")
            if resp.status_code != 200:
                return []
            raw = resp.json()
    except Exception:
        return []

    tabs: list[OpenBrowserTab] = []
    if not isinstance(raw, list):
        return tabs
    for item in raw:
        if not isinstance(item, dict) or item.get("type") != "page":
            continue
        url = str(item.get("url") or "")
        ws_url = str(item.get("webSocketDebuggerUrl") or "")
        if not url.startswith(("http://", "https://")) or not ws_url:
            continue
        tabs.append(
            OpenBrowserTab(
                id=str(item.get("id") or ""),
                title=str(item.get("title") or url),
                url=url,
                ws_url=ws_url,
            )
        )
    return tabs


def find_matching_open_tab(
    tabs: list[OpenBrowserTab], target_url: str
) -> OpenBrowserTab | None:
    """Match an already-open tab against a configured web chat URL by hostname."""
    from urllib.parse import urlparse

    target_host = (urlparse(target_url).hostname or "").lower().removeprefix("www.")
    if not target_host:
        return None
    for tab in tabs:
        tab_host = (urlparse(tab.url).hostname or "").lower().removeprefix("www.")
        if tab_host == target_host or tab_host.endswith("." + target_host):
            return tab
    return None


async def read_open_tab_text(ws_url: str, *, max_chars: int = 8000) -> str:
    """Read pure DOM text from an already-open browser tab via CDP Runtime.evaluate."""
    js_expr = (
        "(() => {"
        "  const main = document.querySelector('main') || document.body;"
        "  return (main && main.innerText) ? main.innerText : (document.body?.innerText || '');"
        "})()"
    )
    async with websockets.connect(
        ws_url, open_timeout=5, close_timeout=3, max_size=4_000_000
    ) as ws:
        req = {
            "id": 1,
            "method": "Runtime.evaluate",
            "params": {"expression": js_expr, "returnByValue": True},
        }
        await ws.send(json.dumps(req))
        for _ in range(10):
            raw = await ws.recv()
            msg = json.loads(raw)
            if msg.get("id") != 1:
                continue
            val = (msg.get("result") or {}).get("result", {}).get("value", "")
            text = str(val or "").strip()
            return text[:max_chars]
    return ""


_DISCOVER_DIALOGS_JS = (
    "(() => {"
    "  const found = new Set();"
    "  const sels = ["
    "    '[role=\"listitem\"]', '[role=\"row\"]', '[role=\"option\"]',"
    "    '.chatlist-chat', '.ListItem', '[data-testid=\"cell-frame-title\"]',"
    "    '[class*=\"dialog\"]', '[class*=\"chat-item\"]', '[class*=\"peer-title\"]',"
    "    'aside a', 'nav a', '[aria-label]'"
    "  ];"
    "  const skip = /^(поиск|search|настройки|settings|архив|archive|меню|menu|"
    "чаты|chats|все чаты|контакты|звонки|папки)$/i;"
    "  for (const s of sels) {"
    "    document.querySelectorAll(s).forEach(el => {"
    "      if (!el || !el.offsetParent) return;"
    "      const raw = (el.innerText || el.getAttribute('aria-label') || '').trim();"
    "      if (!raw) return;"
    "      const firstLine = raw.split(/\\r?\\n/).map(x => x.trim())"
    "        .find(x => x.length >= 2 && x.length <= 64);"
    "      if (!firstLine || skip.test(firstLine) || /^\\d{1,2}:\\d{2}$/.test(firstLine)) return;"
    "      found.add(firstLine);"
    "    });"
    "  }"
    "  return JSON.stringify([...found].slice(0, 120));"
    "})()"
)


async def discover_dialogs_from_tab(ws_url: str) -> list[str]:
    """Extract visible chat/contact names from an already-open web chat tab via CDP."""
    async with websockets.connect(
        ws_url, open_timeout=5, close_timeout=3, max_size=4_000_000
    ) as ws:
        req = {
            "id": 2,
            "method": "Runtime.evaluate",
            "params": {"expression": _DISCOVER_DIALOGS_JS, "returnByValue": True},
        }
        await ws.send(json.dumps(req))
        for _ in range(10):
            raw = await ws.recv()
            msg = json.loads(raw)
            if msg.get("id") != 2:
                continue
            val = (msg.get("result") or {}).get("result", {}).get("value", "[]")
            try:
                parsed = json.loads(str(val))
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except Exception:
                return []
    return []


def get_cdp_launch_hint(cdp_port: int = 9222) -> dict[str, Any]:
    """Return cross-platform command hint to launch user's normal browser with CDP enabled."""
    if sys.platform.startswith("win"):
        cmd = (
            f'chrome.exe --remote-debugging-port={cdp_port} '
            f'(или msedge.exe --remote-debugging-port={cdp_port})'
        )
    else:
        cmd = f"google-chrome --remote-debugging-port={cdp_port}"
    return {
        "port": cdp_port,
        "command_hint": cmd,
        "explanation": (
            "Запусти свой обычный Chrome/Edge с этим флагом (предварительно закрыв старые окна "
            "браузера) — тогда AIFriend сможет мгновенно читать текст уже открытых вкладок "
            "(MAX, Telegram, WhatsApp и др.) БЕЗ повторной авторизации и БЕЗ скриншотов!"
        ),
    }


def launch_browser_with_cdp(cdp_port: int = 9222) -> dict[str, Any]:
    """Launch user's Chrome/Edge with --remote-debugging-port enabled (Windows + Linux)."""
    exe: str | None = None
    if sys.platform.startswith("win"):
        bases = [
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rels = (
            r"Google\Chrome\Application\chrome.exe",
            r"Microsoft\Edge\Application\msedge.exe",
            r"BraveSoftware\Brave-Browser\Application\brave.exe",
        )
        for base in bases:
            if not base:
                continue
            for rel in rels:
                cand = Path(base) / rel
                if cand.is_file():
                    exe = str(cand)
                    break
            if exe:
                break
    else:
        for cand_name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            found = shutil.which(cand_name)
            if found:
                exe = found
                break

    if not exe:
        raise RuntimeError("Не найден Chrome / Edge / Chromium для запуска с CDP.")

    subprocess.Popen(
        [exe, f"--remote-debugging-port={cdp_port}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {
        "ok": True,
        "browser": Path(exe).name,
        "port": cdp_port,
        "message": (
            f"Запущен {Path(exe).name} с портом CDP {cdp_port}. "
            "Важно: если браузер уже был открыт ранее без этого флага, закрой старые окна "
            "браузера и нажми эту кнопку снова, чтобы порт 9222 активировался."
        ),
    }
