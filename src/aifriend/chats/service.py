"""Cross-platform Web Chats (Playwright MCP + Persistent Browser Profile) & OpenJarvis Channels."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from aifriend.chats.browser_cdp import (
    _DISCOVER_DIALOGS_JS,
    build_discover_participants_js,
    discover_dialogs_from_tab,
    discover_participants_from_tab,
    find_matching_open_tab,
    get_cdp_launch_hint,
    launch_browser_with_cdp,
    list_open_browser_tabs,
    parse_discover_payload,
    parse_participants_payload,
    read_open_tab_text,
)
from aifriend.chats.store import WebChatEntry, WebChatRegistry
from aifriend.config import Settings
from aifriend.mcp_hub.channels import (
    configure_telegram_channel,
    configure_whatsapp_baileys_channel,
    get_configured_channels,
)
from aifriend.pc_control.confirmations import PendingAction, PendingActionManager
from aifriend.pc_control.mcp_client import MCPToolHub
from aifriend.platform import get_platform_adapter
from aifriend.portable import configure_portable_env

_SNAPSHOT_ITEM_RE = re.compile(
    r"(?:listitem|row|option|link|button|gridcell)\s+\"([^\"]{2,64})\"",
    re.IGNORECASE,
)
_SNAPSHOT_SKIP_RE = re.compile(
    r"^(?:поиск|search|настройки|settings|архив|archive|меню|menu|чаты|chats|все чаты|"
    r"контакты|contacts|звонки|calls|папки|folders|профиль|profile|войти|вход|далее|"
    r"next|назад|back|закрыть|close|\d{1,2}[:.]\d{2}|\d+|online|в сети|сегодня|вчера)$",
    re.IGNORECASE,
)
_SNAPSHOT_LOGIN_RE = re.compile(
    r"(?:войти по qr|отсканируйте qr|log in by qr|scan qr|вход по номеру|"
    r"введите номер телефона|enter your phone|link with phone|связать устройство)",
    re.IGNORECASE,
)


def extract_dialogs_from_snapshot(snapshot_text: str) -> tuple[list[str], bool]:
    """Fallback dialog extractor from Playwright accessibility-tree snapshots."""
    if not snapshot_text:
        return [], False
    found: list[str] = []
    seen: set[str] = set()
    for m in _SNAPSHOT_ITEM_RE.finditer(snapshot_text):
        raw = m.group(1).strip()
        first = raw.splitlines()[0].strip() if raw else ""
        if not first or len(first) < 2 or len(first) > 64:
            continue
        if _SNAPSHOT_SKIP_RE.match(first) or first.startswith(("http://", "https://")):
            continue
        key = first.lower()
        if key not in seen:
            seen.add(key)
            found.append(first)
        if len(found) >= 120:
            break
    needs_login = len(found) <= 3 and bool(_SNAPSHOT_LOGIN_RE.search(snapshot_text))
    if needs_login:
        return [], True
    return found, False


def _find_chromium_binary() -> str | None:
    """Locate a local Chromium/Chrome/Edge binary for instant persistent-profile login."""
    if sys.platform.startswith("win"):
        program_files = [
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rel_paths = (
            r"Google\Chrome\Application\chrome.exe",
            r"Microsoft\Edge\Application\msedge.exe",
            r"BraveSoftware\Brave-Browser\Application\brave.exe",
            r"Chromium\Application\chrome.exe",
        )
        for base in program_files:
            if not base:
                continue
            for rel in rel_paths:
                cand = Path(base) / rel
                if cand.is_file():
                    return str(cand)
        return shutil.which("chrome") or shutil.which("msedge")

    for name in (
        "google-chrome",
        "chromium",
        "chromium-browser",
        "brave-browser",
        "microsoft-edge",
    ):
        found = shutil.which(name)
        if found:
            return found
    return None


class ChatsService:
    """Manages saved web chats, persistent browser login, Playwright MCP actions & OpenJarvis."""

    def __init__(
        self,
        settings: Settings,
        *,
        mcp_hub: MCPToolHub,
        confirmations: PendingActionManager,
    ) -> None:
        self.settings = settings
        self.paths = configure_portable_env(settings)
        self.data_dir = settings.resolve_path(settings.app.data_dir)
        self.profile_dir = self.paths["browser_profile"]
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self.registry = WebChatRegistry(self.data_dir)
        self.mcp_hub = mcp_hub
        self.confirmations = confirmations
        self.platform = get_platform_adapter()
        self._login_procs: list[subprocess.Popen[bytes]] = []

    def _profile_stats(self) -> dict[str, Any]:
        exists = self.profile_dir.is_dir()
        files = 0
        total_bytes = 0
        if exists:
            stack = [self.profile_dir]
            visited = 0
            while stack and visited < 2000:
                cur = stack.pop()
                try:
                    for e in cur.iterdir():
                        visited += 1
                        if e.is_file():
                            files += 1
                            total_bytes += e.stat().st_size
                        elif e.is_dir() and not e.is_symlink():
                            stack.append(e)
                except OSError:
                    continue
        return {
            "path": str(self.profile_dir),
            "initialized": files > 2,
            "file_count": files,
            "size_mb": round(total_bytes / (1024 * 1024), 2),
        }

    def status_snapshot(self) -> dict[str, Any]:
        mcp_list = self.mcp_hub.status_snapshot()
        pw_srv = next((s for s in mcp_list if s["id"] == "playwright"), None)
        return {
            "web_chats": [c.to_dict() for c in self.registry.list_chats()],
            "browser_profile": self._profile_stats(),
            "chromium_found": bool(_find_chromium_binary()),
            "playwright_mcp": pw_srv or {
                "id": "playwright",
                "enabled": False,
                "command_available": False,
                "running": False,
            },
            "openjarvis_channels": get_configured_channels(self.settings),
            "confirm_before_sending": self.settings.mcp.browser_chats.confirm_before_sending,
        }

    def launch_persistent_browser_login(self, url: str) -> dict[str, Any]:
        """
        Open a standalone browser window pinned to portable `data/browser_profile/`
        so the user signs into Telegram Web / WhatsApp Web / custom web chats once.
        """
        target = url.strip()
        if not target.startswith(("http://", "https://")):
            target = "https://" + target
        self.profile_dir.mkdir(parents=True, exist_ok=True)

        # Prefer local Chrome/Edge/Chromium with dedicated --user-data-dir for instant launch
        chromium = _find_chromium_binary()
        if chromium:
            cmd = [
                chromium,
                f"--user-data-dir={self.profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
                target,
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._login_procs.append(proc)
            return {
                "ok": True,
                "launcher": Path(chromium).name,
                "url": target,
                "profile_dir": str(self.profile_dir),
                "message": (
                    f"Открыт портативный браузер ({Path(chromium).name}) для {target}. "
                    "Войдите в чат один раз — сессия сохранится в папке data/browser_profile/!"
                ),
            }

        # Fallback: npx playwright open --user-data-dir ...
        npx_bin = shutil.which(self.platform.npx_executable)
        if npx_bin:
            cmd = [
                npx_bin,
                "-y",
                "playwright",
                "open",
                "--user-data-dir",
                str(self.profile_dir),
                target,
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._login_procs.append(proc)
            return {
                "ok": True,
                "launcher": "playwright",
                "url": target,
                "profile_dir": str(self.profile_dir),
                "message": (
                    f"Запущен Playwright-браузер для {target}. "
                    "Войдите в аккаунт — профиль сохранится автоматически."
                ),
            }

        raise RuntimeError(
            "Не найден ни локальный Chrome/Edge/Chromium, ни npx/Playwright. "
            "Установите Chrome/Chromium или Node.js LTS."
        )

    def close_login_browsers(self) -> int:
        """Close any standalone persistent-profile login browsers & stale headless holders."""
        from aifriend.pc_control.mcp_client import terminate_process_tree

        closed = 0
        for proc in list(self._login_procs):
            if proc.poll() is None:
                terminate_process_tree(proc.pid)
                closed += 1
        self._login_procs.clear()
        closed += self.release_stale_profile_holders(headless_only=False)
        return closed

    def release_stale_profile_holders(self, *, headless_only: bool = True) -> int:
        """
        Terminate orphaned browser processes still holding our portable
        ``data/browser_profile`` lock (NEVER touches the user's normal browser!).
        """
        from aifriend.pc_control.mcp_client import terminate_process_tree

        prof_str = str(self.profile_dir.resolve()).lower()
        killed = 0
        if sys.platform.startswith("win"):
            ps_script = (
                "Get-CimInstance Win32_Process | "
                "Where-Object { $_.Name -match '^(chrome|msedge|chromium|brave|node)' "
                "  -and $_.CommandLine -and $_.CommandLine.ToLower().Contains($env:AIF_PROF) } | "
                "Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress"
            )
            env = os.environ.copy()
            env["AIF_PROF"] = prof_str
            try:
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_script],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=6,
                    check=False,
                )
                raw = (res.stdout or "").strip()
                if raw:
                    items = json.loads(raw)
                    if isinstance(items, dict):
                        items = [items]
                    for item in items:
                        cmd = str(item.get("CommandLine") or "").lower()
                        pid = int(item.get("ProcessId") or 0)
                        if not pid or pid == os.getpid():
                            continue
                        if headless_only and "--headless" not in cmd and "playwright" not in cmd:
                            continue
                        terminate_process_tree(pid)
                        killed += 1
            except Exception:
                pass
        else:
            try:
                res = subprocess.run(
                    ["pgrep", "-af", str(self.profile_dir)],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                for line in (res.stdout or "").splitlines():
                    parts = line.strip().split(None, 1)
                    if len(parts) < 2:
                        continue
                    pid = int(parts[0])
                    cmd = parts[1].lower()
                    if pid == os.getpid():
                        continue
                    if headless_only and "--headless" not in cmd and "playwright" not in cmd:
                        continue
                    terminate_process_tree(pid)
                    killed += 1
            except Exception:
                pass

        for lock_name in ("SingletonLock", "SingletonCookie", "SingletonSocket", "lockfile"):
            lp = self.profile_dir / lock_name
            if lp.exists():
                try:
                    lp.unlink()
                except OSError:
                    pass
        return killed

    async def _call_playwright(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Call Playwright MCP, auto-recovering once if a stale Chromium locked browser_profile."""
        res = await self.mcp_hub.call_server_tool("playwright", tool_name, arguments)
        if "Browser is already in use" in res or "already in use for" in res:
            await self.mcp_hub.close_server("playwright")
            await asyncio.to_thread(self.release_stale_profile_holders, headless_only=False)
            await asyncio.sleep(0.8)
            res = await self.mcp_hub.call_server_tool("playwright", tool_name, arguments)
        return res

    async def read_web_chat_via_mcp(
        self,
        chat: WebChatEntry,
        *,
        summarize: bool = True,
    ) -> dict[str, Any]:
        """
        Read a web chat cleanly as pure text (0 vision tokens!).
        Priority 1: Already-open browser tab via CDP (127.0.0.1:9222) — zero re-login!
        Priority 2: Portable Playwright MCP profile (`data/browser_profile/`).
        """
        source_mode = "playwright_mcp"
        trimmed = ""

        # Priority 1: Check already-open tabs via Chrome DevTools Protocol (no re-auth needed!)
        open_tabs = await list_open_browser_tabs()
        matched_tab = find_matching_open_tab(open_tabs, chat.url)
        if matched_tab is not None:
            try:
                tab_text = await read_open_tab_text(matched_tab.ws_url, max_chars=8000)
                if tab_text.strip():
                    trimmed = f"[Открытая вкладка: {matched_tab.title}]\n{tab_text}"
                    source_mode = "browser_cdp"
            except Exception:
                trimmed = ""

        # Priority 2: Fallback to isolated portable Playwright MCP profile
        if not trimmed:
            await self._call_playwright("browser_navigate", {"url": chat.url})
            await asyncio.sleep(2.5)
            # Extract clean visible page text instead of raw accessibility YAML boilerplate
            eval_txt = await self._call_playwright(
                "browser_evaluate",
                {
                    "function": (
                        "() => (document.body ? (document.body.innerText || '') : '')"
                        ".slice(0, 8000)"
                    )
                },
            )
            cleaned_eval = ""
            if eval_txt and "### Result" in eval_txt:
                after = eval_txt.split("### Result", 1)[1]
                after = after.split("### Ran Playwright", 1)[0].strip()
                try:
                    decoded = json.loads(after)
                    if isinstance(decoded, str):
                        cleaned_eval = decoded.strip()
                except Exception:
                    cleaned_eval = after.strip()
            if len(cleaned_eval) >= 40:
                trimmed = cleaned_eval[:8000]
            else:
                raw_snapshot = await self._call_playwright("browser_snapshot", {})
                trimmed = raw_snapshot[:8000]

        summary = ""
        if summarize and trimmed.strip():
            summary = await self._summarize_chat_snapshot(chat.name, trimmed)
        return {
            "ok": True,
            "source": source_mode,
            "chat": chat.to_dict(),
            "snapshot_preview": trimmed[:2500],
            "summary": summary or trimmed[:1000],
        }

    async def inspect_cdp_status(self) -> dict[str, Any]:
        tabs = await list_open_browser_tabs()
        return {
            "connected": len(tabs) > 0,
            "tabs_count": len(tabs),
            "tabs": [t.to_dict() for t in tabs[:20]],
            "hint": get_cdp_launch_hint(),
        }

    def launch_cdp_browser(self) -> dict[str, Any]:
        return launch_browser_with_cdp()

    def _dialogs_cache_path(self) -> Path:
        return self.data_dir / "discovered_dialogs.json"

    def get_cached_dialogs(self, chat_id: str | None = None) -> dict[str, list[str]]:
        p = self._dialogs_cache_path()
        data: dict[str, list[str]] = {}
        if p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    data = {
                        str(k): [str(x) for x in v if str(x).strip()]
                        for k, v in raw.items()
                        if isinstance(v, list)
                    }
            except Exception:
                pass
        if chat_id:
            return {chat_id: data.get(chat_id, [])}
        return data

    def _save_cached_dialogs(self, chat_id: str, dialogs: list[str]) -> None:
        all_cached = self.get_cached_dialogs()
        all_cached[chat_id] = list(dict.fromkeys(dialogs))[:1000]
        self._dialogs_cache_path().write_text(
            json.dumps(all_cached, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    async def discover_chat_dialogs(self, chat_ids: list[str]) -> dict[str, Any]:
        """
        Scan the user's open browser (CDP 9222) or portable Playwright MCP profile
        to list all real dialog/contact names grouped by messenger with clear diagnostics.
        """
        open_tabs = await list_open_browser_tabs()
        discovered: list[dict[str, str]] = []
        messengers: list[dict[str, Any]] = []
        sources: dict[str, str] = {}

        for cid in chat_ids:
            entry = self.registry.get(cid)
            if not entry:
                continue
            names: list[str] = []
            src = "none"
            status = "empty"
            msg_text = ""
            needs_login = False

            # Priority 1: Already-open browser tab (CDP 9222 — zero re-login!)
            tab = find_matching_open_tab(open_tabs, entry.url)
            if tab is not None:
                try:
                    payload = await discover_dialogs_from_tab(tab.ws_url)
                    names = list(payload.get("dialogs") or [])
                    needs_login = bool(payload.get("needs_login"))
                    if names:
                        src = "browser_cdp"
                        status = "ok"
                        msg_text = f"Считано из открытой вкладки браузера ({len(names)})."
                    elif needs_login:
                        src = "browser_cdp"
                        status = "needs_login"
                        msg_text = "В открытой вкладке браузера требуется вход (QR / логин)."
                except Exception as exc:
                    msg_text = f"CDP: {exc}"

            # Priority 2: Portable Playwright MCP profile
            if not names and not needs_login:
                try:
                    await self._call_playwright("browser_navigate", {"url": entry.url})
                    for attempt in range(3):
                        await asyncio.sleep(2.0)
                        eval_res = await self._call_playwright(
                            "browser_evaluate",
                            {"function": f"async () => await {_DISCOVER_DIALOGS_JS}"},
                        )
                        payload = parse_discover_payload(eval_res)
                        names = list(payload.get("dialogs") or [])
                        needs_login = bool(payload.get("needs_login"))
                        if names or needs_login:
                            break
                        if attempt == 2:
                            # Fallback to accessibility snapshot if DOM selectors missed SPA items
                            snap = await self._call_playwright("browser_snapshot", {})
                            snap_names, snap_login = extract_dialogs_from_snapshot(snap)
                            if snap_names:
                                names = snap_names
                            elif snap_login:
                                needs_login = True

                    if names:
                        src = "playwright_mcp"
                        status = "ok"
                        msg_text = f"Считано через профиль Playwright ({len(names)})."
                    elif needs_login:
                        src = "playwright_mcp"
                        status = "needs_login"
                        msg_text = (
                            "Открыта страница входа (QR / телефон). Нажми «🔑 Войти» "
                            "или подключи свой уже открытый браузер через CDP 9222."
                        )
                    else:
                        status = "empty"
                        msg_text = (
                            "Диалоги на странице не найдены — проверь, что в этом "
                            "мессенджере выполнен вход и список чатов загрузился."
                        )
                except Exception as exc:
                    status = "error"
                    msg_text = f"Не удалось просканировать через Playwright: {exc}"

            if names:
                self._save_cached_dialogs(cid, names)
            else:
                cached = self.get_cached_dialogs(cid).get(cid, [])
                if cached:
                    names = cached
                    src = "cache"
                    status = "ok"
                    msg_text = f"Показан сохранённый список ({len(names)})."

            sources[cid] = src
            messengers.append(
                {
                    "chat_id": cid,
                    "chat_name": entry.name,
                    "url": entry.url,
                    "source": src,
                    "status": status,
                    "message": msg_text,
                    "dialogs": names,
                }
            )
            for n in names:
                discovered.append({"chat_id": cid, "chat_name": entry.name, "title": n})

        return {
            "ok": True,
            "dialogs": discovered,
            "messengers": messengers,
            "sources": sources,
            "count": len(discovered),
            "cdp_connected": bool(open_tabs),
        }

    def _participants_cache_path(self) -> Path:
        data_dir = self.settings.resolve_path(self.settings.app.data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir / "discovered_participants.json"

    def get_cached_participants(
        self, chat_id: str | None = None, dialog_name: str | None = None
    ) -> dict[str, list[str]]:
        p = self._participants_cache_path()
        data: dict[str, list[str]] = {}
        if p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    data = {
                        str(k): [str(x) for x in v if str(x).strip()]
                        for k, v in raw.items()
                        if isinstance(v, list)
                    }
            except Exception:
                pass
        if chat_id and dialog_name:
            key = f"{chat_id}::{dialog_name.strip().lower()}"
            return {key: data.get(key, [])}
        return data

    def _save_cached_participants(
        self, chat_id: str, dialog_name: str, participants: list[str]
    ) -> None:
        all_cached = self.get_cached_participants()
        key = f"{chat_id}::{dialog_name.strip().lower()}"
        all_cached[key] = list(dict.fromkeys(participants))[:400]
        self._participants_cache_path().write_text(
            json.dumps(all_cached, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    async def discover_dialog_participants(
        self,
        chat_id: str,
        dialog_name: str,
        *,
        time_window: str = "today",
        since_ts: float = 0.0,
        date_from: str = "",
        date_to: str = "",
    ) -> dict[str, Any]:
        """
        Open a specific group chat (e.g. 'Школьный чат' or 'Defold Chat') inside ``chat_id``
        via CDP 9222 or silent Playwright MCP and extract participants + time-filtered messages.
        """
        entry = self.registry.get(chat_id)
        if not entry:
            raise ValueError(f"Мессенджер «{chat_id}» не найден.")
        clean_dialog = (dialog_name or "").strip()
        open_tabs = await list_open_browser_tabs()
        participants: list[str] = []
        messages_excerpt = ""
        opened_dialog = clean_dialog
        collected_count = 0
        total_seen_count = 0
        latest_msg_date = ""
        found_any = False
        src = "none"
        status = "empty"
        msg_text = ""

        # Priority 1: Already-open browser tab (CDP 9222)
        tab = find_matching_open_tab(open_tabs, entry.url)
        if tab is not None:
            try:
                payload = await discover_participants_from_tab(
                    tab.ws_url,
                    clean_dialog,
                    time_window=time_window,
                    since_ts=since_ts,
                    date_from=date_from,
                    date_to=date_to,
                )
                found_dlg = bool(payload.get("found_dialog", True)) or not clean_dialog
                if found_dlg:
                    found_any = True
                    participants = list(payload.get("participants") or [])
                    messages_excerpt = str(payload.get("messages_excerpt") or "")
                    opened_dialog = str(payload.get("opened_dialog") or clean_dialog)
                    collected_count = int(payload.get("collected_count") or 0)
                    total_seen_count = int(payload.get("total_seen_count") or 0)
                    latest_msg_date = str(payload.get("latest_msg_date") or "")
                    if participants or messages_excerpt or total_seen_count > 0:
                        src = "browser_cdp"
                        status = "ok"
                        msg_text = f"Считано из открытой вкладки ({len(participants)} участников)."
            except Exception as exc:
                msg_text = f"CDP: {exc}"

        # Priority 2: Portable Playwright MCP profile (headless by default)
        if not found_any:
            try:
                nav_res = await self._call_playwright("browser_navigate", {"url": entry.url})
                if "Browser is already in use" in nav_res:
                    raise RuntimeError(
                        "Профиль data/browser_profile занят открытым окном браузера входа — "
                        "закрой окно входа и повтори попытку."
                    )
                js_expr = build_discover_participants_js(
                    clean_dialog,
                    time_window=time_window,
                    since_ts=since_ts,
                    date_from=date_from,
                    date_to=date_to,
                )
                found_dlg = False
                for _attempt in range(3):
                    await asyncio.sleep(2.2)
                    eval_res = await self._call_playwright(
                        "browser_evaluate",
                        {"function": f"async () => await {js_expr}"},
                    )
                    payload = parse_participants_payload(eval_res)
                    found_dlg = bool(payload.get("found_dialog", True)) or not clean_dialog
                    if found_dlg:
                        participants = list(payload.get("participants") or [])
                        messages_excerpt = str(payload.get("messages_excerpt") or "")
                        opened_dialog = str(payload.get("opened_dialog") or clean_dialog)
                        collected_count = int(payload.get("collected_count") or 0)
                        total_seen_count = int(payload.get("total_seen_count") or 0)
                        latest_msg_date = str(payload.get("latest_msg_date") or "")
                        if messages_excerpt or participants or total_seen_count > 0:
                            break
                if found_dlg and (participants or messages_excerpt or total_seen_count > 0):
                    src = "playwright_mcp"
                    status = "ok"
                    msg_text = (
                        f"Считано через Playwright ({len(participants)} участников, "
                        f"за период: {collected_count} сообщ.)."
                    )
                else:
                    status = "empty"
                    msg_text = (
                        f"Чат «{clean_dialog}» не найден в «{entry.name}» — проверь вход "
                        "или точное название чата."
                    )
            except Exception as exc:
                status = "error"
                msg_text = f"Ошибка Playwright: {exc}"

        if participants:
            self._save_cached_participants(chat_id, clean_dialog, participants)
        else:
            key = f"{chat_id}::{clean_dialog.lower()}"
            cached = self.get_cached_participants(chat_id, clean_dialog).get(key, [])
            if cached:
                participants = cached
                src = "cache"
                status = "ok"
                msg_text = f"Показан сохранённый список ({len(participants)} участников)."

        return {
            "ok": True,
            "chat_id": chat_id,
            "chat_name": entry.name,
            "dialog_name": opened_dialog or clean_dialog,
            "participants": participants,
            "messages_excerpt": messages_excerpt,
            "collected_count": collected_count,
            "total_seen_count": total_seen_count,
            "latest_msg_date": latest_msg_date,
            "time_window": time_window,
            "source": src,
            "status": status,
            "message": msg_text,
            "count": len(participants),
        }

    async def _summarize_chat_snapshot(self, chat_name: str, snapshot_text: str) -> str:
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(
                    f"{self.settings.ollama.base_url.rstrip('/')}/api/chat",
                    json={
                        "model": self.settings.ollama.default_model,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Ты помощник, который читает accessibility-снимок веб-чата. "
                                    "Кратко на русском (2–4 предложения) перечисли, вошёл ли "
                                    "пользователь в аккаунт (или требуется QR/вход), и какие "
                                    "последние диалоги/сообщения видны. Без markdown."
                                ),
                            },
                            {
                                "role": "user",
                                "content": f"Веб-чат «{chat_name}»:\n{snapshot_text[:5000]}",
                            },
                        ],
                        "think": False,
                        "stream": False,
                        "options": {"temperature": 0.3, "num_predict": 240},
                    },
                )
                if resp.status_code == 200:
                    return str(resp.json().get("message", {}).get("content", "")).strip()
        except Exception:
            pass
        return ""

    async def queue_send_web_chat_message(
        self,
        *,
        chat: WebChatEntry,
        recipient: str,
        text: str,
        source: str = "chats_ui",
    ) -> PendingAction:
        """
        ALWAYS gate outgoing web chat messages through PendingActionManager
        so nothing is ever sent without explicit user approval in HUD or by voice.
        """
        clean_recipient = recipient.strip() or "текущий диалог"
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Текст сообщения не может быть пустым.")

        async def _execute_send() -> str:
            await self.mcp_hub.call_server_tool("playwright", "browser_navigate", {"url": chat.url})
            await asyncio.sleep(2.5)
            # Use browser_evaluate to locate active composer / search cleanly across web chats
            js_payload = json.dumps(
                {"recipient": recipient.strip(), "text": clean_text}, ensure_ascii=False
            )
            eval_script = (
                "() => {"
                f"const cfg = {js_payload};"
                "const boxes = [...document.querySelectorAll("
                "'div[contenteditable=\"true\"], textarea, input[type=\"text\"]'"
                ")].filter(el => el.offsetParent !== null);"
                "if (!boxes.length) return 'Поле ввода не найдено (возможно нужно войти в чат).';"
                "const target = boxes[boxes.length - 1];"
                "target.focus();"
                "if (target.tagName === 'TEXTAREA' || target.tagName === 'INPUT') {"
                "  target.value = cfg.text;"
                "  target.dispatchEvent(new Event('input', {bubbles: true}));"
                "} else {"
                "  document.execCommand('insertText', false, cfg.text);"
                "}"
                "return 'Текст вставлен в поле ввода чата.';"
                "}"
            )
            res = await self.mcp_hub.call_server_tool(
                "playwright", "browser_evaluate", {"function": eval_script}
            )
            await self.mcp_hub.call_server_tool("playwright", "browser_press_key", {"key": "Enter"})
            return (
                f"Сообщение в «{chat.name}» ({clean_recipient}) отправлено через Playwright MCP. "
                f"{res}"
            )

        return await self.confirmations.create(
            tool_name="channel_send",
            title_ru=f"Отправка сообщения ({chat.name})",
            prompt_ru=(
                f"Отправить сообщение в «{chat.name}» для «{clean_recipient}»: "
                f"«{clean_text[:120]}»? Подтверди голосом или нажми Разрешить."
            ),
            args={
                "chat_id": chat.id,
                "chat_name": chat.name,
                "target": clean_recipient,
                "text": clean_text,
            },
            risk="confirm",
            reason="Outgoing chat message always requires explicit user confirmation.",
            executor=_execute_send,
            source=source,
        )

    def setup_openjarvis_telegram(
        self, *, bot_token: str, allowed_chat_ids: list[str] | None = None
    ) -> dict[str, Any]:
        token = bot_token.strip()
        if not token or ":" not in token:
            raise ValueError("Некорректный токен Telegram-бота (ожидается формат 123456:ABC-...).")
        path = configure_telegram_channel(
            self.settings,
            bot_token=token,
            allowed_chat_ids=allowed_chat_ids,
        )
        return {
            "ok": True,
            "channel": "telegram",
            "config_path": str(path),
            "message": (
                f"Канал OpenJarvis Telegram сохранён в портативный {path.name} "
                "(в .gitignore, не попадёт в Git)."
            ),
        }

    def setup_openjarvis_whatsapp(self) -> dict[str, Any]:
        path = configure_whatsapp_baileys_channel(self.settings)
        return {
            "ok": True,
            "channel": "whatsapp_baileys",
            "config_path": str(path),
            "message": f"Канал OpenJarvis WhatsApp Baileys включён в {path.name}.",
        }
