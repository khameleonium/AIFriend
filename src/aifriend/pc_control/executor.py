"""Cross-platform PC Control & MCP tool executor gated by ActionSafetyPolicy."""

from __future__ import annotations

import asyncio
import datetime
import platform
import re
import shutil
from dataclasses import dataclass
from typing import Any, Literal

import psutil

from aifriend.config import Settings
from aifriend.mcp_hub.safety import ActionSafetyPolicy
from aifriend.pc_control.confirmations import PendingAction, PendingActionManager
from aifriend.pc_control.mcp_client import MCPToolHub
from aifriend.platform import get_platform_adapter

ToolExecStatus = Literal["executed", "pending", "blocked", "error"]


@dataclass
class ToolExecOutcome:
    tool_name: str
    status: ToolExecStatus
    text: str
    pending_action: PendingAction | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "status": self.status,
            "text": self.text,
            "pending_action": self.pending_action.to_dict() if self.pending_action else None,
        }


_TOOL_TITLES_RU: dict[str, str] = {
    "pc_system_info": "Состояние ПК",
    "pc_list_windows": "Список открытых окон",
    "pc_clipboard_read": "Чтение буфера обмена",
    "pc_open_url": "Открыть сайт в браузере",
    "pc_launch_app": "Запуск программы",
    "pc_media_control": "Управление звуком и плеером",
    "pc_hotkey": "Горячие клавиши",
    "pc_run_shell": "Команда в терминале",
    "mcp_call": "Внешний MCP-инструмент",
}

_KNOWN_APP_NAMES_RE = (
    r"калькулятор|calculator|calc|блокнот|notepad|проводник|explorer|"
    r"терминал|powershell|cmd|пэинт|paint|диспетчер\s+задач|taskmgr|"
    r"настройки|браузер|chrome|хром|edge|телеграм|telegram|vscode|vs\s*code"
)
_EXPLICIT_LAUNCH_RE = re.compile(
    rf"^\s*(?:пожалуйста[\s,]+)?(?:запусти|открой|включи|вызови|launch|open)\s+"
    rf"(?:программу\s+|приложение\s+)?(?P<app>{_KNOWN_APP_NAMES_RE})\s*[.!?,]*\s*$",
    re.IGNORECASE,
)
_EXPLICIT_URL_RE = re.compile(
    r"^\s*(?:пожалуйста[\s,]+)?(?:открой|запусти|перейди\s+на|open)\s+"
    r"(?:сайт\s+)?(?P<site>ютуб|youtube|гугл|google|яндекс|yandex|гитхаб|github|https?://\S+|\S+\.(?:com|ru|org|net|io))\s*[.!?,]*\s*$",
    re.IGNORECASE,
)
_SITE_ALIASES: dict[str, str] = {
    "ютуб": "https://www.youtube.com",
    "youtube": "https://www.youtube.com",
    "гугл": "https://www.google.com",
    "google": "https://www.google.com",
    "яндекс": "https://ya.ru",
    "yandex": "https://ya.ru",
    "гитхаб": "https://github.com",
    "github": "https://github.com",
}
_EXPLICIT_MEDIA_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?:сделай|ставь|поставь)?\s*(?:погромче|громче|прибавь\s+громкость|увеличь\s+громкость)",
            re.I,
        ),
        "volume_up",
    ),
    (
        re.compile(
            r"(?:сделай|ставь|поставь)?\s*(?:потише|тише|убавь\s+громкость|уменьши\s+громкость)",
            re.I,
        ),
        "volume_down",
    ),
    (re.compile(r"(?:выключи|отключи|убери|включи)\s+звук|\bmute\b", re.I), "mute"),
    (
        re.compile(
            r"^\s*(?:поставь\s+на\s+)?(?:паузу|пауза|плей|продолжи\s+музыку|play\s*pause)\s*[.!]*$",
            re.I,
        ),
        "play_pause",
    ),
    (
        re.compile(r"^\s*(?:следующий\s+трек|следующая\s+песня|next\s+track)\s*[.!]*$", re.I),
        "next_track",
    ),
    (
        re.compile(
            r"^\s*(?:предыдущий\s+трек|предыдущая\s+песня|prev\w*\s+track)\s*[.!]*$", re.I
        ),
        "prev_track",
    ),
)


def detect_explicit_pc_command(text: str) -> tuple[str, dict[str, Any]] | None:
    """Fast deterministic detector for unambiguous direct Russian/English PC commands."""
    clean = (text or "").strip()
    if not clean or len(clean) > 100:
        return None
    m_app = _EXPLICIT_LAUNCH_RE.match(clean)
    if m_app:
        app = m_app.group("app").strip().lower()
        if app == "хром":
            app = "chrome"
        elif app.replace(" ", "") == "vscode":
            app = "vscode"
        return "pc_launch_app", {"app_name": app}

    m_url = _EXPLICIT_URL_RE.match(clean)
    if m_url:
        raw_site = m_url.group("site").strip().rstrip(".,!?")
        url = _SITE_ALIASES.get(raw_site.lower(), raw_site)
        return "pc_open_url", {"url": url}

    for pat, media_act in _EXPLICIT_MEDIA_PATTERNS:
        if pat.search(clean) and len(clean) <= 45:
            return "pc_media_control", {"action": media_act}

    return None


class PCActionExecutor:
    """Executes safe read-only PC tools immediately and queues state-changing ones for approval."""

    def __init__(
        self,
        settings: Settings,
        *,
        confirmations: PendingActionManager,
        mcp_hub: MCPToolHub | None = None,
    ) -> None:
        self.settings = settings
        self.confirmations = confirmations
        self.mcp_hub = mcp_hub or MCPToolHub(settings)
        self.platform = get_platform_adapter()
        self.confirm_actions: bool = settings.mcp.desktop_automation.confirm_destructive_actions

    def _policy(self) -> ActionSafetyPolicy:
        return ActionSafetyPolicy(
            confirm_destructive=self.confirm_actions,
            confirm_sending=self.settings.mcp.browser_chats.confirm_before_sending,
        )

    def get_ollama_tools(self) -> list[dict[str, Any]]:
        """Return compact Ollama native tool definitions for PC control."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "pc_system_info",
                    "description": (
                        "Узнать состояние компьютера: загрузка CPU, память RAM, "
                        "свободное место на диске, ОС и текущее время."
                    ),
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "pc_list_windows",
                    "description": "Показать список открытых окон на рабочем столе.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "pc_clipboard_read",
                    "description": "Прочитать текущий текст из буфера обмена компьютера.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "pc_open_url",
                    "description": "Открыть указанный сайт (URL) в браузере пользователя.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "Полный адрес сайта, например https://youtube.com",
                            }
                        },
                        "required": ["url"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "pc_launch_app",
                    "description": (
                        "Запустить программу на компьютере (например: блокнот, калькулятор, "
                        "проводник, терминал, браузер, telegram, vscode)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "app_name": {
                                "type": "string",
                                "description": "Название программы или исполняемый файл",
                            }
                        },
                        "required": ["app_name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "pc_media_control",
                    "description": "Управлять громкостью и воспроизведением медиа на ПК.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": [
                                    "volume_up",
                                    "volume_down",
                                    "mute",
                                    "play_pause",
                                    "next_track",
                                    "prev_track",
                                ],
                                "description": "Медиа-действие",
                            }
                        },
                        "required": ["action"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "pc_hotkey",
                    "description": (
                        "Нажать сочетание клавиш, например 'win+d', 'alt+tab', 'ctrl+c'."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "keys": {
                                "type": "string",
                                "description": "Клавиши через плюс, например win+d",
                            }
                        },
                        "required": ["keys"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "pc_run_shell",
                    "description": (
                        "Выполнить команду в терминале (PowerShell на Windows, bash на Linux). "
                        "Используй только когда пользователь явно просит выполнить команду."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "Текст команды для терминала",
                            }
                        },
                        "required": ["command"],
                    },
                },
            },
        ]

    def _run_system_info(self) -> str:
        cpu = psutil.cpu_percent(interval=0.15)
        vm = psutil.virtual_memory()
        disk_root = self.settings.resolve_path(self.settings.app.data_dir)
        du = shutil.disk_usage(disk_root)
        now = datetime.datetime.now().strftime("%H:%M, %d.%m.%Y")
        return (
            f"ОС: {platform.system()} {platform.release()} | Время: {now} | "
            f"CPU: {cpu:.0f}% | RAM: {vm.used / (1024**3):.1f} / {vm.total / (1024**3):.1f} ГБ "
            f"({vm.percent:.0f}%) | Диск свободно: {du.free / (1024**3):.1f} ГБ"
        )

    async def _perform(self, tool_name: str, args: dict[str, Any]) -> str:
        name = tool_name.strip().lower()
        if name == "pc_system_info":
            return await asyncio.to_thread(self._run_system_info)
        if name == "pc_list_windows":
            wins = await asyncio.to_thread(self.platform.list_open_windows)
            if not wins:
                return "Открытых видимых окон не обнаружено."
            return "Открытые окна:\n" + "\n".join(f"- {w}" for w in wins[:15])
        if name == "pc_clipboard_read":
            text = await asyncio.to_thread(self.platform.read_clipboard)
            return text or "Буфер обмена пуст."
        if name == "pc_open_url":
            url = str(args.get("url") or "").strip()
            if not url:
                raise ValueError("Не указан адрес сайта (url).")
            return await asyncio.to_thread(self.platform.open_url, url)
        if name == "pc_launch_app":
            app_name = str(args.get("app_name") or args.get("name") or "").strip()
            if not app_name:
                raise ValueError("Не указано название программы (app_name).")
            return await asyncio.to_thread(self.platform.launch_app, app_name)
        if name == "pc_media_control":
            action = str(args.get("action") or "").strip()
            return await asyncio.to_thread(self.platform.media_control, action)
        if name == "pc_hotkey":
            keys = str(args.get("keys") or "").strip()
            return await asyncio.to_thread(self.platform.send_hotkey, keys)
        if name == "pc_run_shell":
            cmd = str(args.get("command") or args.get("cmd") or "").strip()
            if not cmd:
                raise ValueError("Не указана команда (command).")
            return await asyncio.to_thread(self.platform.run_shell, cmd)
        if name == "mcp_call":
            server_id = str(args.get("server_id") or "").strip()
            remote_tool = str(args.get("tool_name") or "").strip()
            remote_args = dict(args.get("arguments") or {})
            return await self.mcp_hub.call_server_tool(server_id, remote_tool, remote_args)
        raise ValueError(f"Неизвестный инструмент управления ПК: {tool_name}")

    async def execute_tool(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        source: str = "assistant",
        bypass_confirmation: bool = False,
    ) -> ToolExecOutcome:
        clean_args = dict(args or {})
        decision = self._policy().evaluate(tool_name, clean_args)

        if decision.risk == "blocked":
            return ToolExecOutcome(
                tool_name=tool_name,
                status="blocked",
                text=f"Действие заблокировано политикой безопасности: {decision.reason}",
            )

        if decision.risk == "confirm" and not bypass_confirmation:
            title_ru = _TOOL_TITLES_RU.get(tool_name, tool_name)
            prompt_ru = decision.confirmation_prompt_ru or f"Разрешить действие «{title_ru}»?"

            async def _deferred() -> str:
                return await self._perform(tool_name, clean_args)

            pending = await self.confirmations.create(
                tool_name=tool_name,
                title_ru=title_ru,
                prompt_ru=prompt_ru,
                args=clean_args,
                risk=decision.risk,
                reason=decision.reason,
                executor=_deferred,
                source=source,
            )
            return ToolExecOutcome(
                tool_name=tool_name,
                status="pending",
                text=prompt_ru,
                pending_action=pending,
            )

        try:
            res_text = await self._perform(tool_name, clean_args)
            return ToolExecOutcome(tool_name=tool_name, status="executed", text=res_text)
        except Exception as exc:
            return ToolExecOutcome(
                tool_name=tool_name,
                status="error",
                text=f"Ошибка инструмента {tool_name}: {exc}",
            )
