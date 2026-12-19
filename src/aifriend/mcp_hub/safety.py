"""Safety policy for PC automation, shell commands, and outgoing chat messages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

ActionRiskLevel = Literal["safe", "confirm", "blocked"]

_BLOCKED_SHELL_PATTERNS = (
    re.compile(r"\brm\s+-rf\s+/(?:\s|$)", re.IGNORECASE),
    re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\bshutdown\b|\breboot\b", re.IGNORECASE),
    re.compile(r"\bRemove-Item\b.*-Recurse.*-Force.*[A-Z]:\\", re.IGNORECASE),
)

_CONFIRM_TOOLS = frozenset(
    {
        "channel_send",
        "shell_exec",
        "pc_run_shell",
        "pc_launch_app",
        "pc_open_url",
        "pc_media_control",
        "pc_hotkey",
        "file_write",
        "apply_patch",
        "git_commit",
        "windows_click",
        "windows_type",
        "windows_powershell",
        "browser_click",
        "browser_type",
        "browser_press_key",
    }
)


@dataclass(frozen=True)
class SafetyDecision:
    risk: ActionRiskLevel
    reason: str
    confirmation_prompt_ru: str = ""


class ActionSafetyPolicy:
    """Evaluates whether an agent tool call is safe, needs user confirmation, or is blocked."""

    def __init__(
        self,
        *,
        confirm_destructive: bool = True,
        confirm_sending: bool = True,
    ) -> None:
        self.confirm_destructive = confirm_destructive
        self.confirm_sending = confirm_sending

    def evaluate(self, tool_name: str, params: dict[str, Any] | None = None) -> SafetyDecision:
        name = tool_name.strip().lower()
        args = params or {}

        if name in {"shell_exec", "pc_run_shell", "windows_powershell", "powershell-tool"}:
            cmd = str(args.get("command") or args.get("cmd") or "")
            for pat in _BLOCKED_SHELL_PATTERNS:
                if pat.search(cmd):
                    return SafetyDecision(
                        risk="blocked",
                        reason=f"Dangerous shell command blocked: {cmd[:80]}",
                    )
            if self.confirm_destructive:
                return SafetyDecision(
                    risk="confirm",
                    reason="Shell execution requires confirmation.",
                    confirmation_prompt_ru=(
                        f"Выполнить команду: «{cmd[:100]}»? Подтверди голосом или в HUD."
                    ),
                )

        if name == "pc_launch_app" and self.confirm_destructive:
            app_name = str(args.get("app_name") or args.get("name") or "приложение")
            return SafetyDecision(
                risk="confirm",
                reason=f"Launching application '{app_name}'.",
                confirmation_prompt_ru=(
                    f"Запустить приложение «{app_name}»? Подтверди голосом или нажми Разрешить."
                ),
            )

        if name == "pc_open_url" and self.confirm_destructive:
            url = str(args.get("url") or "")
            return SafetyDecision(
                risk="confirm",
                reason=f"Opening URL '{url}'.",
                confirmation_prompt_ru=(
                    f"Открыть сайт «{url[:90]}» в браузере? Подтверди голосом или в HUD."
                ),
            )

        if name == "pc_media_control" and self.confirm_destructive:
            act = str(args.get("action") or "")
            return SafetyDecision(
                risk="confirm",
                reason=f"Media/volume action '{act}'.",
                confirmation_prompt_ru=(
                    f"Выполнить управление звуком/плеером ({act})? Подтверди в HUD или голосом."
                ),
            )

        if name == "pc_hotkey" and self.confirm_destructive:
            keys = str(args.get("keys") or "")
            return SafetyDecision(
                risk="confirm",
                reason=f"Sending hotkey '{keys}'.",
                confirmation_prompt_ru=(
                    f"Нажать сочетание клавиш «{keys}»? Подтверди голосом или в HUD."
                ),
            )

        if name.startswith("mcp_") and self.confirm_destructive:
            return SafetyDecision(
                risk="confirm",
                reason=f"External MCP tool '{name}' modifies desktop/browser state.",
                confirmation_prompt_ru=(
                    f"Выполнить внешнее MCP-действие «{name}»? Подтверди голосом или в HUD."
                ),
            )

        if name == "channel_send" or ("send" in name and ("chat" in name or "message" in name)):
            if self.confirm_sending:
                target = str(args.get("target") or args.get("recipient") or "чат")
                text = str(args.get("text") or args.get("message") or "")
                return SafetyDecision(
                    risk="confirm",
                    reason="Outgoing chat message requires confirmation.",
                    confirmation_prompt_ru=(
                        f"Отправить сообщение в {target}: «{text[:100]}»? Подтверди отправку."
                    ),
                )

        if self.confirm_destructive and name in _CONFIRM_TOOLS:
            return SafetyDecision(
                risk="confirm",
                reason=f"Tool '{name}' modifies external state.",
                confirmation_prompt_ru=f"Разрешить действие «{name}»?",
            )

        return SafetyDecision(risk="safe", reason="Read-only or non-destructive tool.")
