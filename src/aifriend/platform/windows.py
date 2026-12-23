"""Windows-specific platform adapter (strictly isolated OS operations)."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from aifriend.platform.base import PlatformAdapter

_WIN_APP_ALIASES: dict[str, tuple[str, list[str]]] = {
    "блокнот": ("Блокнот", ["notepad.exe"]),
    "notepad": ("Блокнот", ["notepad.exe"]),
    "калькулятор": ("Калькулятор", ["calc.exe"]),
    "calculator": ("Калькулятор", ["calc.exe"]),
    "calc": ("Калькулятор", ["calc.exe"]),
    "проводник": ("Проводник", ["explorer.exe"]),
    "explorer": ("Проводник", ["explorer.exe"]),
    "терминал": ("PowerShell", ["powershell.exe"]),
    "powershell": ("PowerShell", ["powershell.exe"]),
    "cmd": ("Командная строка", ["cmd.exe"]),
    "paint": ("Paint", ["mspaint.exe"]),
    "пэинт": ("Paint", ["mspaint.exe"]),
    "диспетчер задач": ("Диспетчер задач", ["taskmgr.exe"]),
    "taskmgr": ("Диспетчер задач", ["taskmgr.exe"]),
    "настройки": ("Параметры Windows", ["cmd.exe", "/c", "start", "", "ms-settings:"]),
    "settings": ("Параметры Windows", ["cmd.exe", "/c", "start", "", "ms-settings:"]),
    "браузер": ("Браузер", ["cmd.exe", "/c", "start", "", "https://www.google.com"]),
    "browser": ("Браузер", ["cmd.exe", "/c", "start", "", "https://www.google.com"]),
    "chrome": ("Google Chrome", ["cmd.exe", "/c", "start", "", "chrome"]),
    "edge": ("Microsoft Edge", ["cmd.exe", "/c", "start", "", "msedge"]),
    "telegram": ("Telegram", ["cmd.exe", "/c", "start", "", "tg://"]),
    "телеграм": ("Telegram", ["cmd.exe", "/c", "start", "", "tg://"]),
    "vscode": ("VS Code", ["cmd.exe", "/c", "start", "", "code"]),
}

# Virtual-Key codes for media & common hotkeys on Windows
_VK_MAP: dict[str, int] = {
    "volume_mute": 0xAD,
    "mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
    "next_track": 0xB0,
    "prev_track": 0xB1,
    "play_pause": 0xB3,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "meta": 0x5B,
    "tab": 0x09,
    "enter": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "backspace": 0x08,
    "delete": 0x2E,
    "del": 0x2E,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "f4": 0x73,
    "f5": 0x74,
    "f11": 0x7A,
}


def _win_press_vk(vk: int, *, repeats: int = 1) -> None:
    keyeventf_keyup = 0x0002
    user32 = ctypes.windll.user32
    for _ in range(max(1, repeats)):
        user32.keybd_event(vk, 0, 0, 0)
        user32.keybd_event(vk, 0, keyeventf_keyup, 0)


def _resolve_vk(key: str) -> int | None:
    k = key.strip().lower()
    if k in _VK_MAP:
        return _VK_MAP[k]
    if len(k) == 1 and ("a" <= k <= "z" or "0" <= k <= "9"):
        return ord(k.upper())
    return None


@dataclass(frozen=True)
class WindowsPlatformAdapter(PlatformAdapter):
    def open_folder(self, path: Path) -> str:
        target = path.resolve()
        target.mkdir(parents=True, exist_ok=True)
        os.startfile(str(target))  # type: ignore[attr-defined]
        return f"Открыта папка: {target}"

    def reveal_file(self, path: Path) -> str:
        target = path.resolve()
        if target.exists():
            subprocess.Popen(
                ["explorer", "/select,", str(target)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return f"Файл выделен в Проводнике: {target}"
        return self.open_folder(target.parent)

    def copy_file_to_clipboard(self, path: Path) -> str:
        target = path.resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Файл не найден: {target}")
        ps_script = (
            "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; "
            "$p = [Console]::In.ReadToEnd().Trim(); "
            "if (-not (Test-Path -LiteralPath $p)) { exit 2 }; "
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$col = New-Object System.Collections.Specialized.StringCollection; "
            "[void]$col.Add($p); "
            "[System.Windows.Forms.Clipboard]::SetFileDropList($col)"
        )
        res = subprocess.run(
            ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
            input=str(target),
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=10,
            check=False,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout).strip()[:240]
            raise RuntimeError(f"Не удалось скопировать файл в буфер обмена: {err}")
        return f"Файл скопирован в буфер обмена: {target.name}"

    def pick_folder_dialog(
        self, initial_dir: Path | None = None, title: str = "Выберите папку"
    ) -> str | None:
        safe_title = title.replace("'", "''")
        init_line = ""
        if initial_dir and initial_dir.exists():
            safe_init = str(initial_dir.resolve()).replace("'", "''")
            init_line = f"$d.SelectedPath = '{safe_init}'; "
        ps_script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
            f"$d.Description = '{safe_title}'; "
            "$d.ShowNewFolderButton = $true; "
            f"{init_line}"
            "$top = New-Object System.Windows.Forms.Form; $top.TopMost = $true; "
            "if ($d.ShowDialog($top) -eq 'OK') { [Console]::Out.Write($d.SelectedPath) }; "
            "$top.Dispose(); $d.Dispose()"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
            )
            chosen = (res.stdout or "").strip()
            return chosen or None
        except Exception:
            return None

    def list_open_windows(self) -> list[str]:
        titles: list[str] = []
        try:
            user32 = ctypes.windll.user32
            enum_proc_t = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

            def _cb(hwnd: int, _lparam: int) -> bool:
                if not user32.IsWindowVisible(hwnd):
                    return True
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    text = buf.value.strip()
                    if text and text not in titles:
                        titles.append(text)
                return True

            user32.EnumWindows(enum_proc_t(_cb), 0)
        except Exception:
            pass
        return titles[:30]

    def read_clipboard(self) -> str:
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"],
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            return out.strip()[:4000]
        except Exception as exc:
            return f"Не удалось прочитать буфер обмена: {exc}"

    def write_clipboard(self, text: str) -> bool:
        try:
            subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Set-Clipboard -Value ([Console]::In.ReadToEnd())",
                ],
                input=text,
                text=True,
                encoding="utf-8",
                timeout=5,
                check=False,
            )
            return True
        except Exception:
            return False

    def launch_app(self, app_name: str) -> str:
        clean = app_name.strip()
        key = clean.lower()
        if key in _WIN_APP_ALIASES:
            label, cmd = _WIN_APP_ALIASES[key]
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Запущено приложение: {label}"

        found = shutil.which(clean) or shutil.which(f"{clean}.exe")
        if found:
            subprocess.Popen([found], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Запущено приложение: {clean}"

        # Safe fallback through Windows ShellExecute via PowerShell Start-Process
        res = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"Start-Process -FilePath '{clean.replace(chr(39), chr(39) * 2)}'",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            return f"Запущено приложение: {clean}"
        raise RuntimeError(
            f"Не удалось запустить «{clean}»: {(res.stderr or res.stdout).strip()[:200]}"
        )

    def media_control(self, action: str) -> str:
        act = action.strip().lower()
        labels = {
            "volume_up": ("Громкость увеличена", 5),
            "volume_down": ("Громкость уменьшена", 5),
            "mute": ("Звук переключён (выкл/вкл)", 1),
            "volume_mute": ("Звук переключён (выкл/вкл)", 1),
            "play_pause": ("Воспроизведение: пауза / старт", 1),
            "next_track": ("Следующий трек", 1),
            "prev_track": ("Предыдущий трек", 1),
        }
        vk = _VK_MAP.get(act)
        if vk is None or act not in labels:
            raise ValueError(f"Неизвестная медиа-команда: {action}")
        msg, repeats = labels[act]
        _win_press_vk(vk, repeats=repeats)
        return msg

    def send_hotkey(self, keys: str) -> str:
        parts = [p.strip() for p in keys.replace("-", "+").split("+") if p.strip()]
        vks = [_resolve_vk(p) for p in parts]
        if not vks or any(v is None for v in vks):
            raise ValueError(f"Нераспознанное сочетание клавиш: {keys}")
        user32 = ctypes.windll.user32
        keyeventf_keyup = 0x0002
        resolved = [int(v) for v in vks if v is not None]
        for vk in resolved:
            user32.keybd_event(vk, 0, 0, 0)
        for vk in reversed(resolved):
            user32.keybd_event(vk, 0, keyeventf_keyup, 0)
        return f"Нажато сочетание клавиш: {'+'.join(parts)}"

    def run_shell(self, command: str, *, timeout_sec: int = 15) -> str:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        out = (res.stdout or "").strip()
        err = (res.stderr or "").strip()
        combined = out if not err else f"{out}\n[stderr]: {err}".strip()
        return combined[:3000] or f"Команда выполнена (код {res.returncode})."


def get_windows_adapter() -> PlatformAdapter:
    npx = shutil.which("npx.cmd") or shutil.which("npx") or "npx.cmd"
    return WindowsPlatformAdapter(
        os_name="windows",
        desktop_mcp_hint="Windows-MCP (CursorTouch/Windows-MCP via UI Automation)",
        audio_backend_hint="WASAPI / PortAudio (sounddevice)",
        npx_executable=npx,
    )
