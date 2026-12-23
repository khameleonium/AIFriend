"""Linux-specific platform adapter (strictly isolated OS operations)."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from aifriend.platform.base import PlatformAdapter

_LINUX_APP_ALIASES: dict[str, tuple[str, list[str]]] = {
    "блокнот": ("Текстовый редактор", ["gedit", "kate", "mousepad", "xed"]),
    "notepad": ("Текстовый редактор", ["gedit", "kate", "mousepad", "xed"]),
    "калькулятор": ("Калькулятор", ["gnome-calculator", "kcalc", "galculator"]),
    "calculator": ("Калькулятор", ["gnome-calculator", "kcalc", "galculator"]),
    "проводник": ("Файловый менеджер", ["xdg-open"]),
    "explorer": ("Файловый менеджер", ["xdg-open"]),
    "терминал": ("Терминал", ["x-terminal-emulator", "gnome-terminal", "konsole", "kitty"]),
    "браузер": ("Браузер", ["xdg-open"]),
    "browser": ("Браузер", ["xdg-open"]),
    "vscode": ("VS Code", ["code"]),
}


@dataclass(frozen=True)
class LinuxPlatformAdapter(PlatformAdapter):
    def open_folder(self, path: Path) -> str:
        target = path.resolve()
        target.mkdir(parents=True, exist_ok=True)
        opener = shutil.which("xdg-open")
        if not opener:
            raise RuntimeError("Утилита xdg-open не найдена в системе Linux.")
        subprocess.Popen(
            [opener, str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return f"Открыта папка: {target}"

    def reveal_file(self, path: Path) -> str:
        target = path.resolve()
        dbus = shutil.which("dbus-send")
        if target.exists() and dbus:
            try:
                uri = target.as_uri()
                res = subprocess.run(
                    [
                        dbus,
                        "--session",
                        "--dest=org.freedesktop.FileManager1",
                        "--type=method_call",
                        "/org/freedesktop/FileManager1",
                        "org.freedesktop.FileManager1.ShowItems",
                        f"array:string:{uri}",
                        "string:",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                    check=False,
                )
                if res.returncode == 0:
                    return f"Файл показан в файловом менеджере: {target}"
            except Exception:
                pass
        return self.open_folder(target.parent)

    def copy_file_to_clipboard(self, path: Path) -> str:
        target = path.resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Файл не найден: {target}")
        uri_payload = f"{target.as_uri()}\r\n"
        for cmd in (
            ["wl-copy", "--type", "text/uri-list"],
            ["xclip", "-selection", "clipboard", "-t", "text/uri-list"],
        ):
            if shutil.which(cmd[0]):
                res = subprocess.run(
                    cmd,
                    input=uri_payload,
                    text=True,
                    encoding="utf-8",
                    timeout=5,
                    check=False,
                )
                if res.returncode == 0:
                    return f"Файл скопирован в буфер обмена: {target.name}"
        raise RuntimeError(
            "Для копирования файла в буфер обмена в Linux установите wl-copy или xclip."
        )

    def pick_folder_dialog(
        self, initial_dir: Path | None = None, title: str = "Выберите папку"
    ) -> str | None:
        start = str(initial_dir.resolve()) if initial_dir and initial_dir.exists() else ""
        if shutil.which("zenity"):
            cmd = ["zenity", "--file-selection", "--directory", f"--title={title}"]
            if start:
                cmd.append(f"--filename={start}/")
            res = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120, check=False
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
            return None
        if shutil.which("kdialog"):
            cmd = ["kdialog", "--getexistingdirectory", start or ".", "--title", title]
            res = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120, check=False
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        return None

    def list_open_windows(self) -> list[str]:
        if shutil.which("wmctrl"):
            res = subprocess.run(["wmctrl", "-l"], capture_output=True, text=True, timeout=5)
            if res.returncode == 0:
                titles = []
                for line in res.stdout.splitlines():
                    parts = line.split(None, 3)
                    if len(parts) == 4 and parts[3].strip():
                        titles.append(parts[3].strip())
                return titles[:30]
        return []

    def read_clipboard(self) -> str:
        for cmd in (
            ["wl-paste", "--no-newline"],
            ["xclip", "-o", "-selection", "clipboard"],
            ["xsel", "-ob"],
        ):
            if shutil.which(cmd[0]):
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=4, check=False)
                if res.returncode == 0:
                    return res.stdout.strip()[:4000]
        return ""

    def write_clipboard(self, text: str) -> bool:
        for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-ib"]):
            if shutil.which(cmd[0]):
                res = subprocess.run(cmd, input=text, text=True, timeout=4, check=False)
                if res.returncode == 0:
                    return True
        return False

    def launch_app(self, app_name: str) -> str:
        clean = app_name.strip()
        key = clean.lower()
        if key in _LINUX_APP_ALIASES:
            label, candidates = _LINUX_APP_ALIASES[key]
            for exe in candidates:
                found = shutil.which(exe)
                if found:
                    args = [found, str(os.path.expanduser("~"))] if exe == "xdg-open" else [found]
                    subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return f"Запущено приложение: {label}"
        found = shutil.which(clean)
        if found:
            subprocess.Popen([found], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Запущено приложение: {clean}"
        raise RuntimeError(f"Приложение «{clean}» не найдено в системе Linux.")

    def media_control(self, action: str) -> str:
        act = action.strip().lower()
        if act in ("volume_up", "volume_down", "mute", "volume_mute"):
            if shutil.which("pactl"):
                cmd_map = {
                    "volume_up": ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "+10%"],
                    "volume_down": ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "-10%"],
                    "mute": ["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"],
                    "volume_mute": ["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"],
                }
                subprocess.run(cmd_map[act], check=False, timeout=4)
                return f"Выполнена аудиокоманда: {act}"
            if shutil.which("amixer"):
                cmd_map = {
                    "volume_up": ["amixer", "sset", "Master", "10%+"],
                    "volume_down": ["amixer", "sset", "Master", "10%-"],
                    "mute": ["amixer", "sset", "Master", "toggle"],
                    "volume_mute": ["amixer", "sset", "Master", "toggle"],
                }
                subprocess.run(cmd_map[act], check=False, timeout=4)
                return f"Выполнена аудиокоманда: {act}"
        if act in ("play_pause", "next_track", "prev_track") and shutil.which("playerctl"):
            p_map = {"play_pause": "play-pause", "next_track": "next", "prev_track": "previous"}
            subprocess.run(["playerctl", p_map[act]], check=False, timeout=4)
            return f"Выполнена медиакоманда: {act}"
        raise RuntimeError(f"Не найдены утилиты pactl/amixer/playerctl для «{action}».")

    def send_hotkey(self, keys: str) -> str:
        if shutil.which("xdotool"):
            subprocess.run(["xdotool", "key", keys], check=False, timeout=4)
            return f"Нажато сочетание клавиш: {keys}"
        raise RuntimeError("Для горячих клавиш в Linux установите xdotool (или ydotool).")

    def run_shell(self, command: str, *, timeout_sec: int = 15) -> str:
        res = subprocess.run(
            ["bash", "-lc", command],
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


def get_linux_adapter() -> PlatformAdapter:
    session_type = os.environ.get("XDG_SESSION_TYPE", "unknown")
    npx = shutil.which("npx") or "npx"
    return LinuxPlatformAdapter(
        os_name=f"linux ({session_type})",
        desktop_mcp_hint="Linux Desktop Adapter (AT-SPI / xdotool / ydotool + Playwright MCP)",
        audio_backend_hint="PipeWire / PulseAudio / ALSA (sounddevice)",
        npx_executable=npx,
    )
