"""Cross-platform OS abstraction layer (Windows + Linux)."""

from __future__ import annotations

import shutil
import subprocess
import webbrowser
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GPUInfo:
    name: str
    total_vram_mb: int
    driver_version: str
    supports_bf16: bool
    used_vram_mb: int = 0
    utilization_pct: int = 0


@dataclass(frozen=True)
class PlatformAdapter:
    os_name: str
    desktop_mcp_hint: str
    audio_backend_hint: str
    npx_executable: str

    def find_executable(self, name: str) -> str | None:
        return shutil.which(name)

    def open_url(self, url: str) -> str:
        target = url.strip()
        if not target.startswith(("http://", "https://")):
            target = "https://" + target
        webbrowser.open(target)
        return f"Открыт адрес: {target}"

    def open_folder(self, path: Path) -> str:
        raise NotImplementedError("open_folder is not implemented for this OS")

    def reveal_file(self, path: Path) -> str:
        """Open file manager and highlight/select a specific file when supported."""
        return self.open_folder(path.parent)

    def copy_file_to_clipboard(self, path: Path) -> str:
        """Copy a file object into the OS clipboard for Ctrl+V pasting into messengers."""
        raise NotImplementedError("copy_file_to_clipboard is not implemented for this OS")

    def pick_folder_dialog(
        self, initial_dir: Path | None = None, title: str = "Выберите папку"
    ) -> str | None:
        """Open a native folder selection dialog and return the chosen path or None."""
        return None

    def list_open_windows(self) -> list[str]:
        return []

    def read_clipboard(self) -> str:
        return ""

    def write_clipboard(self, text: str) -> bool:
        return False

    def launch_app(self, app_name: str) -> str:
        raise NotImplementedError("launch_app is not implemented for this OS")

    def media_control(self, action: str) -> str:
        raise NotImplementedError("media_control is not implemented for this OS")

    def send_hotkey(self, keys: str) -> str:
        raise NotImplementedError("send_hotkey is not implemented for this OS")

    def run_shell(self, command: str, *, timeout_sec: int = 15) -> str:
        raise NotImplementedError("run_shell is not implemented for this OS")


def detect_nvidia_gpu() -> GPUInfo | None:
    """Query local NVIDIA GPU via nvidia-smi (works identically on Windows and Linux)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [
                smi,
                "--query-gpu=name,memory.total,driver_version,compute_cap,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0]
        total_mb = int(float(parts[1]))
        driver = parts[2]
        compute_cap = float(parts[3]) if len(parts) > 3 else 0.0
        used_mb = int(float(parts[4])) if len(parts) > 4 else 0
        util_pct = int(float(parts[5])) if len(parts) > 5 else 0
        # Ampere (8.0+) has native BF16; Turing (7.5, e.g. RTX 2080 Ti) does NOT.
        return GPUInfo(
            name=name,
            total_vram_mb=total_mb,
            driver_version=driver,
            supports_bf16=compute_cap >= 8.0,
            used_vram_mb=used_mb,
            utilization_pct=util_pct,
        )
    except Exception:
        return None
