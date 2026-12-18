"""Cross-platform OS abstraction layer (Windows + Linux)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass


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
