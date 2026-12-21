"""Cross-platform Smart Memory Guardian (VRAM + RAM inspector, preflight & recovery)."""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import platform
import re
import signal
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from aifriend.music import AceStepClient
from aifriend.platform import detect_nvidia_gpu
from aifriend.vram.manager import OllamaVRAMManager

_PROTECTED_PROCESS_NAMES = {
    "system",
    "idle",
    "csrss.exe",
    "dwm.exe",
    "explorer.exe",
    "winlogon.exe",
    "services.exe",
    "lsass.exe",
    "svchost.exe",
    "searchapp.exe",
    "textinputhost.exe",
    "shellexperiencehost.exe",
    "lockapp.exe",
    "applicationframehost.exe",
    "startmenuexperiencehost.exe",
    "xorg",
    "xwayland",
    "kwin_wayland",
    "kwin_x11",
    "gnome-shell",
    "systemd",
}

_BROWSER_PROCESS_NAMES = {
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "librewolf.exe",
    "opera.exe",
    "brave.exe",
    "chrome",
    "firefox",
    "chromium",
}

# Realistic VRAM footprints (MB) for AIFriend models on 11 GB Turing / Ampere GPUs
MODEL_VRAM_ESTIMATES_MB: dict[str, tuple[str, int]] = {
    "ollama": ("Ollama LLM", 5800),
    "acestep": ("ACE-Step 1.5 (генерация музыки)", 5400),
    "qwen3_tts": ("Qwen3-TTS 0.6B (клонирование голоса)", 2400),
    "silero_v5": ("Silero TTS v5 (CPU)", 0),
    "faster_whisper": ("Faster-Whisper (STT)", 1600),
    "gigaam_v3": ("GigaAM v3 STT (CPU)", 400),
}

_SAFETY_HEADROOM_MB = 512


@dataclass
class MemoryConsumer:
    pid: int
    name: str
    label: str
    vram_mb: int
    kind: str  # "model" | "external_app" | "system"
    model_id: str | None = None
    protected: bool = False
    is_browser: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_system_ram_mb() -> dict[str, int]:
    """Cross-platform RAM stats (total/used/free MB) with zero extra dependencies."""
    sys_name = platform.system().lower()
    if sys_name == "windows":
        try:

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            total = int(stat.ullTotalPhys // (1024 * 1024))
            free = int(stat.ullAvailPhys // (1024 * 1024))
            return {"total_mb": total, "free_mb": free, "used_mb": max(0, total - free)}
        except Exception:
            pass
    else:
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        num = int(parts[1].strip().split()[0])
                        info[parts[0].strip()] = num // 1024
            total = info.get("MemTotal", 0)
            free = info.get("MemAvailable", info.get("MemFree", 0))
            return {"total_mb": total, "free_mb": free, "used_mb": max(0, total - free)}
        except Exception:
            pass
    return {"total_mb": 0, "free_mb": 0, "used_mb": 0}


def _query_gpu_processes_windows() -> list[tuple[int, str, int]]:
    """Return ``(pid, process_name, vram_mb)`` via Windows WDDM GPU Performance Counters."""
    ps_script = (
        "$ErrorActionPreference='SilentlyContinue';"
        "$samples=(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage').CounterSamples | "
        "Where-Object { $_.CookedValue -gt 30MB };"
        "$out=@();"
        "foreach($s in $samples){"
        "  if($s.InstanceName -match 'pid_(\\d+)_'){"
        "    $p=[int]$Matches[1];"
        "    $mb=[math]::Round($s.CookedValue/1MB);"
        "    $proc=Get-Process -Id $p;"
        "    $name=if($proc){$proc.ProcessName + '.exe'}else{'PID_' + $p};"
        "    $out += [PSCustomObject]@{pid=$p;name=$name;vram_mb=$mb}"
        "  }"
        "};"
        "$out | ConvertTo-Json -Compress"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        raw = (res.stdout or "").strip()
        if not raw:
            return []
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed = [parsed]
        # Aggregate per-PID across multiple LUID/engine rows
        by_pid: dict[int, tuple[str, int]] = {}
        for row in parsed:
            pid = int(row.get("pid", 0))
            name = str(row.get("name", f"PID_{pid}"))
            mb = int(row.get("vram_mb", 0))
            prev_name, prev_mb = by_pid.get(pid, (name, 0))
            by_pid[pid] = (prev_name if not prev_name.startswith("PID_") else name, prev_mb + mb)
        return [(pid, name, mb) for pid, (name, mb) in by_pid.items() if mb >= 30]
    except Exception:
        return []


def _query_gpu_processes_linux() -> list[tuple[int, str, int]]:
    """Return ``(pid, process_name, vram_mb)`` via nvidia-smi on Linux."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if res.returncode != 0:
            return []
        rows: list[tuple[int, str, int]] = []
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                pid = int(parts[0])
                name = os.path.basename(parts[1]) or f"PID_{pid}"
                mb = int(float(parts[2]))
                if mb >= 30:
                    rows.append((pid, name, mb))
            except ValueError:
                continue
        return rows
    except Exception:
        return []


def query_gpu_processes() -> list[tuple[int, str, int]]:
    if platform.system().lower() == "windows":
        return _query_gpu_processes_windows()
    return _query_gpu_processes_linux()


class MemoryGuardian:
    """Monitors VRAM & RAM across AIFriend models and external apps, and prevents OOM/swap."""

    def __init__(
        self,
        *,
        vram_mgr: OllamaVRAMManager,
        music_client: AceStepClient,
        tts_mgr: Any,
        stt_mgr: Any = None,
    ) -> None:
        self.vram_mgr = vram_mgr
        self.music_client = music_client
        self.tts_mgr = tts_mgr
        self.stt_mgr = stt_mgr

    def _is_engine_loaded(self, mgr: Any, eng_id: str) -> bool:
        if mgr is None or not hasattr(mgr, "engines"):
            return False
        eng = mgr.engines.get(eng_id)
        if eng is None:
            return False
        fn = getattr(eng, "is_loaded", None)
        if callable(fn):
            return bool(fn())
        return getattr(eng, "_model", None) is not None or getattr(eng, "_api", None) is not None

    async def _query_ollama_ps(self) -> list[dict[str, Any]]:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{self.vram_mgr.base_url}/api/ps")
                if resp.status_code == 200:
                    return list(resp.json().get("models", []))
        except Exception:
            pass
        return []

    def _is_qwen3_loaded(self) -> bool:
        return self._is_engine_loaded(self.tts_mgr, "qwen3_tts")

    async def inspect(self) -> dict[str, Any]:
        """Collect complete VRAM, RAM, and per-process / per-model breakdown."""
        gpu = detect_nvidia_gpu()
        ram = get_system_ram_mb()
        raw_procs, ollama_ps, ace_vram = await asyncio.gather(
            asyncio.to_thread(query_gpu_processes),
            self._query_ollama_ps(),
            self.music_client.get_vram_stats(),
        )
        ace_vram = ace_vram or {}

        self_pid = os.getpid()
        ace_pid = ace_vram.get("pid")
        ollama_models = [str(m.get("name", "")) for m in ollama_ps]
        ollama_vram_mb = sum(
            int(m.get("size_vram", 0) or 0) // (1024 * 1024) for m in ollama_ps
        )
        qwen_loaded = self._is_qwen3_loaded()
        silero_loaded = self._is_engine_loaded(self.tts_mgr, "silero_v5")
        whisper_loaded = self._is_engine_loaded(self.stt_mgr, "faster_whisper")
        gigaam_loaded = self._is_engine_loaded(self.stt_mgr, "gigaam_v3")

        consumers: list[MemoryConsumer] = []
        seen_model_ids: set[str] = set()

        # Per-model slots so Web UI & System Tray can unload ANY single model selectively
        model_slots: list[dict[str, Any]] = []
        for om in ollama_ps:
            m_name = str(om.get("name", "")).strip()
            if not m_name:
                continue
            m_mb = int(om.get("size_vram", 0) or 0) // (1024 * 1024)
            model_slots.append(
                {
                    "id": f"ollama:{m_name}",
                    "label": f"🧠 Ollama: {m_name}",
                    "loaded": True,
                    "vram_mb": m_mb,
                    "kind": "llm",
                }
            )
        if not ollama_ps:
            model_slots.append(
                {
                    "id": "ollama",
                    "label": "🧠 Ollama (LLM / Vision)",
                    "loaded": False,
                    "vram_mb": 0,
                    "kind": "llm",
                }
            )
        model_slots.extend(
            [
                {
                    "id": "acestep",
                    "label": "🎵 ACE-Step 1.5 (Музыка)",
                    "loaded": bool(ace_vram.get("models_loaded")),
                    "vram_mb": int(ace_vram.get("reserved_mb") or 0),
                    "kind": "music",
                },
                {
                    "id": "qwen3_tts",
                    "label": "🧬 Qwen3-TTS 0.6B (Клонирование)",
                    "loaded": qwen_loaded,
                    "vram_mb": MODEL_VRAM_ESTIMATES_MB["qwen3_tts"][1] if qwen_loaded else 0,
                    "kind": "tts",
                },
                {
                    "id": "silero_v5",
                    "label": "🗣️ Silero TTS v5 (CPU/RAM)",
                    "loaded": silero_loaded,
                    "vram_mb": 200 if silero_loaded else 0,
                    "kind": "tts",
                },
                {
                    "id": "faster_whisper",
                    "label": "🎧 Faster-Whisper (STT)",
                    "loaded": whisper_loaded,
                    "vram_mb": (
                        MODEL_VRAM_ESTIMATES_MB["faster_whisper"][1] if whisper_loaded else 0
                    ),
                    "kind": "stt",
                },
                {
                    "id": "gigaam_v3",
                    "label": "🎧 GigaAM v3 ONNX (STT)",
                    "loaded": gigaam_loaded,
                    "vram_mb": MODEL_VRAM_ESTIMATES_MB["gigaam_v3"][1] if gigaam_loaded else 0,
                    "kind": "stt",
                },
            ]
        )

        for pid, name, mb in raw_procs:
            low = name.lower()
            if ace_pid and pid == ace_pid:
                seen_model_ids.add("acestep")
                consumers.append(
                    MemoryConsumer(
                        pid=pid,
                        name=name,
                        label="🎵 ACE-Step 1.5 (музыкальная модель)",
                        vram_mb=max(mb, int(ace_vram.get("reserved_mb", 0))),
                        kind="model",
                        model_id="acestep",
                    )
                )
                continue

            if "llama-server" in low or "ollama" in low:
                seen_model_ids.add("ollama")
                model_names = ", ".join(ollama_models) if ollama_models else "LLM"
                consumers.append(
                    MemoryConsumer(
                        pid=pid,
                        name=name,
                        label=f"🧠 Ollama ({model_names})",
                        vram_mb=max(mb, ollama_vram_mb),
                        kind="model",
                        model_id="ollama",
                    )
                )
                continue

            if pid == self_pid:
                if qwen_loaded:
                    seen_model_ids.add("qwen3_tts")
                    consumers.append(
                        MemoryConsumer(
                            pid=pid,
                            name=name,
                            label="🧬 Qwen3-TTS 0.6B (клонирование голоса)",
                            vram_mb=mb,
                            kind="model",
                            model_id="qwen3_tts",
                        )
                    )
                continue

            # Heuristic for an ACE-Step python process started without /aifriend/vram
            if "python" in low and mb >= 2500 and "acestep" not in seen_model_ids:
                if await self.music_client.is_running():
                    seen_model_ids.add("acestep")
                    consumers.append(
                        MemoryConsumer(
                            pid=pid,
                            name=name,
                            label="🎵 ACE-Step 1.5 (музыкальная модель)",
                            vram_mb=mb,
                            kind="model",
                            model_id="acestep",
                        )
                    )
                    continue

            is_protected = low in _PROTECTED_PROCESS_NAMES or pid <= 4
            is_browser = low in _BROWSER_PROCESS_NAMES
            pretty_label = (
                f"🌐 Браузер ({name})"
                if is_browser
                else (
                    f"⚙️ Система ({name})"
                    if is_protected
                    else (
                        f"🎮 Программа/Игра ({name})"
                        if not re.match(r"^PID_\d+$", name)
                        else f"🎮 Тяжёлая программа / игра ({name}, защищённый процесс)"
                    )
                )
            )
            consumers.append(
                MemoryConsumer(
                    pid=pid,
                    name=name,
                    label=pretty_label,
                    vram_mb=mb,
                    kind="system" if is_protected else "external_app",
                    protected=is_protected,
                    is_browser=is_browser,
                )
            )

        # Ensure loaded AIFriend models appear even if OS counters missed them
        if ollama_models and "ollama" not in seen_model_ids:
            consumers.append(
                MemoryConsumer(
                    pid=0,
                    name="ollama",
                    label=f"🧠 Ollama ({', '.join(ollama_models)})",
                    vram_mb=ollama_vram_mb or MODEL_VRAM_ESTIMATES_MB["ollama"][1],
                    kind="model",
                    model_id="ollama",
                )
            )
        if ace_vram.get("models_loaded") and "acestep" not in seen_model_ids:
            consumers.append(
                MemoryConsumer(
                    pid=int(ace_pid or 0),
                    name="acestep",
                    label="🎵 ACE-Step 1.5 (музыкальная модель)",
                    vram_mb=int(
                        ace_vram.get("reserved_mb") or MODEL_VRAM_ESTIMATES_MB["acestep"][1]
                    ),
                    kind="model",
                    model_id="acestep",
                )
            )
        if qwen_loaded and "qwen3_tts" not in seen_model_ids:
            consumers.append(
                MemoryConsumer(
                    pid=self_pid,
                    name="qwen3_tts",
                    label="🧬 Qwen3-TTS 0.6B (клонирование голоса)",
                    vram_mb=MODEL_VRAM_ESTIMATES_MB["qwen3_tts"][1],
                    kind="model",
                    model_id="qwen3_tts",
                )
            )

        consumers.sort(key=lambda c: c.vram_mb, reverse=True)

        vram_total = gpu.total_vram_mb if gpu else 0
        vram_used = gpu.used_vram_mb if gpu else 0
        vram_free = max(0, vram_total - vram_used)

        return {
            "gpu_name": gpu.name if gpu else "CPU only",
            "vram": {
                "total_mb": vram_total,
                "used_mb": vram_used,
                "free_mb": vram_free,
                "pct": round((vram_used / vram_total) * 100, 1) if vram_total else 0.0,
            },
            "ram": {
                **ram,
                "pct": (
                    round((ram["used_mb"] / ram["total_mb"]) * 100, 1) if ram["total_mb"] else 0.0
                ),
            },
            "loaded_models": [c.model_id for c in consumers if c.kind == "model" and c.model_id],
            "model_slots": model_slots,
            "consumers": [c.to_dict() for c in consumers[:12]],
        }

    async def preflight(
        self,
        *,
        task_kind: str,
        tts_engine: str = "",
        speak: bool = False,
        model_label: str = "",
    ) -> dict[str, Any]:
        """
        Evaluate whether ``task_kind`` fits comfortably in free VRAM.
        If overflow into RAM/swap is likely, returns a clear Russian warning + action options.
        """
        state = await self.inspect()
        vram_total = state["vram"]["total_mb"]
        if vram_total <= 0:
            return {"ok": True, "needs_confirmation": False, "state": state}

        loaded = set(state["loaded_models"])
        consumers = state["consumers"]

        # Determine which GPU models this task needs
        required_models: list[str] = []
        task_title = ""
        if task_kind in {"assistant_chat", "live_voice"}:
            required_models.append("ollama")
            task_title = "Чат / живой диалог с ИИ (Ollama)"
            if speak and tts_engine == "qwen3_tts":
                required_models.append("qwen3_tts")
                task_title = "Диалог (Ollama) + озвучка (Qwen3-TTS)"
        elif task_kind == "music_generate":
            required_models.append("acestep")
            task_title = "Генерация музыки (ACE-Step 1.5)"
        elif task_kind == "tts_synthesize":
            if tts_engine == "qwen3_tts":
                required_models.append("qwen3_tts")
                task_title = "Клонирование / синтез речи (Qwen3-TTS 0.6B)"
            else:
                return {"ok": True, "needs_confirmation": False, "state": state}
        elif task_kind == "music_lyrics":
            required_models.append("ollama")
            task_title = "Сочинение текста песни (Ollama)"

        # Compute incremental VRAM required (models not already loaded)
        missing_models = [m for m in required_models if m not in loaded]
        needed_mb = sum(MODEL_VRAM_ESTIMATES_MB.get(m, ("", 0))[1] for m in missing_models)
        needed_names = [
            model_label or MODEL_VRAM_ESTIMATES_MB.get(m, (m, 0))[0] for m in missing_models
        ]

        vram_free = state["vram"]["free_mb"]
        ram_free = state["ram"]["free_mb"]

        # Fits cleanly with headroom!
        if needed_mb == 0 or (vram_free - _SAFETY_HEADROOM_MB) >= needed_mb:
            return {
                "ok": True,
                "needs_confirmation": False,
                "needed_vram_mb": needed_mb,
                "state": state,
            }

        # Build human-readable top consumers summary
        top_names = [f"{c['label']} (~{c['vram_mb']} МБ)" for c in consumers[:3]]
        top_text = ", ".join(top_names) if top_names else "фоновые процессы ОС"
        models_str = " + ".join(needed_names) or task_title

        warning_message = (
            f"Внимание! Для операции «{task_title}» потребуется загрузить "
            f"[{models_str}] (~{needed_mb} МБ VRAM). "
            f"Сейчас свободно {vram_free} МБ VRAM и {ram_free} МБ RAM. "
            f"Большую часть памяти сейчас занимает: {top_text}."
        )

        options: list[dict[str, Any]] = []

        # Option 1: Unload AIFriend models that are NOT used by this task
        unused_models = [
            c
            for c in consumers
            if c["kind"] == "model" and c["model_id"] and c["model_id"] not in required_models
        ]
        if unused_models:
            freed_est = sum(int(c["vram_mb"]) for c in unused_models)
            labels = ", ".join(c["label"] for c in unused_models)
            options.append(
                {
                    "id": "unload_unused",
                    "recommended": True,
                    "title": f"🧹 Выгрузить неиспользуемые модели (+~{freed_est} МБ VRAM)",
                    "description": (
                        f"Выгрузит из видеопамяти: {labels}. "
                        "При повторном обращении они загрузятся снова автоматически."
                    ),
                    "targets": [c["model_id"] for c in unused_models],
                }
            )

        # Option 2: Sequential execution if task needs 2+ heavy GPU models
        if len(required_models) >= 2:
            options.append(
                {
                    "id": "sequential",
                    "recommended": not bool(unused_models),
                    "title": "🔄 Выполнять пошагово (по очереди без переполнения)",
                    "description": (
                        "Сначала выполнит 1-й шаг (Ollama), затем выгрузит LLM и загрузит "
                        "голосовую модель (Qwen3-TTS) — медленнее на 2–3 сек, но без свопа!"
                    ),
                    "targets": [c["model_id"] for c in unused_models],
                }
            )

        # Option 3: Close heavy external non-system apps/games (> 350 MB VRAM)
        heavy_externals = [
            c
            for c in consumers
            if c["kind"] == "external_app"
            and not c["protected"]
            and int(c["vram_mb"]) >= 350
            and int(c["pid"]) > 4
        ]
        for app_c in heavy_externals[:2]:
            note = (
                " (осторожно: если это браузер со студией, вкладка закроется!)"
                if app_c["is_browser"]
                else " (освободит видеопамять для быстрой работы нейросети)"
            )
            options.append(
                {
                    "id": f"close_app:{app_c['pid']}",
                    "recommended": False,
                    "title": f"❌ Закрыть {app_c['name']} (~{app_c['vram_mb']} МБ VRAM)",
                    "description": f"PID {app_c['pid']} · {app_c['label']}{note}",
                    "pid": app_c["pid"],
                }
            )

        # Option 4: Force run with RAM/swap overflow
        options.append(
            {
                "id": "force_overflow",
                "recommended": False,
                "title": "🐢 Всё равно выполнить (с переполнением в RAM/Swap)",
                "description": (
                    "Задача запустится без выгрузки программ, часть слоёв уйдёт в ОЗУ/swap "
                    "(может работать заметно медленнее)."
                ),
            }
        )

        return {
            "ok": False,
            "needs_confirmation": True,
            "task_title": task_title,
            "needed_vram_mb": needed_mb,
            "warning_message": warning_message,
            "options": options,
            "state": state,
        }

    async def resolve(
        self,
        *,
        action: str,
        targets: list[str] | None = None,
        pid: int | None = None,
    ) -> dict[str, Any]:
        """Execute user-chosen memory recovery action safely."""
        freed_notes: list[str] = []
        act = action.strip().lower()

        if act in {"unload_unused", "sequential", "unload_all_models"}:
            to_unload = targets or [
                "acestep",
                "ollama",
                "qwen3_tts",
                "silero_v5",
                "faster_whisper",
                "gigaam_v3",
            ]
            for item in to_unload:
                if item == "acestep":
                    if await self.music_client.is_running():
                        res = await self.music_client.unload_vram()
                        if res.get("unloaded"):
                            freed_notes.append(
                                f"ACE-Step 1.5 выгружен (-{res.get('freed_mb', 0)} МБ)"
                            )
                        else:
                            await self._terminate_acestep_fallback()
                            freed_notes.append("ACE-Step 1.5 остановлен для освобождения VRAM")
                elif item == "ollama":
                    unloaded = await self.vram_mgr.unload_all()
                    if unloaded:
                        freed_notes.append(f"Ollama выгружена ({', '.join(unloaded)})")
                elif item.startswith("ollama:"):
                    m_name = item.split(":", 1)[1].strip()
                    if m_name:
                        try:
                            await self.vram_mgr.unload_model(m_name)
                            freed_notes.append(f"Ollama модель «{m_name}» выгружена")
                        except Exception:
                            pass
                elif item in {"qwen3_tts", "silero_v5", "chatterbox", "f5_tts"}:
                    if hasattr(self.tts_mgr, "unload_engine"):
                        self.tts_mgr.unload_engine(item)
                    else:
                        self.tts_mgr.unload_all()
                    freed_notes.append(f"TTS «{item}» выгружен")
                elif item in {"faster_whisper", "gigaam_v3"} and self.stt_mgr is not None:
                    if hasattr(self.stt_mgr, "unload_engine"):
                        self.stt_mgr.unload_engine(item)
                    else:
                        self.stt_mgr.unload_all()
                    freed_notes.append(f"STT «{item}» выгружен")

        elif act == "unload_model" and targets:
            return await self.resolve(action="unload_unused", targets=targets)

        elif act.startswith("close_app") and (pid or ":" in act):
            target_pid = pid or int(act.split(":", 1)[1])
            self._close_external_pid(target_pid)
            freed_notes.append(f"Отправлен запрос на закрытие процесса PID {target_pid}")
            await asyncio.sleep(1.2)

        await asyncio.sleep(0.5)
        new_state = await self.inspect()
        return {
            "resolved": True,
            "actions_taken": freed_notes,
            "state": new_state,
        }

    async def _terminate_acestep_fallback(self) -> None:
        if self.music_client._proc is not None and self.music_client._proc.poll() is None:
            self.music_client.stop_sidecar()

    @staticmethod
    def _close_external_pid(target_pid: int) -> None:
        if target_pid <= 4 or target_pid == os.getpid():
            raise ValueError("Нельзя закрывать системный процесс или сам AIFriend.")
        if platform.system().lower() == "windows":
            # Polite close first (without /F so games/apps can save cleanly); fallback /F if needed
            res = subprocess.run(
                ["taskkill", "/PID", str(target_pid)],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode != 0:
                subprocess.run(
                    ["taskkill", "/F", "/PID", str(target_pid)],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
        else:
            os.kill(target_pid, signal.SIGTERM)
