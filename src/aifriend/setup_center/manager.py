"""Beginner-friendly Setup, Diagnostics & Auto-Installer Center (Windows + Linux)."""
# ruff: noqa: E501

from __future__ import annotations

import asyncio
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from aifriend.config import Settings
from aifriend.music import AceStepClient
from aifriend.platform import detect_nvidia_gpu
from aifriend.portable import configure_portable_env


@dataclass
class ErrorDiagnosis:
    summary: str
    causes: list[str]
    steps: list[str]
    raw_error: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def diagnose_setup_error(error_text: str) -> ErrorDiagnosis:
    """Translate raw technical errors into plain Russian explanations & recovery steps."""
    raw = (error_text or "").strip()
    low = raw.lower()

    if any(k in low for k in ("access permissions", "winerror 10013", "permission denied", "wsaeacces")):
        return ErrorDiagnosis(
            summary="Сетевое подключение заблокировано системой, антивирусом или VPN.",
            causes=[
                "Активный VPN в режиме TUN/системного прокси блокирует исходящие запросы утилиты (часто бывает с Ollama на Windows).",
                "Брандмауэр Windows или антивирус запретил доступ в сеть для этого исполняемого файла.",
            ],
            steps=[
                "Временно переключите регион/режим VPN (или отключите TUN) и повторите попытку.",
                "Добавьте папку проекта и Ollama в исключения брандмауэра/антивируса.",
                "Для LLM-моделей можно скачать файл .gguf вручную через браузер и импортировать офлайн через `ollama create`.",
            ],
            raw_error=raw[:1200],
        )

    if any(k in low for k in ("unexpected_eof_while_reading", "ssl", "certificate_verify_failed", "tls")):
        return ErrorDiagnosis(
            summary="Разорвано защищённое HTTPS/SSL соединение при скачивании.",
            causes=[
                "VPN, корпоративный прокси или провайдер прерывает TLS-сессию к серверу моделей.",
                "Временный сбой на стороне зеркала или GitHub/HuggingFace.",
            ],
            steps=[
                "Повторите попытку — установщик автоматически использует запасной способ через curl и отключает проблемный hf-xet.",
                "Если ошибка повторяется, переключите сервер VPN или скачайте файл по прямой ссылке вручную (см. инструкцию в карточке).",
            ],
            raw_error=raw[:1200],
        )

    if any(k in low for k in ("no space left", "errno 28", "not enough space", "недостаточно места")):
        return ErrorDiagnosis(
            summary="На диске закончилось свободное место.",
            causes=[
                "Веса нейросетей требуют от 100 МБ (Silero) до 11 ГБ (ACE-Step 1.5).",
            ],
            steps=[
                "Освободите место на диске (для полного комплекта нужно ~18–20 ГБ).",
                "Или укажите другой диск для моделей в файле configs/local.yaml в поле app.models_dir.",
            ],
            raw_error=raw[:1200],
        )

    if any(k in low for k in ("out of memory", "cuda oom", "cublas_status_alloc_failed")):
        return ErrorDiagnosis(
            summary="Недостаточно свободной видеопамяти (VRAM) на видеокарте.",
            causes=[
                "Одновременно запущены тяжёлые приложения (игры, браузер с десятками вкладок, другая нейросеть).",
                "В Ollama осталась загруженной большая языковая модель.",
            ],
            steps=[
                "Нажмите кнопку «Освободить VRAM» в правом верхнем углу студии.",
                "Закройте лишние вкладки браузера или игры и повторите запуск.",
            ],
            raw_error=raw[:1200],
        )

    if any(k in low for k in ("401", "403", "429", "rate limit", "gated repo", "huggingface")):
        return ErrorDiagnosis(
            summary="HuggingFace временно ограничил загрузку или отклонил запрос.",
            causes=[
                "Слишком много запросов с общего IP (часто на бесплатных VPN).",
                "Временная перегрузка сервера HuggingFace.",
            ],
            steps=[
                "Подождите 1–2 минуты и повторите установку.",
                "Смените IP/сервер VPN или задайте бесплатный токен HF_TOKEN в переменных среды.",
            ],
            raw_error=raw[:1200],
        )

    if any(k in low for k in ("not recognized", "not found", "filenotfounderror", "no such file")):
        return ErrorDiagnosis(
            summary="Не найдена необходимая системная программа или файл.",
            causes=[
                "В системе не установлена базовая утилита (Git, uv, Node.js или Ollama), либо она не добавлена в PATH.",
                "После установки утилиты терминал/программа ещё не перезапускалась.",
            ],
            steps=[
                "Откройте инструкцию «Где скачать вручную» в соответствующей карточке.",
                "После установки перезапустите AIFriend, чтобы подхватился обновлённый PATH.",
            ],
            raw_error=raw[:1200],
        )

    if any(k in low for k in ("timed out", "timeout", "connection refused", "10061", "connecterror")):
        return ErrorDiagnosis(
            summary="Не удалось подключиться к локальному сервису или серверу загрузки.",
            causes=[
                "Сервис (Ollama или ACE-Step) ещё не запущен или не успел стартовать.",
                "Нестабильное интернет-соединение или заблокирован доступ к серверу.",
            ],
            steps=[
                "Убедитесь, что интернет работает, и нажмите «Повторить».",
                "Если речь про Ollama — нажмите «▶ Запустить Ollama» в Мастере настройки.",
            ],
            raw_error=raw[:1200],
        )

    return ErrorDiagnosis(
        summary="Произошла непредвиденная ошибка при установке или проверке компонента.",
        causes=[
            "Несовместимость версий библиотек, обрыв интернета или нехватка прав на запись в папку.",
        ],
        steps=[
            "Проверьте подробный технический лог ниже и убедитесь, что папка проекта доступна на запись.",
            "Попробуйте повторить действие или воспользоваться ручной инструкцией из карточки компонента.",
        ],
        raw_error=raw[:1200],
    )


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _find_ollama_bin() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    if platform.system().lower() == "windows":
        candidate = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def _disk_free_gb(path: Path) -> float:
    try:
        target = path if path.exists() else path.parent
        usage = shutil.disk_usage(str(target))
        return round(usage.free / (1024**3), 1)
    except Exception:
        return 0.0


def _dir_has_large_files(directory: Path, min_mb: float = 50.0) -> bool:
    if not directory.is_dir():
        return False
    threshold = int(min_mb * 1024 * 1024)
    try:
        for p in directory.rglob("*"):
            if p.is_file() and p.stat().st_size >= threshold:
                return True
    except Exception:
        return False
    return False


class SetupManager:
    """Inspects every portable component and provides 1-click automatic installation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.paths = configure_portable_env(settings)
        self.data_dir = settings.resolve_path(settings.app.data_dir)
        self.models_dir = settings.resolve_path(settings.app.models_dir)
        self.music_client = AceStepClient(settings)

    async def _check_ollama(self) -> tuple[bool, list[str]]:
        base = self.settings.ollama.base_url.rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{base}/api/tags")
                if resp.status_code != 200:
                    return False, []
                models = [str(m.get("name", "")) for m in resp.json().get("models", [])]
                return True, models
        except Exception:
            return False, []

    async def inspect_all(self) -> dict[str, Any]:
        """Return full beginner-friendly status report for all components."""
        gpu = detect_nvidia_gpu()
        ollama_bin = _find_ollama_bin()
        ollama_running, ollama_models = await self._check_ollama()
        ace_running = await self.music_client.is_running()
        uv_bin = shutil.which("uv")
        git_bin = shutil.which("git")
        node_bin = shutil.which("node")
        npx_bin = shutil.which("npx")

        models_dir = self.models_dir
        hf_home = self.paths["hf_home"]
        torch_home = self.paths["torch_home"]
        free_gb = _disk_free_gb(models_dir)

        # Check CUDA PyTorch
        torch_installed = _has_module("torch")
        torch_cuda = False
        torch_ver = ""
        if torch_installed:
            try:
                import torch

                torch_ver = str(torch.__version__)
                torch_cuda = bool(torch.cuda.is_available())
            except Exception:
                pass

        # Check Silero v5 weights
        silero_pt = torch_home / "hub" / "v5_ru.pt"
        silero_alt = torch_home / "v5_ru.pt"
        silero_ready = (
            torch_installed
            and _has_module("omegaconf")
            and (silero_pt.is_file() or silero_alt.is_file() or _dir_has_large_files(torch_home, 40.0))
        )

        # Check GigaAM v3 ONNX
        gigaam_pkg = _has_module("onnx_asr")
        gigaam_cached = _dir_has_large_files(hf_home, 120.0) and any(
            "gigaam" in p.name.lower() for p in hf_home.rglob("*") if p.is_dir()
        )

        # Check Qwen3-TTS
        qwen_pkg = _has_module("qwen_tts")
        qwen_cached = any(
            "qwen3-tts" in p.name.lower() for p in (hf_home / "hub").glob("*") if p.is_dir()
        ) if (hf_home / "hub").is_dir() else False

        # Check ACE-Step 1.5
        ace_installed = self.music_client.is_installed()
        ace_venv = self.music_client.has_venv()
        ace_ckpt_dir = self.music_client.checkpoints_dir
        ace_models_ready = (
            (ace_ckpt_dir / "acestep-v15-turbo").is_dir()
            and (ace_ckpt_dir / "vae").is_dir()
            and (ace_ckpt_dir / "Qwen3-Embedding-0.6B").is_dir()
        )

        # Check MCP config / Playwright
        mcp_cfg = self.data_dir / "mcp_servers.json"

        items: list[dict[str, Any]] = [
            # 1. Core Python + uv
            {
                "id": "core_env",
                "title": "🐍 Базовая среда (Python 3.12 + uv + Git)",
                "category": "core",
                "required": True,
                "status": "ready" if (uv_bin and git_bin) else "warning",
                "summary": (
                    f"Python {platform.python_version()} · uv {'OK' if uv_bin else 'не найден'} · "
                    f"Git {'OK' if git_bin else 'не найден'} · Свободно {free_gb} ГБ"
                ),
                "why_needed": (
                    "Основа портативного запуска. «uv» быстро ставит Python-библиотеки внутрь папки проекта, "
                    "а «Git» нужен для скачивания музыкального движка ACE-Step 1.5."
                ),
                "manual_guide": (
                    "Скачать uv: https://docs.astral.sh/uv/getting-started/installation/\n"
                    "Скачать Git: https://git-scm.com/downloads\n"
                    "На Windows можно просто запустить scripts/start_windows.bat — он всё проверит сам."
                ),
                "disk_hint": "~150 МБ",
                "can_auto_install": False,
                "auto_action_label": "",
            },
            # 2. GPU & PyTorch CUDA
            {
                "id": "pytorch_cuda",
                "title": "🎮 Видеокарта NVIDIA и PyTorch CUDA",
                "category": "core",
                "required": False,
                "status": (
                    "ready"
                    if (torch_installed and (torch_cuda or gpu is None))
                    else ("warning" if gpu is not None else "missing")
                ),
                "summary": (
                    f"{gpu.name} ({gpu.total_vram_mb / 1024:.1f} ГБ VRAM) · PyTorch {torch_ver} "
                    f"({'CUDA активна ✅' if torch_cuda else 'только CPU ⚠️'})"
                    if gpu
                    else f"NVIDIA GPU не обнаружена (работа на CPU) · PyTorch {torch_ver or 'не установлен'}"
                ),
                "why_needed": (
                    "Ускоряет клонирование голоса (Qwen3-TTS) и нейросетевую озвучку в 10–30 раз. "
                    "Без видеокарты базовые Silero TTS и GigaAM STT всё равно будут отлично работать на процессоре!"
                ),
                "manual_guide": (
                    "Драйверы NVIDIA: https://www.nvidia.com/drivers\n"
                    "Ручная установка PyTorch CUDA 12.6:\n"
                    "uv pip install --python .venv torch torchaudio --index-url https://download.pytorch.org/whl/cu126"
                ),
                "disk_hint": "~2.6 ГБ",
                "can_auto_install": not (torch_installed and (torch_cuda or gpu is None)),
                "auto_action_label": "⚡ Установить PyTorch CUDA" if gpu else "⚡ Установить PyTorch",
            },
            # 3. Ollama App
            {
                "id": "ollama_app",
                "title": "🧠 Ollama (движок локального ИИ-ассистента)",
                "category": "llm",
                "required": True,
                "status": (
                    "ready"
                    if ollama_running
                    else ("stopped" if ollama_bin else "missing")
                ),
                "summary": (
                    f"Работает на {self.settings.ollama.base_url} ✅"
                    if ollama_running
                    else (
                        f"Установлена ({ollama_bin}), но сейчас не запущена"
                        if ollama_bin
                        else "Не установлена — нужна для диалога, поиска и авто-сочинения песен"
                    )
                ),
                "why_needed": (
                    "Локальный «мозг» ассистента: отвечает на вопросы, управляет ПК, ищет в интернете "
                    "и сочиняет тексты песен в Music Lab полностью офлайн."
                ),
                "manual_guide": (
                    "Официальный сайт: https://ollama.com/download\n"
                    "После установки модели автоматически сохраняются в портативную папку: "
                    f"{self.paths['ollama_models']}"
                ),
                "disk_hint": "~750 МБ",
                "can_auto_install": not ollama_running,
                "auto_action_label": "▶ Запустить Ollama" if ollama_bin else "⚡ Скачать и установить Ollama",
            },
            # 4. Ollama LLM Model
            {
                "id": "ollama_model",
                "title": "💬 Языковая модель (LLM) для общения",
                "category": "llm",
                "required": True,
                "status": "ready" if ollama_models else ("missing" if ollama_running else "warning"),
                "summary": (
                    f"Установлены модели: {', '.join(ollama_models[:4])}"
                    if ollama_models
                    else (
                        "Нет ни одной модели в Ollama — скачайте базовую модель"
                        if ollama_running
                        else "Сначала установите и запустите Ollama"
                    )
                ),
                "why_needed": (
                    "Сама нейросеть (например, Gemma / Qwen), которая понимает русский язык и ведёт беседу."
                ),
                "manual_guide": (
                    "Команда в терминале: ollama pull gemma3:4b (или qwen2.5:7b)\n"
                    "Если VPN/сеть блокирует `ollama pull`, скачайте любой .gguf с https://huggingface.co "
                    "(например gemma-4-E4B-it-GGUF) и выполните: ollama create my-model -f Modelfile"
                ),
                "disk_hint": "~3.3–5.0 ГБ",
                "can_auto_install": ollama_running and not bool(ollama_models),
                "auto_action_label": "⬇ Скачать базовую модель (gemma3:4b)",
            },
            # 5. STT GigaAM v3
            {
                "id": "stt_gigaam",
                "title": "🎧 Распознавание русской речи (GigaAM v3 ONNX)",
                "category": "speech",
                "required": True,
                "status": "ready" if (gigaam_pkg and gigaam_cached) else ("stopped" if gigaam_pkg else "missing"),
                "summary": (
                    "Готово к работе (CPU INT8, ~0.35с, 0 ГБ VRAM) ✅"
                    if (gigaam_pkg and gigaam_cached)
                    else (
                        "Библиотека установлена, веса скачаются при первом запуске или по кнопке"
                        if gigaam_pkg
                        else "Не установлена библиотека onnx-asr"
                    )
                ),
                "why_needed": (
                    "Лучшее локальное распознавание русской речи с пунктуацией — работает быстро на CPU и не занимает VRAM."
                ),
                "manual_guide": (
                    "Библиотека: uv pip install onnx-asr\n"
                    "Веса автоматически кэшируются в: " + str(hf_home)
                ),
                "disk_hint": "~240 МБ",
                "can_auto_install": not (gigaam_pkg and gigaam_cached),
                "auto_action_label": "⬇ Скачать и прогреть GigaAM v3",
            },
            # 6. TTS Silero v5
            {
                "id": "tts_silero",
                "title": "🗣️ Быстрая русская озвучка (Silero TTS v5, 14 голосов)",
                "category": "speech",
                "required": True,
                "status": "ready" if silero_ready else "missing",
                "summary": (
                    "Готово к работе (14 голосов, CPU, ~0.4с, 0 ГБ VRAM) ✅"
                    if silero_ready
                    else "Файл модели v5_ru.pt ещё не скачан"
                ),
                "why_needed": (
                    "Мгновенный живой голос ассистента на русском языке без нагрузки на видеокарту."
                ),
                "manual_guide": (
                    "Прямая ссылка на модель: https://models.silero.ai/models/tts/ru/v5_ru.pt\n"
                    f"Положите скачанный файл v5_ru.pt в папку: {torch_home / 'hub'}"
                ),
                "disk_hint": "~100 МБ",
                "can_auto_install": not silero_ready,
                "auto_action_label": "⬇ Скачать Silero v5 (100 МБ)",
            },
            # 7. TTS Qwen3-TTS
            {
                "id": "tts_qwen3",
                "title": "🧬 Клонирование голоса (Qwen3-TTS 0.6B)",
                "category": "speech",
                "required": False,
                "status": "ready" if (qwen_pkg and qwen_cached) else "missing",
                "summary": (
                    "Установлен и готов к клонированию голоса по образцу 5–15с ✅"
                    if (qwen_pkg and qwen_cached)
                    else (
                        "Библиотека установлена, веса скачаются при первом синтезе или по кнопке"
                        if qwen_pkg
                        else "Не установлен (опционально — для клонирования своего голоса)"
                    )
                ),
                "why_needed": (
                    "Позволяет записать 10 секунд своего голоса и озвучивать им любой текст на русском и других языках."
                ),
                "manual_guide": (
                    "Модели на HuggingFace: Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice и Qwen/Qwen3-TTS-12Hz-0.6B-Base\n"
                    f"Кэш моделей: {hf_home}"
                ),
                "disk_hint": "~2.6 ГБ",
                "can_auto_install": not (qwen_pkg and qwen_cached),
                "auto_action_label": "⚡ Установить Qwen3-TTS и скачать веса",
            },
            # 8. Music Lab ACE-Step 1.5 Environment
            {
                "id": "music_acestep_env",
                "title": "🎵 Музыкальная студия ACE-Step 1.5 (движок)",
                "category": "music",
                "required": False,
                "status": (
                    "ready"
                    if ace_running
                    else ("stopped" if (ace_installed and ace_venv) else "missing")
                ),
                "summary": (
                    f"Движок установлен и ЗАПУЩЕН на {self.music_client.base_url} ✅"
                    if ace_running
                    else (
                        "Установлен в data/ace-step/, но сервер остановлен"
                        if (ace_installed and ace_venv)
                        else "Не установлен (опционально — для генерации песен и музыки как в Suno)"
                    )
                ),
                "why_needed": (
                    "Открытая нейросеть генерации песен с вокалом, продолжением треков, перерисовкой и каверами."
                ),
                "manual_guide": (
                    "Репозиторий: https://github.com/ace-step/ACE-Step-1.5\n"
                    f"Установка вручную: git clone https://github.com/ace-step/ACE-Step-1.5 {self.music_client.install_dir}\n"
                    "Затем внутри папки: uv sync --python 3.12"
                ),
                "disk_hint": "~3.5 ГБ (окружение PyTorch)",
                "can_auto_install": not ace_running,
                "auto_action_label": (
                    "▶ Запустить сервер ACE-Step 1.5"
                    if (ace_installed and ace_venv)
                    else "⚡ Установить ACE-Step 1.5 автоматически"
                ),
            },
            # 9. Music Lab ACE-Step 1.5 Models
            {
                "id": "music_acestep_models",
                "title": "🎼 Веса нейросети ACE-Step 1.5 (DiT + VAE + 5Hz LM)",
                "category": "music",
                "required": False,
                "status": "ready" if ace_models_ready else "missing",
                "summary": (
                    f"Все основные веса на месте ({ace_ckpt_dir}) ✅"
                    if ace_models_ready
                    else f"Веса не скачаны — нужно ~11 ГБ (свободно {free_gb} ГБ)"
                ),
                "why_needed": (
                    "Обученные веса для генерации музыки (acestep-v15-turbo, vae, Qwen3-Embedding, 5Hz LM)."
                ),
                "manual_guide": (
                    "Репозиторий весов: https://huggingface.co/ACE-Step/Ace-Step1.5\n"
                    f"Папка хранения: {ace_ckpt_dir}"
                ),
                "disk_hint": "~11 ГБ",
                "can_auto_install": (ace_installed and ace_venv) and not ace_models_ready,
                "auto_action_label": "⬇ Скачать веса ACE-Step 1.5 (~11 ГБ)",
            },
            # 10. MCP & Web Chats (Node / Playwright)
            {
                "id": "mcp_automation",
                "title": "🖥️ Управление ПК и веб-чаты (Node.js + MCP)",
                "category": "automation",
                "required": False,
                "status": "ready" if (node_bin and npx_bin and mcp_cfg.is_file()) else "warning",
                "summary": (
                    f"Node.js + MCP настроены ({mcp_cfg.name}) ✅"
                    if (node_bin and npx_bin and mcp_cfg.is_file())
                    else (
                        "Node.js найден — нажмите «Настроить MCP» для генерации конфига"
                        if (node_bin and npx_bin)
                        else "Node.js не установлен (нужен только для веб-чатов Playwright MCP)"
                    )
                ),
                "why_needed": (
                    "Позволяет ассистенту управлять рабочим столом и открывать Telegram/WhatsApp Web в отдельном профиле браузера."
                ),
                "manual_guide": (
                    "Скачать Node.js LTS: https://nodejs.org/\n"
                    "Команда настройки: uv run --no-sync aifriend mcp-setup"
                ),
                "disk_hint": "~120 МБ",
                "can_auto_install": bool(node_bin and npx_bin and not mcp_cfg.is_file()),
                "auto_action_label": "🔧 Настроить MCP автоматически",
            },
        ]

        ready_count = sum(1 for it in items if it["status"] == "ready")
        missing_required = sum(1 for it in items if it["required"] and it["status"] != "ready")
        missing_any = sum(1 for it in items if it["status"] != "ready")

        return {
            "os": f"{platform.system()} {platform.release()}",
            "portable_mode": self.settings.app.portable_mode,
            "models_dir": str(models_dir),
            "data_dir": str(self.data_dir),
            "disk_free_gb": free_gb,
            "ready_count": ready_count,
            "total_count": len(items),
            "missing_required": missing_required,
            "missing_any": missing_any,
            "items": items,
        }

    async def run_install_action(
        self,
        component_id: str,
        *,
        on_progress: Callable[[str, float | None], None] | None = None,
    ) -> dict[str, Any]:
        """Automatically install, download, or start the requested component."""

        def report(msg: str, pct: float | None = None) -> None:
            if on_progress:
                on_progress(msg, pct)

        try:
            if component_id == "pytorch_cuda":
                return await self._install_pytorch(report)
            if component_id == "ollama_app":
                return await self._install_or_start_ollama(report)
            if component_id == "ollama_model":
                return await self._pull_ollama_model(report)
            if component_id == "stt_gigaam":
                return await self._setup_gigaam(report)
            if component_id == "tts_silero":
                return await self._setup_silero(report)
            if component_id == "tts_qwen3":
                return await self._setup_qwen3(report)
            if component_id == "music_acestep_env":
                return await self._setup_acestep_env(report)
            if component_id == "music_acestep_models":
                return await self._download_acestep_models(report)
            if component_id == "mcp_automation":
                return await self._setup_mcp(report)
            raise ValueError(f"Неизвестный компонент: {component_id}")
        except Exception as exc:
            diag = diagnose_setup_error(str(exc))
            return {"ok": False, "component_id": component_id, "diagnosis": diag.to_dict()}

    async def _run_subproc(
        self,
        cmd: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int = 1800,
    ) -> str:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(cwd) if cwd else None,
            env=env or os.environ.copy(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            out_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except TimeoutError as exc:
            proc.kill()
            raise RuntimeError(f"Команда превысила лимит времени ({timeout_sec}с): {' '.join(cmd)}") from exc
        output = out_bytes.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            raise RuntimeError(output or f"Процесс завершился с кодом {proc.returncode}")
        return output

    async def _install_pytorch(self, report: Callable[[str, float | None], None]) -> dict[str, Any]:
        uv_bin = shutil.which("uv")
        if not uv_bin:
            raise RuntimeError("Утилита uv не найдена в PATH.")
        gpu = detect_nvidia_gpu()
        report("Устанавливаю PyTorch + torchaudio...", 15.0)
        cmd = [uv_bin, "pip", "install", "--python", sys.executable, "torch", "torchaudio"]
        if gpu is not None:
            cmd.extend(["--index-url", "https://download.pytorch.org/whl/cu126"])
        await self._run_subproc(cmd)
        report("PyTorch успешно установлен!", 100.0)
        return {"ok": True, "message": "PyTorch установлен. Перезапустите AIFriend для активации CUDA."}

    async def _install_or_start_ollama(
        self, report: Callable[[str, float | None], None]
    ) -> dict[str, Any]:
        running, _ = await self._check_ollama()
        if running:
            return {"ok": True, "message": "Ollama уже работает."}

        ollama_bin = _find_ollama_bin()
        if not ollama_bin:
            system = platform.system().lower()
            if system == "windows":
                report("Скачиваю официальный установщик OllamaSetup.exe...", 20.0)
                installer = self.data_dir / "OllamaSetup.exe"
                curl_bin = shutil.which("curl.exe") or shutil.which("curl")
                url = "https://ollama.com/download/OllamaSetup.exe"
                if curl_bin:
                    await self._run_subproc([curl_bin, "-L", "-f", "-o", str(installer), url])
                else:
                    await asyncio.to_thread(urllib.request.urlretrieve, url, str(installer))
                report("Устанавливаю Ollama в тихом режиме...", 65.0)
                await self._run_subproc([str(installer), "/VERYSILENT", "/NORESTART"])
                installer.unlink(missing_ok=True)
                ollama_bin = _find_ollama_bin()
            else:
                report("Устанавливаю Ollama для Linux (официальный скрипт)...", 35.0)
                await self._run_subproc(["sh", "-c", "curl -fsSL https://ollama.com/install.sh | sh"])
                ollama_bin = _find_ollama_bin()

        if not ollama_bin:
            raise RuntimeError("Ollama установлена, но исполняемый файл не найден в PATH.")

        report("Запускаю локальный сервер Ollama...", 85.0)
        env = os.environ.copy()
        env["OLLAMA_MODELS"] = str(self.paths["ollama_models"])
        env["OLLAMA_HOST"] = "127.0.0.1:11434"
        gpu = detect_nvidia_gpu()
        if gpu is not None and not gpu.supports_bf16:
            env["OLLAMA_FLASH_ATTENTION"] = "0"
        subprocess.Popen(
            [ollama_bin, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(15):
            await asyncio.sleep(1.0)
            ok, _ = await self._check_ollama()
            if ok:
                report("Ollama запущена и готова!", 100.0)
                return {"ok": True, "message": "Ollama запущена и готова к работе."}
        raise RuntimeError("Ollama не ответила на http://127.0.0.1:11434 в течение 15 секунд.")

    async def _pull_ollama_model(
        self, report: Callable[[str, float | None], None]
    ) -> dict[str, Any]:
        ollama_bin = _find_ollama_bin()
        if not ollama_bin:
            raise RuntimeError("Ollama не найдена. Сначала установите и запустите Ollama.")
        model_name = "gemma3:4b"
        report(f"Скачиваю модель {model_name} через Ollama (~3.3 ГБ)...", 20.0)
        env = os.environ.copy()
        env["OLLAMA_MODELS"] = str(self.paths["ollama_models"])
        await self._run_subproc([ollama_bin, "pull", model_name], env=env, timeout_sec=3600)
        report(f"Модель {model_name} готова!", 100.0)
        return {"ok": True, "message": f"Модель {model_name} успешно загружена в Ollama."}

    async def _setup_gigaam(self, report: Callable[[str, float | None], None]) -> dict[str, Any]:
        uv_bin = shutil.which("uv")
        if not _has_module("onnx_asr") and uv_bin:
            report("Устанавливаю библиотеку onnx-asr...", 25.0)
            await self._run_subproc([uv_bin, "pip", "install", "--python", sys.executable, "onnx-asr"])
        report("Скачиваю и прогреваю веса GigaAM v3 INT8 (~240 МБ)...", 60.0)
        env = os.environ.copy()
        env["HF_HOME"] = str(self.paths["hf_home"])
        env["HF_HUB_DISABLE_XET"] = "1"
        await self._run_subproc(
            [
                sys.executable,
                "-c",
                "import onnx_asr; onnx_asr.load_model('gigaam-v3-e2e-rnnt', quantization='int8')",
            ],
            env=env,
        )
        report("GigaAM v3 готов!", 100.0)
        return {"ok": True, "message": "GigaAM v3 ONNX успешно установлен и готов."}

    async def _setup_silero(self, report: Callable[[str, float | None], None]) -> dict[str, Any]:
        uv_bin = shutil.which("uv")
        if not _has_module("omegaconf") and uv_bin:
            report("Устанавливаю omegaconf...", 20.0)
            await self._run_subproc([uv_bin, "pip", "install", "--python", sys.executable, "omegaconf"])
        hub_dir = self.paths["torch_home"] / "hub"
        hub_dir.mkdir(parents=True, exist_ok=True)
        dest = hub_dir / "v5_ru.pt"
        url = "https://models.silero.ai/models/tts/ru/v5_ru.pt"
        report("Скачиваю русскую голосовую модель Silero v5 (~100 МБ)...", 50.0)
        curl_bin = shutil.which("curl.exe") or shutil.which("curl")
        if curl_bin:
            await self._run_subproc([curl_bin, "-L", "-f", "-o", str(dest), url])
        else:
            await asyncio.to_thread(urllib.request.urlretrieve, url, str(dest))
        if not dest.is_file() or dest.stat().st_size < 10_000_000:
            dest.unlink(missing_ok=True)
            raise RuntimeError("Скачанный файл v5_ru.pt повреждён или пустой.")
        report("Silero TTS v5 готов!", 100.0)
        return {"ok": True, "message": "Silero TTS v5 (14 голосов) успешно скачан и готов!"}

    async def _setup_qwen3(self, report: Callable[[str, float | None], None]) -> dict[str, Any]:
        uv_bin = shutil.which("uv")
        if not _has_module("qwen_tts"):
            if not uv_bin:
                raise RuntimeError("Утилита uv не найдена в PATH.")
            report("Устанавливаю библиотеку qwen-tts...", 20.0)
            await self._run_subproc(
                [
                    uv_bin,
                    "pip",
                    "install",
                    "--python",
                    sys.executable,
                    "qwen-tts",
                    "huggingface-hub==0.36.2",
                ]
            )
        report("Скачиваю веса Qwen3-TTS 0.6B (~2.6 ГБ, HF_HUB_DISABLE_XET=1)...", 55.0)
        env = os.environ.copy()
        env["HF_HOME"] = str(self.paths["hf_home"])
        env["HF_HUB_DISABLE_XET"] = "1"
        await self._run_subproc(
            [
                sys.executable,
                "-c",
                (
                    "from huggingface_hub import snapshot_download; "
                    "snapshot_download('Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice'); "
                    "snapshot_download('Qwen/Qwen3-TTS-12Hz-0.6B-Base')"
                ),
            ],
            env=env,
            timeout_sec=3600,
        )
        report("Qwen3-TTS 0.6B готов!", 100.0)
        return {"ok": True, "message": "Qwen3-TTS установлен и веса загружены."}

    async def _setup_acestep_env(
        self, report: Callable[[str, float | None], None]
    ) -> dict[str, Any]:
        if self.music_client.is_installed() and self.music_client.has_venv():
            report("Запускаю сервер ACE-Step 1.5...", 50.0)
            self.music_client.start_sidecar()
            for _ in range(25):
                await asyncio.sleep(1.0)
                if await self.music_client.is_running():
                    report("Сервер ACE-Step 1.5 запущен!", 100.0)
                    return {"ok": True, "message": "Сервер ACE-Step 1.5 успешно запущен!"}
            raise RuntimeError("Сервер ACE-Step 1.5 не ответил на http://127.0.0.1:8001 за 25с.")

        git_bin = shutil.which("git")
        uv_bin = shutil.which("uv")
        if not git_bin:
            raise RuntimeError("Git не найден. Установите Git: https://git-scm.com/downloads")
        if not uv_bin:
            raise RuntimeError("uv не найден. Установите uv: https://docs.astral.sh/uv/")

        install_dir = self.music_client.install_dir
        if not self.music_client.is_installed():
            report("Клонирую репозиторий ACE-Step 1.5...", 20.0)
            install_dir.parent.mkdir(parents=True, exist_ok=True)
            await self._run_subproc(
                [git_bin, "clone", "--depth", "1", "https://github.com/ace-step/ACE-Step-1.5.git", str(install_dir)]
            )

        # Link checkpoints dir into portable models_dir/ace-step if not already linked
        ckpt_link = install_dir / "checkpoints"
        ckpt_target = self.music_client.checkpoints_dir
        ckpt_target.mkdir(parents=True, exist_ok=True)
        if not ckpt_link.exists():
            if platform.system().lower() == "windows":
                await self._run_subproc(
                    ["cmd", "/c", "mklink", "/J", str(ckpt_link), str(ckpt_target)]
                )
            else:
                ckpt_link.symlink_to(ckpt_target, target_is_directory=True)

        report("Устанавливаю изолированное окружение ACE-Step 1.5 (uv sync --python 3.12)...", 55.0)
        await self._run_subproc([uv_bin, "sync", "--python", "3.12"], cwd=install_dir, timeout_sec=3600)
        report("Окружение ACE-Step 1.5 готово!", 100.0)
        return {"ok": True, "message": "ACE-Step 1.5 успешно установлен!"}

    async def _download_acestep_models(
        self, report: Callable[[str, float | None], None]
    ) -> dict[str, Any]:
        venv_py = self.music_client._venv_python()
        if not venv_py:
            raise RuntimeError("Сначала установите окружение ACE-Step 1.5.")
        report("Скачиваю веса ACE-Step 1.5 (~11 ГБ, HF_HUB_DISABLE_XET=1)...", 20.0)
        env = os.environ.copy()
        env["HF_HOME"] = str(self.paths["hf_home"])
        env["HF_HUB_DISABLE_XET"] = "1"
        env["ACESTEP_PROJECT_ROOT"] = str(self.music_client.install_dir)
        await self._run_subproc(
            [
                str(venv_py),
                "-c",
                (
                    "from acestep.model_downloader import ensure_main_model, ensure_lm_model; "
                    "ensure_main_model(); ensure_lm_model('acestep-5Hz-lm-0.6B')"
                ),
            ],
            cwd=self.music_client.install_dir,
            env=env,
            timeout_sec=7200,
        )
        report("Веса ACE-Step 1.5 скачаны!", 100.0)
        return {"ok": True, "message": "Все веса ACE-Step 1.5 успешно загружены."}

    async def _setup_mcp(self, report: Callable[[str, float | None], None]) -> dict[str, Any]:
        from aifriend.mcp_hub import sync_mcp_configuration

        report("Создаю портативную конфигурацию MCP серверов...", 50.0)
        manifest_path, servers = sync_mcp_configuration(self.settings)
        report("MCP серверы настроены!", 100.0)
        return {
            "ok": True,
            "message": f"Настроено {len(servers)} MCP-серверов ({manifest_path.name}).",
        }

    async def list_model_catalog(self, active_music_model: str = "acestep-v15-turbo") -> dict[str, Any]:
        """Return installed & available LLM, Vision, and Music models for 1-click switching/updating."""
        ollama_ok, ollama_models = await self._check_ollama()
        ckpt_dir = self.music_client.checkpoints_dir
        downloaded_ckpts = sorted(
            p.name for p in ckpt_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
        ) if ckpt_dir.exists() else []

        music_catalog = [
            {
                "id": "acestep-v15-turbo",
                "name": "ACE-Step 1.5 Turbo (рекомендуется)",
                "steps_hint": "8 шагов",
                "description": "Быстрая и стабильная модель, отлично работает на RTX 2080 Ti (11 ГБ).",
                "downloaded": (ckpt_dir / "acestep-v15-turbo").is_dir(),
                "active": active_music_model == "acestep-v15-turbo",
            },
            {
                "id": "acestep-v15-sft",
                "name": "ACE-Step 1.5 SFT (студийное качество)",
                "steps_hint": "32–50 шагов",
                "description": (
                    "Максимальная детализация вокала и аранжировки (дольше рендерится; "
                    "веса ~4.5 ГБ догрузятся автоматически при первом запуске)."
                ),
                "downloaded": (ckpt_dir / "acestep-v15-sft").is_dir(),
                "active": active_music_model == "acestep-v15-sft",
            },
            {
                "id": "acestep-v15-base",
                "name": "ACE-Step 1.5 Base (экспериментальная)",
                "steps_hint": "32–50 шагов",
                "description": "Базовая модель с широким разнообразием тембров и поддержкой LoRA.",
                "downloaded": (ckpt_dir / "acestep-v15-base").is_dir(),
                "active": active_music_model == "acestep-v15-base",
            },
            {
                "id": "acestep-v15-turbo-shift3",
                "name": "ACE-Step 1.5 Turbo Shift-3",
                "steps_hint": "8 шагов",
                "description": "Вариант Turbo с более агрессивной динамикой и чёткими барабанами.",
                "downloaded": (ckpt_dir / "acestep-v15-turbo-shift3").is_dir(),
                "active": active_music_model == "acestep-v15-turbo-shift3",
            },
        ]

        recommended_ollama = [
            {
                "id": "gemma3:4b",
                "role": "Лёгкая LLM + Vision",
                "size": "~3.3 ГБ",
                "note": "Быстрая модель с поддержкой картинок, оставляет много VRAM.",
            },
            {
                "id": "qwen2.5:7b",
                "role": "Умный русский диалог + инструменты",
                "size": "~4.7 ГБ",
                "note": "Отличный русский язык, хорошо вызывает команды ПК.",
            },
            {
                "id": "qwen2.5vl:7b",
                "role": "Зрение (Vision) + экран",
                "size": "~6.0 ГБ",
                "note": "Точно читает мелкий текст и интерфейсы на скриншотах.",
            },
            {
                "id": "qwen3:8b",
                "role": "Универсальная LLM нового поколения",
                "size": "~5.2 ГБ",
                "note": "Сильное рассуждение, сочинение песен и диалог.",
            },
        ]

        return {
            "models_dir": str(self.models_dir),
            "ollama_running": ollama_ok,
            "ollama_installed": ollama_models,
            "ollama_recommended": recommended_ollama,
            "music_active_model": active_music_model,
            "music_checkpoints_dir": str(ckpt_dir),
            "music_downloaded_dirs": downloaded_ckpts,
            "music_catalog": music_catalog,
        }

    async def pull_ollama_model_by_name(
        self,
        model_name: str,
        report: Callable[[str, float | None], None] | None = None,
    ) -> dict[str, Any]:
        clean = model_name.strip()
        if not clean:
            raise ValueError("Укажите название модели Ollama, например qwen2.5:7b.")
        ollama_bin = _find_ollama_bin()
        if not ollama_bin:
            raise RuntimeError("Ollama не установлена. Сначала установите её в Мастере настройки.")
        if report:
            report(f"Скачиваю / обновляю модель Ollama «{clean}»...", 20.0)
        env = os.environ.copy()
        env["OLLAMA_MODELS"] = str(self.paths["ollama_models"])
        await self._run_subproc([ollama_bin, "pull", clean], env=env, timeout_sec=3600)
        if report:
            report(f"Модель «{clean}» готова!", 100.0)
        return {"ok": True, "model": clean, "message": f"Модель «{clean}» скачана и готова к выбору!"}

    async def update_acestep_engine(
        self,
        report: Callable[[str, float | None], None] | None = None,
    ) -> dict[str, Any]:
        install_dir = self.music_client.install_dir
        if not (install_dir / ".git").exists():
            raise RuntimeError("ACE-Step 1.5 не установлен через git в data/ace-step/.")
        git_bin = shutil.which("git")
        if not git_bin:
            raise RuntimeError("Git не найден в PATH.")
        if report:
            report("Проверяю обновления ACE-Step 1.5 (git pull)...", 35.0)
        out = await self._run_subproc([git_bin, "pull", "--ff-only"], cwd=install_dir, timeout_sec=300)
        if report:
            report("ACE-Step 1.5 обновлён!", 100.0)
        return {"ok": True, "output": out, "message": f"Обновление ACE-Step 1.5 завершено: {out[:220]}"}
