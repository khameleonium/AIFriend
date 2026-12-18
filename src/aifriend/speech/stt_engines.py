"""Pluggable local STT engines: GigaAM v3 (ONNX) and faster-whisper (large-v3-turbo)."""

from __future__ import annotations

import importlib.util
import threading
import time
from pathlib import Path
from typing import Any

from aifriend.config import Settings
from aifriend.speech.base import (
    BaseSTTEngine,
    EngineInfo,
    TranscriptionResult,
    release_torch_cuda_cache,
)


class GigaAMOnnxSTTEngine(BaseSTTEngine):
    """Russian SOTA local ASR via `onnx-asr` (GigaAM v3 e2e_rnnt with built-in punctuation)."""

    engine_id = "gigaam_v3"

    def __init__(
        self,
        model_name: str = "gigaam-v3-e2e-rnnt",
        quantization: str | None = "int8",
    ) -> None:
        self.model_name = model_name
        self.quantization = quantization
        self._model: Any = None
        self._lock = threading.Lock()

    def info(self) -> EngineInfo:
        installed = importlib.util.find_spec("onnx_asr") is not None
        return EngineInfo(
            id=self.engine_id,
            name="GigaAM v3 (Sber / ONNX)",
            kind="stt",
            installed=installed,
            supports_russian=True,
            supports_cloning=False,
            vram_gb=0.4,
            requires_llm_unload=False,
            install_hint="uv sync --extra speech-stt",
            notes="Лучший локальный STT для русского: быстрый, MIT, пунктуация из коробки.",
        )

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        import onnx_asr

        self._model = onnx_asr.load_model(self.model_name, quantization=self.quantization)
        return self._model

    def transcribe_file(self, audio_path: Path, *, language: str = "ru") -> TranscriptionResult:
        with self._lock:
            start = time.perf_counter()
            model = self._ensure_loaded()
            result = model.recognize(str(audio_path))
            text = result if isinstance(result, str) else str(result)
            return TranscriptionResult(
                text=text.strip(),
                language=language,
                elapsed_sec=round(time.perf_counter() - start, 3),
                engine=self.engine_id,
            )

    def unload(self) -> None:
        with self._lock:
            self._model = None


class FasterWhisperSTTEngine(BaseSTTEngine):
    """Multilingual Russian + English (code/tech terms) STT via faster-whisper large-v3-turbo."""

    engine_id = "faster_whisper"

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "int8_float16",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model: Any = None
        self._lock = threading.Lock()

    def info(self) -> EngineInfo:
        installed = importlib.util.find_spec("faster_whisper") is not None
        return EngineInfo(
            id=self.engine_id,
            name=f"Faster-Whisper ({self.model_size})",
            kind="stt",
            installed=installed,
            supports_russian=True,
            supports_cloning=False,
            vram_gb=1.6,
            requires_llm_unload=False,
            install_hint="uv sync --extra speech-stt",
            notes="Мультиязычный STT (хорош для смеси русского и английских IT-терминов).",
        )

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        target_device = self.device
        if target_device == "auto":
            try:
                self._model = WhisperModel(
                    self.model_size,
                    device="cuda",
                    compute_type=self.compute_type,
                )
                return self._model
            except Exception:
                target_device = "cpu"

        ct = "int8" if target_device == "cpu" else self.compute_type
        self._model = WhisperModel(self.model_size, device=target_device, compute_type=ct)
        return self._model

    def transcribe_file(self, audio_path: Path, *, language: str = "ru") -> TranscriptionResult:
        with self._lock:
            start = time.perf_counter()
            model = self._ensure_loaded()
            segments, _ = model.transcribe(
                str(audio_path),
                language=language or None,
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            return TranscriptionResult(
                text=text,
                language=language,
                elapsed_sec=round(time.perf_counter() - start, 3),
                engine=self.engine_id,
            )

    def unload(self) -> None:
        with self._lock:
            self._model = None
            release_torch_cuda_cache()


class STTManager:
    """Registry of pluggable STT engines."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.engines: dict[str, BaseSTTEngine] = {
            "gigaam_v3": GigaAMOnnxSTTEngine(),
            "faster_whisper": FasterWhisperSTTEngine(
                model_size=settings.speech_server.stt.whisper_model,
                device=settings.speech_server.stt.device,
                compute_type=settings.speech_server.stt.whisper_compute_type,
            ),
        }

    def list_infos(self) -> list[EngineInfo]:
        return [eng.info() for eng in self.engines.values()]

    def get(self, engine_id: str | None = None) -> BaseSTTEngine:
        key = engine_id or self.settings.speech_server.stt.engine
        if key not in self.engines:
            raise ValueError(f"Unknown STT engine: {key}")
        return self.engines[key]

    def unload_all(self) -> None:
        for eng in self.engines.values():
            eng.unload()
