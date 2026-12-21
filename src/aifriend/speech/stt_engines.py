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

    def is_loaded(self) -> bool:
        return self._model is not None

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        language: str = "ru",
        **kwargs: Any,
    ) -> TranscriptionResult:
        del kwargs
        with self._lock:
            start = time.perf_counter()
            model = self._ensure_loaded()
            result = model.recognize(str(audio_path))
            text = result if isinstance(result, str) else str(result)
            return TranscriptionResult(
                text=text.strip(),
                language=language or "ru",
                elapsed_sec=round(time.perf_counter() - start, 3),
                engine=self.engine_id,
            )

    def unload(self) -> None:
        acquired = self._lock.acquire(timeout=1.5)
        try:
            self._model = None
        finally:
            if acquired:
                self._lock.release()


class FasterWhisperSTTEngine(BaseSTTEngine):
    """Multilingual Russian + English (code/tech terms) STT via faster-whisper."""

    engine_id = "faster_whisper"
    AVAILABLE_MODELS: tuple[str, ...] = ("large-v3-turbo", "medium", "small", "base")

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
        self._loaded_model_size: str | None = None
        self._lock = threading.Lock()

    def is_loaded(self) -> bool:
        return self._model is not None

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

    def _ensure_loaded(self, model_size: str | None = None) -> Any:
        wanted = (model_size or self.model_size).strip() or "large-v3-turbo"
        if self._model is not None and self._loaded_model_size == wanted:
            return self._model
        if self._model is not None:
            self._model = None
            release_torch_cuda_cache()

        from faster_whisper import WhisperModel

        self.model_size = wanted
        target_device = self.device
        if target_device == "auto":
            try:
                self._model = WhisperModel(
                    wanted,
                    device="cuda",
                    compute_type=self.compute_type,
                )
                self._loaded_model_size = wanted
                return self._model
            except Exception:
                target_device = "cpu"

        ct = "int8" if target_device == "cpu" else self.compute_type
        self._model = WhisperModel(wanted, device=target_device, compute_type=ct)
        self._loaded_model_size = wanted
        return self._model

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        language: str = "ru",
        model_size: str | None = None,
        task: str = "transcribe",
        beam_size: int = 5,
        vad_filter: bool = True,
        initial_prompt: str = "",
    ) -> TranscriptionResult:
        with self._lock:
            start = time.perf_counter()
            model = self._ensure_loaded(model_size)
            eff_lang = None if (not language or language.lower() == "auto") else language.strip()
            eff_task = "translate" if task == "translate" else "transcribe"
            eff_beam = max(1, min(10, int(beam_size or 5)))
            kwargs: dict[str, Any] = {
                "language": eff_lang,
                "task": eff_task,
                "beam_size": eff_beam,
                "vad_filter": bool(vad_filter),
                "condition_on_previous_text": False,
            }
            if initial_prompt and initial_prompt.strip():
                kwargs["initial_prompt"] = initial_prompt.strip()
            segments, seg_info = model.transcribe(str(audio_path), **kwargs)
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            detected_lang = getattr(seg_info, "language", None) or eff_lang or "auto"
            return TranscriptionResult(
                text=text,
                language=str(detected_lang),
                elapsed_sec=round(time.perf_counter() - start, 3),
                engine=self.engine_id,
            )

    def unload(self) -> None:
        acquired = self._lock.acquire(timeout=1.5)
        try:
            self._model = None
            self._loaded_model_size = None
            release_torch_cuda_cache()
        finally:
            if acquired:
                self._lock.release()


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

    def unload_engine(self, engine_id: str) -> bool:
        eng = self.engines.get(engine_id)
        if eng is None:
            return False
        eng.unload()
        return True

    def unload_all(self) -> None:
        for eng in self.engines.values():
            eng.unload()
