"""Core protocols, dataclasses, and audio helpers for AIFriend Speech Engine."""

from __future__ import annotations

import io
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class BuiltinVoice:
    id: str
    name: str
    gender: str = ""
    description: str = ""


@dataclass(frozen=True)
class EngineInfo:
    id: str
    name: str
    kind: Literal["stt", "tts"]
    installed: bool
    supports_russian: bool
    supports_cloning: bool
    vram_gb: float
    requires_llm_unload: bool
    install_hint: str
    notes: str
    builtin_voices: tuple[BuiltinVoice, ...] = ()


@dataclass(frozen=True)
class TTSRequest:
    text: str
    engine: str = "silero_v5"
    voice: str = "default"
    language: str = "ru"
    speed: float = 1.0
    reference_audio: Path | None = None
    reference_text: str | None = None
    instructions: str | None = None


@dataclass(frozen=True)
class SynthesisResult:
    wav_bytes: bytes
    sample_rate: int
    duration_sec: float
    elapsed_sec: float
    engine: str
    voice: str

    @property
    def rtf(self) -> float:
        return (self.elapsed_sec / self.duration_sec) if self.duration_sec > 0 else 0.0


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str
    elapsed_sec: float
    engine: str


class BaseSTTEngine(ABC):
    engine_id: str = "base_stt"

    @abstractmethod
    def info(self) -> EngineInfo:
        """Return engine metadata and availability."""

    @abstractmethod
    def transcribe_file(self, audio_path: Path, *, language: str = "ru") -> TranscriptionResult:
        """Transcribe an audio file (WAV/FLAC/OGG/MP3) to text."""

    def unload(self) -> None:  # noqa: B027
        """Release resident GPU/RAM memory if loaded."""


class BaseTTSEngine(ABC):
    engine_id: str = "base_tts"

    @abstractmethod
    def info(self) -> EngineInfo:
        """Return engine metadata and availability."""

    @abstractmethod
    def synthesize(self, request: TTSRequest) -> SynthesisResult:
        """Synthesize Russian/multilingual speech and return WAV bytes + metrics."""

    def unload(self) -> None:  # noqa: B027
        """Release resident GPU/RAM memory if loaded."""


def float_audio_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> tuple[bytes, float]:
    """Encode a 1D float32 [-1.0, 1.0] or int16 numpy array into mono 16-bit PCM WAV bytes."""
    arr = np.asarray(audio)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if arr.dtype != np.int16:
        arr = (np.clip(arr.astype(np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)

    duration_sec = len(arr) / float(sample_rate) if sample_rate > 0 else 0.0
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())
    return buf.getvalue(), duration_sec


def release_torch_cuda_cache() -> None:
    """Safely release PyTorch CUDA cache if torch is installed."""
    try:
        import gc

        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
