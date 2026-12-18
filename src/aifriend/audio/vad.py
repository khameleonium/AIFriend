"""Neural Voice Activity Detection (Silero VAD / TEN VAD via ONNX) with RMS fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class VADConfig:
    engine: str = "silero_vad"  # silero_vad | ten_vad | rms
    sample_rate: int = 16000
    speech_threshold: float = 0.45
    rms_fallback_threshold: float = 0.012
    min_silence_ms: int = 750
    min_speech_ms: int = 250
    pre_roll_ms: int = 400


class SpeechSegmenter:
    """
    Stateful streaming VAD segmenter that emits complete speech utterances
    without brittle fixed energy thresholds.
    """

    def __init__(self, config: VADConfig | None = None, *, load_neural: bool = True) -> None:
        self.config = config or VADConfig()
        self._vad_model: Any = None
        self._neural_available = False
        if load_neural and self.config.engine in ("silero_vad", "ten_vad"):
            self._try_load_neural_vad()

        self._pre_roll: list[np.ndarray] = []
        self._speech_chunks: list[np.ndarray] = []
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0

        sr = self.config.sample_rate
        self._max_pre_roll_samples = int(sr * self.config.pre_roll_ms / 1000)
        self._min_silence_samples = int(sr * self.config.min_silence_ms / 1000)
        self._min_speech_samples = int(sr * self.config.min_speech_ms / 1000)

    @property
    def backend_name(self) -> str:
        return self.config.engine if self._neural_available else "rms_fallback"

    @property
    def is_speaking(self) -> bool:
        return self._in_speech

    def _try_load_neural_vad(self) -> None:
        try:
            import onnx_asr

            model_key = "ten-vad" if self.config.engine == "ten_vad" else "silero-vad"
            self._vad_model = onnx_asr.load_vad(model_key)
            self._neural_available = True
        except Exception:
            self._vad_model = None
            self._neural_available = False

    def chunk_has_speech(self, chunk_f32: np.ndarray) -> tuple[bool, float]:
        """Return (is_speech, level_or_prob) for a 1D float32 audio chunk."""
        arr = np.asarray(chunk_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return False, 0.0

        rms = float(np.sqrt(np.mean(arr * arr)))
        if self._neural_available and self._vad_model is not None:
            try:
                segments = list(
                    self._vad_model.segment_batch(
                        arr[None, :],
                        np.array([arr.size], dtype=np.int64),
                        threshold=self.config.speech_threshold,
                    )
                )
                has_seg = bool(segments and len(segments[0]) > 0)
                return has_seg, max(rms, 0.8 if has_seg else 0.0)
            except Exception:
                pass

        return rms >= self.config.rms_fallback_threshold, rms

    def reset(self) -> None:
        self._pre_roll.clear()
        self._speech_chunks.clear()
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0

    def push_chunk(self, chunk_f32: np.ndarray) -> np.ndarray | None:
        """
        Feed a float32 audio chunk. Returns a complete 1D float32 utterance array
        when end-of-speech silence is reached, or None while still listening/idle.
        """
        arr = np.asarray(chunk_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return None

        is_speech, _ = self.chunk_has_speech(arr)

        if not self._in_speech:
            self._pre_roll.append(arr.copy())
            self._trim_pre_roll()
            if is_speech:
                self._in_speech = True
                self._speech_chunks = list(self._pre_roll)
                self._pre_roll.clear()
                self._speech_samples = arr.size
                self._silence_samples = 0
            return None

        # Currently inside an utterance
        self._speech_chunks.append(arr.copy())
        if is_speech:
            self._speech_samples += arr.size
            self._silence_samples = 0
            return None

        self._silence_samples += arr.size
        if self._silence_samples >= self._min_silence_samples:
            utterance: np.ndarray | None = None
            if self._speech_samples >= self._min_speech_samples and self._speech_chunks:
                utterance = np.concatenate(self._speech_chunks)
            self.reset()
            return utterance

        return None

    def _trim_pre_roll(self) -> None:
        total = sum(c.size for c in self._pre_roll)
        while len(self._pre_roll) > 1 and total > self._max_pre_roll_samples:
            removed = self._pre_roll.pop(0)
            total -= removed.size
