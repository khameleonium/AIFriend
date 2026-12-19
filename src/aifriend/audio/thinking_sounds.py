"""Lightweight synthesized 'thinking' chime and cached spoken filler phrases."""

from __future__ import annotations

import random
from collections.abc import Awaitable, Callable
from functools import lru_cache

import numpy as np

from aifriend.speech.base import float_audio_to_wav_bytes

_GENERAL_FILLERS: tuple[str, ...] = (
    "Секундочку...",
    "Так, сейчас...",
    "Дай подумать...",
)

_WEB_FILLERS: tuple[str, ...] = (
    "Секунду, проверю...",
    "Сейчас посмотрю в сети...",
)


@lru_cache(maxsize=4)
def generate_thinking_chime_wav(sample_rate: int = 24000, volume: float = 0.16) -> bytes:
    """Generate a gentle, pleasant sci-fi/Jarvis two-note ambient chime (~0.42s WAV)."""
    dur = 0.42
    n = int(sample_rate * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    # Soft harmonic fifth (A4 440Hz -> E5 659.25Hz gentle swell) with smooth envelope
    half = n // 2
    wave = np.zeros(n, dtype=np.float32)

    t1 = t[:half]
    env1 = np.sin(np.pi * t1 / (dur / 2.0)) ** 1.4
    wave[:half] = (
        0.75 * np.sin(2.0 * np.pi * 440.0 * t1) + 0.25 * np.sin(2.0 * np.pi * 880.0 * t1)
    ) * env1

    t2 = t[half:] - (dur / 2.0)
    env2 = np.sin(np.pi * t2 / (dur / 2.0)) ** 1.6
    wave[half:] = (
        0.75 * np.sin(2.0 * np.pi * 587.33 * t2) + 0.25 * np.sin(2.0 * np.pi * 880.0 * t2)
    ) * env2

    peak = float(np.max(np.abs(wave))) or 1.0
    audio = (wave / peak) * float(max(0.02, min(0.5, volume)))
    wav_bytes, _ = float_audio_to_wav_bytes(audio.astype(np.float32), sample_rate)
    return wav_bytes


class ThinkingFillerCache:
    """Caches synthesized short spoken fillers per (voice_key, phrase) in RAM."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], bytes] = {}

    async def get_filler_wav(
        self,
        *,
        voice_key: str,
        is_web: bool,
        synthesize_fn: Callable[[str], Awaitable[bytes]],
    ) -> bytes:
        phrases = _WEB_FILLERS if is_web else _GENERAL_FILLERS
        phrase = random.choice(phrases)
        cache_key = (voice_key, phrase)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        wav = await synthesize_fn(phrase)
        self._cache[cache_key] = wav
        return wav
