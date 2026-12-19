"""Cross-platform full-duplex audio I/O (sounddevice WASAPI / PipeWire / ALSA) with barge-in."""

from __future__ import annotations

import asyncio
import io
import threading
import wave
from collections.abc import AsyncIterator
from typing import Any

import numpy as np


class AcousticEchoGate:
    """
    Lightweight cross-platform software echo suppression gate.
    Tracks recent speaker playback RMS energy so microphone input during playback
    requires higher voice energy (or headphones/OS AEC) to trigger barge-in.
    """

    def __init__(self, *, enabled: bool = True, barge_in_ratio: float = 1.6) -> None:
        self.enabled = enabled
        self.barge_in_ratio = barge_in_ratio
        self._lock = threading.Lock()
        self._playback_rms = 0.0
        self._is_playing = False

    def set_playback_state(self, playing: bool, rms: float = 0.0) -> None:
        with self._lock:
            self._is_playing = playing
            self._playback_rms = rms if playing else 0.0

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._is_playing

    def should_suppress(self, mic_chunk: np.ndarray) -> bool:
        """Return True if the mic chunk is likely speaker echo rather than user barge-in."""
        if not self.enabled:
            return False
        with self._lock:
            if not self._is_playing:
                return False
            ref_rms = self._playback_rms

        arr = np.asarray(mic_chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return True
        mic_rms = float(np.sqrt(np.mean(arr * arr)))
        # Allow strong near-field speech (barge-in) to pass while blocking speaker echo
        threshold = max(0.035, ref_rms * self.barge_in_ratio)
        return mic_rms < threshold


class InterruptibleAudioPlayer:
    """Plays WAV bytes asynchronously with instant stop/barge-in support."""

    def __init__(
        self,
        echo_gate: AcousticEchoGate | None = None,
        *,
        output_device: int | None = None,
    ) -> None:
        self.echo_gate = echo_gate or AcousticEchoGate(enabled=False)
        self.output_device = output_device
        self._stop_event = threading.Event()
        self._play_lock = threading.Lock()

    def stop(self) -> None:
        """Immediately halt active audio playback."""
        self._stop_event.set()
        self.echo_gate.set_playback_state(False, 0.0)
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass

    def play_wav_sync(self, wav_bytes: bytes) -> bool:
        """Play mono/stereo 16-bit WAV bytes synchronously; returns False if interrupted."""
        import sounddevice as sd

        self._stop_event.clear()
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

        audio = pcm.astype(np.float32) / 32768.0
        if channels > 1:
            audio = audio.reshape(-1, channels)

        rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
        with self._play_lock:
            if self._stop_event.is_set():
                return False
            self.echo_gate.set_playback_state(True, rms)
            try:
                sd.play(audio, samplerate=sr, device=self.output_device, blocking=False)
                duration = (len(audio) / float(sr)) if sr > 0 else 0.0
                elapsed = 0.0
                step = 0.05
                while elapsed < duration:
                    if self._stop_event.is_set():
                        sd.stop()
                        return False
                    self._stop_event.wait(step)
                    elapsed += step
                return not self._stop_event.is_set()
            finally:
                self.echo_gate.set_playback_state(False, 0.0)

    async def play_wav(self, wav_bytes: bytes) -> bool:
        return await asyncio.to_thread(self.play_wav_sync, wav_bytes)


def list_audio_devices() -> dict[str, list[dict[str, Any]]]:
    """Return available cross-platform microphone & speaker devices via sounddevice."""
    inputs: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []
    try:
        import sounddevice as sd

        default_in, default_out = sd.default.device
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        seen_in: set[str] = set()
        seen_out: set[str] = set()

        for idx, dev in enumerate(devices):
            name = str(dev.get("name", f"Device {idx}")).strip()
            api_idx = int(dev.get("hostapi", 0))
            api_name = (
                str(hostapis[api_idx].get("name", "")) if 0 <= api_idx < len(hostapis) else ""
            )
            label = f"{name} [{api_name}]" if api_name else name
            if int(dev.get("max_input_channels", 0)) > 0 and label not in seen_in:
                seen_in.add(label)
                inputs.append(
                    {
                        "id": idx,
                        "name": label,
                        "is_default": idx == default_in,
                    }
                )
            if int(dev.get("max_output_channels", 0)) > 0 and label not in seen_out:
                seen_out.add(label)
                outputs.append(
                    {
                        "id": idx,
                        "name": label,
                        "is_default": idx == default_out,
                    }
                )
    except Exception:
        pass
    return {"inputs": inputs, "outputs": outputs}


async def stream_microphone(
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    block_ms: int = 64,
    device: int | None = None,
    stop_event: asyncio.Event | None = None,
) -> AsyncIterator[np.ndarray]:
    """Yield 1D float32 microphone audio chunks asynchronously across Windows & Linux."""
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=64)
    blocksize = int(sample_rate * block_ms / 1000)

    def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info, status
        mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
        try:
            loop.call_soon_threadsafe(queue.put_nowait, mono)
        except Exception:
            pass

    with sd.InputStream(
        samplerate=sample_rate,
        channels=channels,
        dtype="float32",
        blocksize=blocksize,
        device=device,
        callback=_callback,
    ):
        while stop_event is None or not stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(queue.get(), timeout=0.2)
                yield chunk
            except TimeoutError:
                continue
