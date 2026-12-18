"""Async streaming voice dialogue loop connecting Mic -> Speech Server -> OpenJarvis -> Speaker."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import httpx
import numpy as np

from aifriend.audio.duplex import AcousticEchoGate, InterruptibleAudioPlayer, stream_microphone
from aifriend.audio.vad import SpeechSegmenter, VADConfig
from aifriend.audio.wake_word import WakeWordMatcher
from aifriend.config import Settings
from aifriend.jarvis_bridge import JarvisBridge
from aifriend.speech.base import float_audio_to_wav_bytes
from aifriend.speech.text_normalizer import split_sentences

VoiceState = Literal["IDLE", "STANDBY", "LISTENING", "THINKING", "SPEAKING", "FOLLOWUP"]


@dataclass(frozen=True)
class VoiceEvent:
    state: VoiceState
    detail: str = ""
    user_text: str | None = None
    assistant_text: str | None = None
    mic_level: float | None = None


class VoiceAssistantLoop:
    """
    Event-driven cross-platform voice dialogue orchestrator:
    Mic -> EchoGate -> Silero/TEN VAD -> STT -> OpenJarvis -> TTS -> Speaker.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        on_event: Callable[[VoiceEvent], None] | None = None,
        load_neural_vad: bool = True,
    ) -> None:
        self.settings = settings
        self.on_event = on_event
        self.speech_base_url = (
            f"http://{settings.speech_server.host}:{settings.speech_server.port}"
        )
        self.echo_gate = AcousticEchoGate(enabled=settings.audio.aec_enabled)
        self.player = InterruptibleAudioPlayer(echo_gate=self.echo_gate)
        self.matcher = WakeWordMatcher(
            wake_words=settings.audio.wake_words,
            stop_words=settings.audio.stop_words,
        )
        self.segmenter = SpeechSegmenter(
            VADConfig(
                engine=settings.audio.vad_engine,
                sample_rate=settings.audio.sample_rate,
            ),
            load_neural=load_neural_vad,
        )
        self.state: VoiceState = "IDLE"
        self._stop_event = asyncio.Event()
        self._cancel_turn = asyncio.Event()
        self._followup_until: float = 0.0

    def _emit(
        self,
        state: VoiceState,
        detail: str = "",
        *,
        user_text: str | None = None,
        assistant_text: str | None = None,
        mic_level: float | None = None,
    ) -> None:
        self.state = state
        if self.on_event:
            self.on_event(
                VoiceEvent(
                    state=state,
                    detail=detail,
                    user_text=user_text,
                    assistant_text=assistant_text,
                    mic_level=mic_level,
                )
            )

    def cancel_active_turn(self) -> None:
        """Immediately interrupt active LLM/TTS turn (barge-in or Esc)."""
        self._cancel_turn.set()
        self.player.stop()
        self._emit("STANDBY", "Остановлено")

    def stop(self) -> None:
        self._stop_event.set()
        self.cancel_active_turn()
        self._emit("IDLE", "Выключено")

    async def transcribe_utterance(self, audio_f32: np.ndarray) -> str:
        wav_bytes, _ = float_audio_to_wav_bytes(audio_f32, self.settings.audio.sample_rate)
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.speech_base_url}/v1/audio/transcriptions",
                data={"language": self.settings.app.language},
                files={"file": ("utterance.wav", wav_bytes, "audio/wav")},
            )
            resp.raise_for_status()
            return str(resp.json().get("text", "")).strip()

    async def synthesize_sentence(self, sentence: str) -> bytes:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.speech_base_url}/v1/audio/speech",
                json={
                    "model": self.settings.speech_server.tts.engine,
                    "input": sentence,
                    "voice": self.settings.speech_server.tts.default_voice_preset,
                },
            )
            resp.raise_for_status()
            return resp.content

    async def process_user_text(self, query: str, bridge: JarvisBridge) -> str:
        """Query OpenJarvis, split response into sentences, synthesize and play with barge-in."""
        self._cancel_turn.clear()
        self._emit("THINKING", "Думаю...", user_text=query)

        result = await asyncio.to_thread(bridge.ask, query)
        reply = str(result.get("content") or "").strip()
        if not reply or self._cancel_turn.is_set():
            return reply

        self._emit("SPEAKING", "Отвечаю...", assistant_text=reply)
        for sentence in split_sentences(reply):
            if self._cancel_turn.is_set():
                break
            wav_bytes = await self.synthesize_sentence(sentence)
            if self._cancel_turn.is_set():
                break
            finished = await self.player.play_wav(wav_bytes)
            if not finished:
                break

        if not self._cancel_turn.is_set():
            self._followup_until = time.monotonic() + self.settings.audio.followup_window_sec
            self._emit("FOLLOWUP", "Жду продолжения...")
        return reply

    async def handle_utterance(
        self,
        audio_f32: np.ndarray,
        bridge: JarvisBridge,
        *,
        require_wake_word: bool = True,
    ) -> str | None:
        """Transcribe a segmented utterance, check wake/stop intent, and reply if matched."""
        transcript = await self.transcribe_utterance(audio_f32)
        if not transcript:
            return None

        match = self.matcher.analyze_transcript(transcript)
        if match.is_stop:
            self.cancel_active_turn()
            return None

        in_followup = time.monotonic() <= self._followup_until
        if require_wake_word and not in_followup and match.wake_word is None:
            return None

        query = match.cleaned_query or transcript
        if not query:
            self._followup_until = time.monotonic() + self.settings.audio.followup_window_sec
            self._emit("FOLLOWUP", "Слушаю вопрос...")
            return None

        return await self.process_user_text(query, bridge)

    async def run_forever(self, *, require_wake_word: bool = True) -> None:
        """Main continuous microphone loop."""
        self._stop_event.clear()
        self._emit("STANDBY", f"Слушаю ({self.segmenter.backend_name})...")
        with JarvisBridge(self.settings) as bridge:
            async for chunk in stream_microphone(
                sample_rate=self.settings.audio.sample_rate,
                channels=self.settings.audio.channels,
                stop_event=self._stop_event,
            ):
                if self.echo_gate.should_suppress(chunk):
                    continue
                if self.echo_gate.is_playing:
                    # Strong near-field user voice detected during playback -> barge-in!
                    self.cancel_active_turn()

                utterance = self.segmenter.push_chunk(chunk)
                if utterance is not None:
                    await self.handle_utterance(
                        utterance,
                        bridge,
                        require_wake_word=require_wake_word,
                    )
