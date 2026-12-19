"""Async streaming voice dialogue loop connecting Mic -> Speech Server -> OpenJarvis -> Speaker."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

import httpx
import numpy as np

from aifriend.assistant import AssistantSession
from aifriend.audio.duplex import AcousticEchoGate, InterruptibleAudioPlayer, stream_microphone
from aifriend.audio.thinking_sounds import ThinkingFillerCache, generate_thinking_chime_wav
from aifriend.audio.vad import SpeechSegmenter, VADConfig
from aifriend.audio.wake_word import WakeWordMatcher
from aifriend.config import Settings
from aifriend.jarvis_bridge import JarvisBridge
from aifriend.speech.base import float_audio_to_wav_bytes
from aifriend.speech.text_normalizer import clean_text_for_speech, split_sentences

VoiceState = Literal["IDLE", "STANDBY", "LISTENING", "THINKING", "SPEAKING", "FOLLOWUP"]


@dataclass(frozen=True)
class VoiceEvent:
    state: VoiceState
    detail: str = ""
    user_text: str | None = None
    assistant_text: str | None = None
    assistant_partial: bool = False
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
        session: AssistantSession | None = None,
        transcribe_fn: Callable[[np.ndarray], Awaitable[str]] | None = None,
        synthesize_fn: Callable[[str], Awaitable[bytes]] | None = None,
        input_device: int | None = None,
        output_device: int | None = None,
        web_mode: str = "auto",
        speak_replies: bool = True,
        prefetch_pipeline: bool = True,
        thinking_cue: Literal["none", "chime", "filler"] = "none",
    ) -> None:
        self.settings = settings
        self.on_event = on_event
        self.session = session
        self._transcribe_fn = transcribe_fn
        self._synthesize_fn = synthesize_fn
        self.input_device = input_device
        self.output_device = output_device
        self.web_mode = web_mode
        self.speak_replies = speak_replies
        self.prefetch_pipeline = prefetch_pipeline
        self.thinking_cue: Literal["none", "chime", "filler"] = thinking_cue
        self._filler_cache = ThinkingFillerCache()
        self.speech_base_url = (
            f"http://{settings.speech_server.host}:{settings.speech_server.port}"
        )
        self.echo_gate = AcousticEchoGate(enabled=settings.audio.aec_enabled)
        self.player = InterruptibleAudioPlayer(
            echo_gate=self.echo_gate,
            output_device=output_device,
        )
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
        assistant_partial: bool = False,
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
                    assistant_partial=assistant_partial,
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
        if self._transcribe_fn is not None:
            return (await self._transcribe_fn(audio_f32)).strip()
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
        if self._synthesize_fn is not None:
            return await self._synthesize_fn(sentence)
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

    async def process_user_text(
        self,
        query: str,
        bridge: JarvisBridge | None = None,
    ) -> str:
        """Stream LLM reply sentence-by-sentence into TTS & speaker with instant barge-in."""
        self._cancel_turn.clear()
        self._emit("THINKING", "Думаю...", user_text=query)

        if self.session is not None:
            spoken_parts: list[str] = []
            used_web = False
            first_audio_ready = asyncio.Event()
            will_search = (
                self.session.should_use_web(query, self.web_mode)
                if hasattr(self.session, "should_use_web")
                else False
            )

            async def _thinking_watcher() -> None:
                if not self.speak_replies or self.thinking_cue == "none":
                    return
                delay = 0.45 if will_search else 0.85
                try:
                    await asyncio.wait_for(first_audio_ready.wait(), timeout=delay)
                    return  # First sentence arrived fast — no cue needed!
                except TimeoutError:
                    pass
                if self._cancel_turn.is_set() or first_audio_ready.is_set():
                    return
                try:
                    if self.thinking_cue == "chime":
                        cue_wav = generate_thinking_chime_wav()
                    else:
                        voice_key = (
                            f"{self.settings.speech_server.tts.engine}:"
                            f"{self.settings.speech_server.tts.default_voice_preset}"
                        )
                        cue_wav = await self._filler_cache.get_filler_wav(
                            voice_key=voice_key,
                            is_web=will_search,
                            synthesize_fn=self.synthesize_sentence,
                        )
                    if not self._cancel_turn.is_set() and not first_audio_ready.is_set():
                        await self.player.play_wav(cue_wav)
                except Exception:
                    pass

            cue_task = asyncio.create_task(_thinking_watcher())

            def _join_parts(parts: list[str]) -> str:
                out = ""
                for chunk in parts:
                    if not chunk:
                        continue
                    if not out or chunk.startswith("\n"):
                        out += chunk
                    else:
                        out += " " + chunk
                return out.strip()

            if self.prefetch_pipeline and self.speak_replies:
                # Parallel Producer (LLM -> HUD text -> TTS) & Consumer (Speaker)
                audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=4)

                async def _producer() -> None:
                    nonlocal used_web
                    try:
                        async for sentence, web_flag in self.session.stream_sentences(
                            query, web_mode=self.web_mode
                        ):
                            if self._cancel_turn.is_set():
                                break
                            used_web = web_flag
                            spoken_parts.append(sentence)
                            current_text = _join_parts(spoken_parts)
                            detail = "Отвечаю (с веб-поиском)..." if used_web else "Отвечаю..."
                            self._emit(
                                "SPEAKING",
                                detail,
                                assistant_text=current_text,
                                assistant_partial=True,
                            )
                            if not clean_text_for_speech(sentence):
                                continue
                            wav_bytes = await self.synthesize_sentence(sentence)
                            if self._cancel_turn.is_set():
                                break
                            first_audio_ready.set()
                            await audio_queue.put(wav_bytes)
                    finally:
                        first_audio_ready.set()
                        await audio_queue.put(None)

                async def _consumer() -> None:
                    while True:
                        wav_bytes = await audio_queue.get()
                        if wav_bytes is None or self._cancel_turn.is_set():
                            break
                        finished = await self.player.play_wav(wav_bytes)
                        if not finished:
                            self._cancel_turn.set()
                            break

                prod_task = asyncio.create_task(_producer())
                cons_task = asyncio.create_task(_consumer())
                await asyncio.gather(prod_task, cons_task)
            else:
                async for sentence, web_flag in self.session.stream_sentences(
                    query, web_mode=self.web_mode
                ):
                    if self._cancel_turn.is_set():
                        break
                    used_web = web_flag
                    spoken_parts.append(sentence)
                    current_text = _join_parts(spoken_parts)
                    detail = "Отвечаю (с веб-поиском)..." if used_web else "Отвечаю..."
                    self._emit(
                        "SPEAKING",
                        detail,
                        assistant_text=current_text,
                        assistant_partial=True,
                    )
                    if self.speak_replies and clean_text_for_speech(sentence):
                        wav_bytes = await self.synthesize_sentence(sentence)
                        if self._cancel_turn.is_set():
                            break
                        first_audio_ready.set()
                        finished = await self.player.play_wav(wav_bytes)
                        if not finished:
                            break
                first_audio_ready.set()

            if not cue_task.done():
                cue_task.cancel()
            reply = _join_parts(spoken_parts)
            if reply:
                self._emit("SPEAKING", "Готово", assistant_text=reply, assistant_partial=False)
        else:
            if bridge is None:
                raise RuntimeError("Either session or bridge must be provided.")
            result = await asyncio.to_thread(bridge.ask, query)
            reply = str(result.get("content") or "").strip()
            if not reply or self._cancel_turn.is_set():
                return reply

            self._emit("SPEAKING", "Отвечаю...", assistant_text=reply)
            if self.speak_replies:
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
        bridge: JarvisBridge | None = None,
        *,
        require_wake_word: bool = True,
    ) -> str | None:
        """Transcribe a segmented utterance, check wake/stop intent, and reply if matched."""
        self._emit("LISTENING", "Распознаю речь...")
        transcript = await self.transcribe_utterance(audio_f32)
        if not transcript:
            self._emit("STANDBY", f"Слушаю ({self.segmenter.backend_name})...")
            return None

        match = self.matcher.analyze_transcript(transcript)
        if match.is_stop:
            self.cancel_active_turn()
            return None

        in_followup = time.monotonic() <= self._followup_until
        if require_wake_word and not in_followup and match.wake_word is None:
            words = ", ".join(self.settings.audio.wake_words)
            self._emit("STANDBY", f"Жду ключевое слово ({words})...")
            return None

        query = match.cleaned_query or transcript
        if not query:
            self._followup_until = time.monotonic() + self.settings.audio.followup_window_sec
            self._emit("FOLLOWUP", "Слушаю вопрос...")
            return None

        return await self.process_user_text(query, bridge)

    async def run_forever(self, *, require_wake_word: bool = True) -> None:
        """Main continuous microphone loop with live mic-level metering."""
        self._stop_event.clear()
        self._emit("STANDBY", f"Слушаю ({self.segmenter.backend_name})...")
        last_meter_ts = 0.0

        async def _consume(bridge: JarvisBridge | None) -> None:
            nonlocal last_meter_ts
            async for chunk in stream_microphone(
                sample_rate=self.settings.audio.sample_rate,
                channels=self.settings.audio.channels,
                device=self.input_device,
                stop_event=self._stop_event,
            ):
                now = time.monotonic()
                if now - last_meter_ts >= 0.18:
                    rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
                    level = min(1.0, round(rms * 8.0, 3))
                    last_meter_ts = now
                    if self.on_event:
                        self.on_event(VoiceEvent(state=self.state, detail="", mic_level=level))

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

        if self.session is not None:
            await _consume(None)
        else:
            with JarvisBridge(self.settings) as bridge:
                await _consume(bridge)
