"""Pluggable local & hybrid TTS engines with Turing (FP16) safety and voice cloning."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from aifriend.config import Settings
from aifriend.speech.base import (
    BaseTTSEngine,
    BuiltinVoice,
    EngineInfo,
    SynthesisResult,
    TTSRequest,
    float_audio_to_wav_bytes,
    release_torch_cuda_cache,
)
from aifriend.speech.text_normalizer import clean_text_for_speech


def _resolve_torch_device(preferred: str) -> str:
    import torch

    if preferred == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_torch_dtype(device: str, configured: str) -> Any:
    """Strictly avoid bfloat16 on Turing (RTX 2080 Ti) — use float16 on CUDA or float32 on CPU."""
    import torch

    if device == "cpu":
        return torch.float32
    return torch.float16 if configured == "float16" else torch.float32


class Qwen3TTSEngine(BaseTTSEngine):
    """Alibaba Qwen3-TTS (0.6B) supporting zero-shot cloning and 9 CustomVoice speakers."""

    engine_id = "qwen3_tts"
    CLONE_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    CUSTOM_VOICE_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    BUILTIN_VOICES: tuple[BuiltinVoice, ...] = (
        BuiltinVoice("Ryan", "Ryan — мужской, динамичный", "male", "Чёткий ритм, универсальный"),
        BuiltinVoice("Aiden", "Aiden — мужской, мягкий", "male", "Спокойный молодой тембр"),
        BuiltinVoice("Eric", "Eric — мужской, энергичный", "male", "Живая интонация"),
        BuiltinVoice("Dylan", "Dylan — мужской, ровный", "male", "Сдержанный и чистый"),
        BuiltinVoice("Uncle_Fu", "Uncle Fu — мужской, глубокий", "male", "Низкий взрослый бас"),
        BuiltinVoice("Serena", "Serena — женский, тёплый", "female", "Мягкий и дружелюбный"),
        BuiltinVoice("Vivian", "Vivian — женский, выразительный", "female", "Яркий и чёткий"),
        BuiltinVoice("Ono_Anna", "Ono Anna — женский, лёгкий", "female", "Живой и игривый"),
        BuiltinVoice("Sohee", "Sohee — женский, эмоциональный", "female", "Тёплая экспрессия"),
    )

    def __init__(
        self,
        model_id: str | None = None,
        device: str = "auto",
        dtype: str = "float16",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self._model: Any = None
        self._loaded_model_id: str | None = None
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()

    def info(self) -> EngineInfo:
        installed = importlib.util.find_spec("qwen_tts") is not None
        return EngineInfo(
            id=self.engine_id,
            name="Qwen3-TTS (0.6B, BF16/SDPA)",
            kind="tts",
            installed=installed,
            supports_russian=True,
            supports_cloning=True,
            vram_gb=2.2,
            requires_llm_unload=False,
            install_hint="uv pip install qwen-tts",
            notes="Родной русский, 9 встроенных голосов + клонирование по 3–10 сек образца.",
            builtin_voices=self.BUILTIN_VOICES,
        )

    def request_cancel(self) -> None:
        """Signal any active Qwen3-TTS generation loop to abort immediately."""
        self._cancel_event.set()

    def is_loaded(self) -> bool:
        return self._model is not None

    @staticmethod
    def _resolve_model_source(repo_id: str) -> str:
        """Prefer complete local HF snapshot so transformers never stalls on online API checks."""
        if Path(repo_id).exists():
            return repo_id
        try:
            from huggingface_hub import snapshot_download

            snap = Path(snapshot_download(repo_id, local_files_only=True))
            has_weights = any(snap.glob("*.safetensors")) or any(snap.glob("*.bin"))
            if has_weights:
                return str(snap)
        except Exception:
            pass
        return repo_id

    @staticmethod
    def _calc_max_new_tokens(chunk_text: str) -> int:
        """
        Qwen3-TTS runs at 12 Hz (12 tokens = 1 sec of audio). Russian speech is ~13 chars/sec.
        Bounding ``max_new_tokens`` prevents runaway 2048-token loops if EOS is missed.
        """
        est_sec = max(2.5, len(chunk_text) / 10.5)
        return max(72, min(420, int(round(est_sec * 12 * 1.45)) + 36))

    @staticmethod
    def _split_chunks(text: str, max_chars: int = 210) -> list[str]:
        import re

        sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]
        if not sentences:
            return [text]
        chunks: list[str] = []
        buf = ""
        for s in sentences:
            if buf and len(buf) + 1 + len(s) > max_chars:
                chunks.append(buf)
                buf = s
            else:
                buf = f"{buf} {s}".strip() if buf else s
        if buf:
            chunks.append(buf)
        return chunks

    def _build_stopping_criteria(self) -> Any:
        from transformers import StoppingCriteria, StoppingCriteriaList

        cancel_ev = self._cancel_event

        class _CancelCriteria(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                return cancel_ev.is_set()

        return StoppingCriteriaList([_CancelCriteria()])

    def _ensure_loaded(self, target_model_id: str) -> Any:
        if self._model is not None and self._loaded_model_id == target_model_id:
            return self._model
        if self._model is not None:
            self._model = None
            release_torch_cuda_cache()

        import torch
        from qwen_tts import Qwen3TTSModel

        dev = _resolve_torch_device(self.device)
        # Qwen3-TTS overflows into NaN/CUDA assert in FP16 on Turing (RTX 2080 Ti).
        # PyTorch 2.7+ BF16 emulation uses half the VRAM of FP32 (~2.06 GB vs 4.11 GB)
        # and avoids spilling into slow system RAM on 11 GB GPUs!
        dt = torch.bfloat16 if dev == "cuda" else torch.float32
        source_path = self._resolve_model_source(target_model_id)

        self._model = Qwen3TTSModel.from_pretrained(
            source_path,
            device_map=dev,
            dtype=dt,
            attn_implementation="sdpa",
        )
        self._loaded_model_id = target_model_id
        return self._model

    def synthesize(self, request: TTSRequest) -> SynthesisResult:
        text = clean_text_for_speech(request.text)
        if not text:
            wav, dur = float_audio_to_wav_bytes(np.zeros(0, dtype=np.float32), 24000)
            return SynthesisResult(wav, 24000, dur, 0.0, self.engine_id, request.voice)

        with self._lock:
            self._cancel_event.clear()
            start = time.perf_counter()
            lang = "Russian" if request.language.startswith("ru") else "Auto"
            has_ref = bool(request.reference_audio and request.reference_audio.exists())
            target_id = self.model_id or (
                self.CLONE_MODEL_ID if has_ref else self.CUSTOM_VOICE_MODEL_ID
            )
            model = self._ensure_loaded(target_id)
            if self._cancel_event.is_set():
                raise InterruptedError("Синтез речи остановлен пользователем.")

            chunks = self._split_chunks(text, max_chars=210)
            stop_criteria = self._build_stopping_criteria()
            clone_prompt: Any = None
            if has_ref and len(chunks) > 1 and hasattr(model, "create_voice_clone_prompt"):
                try:
                    clone_prompt = model.create_voice_clone_prompt(
                        ref_audio=str(request.reference_audio),
                        ref_text=request.reference_text or "",
                        x_vector_only_mode=not bool(request.reference_text),
                    )
                except Exception:
                    clone_prompt = None

            audio_parts: list[np.ndarray] = []
            sr_out = 24000
            custom_speakers = {v.id for v in self.BUILTIN_VOICES}
            speaker = request.voice if request.voice in custom_speakers else "Ryan"

            for idx, chunk in enumerate(chunks):
                if self._cancel_event.is_set():
                    raise InterruptedError("Синтез речи остановлен пользователем.")
                max_toks = self._calc_max_new_tokens(chunk)
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_toks,
                    "stopping_criteria": stop_criteria,
                }
                if has_ref:
                    if clone_prompt is not None:
                        wavs, sr = model.generate_voice_clone(
                            text=chunk,
                            language=lang,
                            voice_clone_prompt=clone_prompt,
                            **gen_kwargs,
                        )
                    else:
                        wavs, sr = model.generate_voice_clone(
                            text=chunk,
                            language=lang,
                            ref_audio=str(request.reference_audio),
                            ref_text=request.reference_text or "",
                            x_vector_only_mode=not bool(request.reference_text),
                            **gen_kwargs,
                        )
                else:
                    wavs, sr = model.generate_custom_voice(
                        text=chunk,
                        language=lang,
                        speaker=speaker,
                        instruct=request.instructions or "",
                        **gen_kwargs,
                    )
                if self._cancel_event.is_set():
                    raise InterruptedError("Синтез речи остановлен пользователем.")
                sr_out = int(sr)
                piece = np.asarray(
                    wavs[0] if isinstance(wavs, (list, tuple)) else wavs,
                    dtype=np.float32,
                ).reshape(-1)
                if piece.size:
                    audio_parts.append(piece)
                    if idx < len(chunks) - 1:
                        audio_parts.append(np.zeros(int(sr_out * 0.14), dtype=np.float32))

            merged = np.concatenate(audio_parts) if audio_parts else np.zeros(0, dtype=np.float32)
            wav_bytes, dur = float_audio_to_wav_bytes(merged, sr_out)
            return SynthesisResult(
                wav_bytes=wav_bytes,
                sample_rate=sr_out,
                duration_sec=round(dur, 3),
                elapsed_sec=round(time.perf_counter() - start, 3),
                engine=self.engine_id,
                voice=request.voice,
            )

    def unload(self) -> None:
        self._cancel_event.set()
        acquired = self._lock.acquire(timeout=2.0)
        try:
            self._model = None
            self._loaded_model_id = None
            release_torch_cuda_cache()
        finally:
            if acquired:
                self._lock.release()


class ChatterboxTTSEngine(BaseTTSEngine):
    """Resemble AI Chatterbox Multilingual (zero-shot Russian voice cloning)."""

    engine_id = "chatterbox"

    def __init__(self, device: str = "auto") -> None:
        self.device = device
        self._model: Any = None
        self._lock = threading.Lock()

    def info(self) -> EngineInfo:
        installed = importlib.util.find_spec("chatterbox") is not None
        return EngineInfo(
            id=self.engine_id,
            name="Chatterbox Multilingual (Resemble AI)",
            kind="tts",
            installed=installed,
            supports_russian=True,
            supports_cloning=True,
            vram_gb=3.5,
            requires_llm_unload=False,
            install_hint="uv pip install chatterbox-tts",
            notes="Живая естественная интонация и клонирование голоса на русском.",
        )

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        dev = _resolve_torch_device(self.device)
        self._model = ChatterboxMultilingualTTS.from_pretrained(device=dev)
        return self._model

    def synthesize(self, request: TTSRequest) -> SynthesisResult:
        text = clean_text_for_speech(request.text)
        if not text:
            wav, dur = float_audio_to_wav_bytes(np.zeros(0, dtype=np.float32), 24000)
            return SynthesisResult(wav, 24000, dur, 0.0, self.engine_id, request.voice)

        with self._lock:
            start = time.perf_counter()
            model = self._ensure_loaded()
            kwargs: dict[str, Any] = {"language_id": request.language[:2]}
            if request.reference_audio and request.reference_audio.exists():
                kwargs["audio_prompt_path"] = str(request.reference_audio)
            tensor = model.generate(text, **kwargs)
            audio = tensor.squeeze().detach().cpu().numpy()
            sr = int(getattr(model, "sr", 24000))
            wav_bytes, dur = float_audio_to_wav_bytes(audio, sr)
            return SynthesisResult(
                wav_bytes=wav_bytes,
                sample_rate=sr,
                duration_sec=round(dur, 3),
                elapsed_sec=round(time.perf_counter() - start, 3),
                engine=self.engine_id,
                voice=request.voice,
            )

    def unload(self) -> None:
        with self._lock:
            self._model = None
            release_torch_cuda_cache()


class F5TTSEngine(BaseTTSEngine):
    """F5-TTS Diffusion Flow-Matching voice cloning (supports Russian fine-tune)."""

    engine_id = "f5_tts"

    def __init__(self, device: str = "auto") -> None:
        self.device = device
        self._api: Any = None
        self._lock = threading.Lock()

    def info(self) -> EngineInfo:
        installed = importlib.util.find_spec("f5_tts") is not None
        return EngineInfo(
            id=self.engine_id,
            name="F5-TTS (Flow Matching)",
            kind="tts",
            installed=installed,
            supports_russian=True,
            supports_cloning=True,
            vram_gb=3.0,
            requires_llm_unload=True,
            install_hint="uv pip install f5-tts",
            notes="Отлично для экспериментов и выразительной озвучки по референсу + тексту.",
        )

    def _ensure_loaded(self) -> Any:
        if self._api is not None:
            return self._api
        from f5_tts.api import F5TTS

        dev = _resolve_torch_device(self.device)
        self._api = F5TTS(device=dev)
        return self._api

    def synthesize(self, request: TTSRequest) -> SynthesisResult:
        if not request.reference_audio or not request.reference_audio.exists():
            raise ValueError("F5-TTS требует референсный аудиофайл голоса (5–15 сек).")
        text = clean_text_for_speech(request.text)
        with self._lock:
            start = time.perf_counter()
            api = self._ensure_loaded()
            wav, sr, _ = api.infer(
                ref_file=str(request.reference_audio),
                ref_text=request.reference_text or "",
                gen_text=text,
                speed=request.speed,
            )
            wav_bytes, dur = float_audio_to_wav_bytes(np.asarray(wav), int(sr))
            return SynthesisResult(
                wav_bytes=wav_bytes,
                sample_rate=int(sr),
                duration_sec=round(dur, 3),
                elapsed_sec=round(time.perf_counter() - start, 3),
                engine=self.engine_id,
                voice=request.voice,
            )

    def unload(self) -> None:
        with self._lock:
            self._api = None
            release_torch_cuda_cache()


class FishSpeechHTTPEngine(BaseTTSEngine):
    """Bridge adapter to a local Fish Speech / OpenAudio API server (isolated environment)."""

    engine_id = "fish_speech"

    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (base_url or os.environ.get("FISH_SPEECH_URL", "http://127.0.0.1:8080"))
        self.base_url = self.base_url.rstrip("/")

    def info(self) -> EngineInfo:
        reachable = False
        try:
            resp = httpx.get(f"{self.base_url}/v1/health", timeout=0.6)
            reachable = resp.status_code < 500
        except httpx.HTTPError:
            reachable = False
        return EngineInfo(
            id=self.engine_id,
            name="Fish Speech (Local API)",
            kind="tts",
            installed=reachable,
            supports_russian=True,
            supports_cloning=True,
            vram_gb=8.0,
            requires_llm_unload=True,
            install_hint="Запустите локальный сервер Fish Speech на http://127.0.0.1:8080",
            notes="Высокое качество клонирования; рекомендуется запускать в режиме Voice Lab.",
        )

    def synthesize(self, request: TTSRequest) -> SynthesisResult:
        text = clean_text_for_speech(request.text)
        start = time.perf_counter()
        payload: dict[str, Any] = {"text": text, "format": "wav"}
        if request.reference_audio and request.reference_audio.exists():
            import base64

            ref_b64 = base64.b64encode(request.reference_audio.read_bytes()).decode("ascii")
            payload["references"] = [
                {"audio": ref_b64, "text": request.reference_text or ""},
            ]
        resp = httpx.post(f"{self.base_url}/v1/tts", json=payload, timeout=60.0)
        resp.raise_for_status()
        wav_bytes = resp.content
        import wave

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate()
            dur = wf.getnframes() / float(sr) if sr else 0.0
        return SynthesisResult(
            wav_bytes=wav_bytes,
            sample_rate=sr,
            duration_sec=round(dur, 3),
            elapsed_sec=round(time.perf_counter() - start, 3),
            engine=self.engine_id,
            voice=request.voice,
        )


class SileroV5TTSEngine(BaseTTSEngine):
    """Ultra-fast CPU/GPU Russian TTS (0 GB VRAM on CPU) with 14 vocal presets via SSML."""

    engine_id = "silero_v5"
    SPEAKERS = ("aidar", "eugene", "baya", "kseniya", "xenia")
    # Maps preset_id -> (base_speaker, ssml_pitch, default_rate_mult)
    VOICE_PROFILES: dict[str, tuple[str, str | None, float]] = {
        "aidar": ("aidar", None, 1.0),
        "aidar_deep": ("aidar", "low", 0.96),
        "aidar_bass": ("aidar", "x-low", 0.92),
        "aidar_young": ("aidar", "high", 1.06),
        "eugene": ("eugene", None, 1.0),
        "eugene_deep": ("eugene", "low", 0.95),
        "eugene_story": ("eugene", "low", 0.86),
        "baya": ("baya", None, 1.0),
        "baya_soft": ("baya", "low", 0.94),
        "baya_bright": ("baya", "high", 1.05),
        "kseniya": ("kseniya", None, 1.0),
        "kseniya_warm": ("kseniya", "low", 0.96),
        "xenia": ("xenia", None, 1.0),
        "xenia_energetic": ("xenia", "high", 1.08),
    }
    BUILTIN_VOICES: tuple[BuiltinVoice, ...] = (
        BuiltinVoice("aidar", "Айдар — мужской, уверенный", "male", "Чёткая русская дикция"),
        BuiltinVoice("aidar_deep", "Айдар Диктор — мужской, низкий", "male", "Глубокий баритон"),
        BuiltinVoice("aidar_bass", "Айдар Кинобас — мужской, очень низкий", "male", "Мощный бас"),
        BuiltinVoice("aidar_young", "Айдар Молодой — мужской, бодрый", "male", "Живой и лёгкий"),
        BuiltinVoice("eugene", "Евгений — мужской, спокойный", "male", "Мягкий диктор"),
        BuiltinVoice("eugene_deep", "Евгений Баритон — мужской, тёплый", "male", "Низкий тембр"),
        BuiltinVoice("eugene_story", "Евгений Рассказчик — неторопливый", "male", "Аудиокниги"),
        BuiltinVoice("baya", "Бая — женский, мягкий", "female", "Разговорный"),
        BuiltinVoice("baya_soft", "Бая Нежный — женский, спокойный", "female", "Мягкий тембр"),
        BuiltinVoice("baya_bright", "Бая Звонкий — женский, весёлый", "female", "Лёгкий высокий"),
        BuiltinVoice("kseniya", "Ксения — женский, чёткий", "female", "Строгий диктор"),
        BuiltinVoice("kseniya_warm", "Ксения Тёплая — женский, мягкий", "female", "Спокойный"),
        BuiltinVoice("xenia", "Ксения Живая (xenia) — естественный", "female", "Живая речь"),
        BuiltinVoice("xenia_energetic", "Ксения Бодрая — энергичный", "female", "Яркий быстрый"),
    )

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._model: Any = None
        self._lock = threading.Lock()

    def info(self) -> EngineInfo:
        installed = importlib.util.find_spec("torch") is not None
        return EngineInfo(
            id=self.engine_id,
            name="Silero TTS v5 (CPU/GPU, 0 ГБ VRAM)",
            kind="tts",
            installed=installed,
            supports_russian=True,
            supports_cloning=False,
            vram_gb=0.0,
            requires_llm_unload=False,
            install_hint="uv sync --extra speech-torch",
            notes="Мгновенный русский TTS на CPU (14 готовых голосовых пресетов, RTF ~0.06).",
            builtin_voices=self.BUILTIN_VOICES,
        )

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        import torch

        dev = torch.device(self.device if self.device == "cpu" else _resolve_torch_device("auto"))
        model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-models",
            model="silero_tts",
            language="ru",
            speaker="v5_ru",
            trust_repo=True,
        )
        model.to(dev)
        self._model = model
        return self._model

    @staticmethod
    def _escape_ssml(text: str) -> str:
        return (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

    @staticmethod
    def _speed_to_ssml_rate(speed: float) -> str:
        if speed <= 0.8:
            return "x-slow"
        if speed <= 0.93:
            return "slow"
        if speed >= 1.25:
            return "x-fast"
        if speed >= 1.08:
            return "fast"
        return "medium"

    def synthesize(self, request: TTSRequest) -> SynthesisResult:
        text = clean_text_for_speech(request.text)
        if not text:
            wav, dur = float_audio_to_wav_bytes(np.zeros(0, dtype=np.float32), 48000)
            return SynthesisResult(wav, 48000, dur, 0.0, self.engine_id, request.voice)

        with self._lock:
            start = time.perf_counter()
            model = self._ensure_loaded()
            voice_id = request.voice if request.voice in self.VOICE_PROFILES else "aidar"
            base_speaker, pitch, rate_mult = self.VOICE_PROFILES[voice_id]
            eff_speed = request.speed * rate_mult
            rate_label = self._speed_to_ssml_rate(eff_speed)
            sr = 48000

            if pitch or rate_label != "medium":
                attrs = []
                if pitch:
                    attrs.append(f'pitch="{pitch}"')
                if rate_label != "medium":
                    attrs.append(f'rate="{rate_label}"')
                attr_str = " ".join(attrs)
                ssml = f"<speak><prosody {attr_str}>{self._escape_ssml(text)}</prosody></speak>"
                audio_tensor = model.apply_tts(
                    ssml_text=ssml,
                    speaker=base_speaker,
                    sample_rate=sr,
                    put_accent=True,
                    put_yo=True,
                )
            else:
                audio_tensor = model.apply_tts(
                    text=text,
                    speaker=base_speaker,
                    sample_rate=sr,
                    put_accent=True,
                    put_yo=True,
                )
            wav_bytes, dur = float_audio_to_wav_bytes(audio_tensor.cpu().numpy(), sr)
            return SynthesisResult(
                wav_bytes=wav_bytes,
                sample_rate=sr,
                duration_sec=round(dur, 3),
                elapsed_sec=round(time.perf_counter() - start, 3),
                engine=self.engine_id,
                voice=voice_id,
            )

    def unload(self) -> None:
        with self._lock:
            self._model = None
            release_torch_cuda_cache()


class EdgeTTSEngine(BaseTTSEngine):
    """Zero-VRAM online Microsoft Neural Russian TTS fallback (works immediately without GPU)."""

    engine_id = "edge_tts"
    DEFAULT_VOICE = "ru-RU-DmitryNeural"
    BUILTIN_VOICES: tuple[BuiltinVoice, ...] = (
        BuiltinVoice("ru-RU-DmitryNeural", "Дмитрий Neural (мужской)", "male", "Облачный MS"),
        BuiltinVoice("ru-RU-SvetlanaNeural", "Светлана Neural (женский)", "female", "Облачный MS"),
    )

    def info(self) -> EngineInfo:
        installed = importlib.util.find_spec("edge_tts") is not None
        return EngineInfo(
            id=self.engine_id,
            name="Edge-TTS Neural (Online, 0 ГБ VRAM)",
            kind="tts",
            installed=installed,
            supports_russian=True,
            supports_cloning=False,
            vram_gb=0.0,
            requires_llm_unload=False,
            install_hint="uv sync --extra speech-lite",
            notes="Лёгкий облачный резерв без GPU (зависит от доступа к MS).",
            builtin_voices=self.BUILTIN_VOICES,
        )

    def synthesize(self, request: TTSRequest) -> SynthesisResult:
        import edge_tts
        import soundfile as sf

        text = clean_text_for_speech(request.text)
        if not text:
            wav, dur = float_audio_to_wav_bytes(np.zeros(0, dtype=np.float32), 24000)
            return SynthesisResult(wav, 24000, dur, 0.0, self.engine_id, request.voice)

        voice = request.voice if request.voice.startswith("ru-RU-") else self.DEFAULT_VOICE
        rate_pct = int(round((request.speed - 1.0) * 100))
        rate_str = f"{rate_pct:+d}%"

        start = time.perf_counter()
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        async def _generate() -> None:
            comm = edge_tts.Communicate(text, voice, rate=rate_str)
            await comm.save(str(tmp_path))

        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop and loop.is_running():
                # Execute inside a dedicated thread when called from an active event loop
                with threading.Lock():
                    exc_box: list[BaseException] = []

                    def _runner() -> None:
                        try:
                            asyncio.run(_generate())
                        except BaseException as exc:
                            exc_box.append(exc)

                    t = threading.Thread(target=_runner)
                    t.start()
                    t.join()
                    if exc_box:
                        raise exc_box[0]
            else:
                asyncio.run(_generate())

            audio, sr = sf.read(str(tmp_path), dtype="float32")
            wav_bytes, dur = float_audio_to_wav_bytes(audio, int(sr))
            return SynthesisResult(
                wav_bytes=wav_bytes,
                sample_rate=int(sr),
                duration_sec=round(dur, 3),
                elapsed_sec=round(time.perf_counter() - start, 3),
                engine=self.engine_id,
                voice=voice,
            )
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


class TTSManager:
    """Registry of pluggable TTS engines with single-active-heavy-engine discipline."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._active_heavy_id: str | None = None
        self.engines: dict[str, BaseTTSEngine] = {
            "qwen3_tts": Qwen3TTSEngine(
                device=settings.speech_server.tts.device,
                dtype=settings.speech_server.tts.dtype,
            ),
            "chatterbox": ChatterboxTTSEngine(device=settings.speech_server.tts.device),
            "f5_tts": F5TTSEngine(device=settings.speech_server.tts.device),
            "fish_speech": FishSpeechHTTPEngine(),
            "silero_v5": SileroV5TTSEngine(device="cpu"),
            "edge_tts": EdgeTTSEngine(),
        }

    def list_infos(self) -> list[EngineInfo]:
        return [eng.info() for eng in self.engines.values()]

    def get(self, engine_id: str | None = None) -> BaseTTSEngine:
        key = engine_id or self.settings.speech_server.tts.engine
        if key not in self.engines:
            raise ValueError(f"Unknown TTS engine: {key}")
        # Prevent two heavy GPU TTS models from co-existing and overflowing 11 GB VRAM
        eng = self.engines[key]
        if eng.info().vram_gb >= 1.5 and self._active_heavy_id and self._active_heavy_id != key:
            self.engines[self._active_heavy_id].unload()
        if eng.info().vram_gb >= 1.5:
            self._active_heavy_id = key
        return eng

    def request_cancel_all(self) -> None:
        for eng in self.engines.values():
            req_cancel = getattr(eng, "request_cancel", None)
            if callable(req_cancel):
                req_cancel()

    def unload_engine(self, engine_id: str) -> bool:
        eng = self.engines.get(engine_id)
        if eng is None:
            return False
        eng.unload()
        if self._active_heavy_id == engine_id:
            self._active_heavy_id = None
        return True

    def unload_all(self) -> None:
        self.request_cancel_all()
        for eng in self.engines.values():
            eng.unload()
        self._active_heavy_id = None
