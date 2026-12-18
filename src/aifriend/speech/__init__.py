"""Local OpenAI-compatible STT & TTS server, engines, and voice registry."""

from aifriend.speech.base import (
    BaseSTTEngine,
    BaseTTSEngine,
    EngineInfo,
    SynthesisResult,
    TranscriptionResult,
    TTSRequest,
)
from aifriend.speech.server import create_speech_app
from aifriend.speech.stt_engines import STTManager
from aifriend.speech.text_normalizer import clean_text_for_speech, split_sentences
from aifriend.speech.tts_engines import TTSManager
from aifriend.speech.voices import VoicePreset, VoiceRegistry

__all__ = [
    "BaseSTTEngine",
    "BaseTTSEngine",
    "EngineInfo",
    "STTManager",
    "SynthesisResult",
    "TTSManager",
    "TTSRequest",
    "TranscriptionResult",
    "VoicePreset",
    "VoiceRegistry",
    "clean_text_for_speech",
    "create_speech_app",
    "split_sentences",
]
