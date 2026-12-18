"""Cross-platform full-duplex audio pipeline: Silero/TEN VAD, echo gate, wake-word, voice loop."""

from aifriend.audio.duplex import AcousticEchoGate, InterruptibleAudioPlayer, stream_microphone
from aifriend.audio.vad import SpeechSegmenter, VADConfig
from aifriend.audio.voice_loop import VoiceAssistantLoop, VoiceEvent, VoiceState
from aifriend.audio.wake_word import IntentMatch, WakeWordMatcher

__all__ = [
    "AcousticEchoGate",
    "IntentMatch",
    "InterruptibleAudioPlayer",
    "SpeechSegmenter",
    "VADConfig",
    "VoiceAssistantLoop",
    "VoiceEvent",
    "VoiceState",
    "WakeWordMatcher",
    "stream_microphone",
]
