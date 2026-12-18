"""Wake-word and stop-word detection (openWakeWord optional + Russian transcript matcher)."""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass

_PUNCT_RE = re.compile(r"[^\w\sа-яА-ЯёЁ-]+")


@dataclass(frozen=True)
class IntentMatch:
    is_stop: bool = False
    wake_word: str | None = None
    cleaned_query: str = ""


def normalize_ru(text: str) -> str:
    return _PUNCT_RE.sub(" ", text.lower()).strip()


class WakeWordMatcher:
    """
    Matches Russian wake words and emergency stop words in transcripts,
    and optionally reports `openWakeWord` neural detector availability.
    """

    def __init__(
        self,
        wake_words: list[str] | None = None,
        stop_words: list[str] | None = None,
    ) -> None:
        self.wake_words = [w.lower().strip() for w in (wake_words or ["джарвис", "альберт"])]
        self.stop_words = [w.lower().strip() for w in (stop_words or ["стоп", "хватит", "отмена"])]

    @staticmethod
    def neural_wakeword_installed() -> bool:
        return importlib.util.find_spec("openwakeword") is not None

    def analyze_transcript(self, transcript: str) -> IntentMatch:
        raw = transcript.strip()
        norm = normalize_ru(raw)
        if not norm:
            return IntentMatch()

        tokens = norm.split()
        # Emergency stop triggers if phrase is short and contains a stop word
        if len(tokens) <= 3 and any(sw in tokens for sw in self.stop_words):
            return IntentMatch(is_stop=True, cleaned_query="")

        for ww in sorted(self.wake_words, key=len, reverse=True):
            ww_norm = normalize_ru(ww)
            if not ww_norm:
                continue
            pattern = re.compile(rf"(?:^|\s){re.escape(ww_norm)}(?:$|\s)", re.IGNORECASE)
            if pattern.search(norm):
                stripped = re.sub(
                    rf"^\s*(?:эй\s+|привет\s+|слушай\s+)?{re.escape(ww_norm)}[\s,.:;!?-]*",
                    "",
                    raw,
                    flags=re.IGNORECASE,
                ).strip()
                return IntentMatch(is_stop=False, wake_word=ww, cleaned_query=stripped)

        return IntentMatch(is_stop=False, wake_word=None, cleaned_query=raw)
