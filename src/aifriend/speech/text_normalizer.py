"""Text normalization utilities for natural Russian speech synthesis."""

from __future__ import annotations

import re

_SOURCES_FOOTER_RE = re.compile(r"\n*(?:🔗\s*)?Источники:[\s\S]*$", re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HEADER_RE = re.compile(r"^[#\s]+", flags=re.MULTILINE)
_LIST_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+", flags=re.MULTILINE)
_MD_EMPHASIS_RE = re.compile(r"[*_~]+")
_WHITESPACE_RE = re.compile(r"\s+")

_RU_REPLACEMENTS = (
    ("%", " процентов "),
    ("$", " долларов "),
    ("€", " евро "),
    ("₽", " рублей "),
    ("№", " номер "),
    ("—", ", "),
    ("–", ", "),
    ("…", "."),
    ("...", "."),
)

_RU_ABBREVIATIONS = (
    (re.compile(r"\bт\.д\.", re.IGNORECASE), "так далее"),
    (re.compile(r"\bт\.п\.", re.IGNORECASE), "тому подобное"),
    (re.compile(r"\bт\.е\.", re.IGNORECASE), "то есть"),
    (re.compile(r"\bи др\.", re.IGNORECASE), "и другие"),
)


def clean_text_for_speech(text: str) -> str:
    """Strip markdown/code/URLs and normalize common Russian punctuation for TTS."""
    if not text:
        return ""

    out = _SOURCES_FOOTER_RE.sub("", text)
    out = _CODE_BLOCK_RE.sub(" Код выведен в тексте. ", out)
    out = _INLINE_CODE_RE.sub(r"\1", out)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = _URL_RE.sub(" ссылка ", out)
    out = _HTML_TAG_RE.sub(" ", out)
    out = _HEADER_RE.sub("", out)
    out = _LIST_BULLET_RE.sub("", out)
    out = _MD_EMPHASIS_RE.sub("", out)

    for src, dst in _RU_REPLACEMENTS:
        out = out.replace(src, dst)
    for pattern, repl in _RU_ABBREVIATIONS:
        out = pattern.sub(repl, out)

    return _WHITESPACE_RE.sub(" ", out).strip()


def split_sentences(text: str) -> list[str]:
    """Split normalized text into short sentences for streaming TTS playback."""
    cleaned = clean_text_for_speech(text)
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]
