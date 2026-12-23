"""Music Lab: ACE-Step 1.5 integration, AI lyricist, and local track gallery."""

from aifriend.music.builder import (
    STYLE_BUILDER_CATALOG,
    build_custom_style_prompt,
    get_style_builder_catalog,
)
from aifriend.music.client import (
    SUPPORTED_MUSIC_LANGUAGES,
    AceStepClient,
    MusicTrack,
    MusicTrackGallery,
    generate_song_lyrics_with_ollama,
    humanize_acestep_progress,
)
from aifriend.music.styles import (
    MUSIC_STYLE_LIBRARY,
    STYLE_CATEGORIES,
    MusicStylePreset,
    MusicStyleStore,
    list_music_styles,
    list_style_categories,
)

__all__ = [
    "AceStepClient",
    "MUSIC_STYLE_LIBRARY",
    "MusicStylePreset",
    "MusicStyleStore",
    "MusicTrack",
    "MusicTrackGallery",
    "STYLE_BUILDER_CATALOG",
    "STYLE_CATEGORIES",
    "SUPPORTED_MUSIC_LANGUAGES",
    "build_custom_style_prompt",
    "generate_song_lyrics_with_ollama",
    "get_style_builder_catalog",
    "humanize_acestep_progress",
    "list_music_styles",
    "list_style_categories",
]
