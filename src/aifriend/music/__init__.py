"""Music Lab: ACE-Step 1.5 integration, AI lyricist, and local track gallery."""

from aifriend.music.client import (
    SUPPORTED_MUSIC_LANGUAGES,
    AceStepClient,
    MusicTrack,
    MusicTrackGallery,
    generate_song_lyrics_with_ollama,
)

__all__ = [
    "AceStepClient",
    "MusicTrack",
    "MusicTrackGallery",
    "SUPPORTED_MUSIC_LANGUAGES",
    "generate_song_lyrics_with_ollama",
]
