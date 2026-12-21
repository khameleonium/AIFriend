"""Voice cloning preset & reference clip registry stored in `voices/`."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from aifriend.config import Settings, get_project_root

SUPPORTED_AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg")
_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9а-яА-ЯёЁ_-]+")


@dataclass
class VoicePreset:
    id: str
    name: str
    audio_path: str
    transcript: str = ""
    preferred_engine: str = ""
    instructions: str = ""
    language: str = "ru"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sanitize_voice_id(raw_name: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", raw_name.strip()).strip("_").lower()
    return cleaned or "voice"


class VoiceRegistry:
    """Manages local voice reference clips for zero-shot TTS cloning."""

    def __init__(self, voices_dir: Path) -> None:
        self.voices_dir = voices_dir
        self.voices_dir.mkdir(parents=True, exist_ok=True)

    def list_voices(self) -> list[VoicePreset]:
        presets: list[VoicePreset] = []
        for file_path in sorted(self.voices_dir.iterdir()):
            if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_AUDIO_EXTS:
                continue
            presets.append(self._load_preset(file_path))
        return presets

    def get_voice(self, voice_id: str) -> VoicePreset | None:
        for preset in self.list_voices():
            if preset.id == voice_id:
                return preset
        return None

    def save_voice(
        self,
        *,
        name: str,
        audio_bytes: bytes,
        filename: str = "sample.wav",
        transcript: str = "",
        preferred_engine: str = "",
        instructions: str = "",
        language: str = "ru",
    ) -> VoicePreset:
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_AUDIO_EXTS:
            ext = ".wav"
        voice_id = sanitize_voice_id(name)
        audio_path = self.voices_dir / f"{voice_id}{ext}"
        audio_path.write_bytes(audio_bytes)

        meta_path = self.voices_dir / f"{voice_id}.json"
        meta = {
            "id": voice_id,
            "name": name.strip() or voice_id,
            "transcript": transcript.strip(),
            "preferred_engine": preferred_engine.strip(),
            "instructions": instructions.strip(),
            "language": language.strip() or "ru",
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return self._load_preset(audio_path)

    def update_voice(
        self,
        voice_id: str,
        *,
        name: str | None = None,
        transcript: str | None = None,
        preferred_engine: str | None = None,
        instructions: str | None = None,
        language: str | None = None,
    ) -> VoicePreset | None:
        preset = self.get_voice(voice_id)
        if preset is None:
            return None
        meta_path = self.voices_dir / f"{voice_id}.json"
        meta = {
            "id": voice_id,
            "name": (name.strip() if name is not None else preset.name) or voice_id,
            "transcript": (
                transcript.strip() if transcript is not None else preset.transcript
            ),
            "preferred_engine": (
                preferred_engine.strip()
                if preferred_engine is not None
                else preset.preferred_engine
            ),
            "instructions": (
                instructions.strip() if instructions is not None else preset.instructions
            ),
            "language": (language.strip() if language is not None else preset.language) or "ru",
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return self._load_preset(Path(preset.audio_path))

    def delete_voice(self, voice_id: str) -> bool:
        preset = self.get_voice(voice_id)
        if preset is None:
            return False
        audio_file = Path(preset.audio_path)
        if audio_file.exists():
            audio_file.unlink()
        meta_file = self.voices_dir / f"{voice_id}.json"
        if meta_file.exists():
            meta_file.unlink()
        return True

    def _load_preset(self, audio_path: Path) -> VoicePreset:
        voice_id = audio_path.stem
        meta_path = self.voices_dir / f"{voice_id}.json"
        meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
        return VoicePreset(
            id=voice_id,
            name=str(meta.get("name") or voice_id),
            audio_path=audio_path.as_posix(),
            transcript=str(meta.get("transcript") or ""),
            preferred_engine=str(meta.get("preferred_engine") or ""),
            instructions=str(meta.get("instructions") or ""),
            language=str(meta.get("language") or "ru"),
        )


def persist_active_tts_choice(
    settings: Settings,
    *,
    engine: str,
    voice_preset: str,
    local_override_path: Path | None = None,
) -> Path:
    """Save the user's chosen active TTS engine and voice preset into configs/local.yaml."""
    local_file = local_override_path or (get_project_root() / "configs" / "local.yaml")
    local_file.parent.mkdir(parents=True, exist_ok=True)

    data: dict[str, Any] = {}
    if local_file.exists():
        data = yaml.safe_load(local_file.read_text(encoding="utf-8")) or {}

    speech_sec = data.setdefault("speech_server", {})
    tts_sec = speech_sec.setdefault("tts", {})
    tts_sec["engine"] = engine
    tts_sec["default_voice_preset"] = voice_preset

    local_file.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    settings.speech_server.tts.engine = engine  # type: ignore[assignment]
    settings.speech_server.tts.default_voice_preset = voice_preset
    return local_file
