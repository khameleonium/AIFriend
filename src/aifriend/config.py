"""Typed cross-platform configuration loader for AIFriend v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


def get_project_root() -> Path:
    """Resolve repository root cleanly on both Windows and Linux."""
    return Path(__file__).resolve().parents[2]


class AppConfig(BaseModel):
    name: str = "AIFriend"
    language: str = "ru"
    portable_mode: bool = True
    persona_path: str = "prompts/persona_ru.md"
    data_dir: str = "data"
    models_dir: str = "models"


class OllamaConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    default_model: str = "qwen3:8b"
    vision_model: str = "qwen2.5vl:7b"
    keep_alive: str = "10m"


class OpenJarvisConfig(BaseModel):
    base_url: str = "http://127.0.0.1:8000"
    auto_start: bool = False


class VRAMConfig(BaseModel):
    total_mb: int = 11264
    max_live_budget_mb: int = 9800
    compute_dtype: Literal["float16", "int8", "float32"] = "float16"
    unload_llm_for_voice_lab: bool = True


class STTConfig(BaseModel):
    engine: Literal["gigaam_v3", "faster_whisper"] = "gigaam_v3"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    whisper_model: str = "large-v3-turbo"
    whisper_compute_type: str = "int8_float16"


class TTSConfig(BaseModel):
    engine: Literal[
        "qwen3_tts",
        "chatterbox",
        "fish_speech",
        "f5_tts",
        "silero_v5",
        "edge_tts",
    ] = "qwen3_tts"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    dtype: Literal["float16", "float32"] = "float16"
    default_voice_preset: str = "default"
    voices_dir: str = "voices"


class SpeechServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)


class AudioConfig(BaseModel):
    sample_rate: int = 16000
    channels: int = 1
    vad_engine: str = "silero_vad"
    aec_enabled: bool = True
    wake_words: list[str] = Field(default_factory=lambda: ["джарвис", "альберт", "ассистент"])
    stop_words: list[str] = Field(default_factory=lambda: ["стоп", "хватит", "молчи", "отмена"])
    followup_window_sec: float = 5.0


class DesktopAutomationMCPConfig(BaseModel):
    enabled: bool = True
    confirm_destructive_actions: bool = True


class WebSearchMCPConfig(BaseModel):
    enabled: bool = True


class BrowserChatsMCPConfig(BaseModel):
    enabled: bool = True
    persistent_profile_dir: str = "data/browser_profile"
    confirm_before_sending: bool = True
    headless: bool = True


class MCPConfig(BaseModel):
    desktop_automation: DesktopAutomationMCPConfig = Field(
        default_factory=DesktopAutomationMCPConfig
    )
    web_search: WebSearchMCPConfig = Field(default_factory=WebSearchMCPConfig)
    browser_chats: BrowserChatsMCPConfig = Field(default_factory=BrowserChatsMCPConfig)


class Settings(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    openjarvis: OpenJarvisConfig = Field(default_factory=OpenJarvisConfig)
    vram: VRAMConfig = Field(default_factory=VRAMConfig)
    speech_server: SpeechServerConfig = Field(default_factory=SpeechServerConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        path = Path(relative_or_abs)
        return path if path.is_absolute() else (get_project_root() / path).resolve()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_settings(
    config_path: Path | None = None,
    local_override_path: Path | None = None,
) -> Settings:
    """Load default YAML config merged with optional local.yaml override."""
    root = get_project_root()
    default_file = config_path or (root / "configs" / "default.yaml")
    local_file = local_override_path or (root / "configs" / "local.yaml")

    raw: dict[str, Any] = {}
    if default_file.exists():
        raw = yaml.safe_load(default_file.read_text(encoding="utf-8")) or {}

    if local_file.exists():
        override = yaml.safe_load(local_file.read_text(encoding="utf-8")) or {}
        raw = _deep_merge(raw, override)

    return Settings.model_validate(raw)
