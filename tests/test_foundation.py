"""Foundation tests for AIFriend v2 config, platform detection, and VRAM orchestration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from aifriend.config import get_project_root, load_settings
from aifriend.platform import get_platform_adapter
from aifriend.vram import OllamaVRAMManager


def test_load_default_settings() -> None:
    settings = load_settings()
    assert settings.app.name == "AIFriend"
    assert settings.app.language == "ru"
    assert settings.vram.compute_dtype == "float16"
    assert settings.speech_server.tts.dtype == "float16"
    assert settings.speech_server.stt.engine == "gigaam_v3"


def test_load_settings_with_local_override(tmp_path: Path) -> None:
    default_cfg = tmp_path / "default.yaml"
    local_cfg = tmp_path / "local.yaml"
    default_cfg.write_text(
        "ollama:\n  default_model: qwen3:8b\n  keep_alive: 10m\n",
        encoding="utf-8",
    )
    local_cfg.write_text("ollama:\n  default_model: gemma3:4b\n", encoding="utf-8")

    settings = load_settings(config_path=default_cfg, local_override_path=local_cfg)
    assert settings.ollama.default_model == "gemma3:4b"
    assert settings.ollama.keep_alive == "10m"


def test_persona_and_root_paths_exist() -> None:
    settings = load_settings()
    persona = settings.resolve_path(settings.app.persona_path)
    assert get_project_root().is_dir()
    assert persona.is_file()


def test_platform_adapter_returns_valid_hints() -> None:
    adapter = get_platform_adapter()
    assert adapter.os_name
    assert adapter.desktop_mcp_hint
    assert adapter.audio_backend_hint


@pytest.mark.asyncio
async def test_vram_manager_switches_to_voice_lab_and_unloads() -> None:
    mgr = OllamaVRAMManager(base_url="http://127.0.0.1:11434")
    with (
        patch.object(mgr, "is_running", new=AsyncMock(return_value=True)),
        patch.object(mgr, "list_loaded_models", new=AsyncMock(return_value=["qwen3:8b"])),
        patch.object(mgr, "unload_model", new=AsyncMock()) as unload_mock,
    ):
        unloaded = await mgr.switch_profile("voice_lab")
        assert unloaded == ["qwen3:8b"]
        assert mgr.active_profile == "voice_lab"
        unload_mock.assert_awaited_once_with("qwen3:8b")
