"""Tests for portable environment setup and OpenJarvis bridge."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import tomlkit

from aifriend.config import Settings
from aifriend.jarvis_bridge import JarvisBridge, sync_openjarvis_config
from aifriend.portable import configure_portable_env


def test_configure_portable_env_creates_project_dirs(tmp_path: Path, monkeypatch) -> None:
    for var in (
        "OPENJARVIS_HOME",
        "HF_HOME",
        "TORCH_HOME",
        "PLAYWRIGHT_BROWSERS_PATH",
        "OLLAMA_MODELS",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.mcp.browser_chats.persistent_profile_dir = str(tmp_path / "data" / "browser_profile")
    settings.speech_server.tts.voices_dir = str(tmp_path / "voices")

    paths = configure_portable_env(settings)
    assert paths["openjarvis_home"].is_dir()
    assert paths["ollama_models"].is_dir()
    assert paths["browser_profile"].is_dir()


def test_sync_openjarvis_config_writes_and_preserves_custom_sections(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")
    settings.ollama.default_model = "qwen3:8b"

    oj_home = tmp_path / "data" / "openjarvis"
    oj_home.mkdir(parents=True, exist_ok=True)
    existing = oj_home / "config.toml"
    existing.write_text('[channel.telegram]\ntoken = "secret-token"\n', encoding="utf-8")

    cfg_path = sync_openjarvis_config(settings)
    assert cfg_path == existing

    parsed = tomlkit.parse(cfg_path.read_text(encoding="utf-8"))
    assert parsed["engine"]["default"] == "ollama"
    assert parsed["intelligence"]["default_model"] == "qwen3:8b"
    assert parsed["speech"]["compute_type"] == "float16"
    assert parsed["tools"]["mcp"]["enabled"] is True
    # Existing user secrets must survive sync intact
    assert parsed["channel"]["telegram"]["token"] == "secret-token"


def test_jarvis_bridge_ask_delegates_to_sdk(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENJARVIS_HOME", raising=False)
    settings = Settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.models_dir = str(tmp_path / "models")

    fake_jarvis = MagicMock()
    fake_jarvis.ask_full.return_value = {"content": "Привет! Всё работает."}

    with patch("openjarvis.Jarvis", return_value=fake_jarvis) as cls_mock:
        with JarvisBridge(settings) as bridge:
            res = bridge.ask("Тест", agent="simple")
            assert res["content"] == "Привет! Всё работает."

    cls_mock.assert_called_once()
    fake_jarvis.ask_full.assert_called_once()
    fake_jarvis.close.assert_called_once()
