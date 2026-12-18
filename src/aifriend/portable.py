"""Portable self-contained environment helper (keeps all state inside the project folder)."""

from __future__ import annotations

import os
from pathlib import Path

from aifriend.config import Settings, get_project_root


def configure_portable_env(settings: Settings) -> dict[str, Path]:
    """
    Pin OpenJarvis, HuggingFace, PyTorch, Playwright, and Ollama model paths
    inside the project root when `app.portable_mode` is enabled.

    Returns a mapping of logical path names to created directories.
    """
    root = get_project_root()
    data_dir = settings.resolve_path(settings.app.data_dir)
    models_dir = settings.resolve_path(settings.app.models_dir)

    paths = {
        "project_root": root,
        "openjarvis_home": data_dir / "openjarvis",
        "browser_profile": settings.resolve_path(settings.mcp.browser_chats.persistent_profile_dir),
        "playwright_browsers": data_dir / "playwright_browsers",
        "hf_home": models_dir / "hf",
        "torch_home": models_dir / "torch",
        "ollama_models": models_dir / "ollama",
        "voices_dir": settings.resolve_path(settings.speech_server.tts.voices_dir),
    }

    if not settings.app.portable_mode:
        return paths

    for key, directory in paths.items():
        if key != "project_root":
            directory.mkdir(parents=True, exist_ok=True)

    env_map = {
        "OPENJARVIS_HOME": str(paths["openjarvis_home"]),
        "HF_HOME": str(paths["hf_home"]),
        "HF_HUB_DISABLE_XET": "1",
        "TORCH_HOME": str(paths["torch_home"]),
        "PLAYWRIGHT_BROWSERS_PATH": str(paths["playwright_browsers"]),
        "OLLAMA_MODELS": str(paths["ollama_models"]),
    }
    if not os.environ.get("TAVILY_API_KEY") and not os.environ.get("YOUDOTCOM_API_KEY"):
        env_map["OPENJARVIS_WEB_SEARCH_ENGINE"] = "duckduckgo"
    for env_key, value in env_map.items():
        os.environ.setdefault(env_key, value)

    return paths
