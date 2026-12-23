# Repository Guidelines — AIFriend v2

## ⛔ STRICT RULE: Ignore `OldPrototype/`

The directory `OldPrototype/` contains an archived, obsolete v1 prototype.
- **NEVER read, search, glob, grep, index, import, or modify anything inside `OldPrototype/`** unless the user explicitly asks you to inspect a specific archived file.
- Treat `OldPrototype/` as non-existent during normal development.

---

## Project Overview

**AIFriend v2** is a cross-platform (**Windows + Linux**) local-first Voice & Vision AI Assistant built on top of **OpenJarvis** (`open-jarvis/OpenJarvis`) and **Ollama**, featuring:
1. A high-quality Russian/multilingual local **Speech Engine & Voice Lab** (GigaAM v3 / faster-whisper STT, streaming neural TTS with voice cloning: Qwen3-TTS / Chatterbox Multilingual / Fish Speech / F5-TTS / Silero v5, plus Silero VAD, openWakeWord, and AEC).
2. **PC Control & Web Search** via MCP (`Windows-MCP` on Windows, Linux desktop adapter on Linux, plus web search MCP).
3. **Messaging & Web Chats** via OpenJarvis native channels (`telegram`, `whatsapp_baileys`, email) and `@playwright/mcp` with a persistent browser profile for arbitrary web chats.

Primary testing is performed on **Windows** first, while **all code must remain cleanly cross-platform for Linux**.
> **Commit Note Rule:** Until full Linux testing and refinements are completed, always note in commit messages that changes were tested on **Windows only** so far.

## 🎵 STRICT RULE: Sync Music Generator Changes Between AIFriend v2 and Mysotrot

Any feature, fix, UI improvement, style/builder update, or player enhancement related to the **music generator** MUST ALWAYS be applied symmetrically to **both** projects automatically without waiting for the user to ask:
1. **AIFriend v2** (`D:\Project\AIFriend`)
2. **Mysotrot** (`D:\Project\Mysotrot`)

Always run verification (`ruff`, `pytest`, JS syntax check) on both projects when changing music-generator functionality, unless the user explicitly specifies one project only.

---

## Hardware & Precision Constraints (Target Machine)

- **GPU:** NVIDIA GeForce RTX 2080 Ti (**11 GB VRAM**, Turing architecture `sm_75`).
- **Precision rule:** Turing supports native **`float16` and `int8`** Tensor Cores, and **does NOT support native `bfloat16` or `fp8`**. Never default PyTorch/TTS/STT loaders to `bfloat16` or `fp8`; always configure `float16` (or `int8` / `float32` fallback).
- **VRAM discipline:** Total resident VRAM in live dialogue mode must stay under **~10 GB** (leaving headroom for desktop compositor/DWM). Heavy Voice Lab experiments (e.g., 1.7B TTS or Fish Speech) must request Ollama to unload active LLMs (`keep_alive: 0`) via `VRAMManager`.

---

## Cross-Platform & Portability Rules (Windows + Linux)

- **Portable single-folder layout:** When `app.portable_mode: true` (default), all runtime state, OpenJarvis config/memory (`OPENJARVIS_HOME`), model weights (`HF_HOME`, `TORCH_HOME`, `OLLAMA_MODELS`), browser profiles, and voice clips MUST live inside the project folder (`data/`, `models/`, `voices/`) — never scatter state across user home directories.
- Always use `pathlib.Path` — never hardcode Windows backslashes, drive letters, or `.exe` paths in core logic.
- Isolate OS-specific behavior under `src/aifriend/platform/` (`windows.py`, `linux.py`, `base.py`) behind typed interfaces.
- Keep core services (`speech_server`, `vram`, `voice_lab`, `jarvis_bridge`, `audio`) 100% OS-agnostic.
- Provide `uv run aifriend ...` CLI entry points that work identically on Windows and Linux; shell launchers in `scripts/` must be thin wrappers only.

---

## Tech Stack & Commands

Managed via **`uv`** and **Python 3.12** (`pyproject.toml`):

- `uv sync` — install/sync dependencies into `.venv`.
- `uv run aifriend doctor` — check OS, GPU/VRAM, Ollama, OpenJarvis, Node/npx, and audio devices.
- `uv run aifriend speech-server` — run the local OpenAI-compatible STT/TTS server and Voice Lab UI.
- `uv run pytest` — run unit and integration tests.
- `uv run ruff check .` — lint code.

---

## Code Style & Conventions

- Python 3.12+, strict type hints (`from __future__ import annotations`), `pydantic` for configs and API schemas, `asyncio` for I/O and streaming pipelines.
- 4-space indentation, `snake_case` for modules/functions/variables, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants.
- Preserve UTF-8 encoding everywhere (Russian UI, prompts, logs, transcripts).
- Never commit `.venv/`, `OldPrototype/`, `models/`, `voices/*.wav`, `browser_profile/`, `.env`, or personal chat/session data.
- Keep OpenJarvis as an upstream dependency — **do not fork or copy OpenJarvis internals** into `src/aifriend/`.
