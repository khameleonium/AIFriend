# 🤖 AIFriend v2 — Local-First Voice & Vision AI Assistant, Voice/Music Studio & PC Automation

> 🌐 **Language / Язык:** **[🇷🇺 Русская документация → README.md](README.md)** · **🇬🇧 English** (this page)

> ⚠️ **Platform Testing Status:**  
> Currently tested **on Windows only** (Windows 10/11). Cross-platform Linux support (`START.sh`, isolated `src/aifriend/platform/linux.py`, OS-agnostic core) is already architected, but full testing and Linux refinements have not been performed yet.

---

## ✨ Short Overview

**AIFriend v2** is a **100% local, privacy-first, single-folder portable AI Assistant and Creative Studio** built on top of **OpenJarvis** and **Ollama**, engineered for **zero-barrier entry**:
- 🎙️ **Live Voice & Text Assistant** — low-latency streaming Russian/multilingual dialogue, web search with **mandatory clickable source links**, 10 customizable personas, and voice control over every internal studio feature;
- 🗣️ **Voice Lab & Voice Cloning** — clone any voice from a 5–15 second clip (Qwen3-TTS, Silero TTS v5, Edge-TTS) + fast local speech recognition (GigaAM v3 ONNX, faster-whisper);
- 🎵 **Local AI Music Studio (ACE-Step 1.5)** — Suno-class song generation with vocals & instruments directly on your GPU, 32 curated genres & full 3–4 min lyrics, Extend, Repaint, Cover/Remix, and deterministic `seed` recipes;
- 👁️ **Local Screen Vision, Region OCR/Translate & Safe PC Control** — analyze your screen with a local VLM, draw a rectangle on screen from the System Tray for instant OCR or translation, and run PC actions strictly gated by explicit HUD or voice confirmation;
- 💬 **Smart Chat Monitoring & Automations** — Telegram, WhatsApp, MAX (`web.max.ru`), and arbitrary web chats with **zero-relogin open-tab reading via Chrome DevTools Protocol (0 Vision tokens)**, live browser dialog discovery with interactive search, one-line `AND / OR / NOT / RegExp` filters, and 12 ready-made rule templates;
- 🧭 **System Tray & Smart Memory Guardian** — tray status indicator, OS notifications, quick actions, and live VRAM/RAM monitoring with smart model unloading.

---

## 🎯 What This Program Is For & Why It Is Convenient

Most AI assistants either lock you into paid cloud subscriptions that upload your voice, screen, and private chats to remote servers, or require stitching together a dozen cryptic CLI scripts that overwhelm everyday users.

**AIFriend v2 solves both:**
1. **Zero-Barrier Entry for Beginners:** You don't need to manually configure Python environments, hunt for model weights, or memorize RegExp syntax. Just **double-click `START.bat`** — it bootstraps everything inside the project folder, launches Ollama, opens the web studio, and guides you with a **1-click Setup Center**, interactive **`?` help tooltips** on every parameter, and ready-made presets for every workflow.
2. **Portable Single-Folder Layout:** Everything stays cleanly inside one folder (`data/` for state, memory, browser profile & logs; `models/` for weights; `voices/` for reference clips). You can also point `models/` to a shared drive via `configs/local.yaml` or symlinks to avoid duplicating large files.
3. **Privacy & Safety First:** Voice, vision, music, and chat analysis run locally on your hardware. Potentially impactful actions (PC commands, sending messages to chats) **always require explicit confirmation** via HUD buttons or spoken approval.
4. **Consumer GPU VRAM Discipline:** Engineered and tested on an **NVIDIA RTX 2080 Ti (11 GB VRAM, Turing `sm_75`, native `FP16`/`INT8`)**. The built-in **Smart Memory Guardian** checks available VRAM/RAM before heavy operations, identifies what is occupying GPU memory (models or external apps/games), and lets you unload idle models or run tasks sequentially.

---

## 🚀 Quick Start (Zero-Barrier Entry)

### Windows (Tested ✅)
1. Clone or download this repository:
   ```bash
   git clone https://github.com/khameleonium/AIFriend.git
   cd AIFriend
   ```
2. Open the project folder and **double-click [`START.bat`](START.bat)**.
3. Everything happens automatically:
   - Installs `uv` and a local `.venv` inside the project folder if missing.
   - Starts local **Ollama** in the background if installed.
   - Launches the unified studio server (`http://127.0.0.1:8765/`), places the **System Tray icon**, and opens your browser.
   - Double-clicking `START.bat` again when already running simply focuses/opens the UI without port conflicts.
4. Open the **«🛠️ Setup Center» (Мастер настройки)** tab to check your system and install/update any missing neural models in 1 click.

### Linux (Architected, Testing Pending 🧪)
```bash
chmod +x START.sh
./START.sh
```
> Note: Linux execution and desktop integrations have not yet been verified on a live Linux machine. Full Linux testing and fixes will follow in an upcoming milestone.

---

## 🧩 Core Features

### 1. 🎙️ Live Voice & Chat Assistant (Live HUD)
- **Text Before Speech + Zero-Gap Streaming:** Reply text streams into the HUD immediately while a parallel pre-fetch TTS pipeline synthesizes upcoming sentences during playback.
- **Web Search with Mandatory Source Links:** Whenever web search is used, the assistant **always includes clickable source URLs** in its reply (while the TTS normalizer strips the sources footer so URLs are never awkwardly spoken aloud).
- **Rich Persona & Template Control:** 10 built-in personas, selectable voice/gender/speed/verbosity, and 10 customizable response templates/mini-prompts (including busy-state and VRAM-pressure replies).
- **Full Internal Studio Control:** Ask the assistant in natural speech to compose music (with ETA), cancel background jobs, free VRAM, adjust settings, open output folders, or interact with chats.

### 2. 🗣️ Voice Lab & Speech Engine
- **Local Speech-to-Text (STT):** GigaAM v3 ONNX (top-tier Russian accuracy) and `faster-whisper`.
- **Neural Text-to-Speech & Voice Cloning (TTS):** Qwen3-TTS (zero-shot voice cloning from 5–15s audio + style instructions), Silero TTS v5 (ultra-fast local voices), and Edge-TTS fallback.
- **Persistent Settings & User Presets:** All language, voice, and synthesis parameters persist across reloads and can be saved as reusable presets.

### 3. 🎵 Local AI Music Studio (ACE-Step 1.5)
- Full-song vocal & instrumental generation locally on your GPU (Russian, English, and multilingual).
- **32 Curated Style Presets & Full Lyrics:** Ready-to-use genre recipes with 3–4 minute lyrics plus an AI lyricist that automatically matches the language of your prompt.
- **Full Production Suite:** Text-to-music, **Extend** (continue tracks seamlessly from a chosen timestamp), **Repaint** (regenerate a selected time range), **Cover / Remix** (auto-transcodes `.aac`/`.m4a`/`.opus`/`.webm` to 48 kHz stereo WAV via PyAV/ffmpeg), **Reference Audio**, **Batch generation**, and full **Track Recipe metadata (`seed`, parameters)** for exact reproduction or remixing.

### 4. 👁️ Screen Vision, Region OCR/Translate & Safe PC Control
- **Screen Understanding:** Local Vision LLM (`gemma4-vision` / `qwen2.5vl`) sees and explains what is on your screen.
- **Interactive Region Picker (Tray & UI):** Drag a selection box over any part of your screen to run **OCR** or **instant translation** with automatic clipboard copy.
- **Safe PC Automation:** Launch apps and run OS commands via MCP with mandatory confirmation cards in the HUD or voice confirmation.

### 5. 💬 Smart Chat Monitoring & Automations
- **Zero-Relogin Open-Tab Reading (CDP):** If Telegram, WhatsApp, MAX (`https://web.max.ru`), or any web messenger is already open in your browser with `--remote-debugging-port=9222`, AIFriend reads messages directly from the live DOM — **no second login required and zero Vision tokens spent on screenshots**. Persistent Playwright MCP profiles and native OpenJarvis channels are also supported.
- **One-Line `AND / OR / NOT` + `RegExp` Filtering:** Combine complex filters in a single line across multiple messengers instead of duplicating rules:
  - `Wife, Mom, Ivan` *(OR — any matches)*
  - `Ivan + urgent` or `work AND deadline` *(AND — both required)*
  - `discount + !ads` *(NOT — exclude spam)*
  - `^Jen.*` or `\bЖен\w*` *(RegExp prefix matching)*
- **Live Browser Chat Discovery + Interactive Search:** Click **«🔍 Scan Chats»** to pull real open dialogs from your browser, filter them with an interactive search box (supports plain text & RegExp), and select them with 1 click.
- **12 Curated Rule Presets & 8 RegExp Helper Snippets:** Evening work digests, news/link digests, finance tracker, family watch, VIP + urgent alerts, meeting/call detector, keyword-to-script triggers, and polite auto-draft replies (always confirmation-gated).
- **Eco-Friendly Scheduler:** Configurable polling intervals, scheduled daily times (e.g., `21:00`), and quiet hours.

### 6. 🧭 System Tray & Clean Modular Studio UI
- Dynamic color-coded tray icon (`IDLE` / `THINKING` / `SPEAKING` / `PAUSED`), desktop notifications, pause/resume, VRAM unload, screen OCR/translate, voice capture, and restart.
- Clean dark UI with slide-over settings drawers, centered uniform-height card grid (`📐 Grid` customizer), persistent background activity banner, and 1-click output folder openers & temp-file cleanup.

---

## 💡 Usage Examples

1. **Research with Verified Links:**
   - Ask by voice or text: *"What's new in local AI models today?"* — AIFriend searches the web, speaks a concise summary, and displays **clickable source URLs** in the chat feed.
2. **Create a Song Hands-Free:**
   - Say: *"Create a 3-minute melancholic synthwave rock song about a neon night city"* — or pick one of the 32 presets in the **Music** tab and save its deterministic `seed`.
3. **Automate Messengers Without Noise:**
   - Pick the **Evening Work Digest (21:00)** or **Family Watch** preset, click **Scan Chats** to pick your real browser dialogs via interactive search, and receive clean AI-sorted summaries in your HUD & tray.
4. **Instant Screen OCR / Translation:**
   - Right-click the AIFriend tray icon → **Translate Screen Region** → drag over any foreign text in a game, PDF, or image → translation appears immediately and is copied to your clipboard.
5. **Clone a Voice Locally:**
   - Drop a 10-second `.wav`/`.mp3` sample into Voice Lab → choose **Qwen3-TTS** → synthesize custom voiceovers completely offline.

---

## 📚 Credits, Libraries, Models & Upstream Repositories

AIFriend v2 builds upon outstanding open-source projects. Key frameworks like **OpenJarvis** are consumed as **clean upstream dependencies (no forks)**:

| Component | Project / Library | Role in AIFriend v2 |
|---|---|---|
| **Agent Core & Web Search** | [OpenJarvis (`open-jarvis/OpenJarvis`)](https://github.com/open-jarvis/OpenJarvis) | Upstream agent framework, memory, messaging channels (Telegram/WhatsApp), and built-in web search |
| **Local LLM / VLM Runtime** | [Ollama](https://github.com/ollama/ollama) | Local text & vision model inference (Gemma 4, Qwen 3, Qwen2.5-VL, etc.) with VRAM `keep_alive` control |
| **AI Music Generation** | [ACE-Step 1.5 (`ace-step/ACE-Step-1.5`)](https://github.com/ace-step/ACE-Step-1.5) | Local Suno-like song generation, Extend, Repaint, Cover/Remix |
| **Speech-to-Text (STT)** | [GigaAM v3 (`salute-developers/GigaAM`)](https://github.com/salute-developers/GigaAM) via [`onnx-asr`](https://github.com/istupakov/onnx-asr) & [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) | Accurate local Russian & multilingual transcription |
| **Text-to-Speech & Cloning (TTS)** | [Qwen3-TTS (`QwenLM/Qwen3-TTS`)](https://github.com/QwenLM/Qwen3-TTS), [Silero Models (`snakers4/silero-models`)](https://github.com/snakers4/silero-models), [`edge-tts`](https://github.com/rany2/edge-tts) | Zero-shot voice cloning, fast local neural TTS v5, lightweight cloud fallback |
| **Voice Activity Detection (VAD)** | [Silero VAD (`snakers4/silero-vad`)](https://github.com/snakers4/silero-vad) | Speech endpointing for hands-free duplex voice mode |
| **PC Control & Web Chats (MCP)** | [Model Context Protocol](https://modelcontextprotocol.io/), [`@playwright/mcp`](https://github.com/microsoft/playwright-mcp), [Windows-MCP](https://github.com/CursorTouch/Windows-MCP), Chrome DevTools Protocol (CDP) | Desktop automation, persistent browser profile, and zero-relogin open-tab DOM reading |
| **Backend & CLI** | [FastAPI](https://github.com/fastapi/fastapi), [Uvicorn](https://github.com/encode/uvicorn), [Pydantic v2](https://github.com/pydantic/pydantic), [HTTPX](https://github.com/encode/httpx), [Typer](https://github.com/fastapi/typer), [Rich](https://github.com/Textualize/rich) | Async server, WebSocket Live HUD, OpenAI-compatible Speech API, and cross-platform CLI |
| **Audio, Media & System Tray** | [PyTorch](https://pytorch.org/), [`PyAV`](https://github.com/PyAV-Org/PyAV), [`sounddevice`](https://github.com/spatialaudio/python-sounddevice), [`soundfile`](https://github.com/bastibe/python-soundfile), [`pystray`](https://github.com/moses-palmer/pystray), [Pillow](https://github.com/python-pillow/Pillow) | Audio I/O, automatic audio transcoding (`.aac`/`.m4a`/`.opus` → WAV), and tray integration |
| **Tooling & Testing** | [`uv`](https://github.com/astral-sh/uv), [`ruff`](https://github.com/astral-sh/ruff), [`pytest`](https://github.com/pytest-dev/pytest) | Portable Python 3.12 dependency management, linting, and automated test suite |

---

## 📁 Portable Layout & Privacy Protection

With `app.portable_mode: true` (default), all personal runtime data lives inside directories strictly ignored by [`.gitignore`](.gitignore):
- `data/` — OpenJarvis memory & SQLite state (`data/openjarvis/`), persistent browser profile (`data/browser_profile/`), chat rules/events, generated tracks, and temp files;
- `models/` — local model weights (can be redirected to a shared directory via `configs/local.yaml` or symlinks);
- `voices/` — personal voice cloning audio clips;
- `configs/local.yaml`, `.env` — local machine overrides and secrets.

---

## 🛠️ Developer Commands

```bash
# Install / sync dependencies
uv sync --extra dev --extra speech-lite --extra speech-stt

# Run system diagnostics (OS, GPU/VRAM, Ollama, OpenJarvis, Node, audio devices)
uv run aifriend doctor

# Launch unified Studio + Live HUD + System Tray
uv run aifriend run --open-ui

# Run tests & linter
uv run pytest -q
uv run ruff check .
```

For architectural details and VRAM budgeting, see [ARCHITECTURE.md](ARCHITECTURE.md).

## 📄 License

MIT License (see `pyproject.toml`). Third-party neural models and libraries remain under their respective licenses.
