# Architecture — AIFriend v2

## Design Philosophy

AIFriend v2 separates concerns into loosely coupled, cross-platform (**Windows + Linux**) layers built around **OpenJarvis** and **Ollama**:

1. **Do not reinvent the agent runtime:** `open-jarvis/OpenJarvis` provides the agent loop, memory, scheduler, skills, MCP client, and native messaging channels (Telegram, WhatsApp Baileys, Email).
2. **Own the Russian voice experience & Voice Lab:** Local Russian STT/TTS, voice cloning experimentation, full-duplex VAD/AEC/barge-in, and VRAM orchestration live in `src/aifriend/`.
3. **Standardize integrations via MCP:** Desktop control, web search, and arbitrary web chats plug in via Model Context Protocol (MCP) servers rather than fragile regex tags.
4. **Cross-platform by construction:** All core modules run identically on Windows and Linux; OS-specific pieces sit behind `src/aifriend/platform/`.

---

## System Layers

```text
Desktop Shell (Tray / HUD / Hotkeys)      Voice Lab Web UI (Clone & Compare TTS)
                │                                           │
                ▼                                           ▼
     Audio Duplex Client                        Local Speech Server (FastAPI)
  (sounddevice + AEC + Silero VAD        (/v1/audio/speech, /v1/audio/transcriptions,
        + openWakeWord)                    WS stream, pluggable STT/TTS adapters)
                │                                           │
                └───────────────────┬───────────────────────┘
                                    ▼
                        VRAM Manager (Ollama API)
               (Live Dialogue profile ↔ Voice Lab profile)
                                    │
                                    ▼
                     OpenJarvis Core + Ollama Runtime
                 (Agents · Memory · Scheduler · Channels)
                   │                │                 │
                   ▼                ▼                 ▼
            Desktop Control     Web Search       Chats & Web Chats
        (Windows-MCP on Win /  (DuckDuckGo /   (OpenJarvis Telegram +
         Linux AT-SPI / xdo)    SearXNG MCP)    WhatsApp + Playwright MCP
                                                with persistent profile)
```

---

## Directory Layout

```text
AIFriend/
├── OldPrototype/             # ARCHIVED v1 (ignored by Git and AI agents)
├── configs/
│   ├── default.yaml          # Main cross-platform configuration
│   └── mcp.example.json      # Template MCP server registry (Windows/Linux)
├── prompts/
│   └── persona_ru.md         # Russian voice assistant persona & rules
├── scripts/                  # Thin launcher scripts (.ps1/.bat + .sh)
├── src/aifriend/
│   ├── cli.py                # Unified CLI (`aifriend doctor`, `speech-server`, etc.)
│   ├── config.py             # Typed Pydantic config loader (YAML + env + local overrides)
│   ├── vram/                 # Ollama VRAM manager (load/unload profiles for 11 GB GPU)
│   ├── speech/               # Pluggable STT/TTS adapters + FastAPI OpenAI-compat server
│   ├── audio/                # Duplex audio I/O (sounddevice, Silero VAD, AEC, wake-word)
│   ├── voice_lab/            # Local Web UI for voice cloning & TTS experiments
│   ├── jarvis_bridge/        # Thin client/config bridge to OpenJarvis API & channels
│   ├── platform/             # OS abstraction (Windows vs Linux desktop/MCP helpers)
│   └── ui/                   # Cross-platform Tray + compact HUD shell
├── tests/                    # Pytest unit & integration tests
├── voices/                   # Local voice reference clips (gitignored except README)
├── ARCHITECTURE.md
├── AGENTS.md
├── README.md
└── pyproject.toml
```

---

## VRAM Budget Profiles (RTX 2080 Ti — 11 GB, Turing `sm_75`, FP16/INT8)

### Profile A: `live_dialogue` (Resident total target <= 9.8 GB)
- **OS / Compositor headroom:** ~0.8–1.0 GB
- **Ollama LLM (Q4_K_M):** ~5.2–5.8 GB (e.g., `qwen3:8b` or `qwen2.5:7b-instruct`; `qwen2.5vl:7b` on demand for vision)
- **STT:** GigaAM v3 ONNX (~0.5 GB VRAM or CPU ~250 ms) / optional `faster-whisper large-v3-turbo` (`int8_float16`, ~1.5 GB)
- **TTS:** Qwen3-TTS 0.6B (`float16`, ~2.5–3.0 GB) or Chatterbox Multilingual (`float16`, ~3.5 GB) or Silero v5 (CPU, 0 GB)
- **VAD / Wake-Word / AEC:** CPU (<5%, 0 GB)

### Profile B: `voice_lab` (Heavy TTS & Voice Cloning experiments)
- `VRAMManager` unloads active Ollama models (`POST /api/generate` with `keep_alive: 0`).
- Up to ~10 GB VRAM available for Qwen3-TTS 1.7B, Fish Speech 1.5/S2, Chatterbox Multilingual, or F5-TTS Russian.

---

## Implementation Roadmap

- **Phase 0 (Complete):** Archive v1 into `OldPrototype/`, initialize Git, scaffold cross-platform v2 package & tooling.
- **Phase 1:** Install Ollama + OpenJarvis, configure Russian persona, verify agent loop + Web Search MCP.
- **Phase 2:** Build Speech Server (GigaAM v3 + Qwen3-TTS / Chatterbox / Fish Speech / F5-TTS / Silero v5) + Voice Lab Web UI + VRAM Manager + Duplex Audio (Silero VAD + AEC + openWakeWord).
- **Phase 3:** Wire `Windows-MCP` (Windows) / Linux desktop MCP, `@playwright/mcp` persistent browser profile for web chats, and OpenJarvis Telegram/WhatsApp channels.
- **Phase 4:** Cross-platform Tray + HUD shell, end-to-end latency benchmarks, and test coverage.
