# AIFriend v2 — Локальный голосовой ИИ-ассистент и агент (Windows + Linux)

Кроссплатформенный локальный голосовой ассистент на базе **OpenJarvis** и **Ollama** с качественным русским распознаванием речи, клонированием и стримингом голоса, управлением ПК, веб-поиском и интеграцией мессенджеров (включая их веб-версии).

> Старый прототип перенесён в `OldPrototype/` и больше не развивается.

## Основные возможности (архитектура v2)

1. **Живой голос и Voice Lab:**
   - Дуплексный голосовой конвейер: `Silero VAD + WebRTC AEC + openWakeWord`.
   - STT: **GigaAM v3** (SOTA для русского) + опция `faster-whisper large-v3-turbo`.
   - TTS с клонированием голоса: **Qwen3-TTS**, **Chatterbox Multilingual**, **Fish Speech**, **F5-TTS** (и лёгкий CPU-резерв **Silero v5**), плюс веб-студия Voice Lab для экспериментов с голосами.
2. **Агентное ядро (OpenJarvis + Ollama):**
   - Локальные LLM через Ollama с автоматическим управлением VRAM (оптимизировано под RTX 2080 Ti 11 ГБ, `FP16`/`INT8`).
   - Долгосрочная память, навыки, планировщик дайджестов и нативный MCP.
3. **Управление ПК, веб-поиск и чаты:**
   - Управление ОС: `Windows-MCP` (Windows) / Linux desktop adapter (Linux).
   - Веб-поиск и любые веб-чаты (Telegram Web, WhatsApp Web и др.) через `@playwright/mcp` с сохранённым профилем браузера + нативные каналы OpenJarvis.

## Быстрый старт (Windows & Linux)

Требования: [`uv`](https://docs.astral.sh/uv/), Python 3.12 (подтянется через `uv` автоматически), Ollama, Node.js (для Playwright MCP).

```bash
# 1. Установить зависимости проекта
uv sync

# 2. Проверить окружение (ОС, GPU, Ollama, OpenJarvis, Node, аудио)
uv run aifriend doctor
```

Подробная архитектура и дорожная карта описаны в [ARCHITECTURE.md](ARCHITECTURE.md).
