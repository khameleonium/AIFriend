# AIFriend v2 — Локальный голосовой ИИ-ассистент и агент (Windows + Linux)

Портативный кроссплатформенный локальный ИИ-ассистент на базе **OpenJarvis** и **Ollama** с качественным русским STT/TTS, веб-студией клонирования голосов (**Voice Lab**), живым **Live HUD**, управлением ПК через MCP, веб-поиском и доступом к чатам (включая их веб-версии).

> Старый прототип перенесён в `OldPrototype/` и больше не используется.

## 🚀 Быстрый старт (в 1 клик)

- **Windows:** просто откройте папку проекта и дважды кликните по **[`START.bat`](START.bat)**.
- **Linux:** выполните **`./START.sh`** в корне папки проекта.

Что произойдёт автоматически:
1. Если на компьютере нет `uv` или виртуального окружения `.venv` — скрипт сам всё установит внутрь папки проекта.
2. Если установлена **Ollama**, но ещё не запущена — она стартует автоматически в фоне с портативной папкой моделей.
3. Запустится локальная веб-студия и откроется в браузере на `http://127.0.0.1:8765/` (если программа уже запущена, повторный клик просто откроет вкладку без ошибок).
4. Все недостающие нейросети (Ollama, LLM, GigaAM v3, Silero v5, Qwen3-TTS, ACE-Step 1.5) можно установить в 1 клик прямо во вкладке **«🛠️ Мастер настройки»**.
5. Чтобы остановить программу, просто закройте окно консоли (или нажмите `Ctrl+C`).

## Портативность (из одной папки)

При `app.portable_mode: true` (по умолчанию) всё состояние хранится внутри папки проекта:
- `data/openjarvis/` (`OPENJARVIS_HOME`) — настройки, SQLite-память, каналы, история;
- `data/browser_profile/` — постоянный профиль браузера для веб-чатов (Telegram Web, WhatsApp Web и др.);
- `models/` — веса моделей (локально на ПК можно перенаправить на общую папку вроде `D:\AI Models\AIFriend` через `configs/local.yaml`, чтобы не дублировать файлы);
- `voices/` — ваши аудио-референсы для клонирования голоса (5–15 сек WAV/MP3/FLAC).

## Основные команды (Windows и Linux)

```bash
# Установка базовых зависимостей + STT (GigaAM v3 / Faster-Whisper) + лёгкий TTS
uv sync --extra dev --extra speech-lite --extra speech-stt

# Диагностика системы (ОС, GPU/VRAM FP16, портативные пути, Ollama, OpenJarvis, Node)
uv run aifriend doctor

# Синхронизация конфига OpenJarvis и MCP-серверов (Windows-MCP / Linux + Playwright)
uv run aifriend jarvis-init
uv run aifriend mcp-setup

# Запуск единого сервера: Voice Lab (http://127.0.0.1:8765/) + Live HUD (/hud) + Speech API
uv run aifriend run --open-ui

# Один раз войти в Telegram Web / WhatsApp Web в портативном профиле браузера
uv run aifriend browser-login --url https://web.telegram.org/a/
uv run aifriend browser-login --url https://web.whatsapp.com/

# Тест агента и веб-поиска из консоли
uv run aifriend web-search "OpenJarvis github"
uv run aifriend ask "Кратко расскажи новости про локальные нейросети" --web
uv run aifriend chat

# Дуплексный голосовой режим (Silero VAD + EchoGate + Speech Server + OpenJarvis)
uv run aifriend voice-loop

# Выгрузить модели Ollama из VRAM перед экспериментами с тяжёлыми TTS в Voice Lab
uv run aifriend vram-unload
```

## Тестирование и линтинг

```bash
uv run pytest -v
uv run ruff check .
```

Подробная архитектура, бюджет 11 ГБ VRAM (RTX 2080 Ti, `FP16`/`INT8`) и дорожная карта — в [ARCHITECTURE.md](ARCHITECTURE.md).
