#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "============================================================"
echo "  AIFriend v2 — Портативный запуск и автонастройка (Linux)"
echo "============================================================"
echo ""

if ! command -v uv >/dev/null 2>&1; then
    echo "[!] Менеджер окружений 'uv' не найден."
    echo "[*] Устанавливаю uv автоматически с официального сайта astral.sh..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    if ! command -v uv >/dev/null 2>&1; then
        echo "[ОШИБКА] Не удалось установить uv. Установите вручную: https://docs.astral.sh/uv/"
        exit 1
    fi
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "[*] Первый запуск! Создаю портативное окружение Python 3.12 в .venv..."
    uv sync --python 3.12
fi

echo "[*] Запускаю AIFriend Audio Studio на http://127.0.0.1:8765/ ..."
echo "    Все недостающие модели и компоненты можно установить в 1 клик"
echo "    во вкладке 'Мастер настройки' в браузере."
echo ""
if command -v xdg-open >/dev/null 2>&1; then
    (sleep 2 && xdg-open "http://127.0.0.1:8765/" >/dev/null 2>&1 || true) &
fi
exec .venv/bin/aifriend run
