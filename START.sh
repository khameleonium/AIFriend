#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "============================================================"
echo "  AIFriend v2 — Портативный запуск (Linux)"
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

if [ ! -x ".venv/bin/aifriend" ]; then
    echo "[*] Первый запуск! Создаю портативное окружение Python 3.12 в .venv..."
    uv sync --python 3.12
fi

echo "[*] Запускаю AIFriend (интерфейс откроется в браузере автоматически)..."
echo "    Все недостающие нейросети и компоненты можно установить в 1 клик"
echo "    во вкладке 'Мастер настройки' прямо в браузере."
echo ""

export AIFRIEND_LAUNCHER=1
OPEN_UI_FLAG="--open-ui"

while true; do
    set +e
    .venv/bin/aifriend run $OPEN_UI_FLAG
    RC=$?
    set -e
    if [ "$RC" -eq 42 ]; then
        echo ""
        echo "[*] Перезапускаю сервер AIFriend v2..."
        OPEN_UI_FLAG=""
        sleep 1
        continue
    fi
    exit "$RC"
done
