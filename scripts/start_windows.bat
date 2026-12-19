@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0.."

echo ============================================================
echo   AIFriend v2 — Портативный запуск и автонастройка (Windows)
echo ============================================================
echo.

where uv >nul 2>&1
if errorlevel 1 (
    echo [!] Менеджер окружений "uv" не найден на компьютере.
    echo     Он нужен для быстрой портативной установки Python 3.12 и библиотек внутрь папки проекта.
    echo.
    echo [*] Устанавливаю uv автоматически с официального сайта astral.sh...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
    where uv >nul 2>&1
    if errorlevel 1 (
        echo.
        echo [ОШИБКА] Не удалось автоматически установить uv.
        echo Возможные причины: нет интернета, блокировка VPN или антивируса.
        echo Решение: установите uv вручную с https://docs.astral.sh/uv/ и перезапустите этот файл.
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [*] Первый запуск! Создаю портативное окружение Python 3.12 в папке .venv...
    uv sync --python 3.12
    if errorlevel 1 (
        echo.
        echo [ОШИБКА] Не удалось создать окружение Python или скачать пакеты.
        echo Возможные причины: обрыв сети, VPN, нехватка места на диске.
        echo Проверьте интернет и запустите этот файл снова.
        pause
        exit /b 1
    )
)

echo [*] Запускаю AIFriend Audio Studio на http://127.0.0.1:8765/ ...
echo     Все недостающие модели (Ollama, Silero, GigaAM, Qwen3-TTS, ACE-Step) можно
echo     установить в 1 клик прямо в браузере во вкладке "Мастер настройки".
echo.
start "" http://127.0.0.1:8765/
".venv\Scripts\aifriend.exe" run

if errorlevel 1 (
    echo.
    echo [!] AIFriend завершился с ошибкой. Проверьте сообщение выше.
    pause
)
