"""Cross-platform System Tray companion for AIFriend v2 (Windows + Linux)."""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from typing import Any

import httpx

logger = logging.getLogger(__name__)


def tray_available() -> bool:
    """Return True if pystray + Pillow are installed and a graphical display is present."""
    if importlib.util.find_spec("pystray") is None or importlib.util.find_spec("PIL") is None:
        return False
    if not sys.platform.startswith("win") and sys.platform != "darwin":
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            return False
    return True


def open_web_ui(base_url: str, path: str = "/") -> bool:
    """Open Voice Lab, Live HUD, or a specific tab in the default browser (Windows + Linux)."""
    target = f"{base_url.rstrip('/')}{path}"
    return webbrowser.open(target)


def build_tray_icon_image(state: str = "idle") -> Any:
    """Render a crisp 64x64 AIFriend tray icon with a live color status dot."""
    from PIL import Image, ImageDraw

    palette = {
        "idle": ("#22c55e", "#1d4ed8"),
        "busy": ("#a855f7", "#6d28d9"),
        "pending": ("#f59e0b", "#b45309"),
        "paused": ("#94a3b8", "#334155"),
        "error": ("#ef4444", "#991b1b"),
    }
    dot_color, ring_color = palette.get(state, palette["idle"])

    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Dark rounded circle badge
    draw.ellipse((4, 4, 60, 60), fill="#0f172a", outline=ring_color, width=4)
    # Stylized minimalist "AI" wave / microphone bar in center
    draw.rounded_rectangle((20, 22, 26, 42), radius=3, fill="#e2e8f0")
    draw.rounded_rectangle((29, 15, 35, 49), radius=3, fill="#60a5fa")
    draw.rounded_rectangle((38, 24, 44, 40), radius=3, fill="#e2e8f0")
    # Live status dot in bottom-right corner
    draw.ellipse((43, 43, 61, 61), fill=dot_color, outline="#0f172a", width=3)
    return img


class AIFriendTray:
    """
    Runs a native Windows/Linux system tray icon connected to the local AIFriend server.
    Provides live task/VRAM status, OS notifications, quick screen-region OCR/Translation,
    pause/resume, VRAM unload, restart, and exit.
    """

    def __init__(
        self,
        base_url: str,
        *,
        on_quit: Callable[[], None] | None = None,
        on_restart: Callable[[], None] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.on_quit = on_quit
        self.on_restart = on_restart
        self._icon: Any = None
        self._stop_ev = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self._status_line: str = "Статус: запуск..."
        self._paused: bool = False
        self._state_key: str = "idle"
        self._seen_finished_ids: set[str] = set()
        self._seen_pending_ids: set[str] = set()
        self._model_slots: list[dict[str, Any]] = []
        self._model_slots_sig: tuple[tuple[str, int], ...] = ()

    def _notify(self, title: str, message: str) -> None:
        if self._icon is None:
            return
        try:
            self._icon.notify(message[:220], title[:64])
        except Exception:
            pass

    def _post_bg(
        self, path: str, payload: dict[str, Any] | None = None, *, label: str = ""
    ) -> None:
        def _worker() -> None:
            try:
                resp = httpx.post(
                    f"{self.base_url}{path}",
                    json=payload or {},
                    timeout=180.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    msg = (
                        data.get("text")
                        or data.get("assistant_text")
                        or data.get("message")
                        or "Выполнено!"
                    )
                    if label:
                        self._notify(label, str(msg))
                else:
                    detail = resp.text[:160]
                    if label:
                        self._notify(f"{label} — ошибка", detail)
            except Exception as exc:
                if label:
                    self._notify(f"{label} — ошибка", str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _poll_loop(self) -> None:
        client = httpx.Client(timeout=3.0)
        try:
            while not self._stop_ev.wait(3.0):
                try:
                    act = client.get(f"{self.base_url}/api/activity").json()
                    pc = client.get(f"{self.base_url}/api/pc/status").json()
                except Exception:
                    continue

                active = act.get("active") or []
                recent = act.get("recent") or []
                pending = pc.get("pending_actions") or []
                gpu = act.get("gpu") or {}
                vram_txt = ""
                if gpu.get("total_vram_mb"):
                    u = gpu["used_vram_mb"] / 1024.0
                    t = gpu["total_vram_mb"] / 1024.0
                    vram_txt = f" | VRAM {u:.1f}/{t:.1f} ГБ"

                new_state = "idle"
                if pending:
                    new_state = "pending"
                    self._status_line = f"🛡️ Ждёт подтверждения: {pending[0].get('title_ru', '')}"
                    for p_act in pending:
                        pid = str(p_act.get("id") or "")
                        if pid and pid not in self._seen_pending_ids:
                            self._seen_pending_ids.add(pid)
                            self._notify(
                                "🛡️ Требуется подтверждение",
                                str(p_act.get("prompt_ru") or p_act.get("title_ru")),
                            )
                elif active:
                    new_state = "busy"
                    cur = active[0]
                    pct = cur.get("progress_pct")
                    p_str = f" {int(pct)}%" if isinstance(pct, (int, float)) and pct > 0 else ""
                    self._status_line = f"⏳ {cur.get('title', 'Задача')[:42]}{p_str}{vram_txt}"
                elif self._paused:
                    new_state = "paused"
                    self._status_line = f"⏸️ На паузе{vram_txt}"
                else:
                    self._status_line = f"🟢 Свободен{vram_txt}"

                # Notify once when background music/setup tasks finish
                for item in recent[:4]:
                    tid = str(item.get("id") or "")
                    kind = str(item.get("kind") or "")
                    st = str(item.get("status") or "")
                    if not tid or tid in self._seen_finished_ids:
                        continue
                    self._seen_finished_ids.add(tid)
                    if kind in {"music", "setup", "vision", "chats"} and st in {
                        "succeeded",
                        "failed",
                    }:
                        if st == "succeeded":
                            self._notify("✅ Готово", str(item.get("detail") or item.get("title")))
                        else:
                            err_txt = str(item.get("error") or item.get("title"))
                            self._notify("❌ Ошибка задачи", err_txt)

                if self._icon is not None:
                    self._icon.title = f"AIFriend v2 — {self._status_line}"[:120]
                    if new_state != self._state_key:
                        self._state_key = new_state
                        self._icon.icon = build_tray_icon_image(new_state)

                slots = act.get("model_slots")
                if isinstance(slots, list):
                    self._model_slots = list(slots)
                    sig = tuple(
                        (str(s.get("id") or ""), int(s.get("vram_mb") or 0) // 100)
                        for s in slots
                        if s.get("loaded")
                    )
                    if sig != self._model_slots_sig:
                        self._model_slots_sig = sig
                        # On Windows, _Win32SafeTrayIcon rebuilds the native HMENU
                        # synchronously on the Win32 UI thread inside WM_RBUTTONUP.
                        # Never call DestroyMenu/CreatePopupMenu from this background
                        # polling thread on Windows (cross-thread HMENU breaks TrackPopupMenuEx).
                        if self._icon is not None and not sys.platform.startswith("win"):
                            try:
                                self._icon.update_menu()
                            except Exception as exc:
                                logger.warning("Tray update_menu failed: %s", exc)
        finally:
            client.close()

    def _trigger_region(self, mode: str, label: str) -> None:
        def _worker() -> None:
            try:
                resp = httpx.post(
                    f"{self.base_url}/api/vision/region",
                    json={"mode": mode, "target_lang": "русский", "copy_to_clipboard": True},
                    timeout=180.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("cancelled"):
                        return
                    txt = str(data.get("text") or "").strip()
                    self._notify(label, txt or "Готово (скопировано в буфер и Live HUD).")
                    open_web_ui(self.base_url, "/?tab=hud")
                else:
                    self._notify(f"{label} — ошибка", resp.text[:160])
            except Exception as exc:
                self._notify(f"{label} — ошибка", str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _toggle_pause(self) -> None:
        def _worker() -> None:
            try:
                r = httpx.post(f"{self.base_url}/api/system/pause-toggle", timeout=10.0)
                if r.status_code == 200:
                    d = r.json()
                    self._paused = bool(d.get("paused"))
                    self._notify("AIFriend v2", str(d.get("message") or "Режим переключён"))
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _restart_app(self) -> None:
        self._notify("AIFriend v2", "Выгружаю модели, браузер и перезапускаю сервер...")
        if self.on_restart:
            self.stop()
            self.on_restart()
            return
        self._quit_app()

    def _loaded_model_slots(self) -> list[dict[str, Any]]:
        return [s for s in list(self._model_slots) if s.get("loaded")]

    def _unload_single_model(self, model_id: str, label: str) -> None:
        self._post_bg(
            "/api/vram/resolve",
            {"action": "unload_model", "targets": [model_id]},
            label=f"🧹 Выгружено: {label}",
        )

    def _make_unload_callback(self, model_id: str, label: str) -> Callable[[], None]:
        """Build a 0-arg callback compatible with pystray's MenuItem._assert_action."""

        def _callback() -> None:
            self._unload_single_model(model_id, label)

        return _callback

    def _build_unload_menu_items(self) -> Any:
        import pystray

        loaded = self._loaded_model_slots()
        if not loaded:
            yield pystray.MenuItem(
                "🟢 Нет загруженных моделей (память свободна)",
                None,
                enabled=False,
            )
            return

        for slot in loaded:
            mid = str(slot.get("id") or "")
            label = str(slot.get("label") or mid)
            vram_mb = int(slot.get("vram_mb") or 0)
            mem_tag = (
                f" ({vram_mb / 1024:.1f} ГБ)"
                if vram_mb >= 1024
                else (f" ({vram_mb} МБ)" if vram_mb > 0 else "")
            )
            title = f"✅ {label}{mem_tag}"
            yield pystray.MenuItem(
                title,
                self._make_unload_callback(mid, label),
            )

        yield pystray.Menu.SEPARATOR
        yield pystray.MenuItem(
            f"🧹 Выгрузить ВСЕ модели разом ({len(loaded)})",
            lambda: self._post_bg(
                "/api/vram/resolve",
                {
                    "action": "unload_all_models",
                    "targets": [
                        "acestep",
                        "ollama",
                        "qwen3_tts",
                        "silero_v5",
                        "faster_whisper",
                        "gigaam_v3",
                    ],
                },
                label="🧹 Все модели выгружены",
            ),
        )

    def _quit_app(self) -> None:
        self._notify("AIFriend v2", "Останавливаю задачи, выгружаю модели и выхожу...")
        self.stop()
        if self.on_quit:
            self.on_quit()

    def _build_menu(self) -> Any:
        import pystray

        return pystray.Menu(
            pystray.MenuItem(lambda _it: self._status_line, None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "🖥️ Открыть студию AIFriend",
                lambda: open_web_ui(self.base_url, "/"),
                default=True,
            ),
            pystray.MenuItem(
                "🟢 Открыть Живого ассистента",
                lambda: open_web_ui(self.base_url, "/?tab=hud"),
            ),
            pystray.MenuItem(
                "💬 Чаты, выжимки и сценарии",
                lambda: open_web_ui(self.base_url, "/?tab=chats"),
            ),
            pystray.MenuItem(
                "🎵 Музыкальная студия",
                lambda: open_web_ui(self.base_url, "/?tab=music"),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "✂️ Распознать текст с области экрана (OCR)",
                lambda: self._trigger_region("ocr", "✂️ Текст распознан (в буфере и HUD)"),
            ),
            pystray.MenuItem(
                "🌍 Перевести область экрана на русский",
                lambda: self._trigger_region("translate", "🌍 Перевод области (в буфере и HUD)"),
            ),
            pystray.MenuItem(
                "👁️ Посмотри на весь экран",
                lambda: self._post_bg(
                    "/api/vision/screen",
                    {
                        "prompt": "Опиши кратко, что на экране.",
                        "speak": True,
                        "speak_target": "server",
                    },
                    label="👁️ Анализ экрана",
                ),
            ),
            pystray.MenuItem(
                "🎧 Распознать речь (STT Lab)",
                lambda: open_web_ui(self.base_url, "/?tab=stt"),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                lambda _it: (
                    "▶ Возобновить работу"
                    if self._paused
                    else "⏸️ Приостановить (микрофон + чаты)"
                ),
                lambda: self._toggle_pause(),
            ),
            pystray.MenuItem(
                "⏹️ Остановить текущую задачу (СТОП)",
                lambda: self._post_bg(
                    "/api/activity/cancel-all",
                    {},
                    label="⏹️ Текущая задача остановлена",
                ),
            ),
            pystray.MenuItem(
                lambda _it: (
                    f"🧹 Выгрузить модель ({len(self._loaded_model_slots())} в памяти)..."
                    if self._loaded_model_slots()
                    else "🧹 Модели в памяти (0 — свободно)"
                ),
                pystray.Menu(self._build_unload_menu_items),
            ),
            pystray.MenuItem("🔄 Перезапустить сервер", lambda: self._restart_app()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("❌ Выход", lambda: self._quit_app()),
        )

    def _create_icon(self, menu: Any) -> Any:
        import pystray

        icon_cls: type[Any] = pystray.Icon
        if sys.platform.startswith("win") and hasattr(pystray.Icon, "_on_notify"):
            from pystray._util import win32

            class _Win32SafeTrayIcon(pystray.Icon):
                """Win32 pystray.Icon subclass that rebuilds HMENU atomically on the UI thread."""

                def _update_menu(self) -> None:
                    old_handle = getattr(self, "_menu_handle", None)
                    callbacks: list[Any] = []
                    try:
                        hmenu = self._create_menu(self.menu, callbacks)
                    except Exception as exc:
                        logger.warning("Tray menu rebuild failed (keeping old menu): %s", exc)
                        return
                    if not hmenu:
                        return
                    self._menu_handle = (hmenu, callbacks)
                    if old_handle:
                        try:
                            win32.DestroyMenu(old_handle[0])
                        except Exception:
                            pass

                def _on_notify(self, wparam: Any, lparam: Any) -> None:
                    if lparam == win32.WM_RBUTTONUP:
                        # Refresh dynamic status, pause state, and loaded models right on the
                        # Win32 message-loop thread immediately before TrackPopupMenuEx.
                        self._update_menu()
                    super()._on_notify(wparam, lparam)

            icon_cls = _Win32SafeTrayIcon

        return icon_cls(
            "AIFriend",
            build_tray_icon_image("idle"),
            "AIFriend v2 — Готов",
            menu,
        )

    def start_background(self) -> bool:
        """Start the system tray icon in a daemon thread (non-blocking for uvicorn)."""
        if not tray_available():
            return False

        menu = self._build_menu()
        self._icon = self._create_icon(menu)
        self._stop_ev.clear()
        self._poll_thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="aifriend-tray-poll"
        )
        self._poll_thread.start()

        def _run_icon() -> None:
            try:
                self._icon.run()
            except Exception as exc:
                logger.warning("Tray icon loop exited with error: %s", exc)

        threading.Thread(target=_run_icon, daemon=True, name="aifriend-tray-icon").start()
        return True

    def stop(self) -> None:
        self._stop_ev.set()
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass
            self._icon = None


def wait_and_start_tray(
    base_url: str,
    *,
    on_quit: Callable[[], None] | None = None,
    on_restart: Callable[[], None] | None = None,
) -> AIFriendTray | None:
    """Start tray icon as soon as local HTTP server comes online."""
    if not tray_available():
        return None
    tray = AIFriendTray(base_url, on_quit=on_quit, on_restart=on_restart)

    def _delayed() -> None:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"{base_url.rstrip('/')}/health", timeout=0.8).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.3)
        tray.start_background()

    threading.Thread(target=_delayed, daemon=True, name="aifriend-tray-boot").start()
    return tray
