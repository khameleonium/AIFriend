"""Cross-platform interactive screen region selector (Windows + Linux) for OCR & Translation."""

from __future__ import annotations

import argparse
import ctypes
import io
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal

import httpx

from aifriend.config import Settings
from aifriend.vision.screen import ScreenCaptureResult, _encode_pil_image, resolve_vision_model

RegionMode = Literal["ocr", "translate", "describe"]


def _enable_windows_dpi_awareness() -> None:
    if sys.platform.startswith("win"):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def _grab_full_pil_image():
    """Capture full primary screen as a PIL Image (Windows + Linux)."""
    try:
        import mss
        from PIL import Image

        with mss.mss() as sct:
            idx = 1 if len(sct.monitors) > 1 else 0
            shot = sct.grab(sct.monitors[idx])
            return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    except Exception:
        pass

    from PIL import ImageGrab

    return ImageGrab.grab(all_screens=False).convert("RGB")


def _run_picker_gui(out_path: Path, prompt_hint: str) -> int:
    """Fullscreen snipping overlay using stdlib tkinter + Pillow (0=captured, 2=cancelled)."""
    _enable_windows_dpi_awareness()
    import tkinter as tk

    from PIL import ImageEnhance, ImageTk

    full_img = _grab_full_pil_image()
    img_w, img_h = full_img.size

    root = tk.Tk()
    root.attributes("-fullscreen", True)
    root.attributes("-topmost", True)
    root.overrideredirect(True)
    root.configure(cursor="crosshair", bg="#000000")

    scr_w = root.winfo_screenwidth()
    scr_h = root.winfo_screenheight()
    display_img = (
        full_img.resize((scr_w, scr_h)) if (scr_w, scr_h) != (img_w, img_h) else full_img.copy()
    )
    dimmed = ImageEnhance.Brightness(display_img).enhance(0.55)
    tk_dim = ImageTk.PhotoImage(dimmed)

    canvas = tk.Canvas(root, width=scr_w, height=scr_h, highlightthickness=0, bd=0)
    canvas.pack(fill="both", expand=True)
    canvas.create_image(0, 0, anchor="nw", image=tk_dim)

    # Top centered instruction banner
    banner_w = 540
    bx0 = (scr_w - banner_w) // 2
    canvas.create_rectangle(bx0, 18, bx0 + banner_w, 58, fill="#0f172a", outline="#3b82f6", width=2)
    canvas.create_text(
        scr_w // 2,
        38,
        text=prompt_hint,
        fill="#eef2f9",
        font=("Segoe UI", 11, "bold"),
    )

    state: dict[str, object] = {"x0": 0, "y0": 0, "rect": None, "label": None, "box": None}

    def _on_press(ev: tk.Event) -> None:
        state["x0"], state["y0"] = ev.x, ev.y
        if state["rect"]:
            canvas.delete(state["rect"])
        if state["label"]:
            canvas.delete(state["label"])
        state["rect"] = canvas.create_rectangle(
            ev.x, ev.y, ev.x, ev.y, outline="#60a5fa", width=2
        )
        state["label"] = canvas.create_text(
            ev.x + 6, ev.y - 10, text="", fill="#93c5fd", anchor="sw", font=("Segoe UI", 10, "bold")
        )

    def _on_drag(ev: tk.Event) -> None:
        x0, y0 = int(state["x0"]), int(state["y0"])
        if state["rect"]:
            canvas.coords(state["rect"], x0, y0, ev.x, ev.y)
        if state["label"]:
            w, h = abs(ev.x - x0), abs(ev.y - y0)
            canvas.coords(state["label"], min(x0, ev.x) + 4, max(20, min(y0, ev.y) - 6))
            canvas.itemconfig(state["label"], text=f"{w} × {h} px")

    def _on_release(ev: tk.Event) -> None:
        x0, y0 = int(state["x0"]), int(state["y0"])
        left, right = sorted((x0, ev.x))
        top, bottom = sorted((y0, ev.y))
        if right - left >= 12 and bottom - top >= 12:
            sx = img_w / float(scr_w)
            sy = img_h / float(scr_h)
            state["box"] = (
                int(round(left * sx)),
                int(round(top * sy)),
                int(round(right * sx)),
                int(round(bottom * sy)),
            )
        root.quit()

    def _on_cancel(_ev: tk.Event | None = None) -> None:
        state["box"] = None
        root.quit()

    canvas.bind("<ButtonPress-1>", _on_press)
    canvas.bind("<B1-Motion>", _on_drag)
    canvas.bind("<ButtonRelease-1>", _on_release)
    root.bind("<Escape>", _on_cancel)
    root.bind("<ButtonPress-3>", _on_cancel)
    root.focus_force()
    root.mainloop()
    root.destroy()

    box = state["box"]
    if not isinstance(box, tuple):
        return 2

    cropped = full_img.crop(box)
    cropped.save(out_path, format="PNG")
    return 0


def capture_screen_region_interactive(
    *,
    prompt_hint: str = "AIFriend: выделите область экрана мышкой (Esc или ПКМ — отмена)",
    max_side: int = 1600,
    timeout_sec: float = 90.0,
) -> ScreenCaptureResult | None:
    """
    Launch the interactive fullscreen region picker in a clean subprocess.
    Returns ``ScreenCaptureResult`` or ``None`` if the user cancelled.
    """
    from PIL import Image

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "aifriend.vision.region_picker",
                "--out",
                str(tmp_path),
                "--hint",
                prompt_hint,
            ],
            timeout=timeout_sec,
            check=False,
        )
        if res.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            return None
        with Image.open(tmp_path) as cropped:
            return _encode_pil_image(
                cropped.copy(), max_side=max_side, quality=90, backend="region_picker"
            )
    finally:
        tmp_path.unlink(missing_ok=True)


async def analyze_region_image(
    settings: Settings,
    *,
    image_base64: str,
    mode: RegionMode = "ocr",
    target_lang: str = "русский",
) -> dict[str, str]:
    """Run local Vision LLM (e.g. gemma4-vision) on a cropped screen region for OCR/Translation."""
    vision_model, _ = await resolve_vision_model(settings)
    if not vision_model:
        raise RuntimeError(
            "В Ollama не найдена модель со зрением (Vision). "
            "Установите gemma4-vision или qwen2.5vl в Мастере настройки."
        )

    if mode == "ocr":
        prompt = (
            "Точно распознай и перепиши ВЕСЬ текст с этого фрагмента экрана, сохраняя абзацы "
            "и форматирование. Выведи только распознанный текст, без лишних вступлений."
        )
    elif mode == "translate":
        prompt = (
            f"Распознай весь текст на этом фрагменте экрана и качественно переведи его на "
            f"{target_lang} язык. Выведи понятный перевод (без лишней воды)."
        )
    else:
        prompt = "Кратко и понятно объясни, что изображено на этом фрагменте экрана."

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{settings.ollama.base_url.rstrip('/')}/api/chat",
            json={
                "model": vision_model,
                "messages": [
                    {"role": "user", "content": prompt, "images": [image_base64]},
                ],
                "think": False,
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 800},
            },
        )
        resp.raise_for_status()
        text = str(resp.json().get("message", {}).get("content", "")).strip()

    return {"text": text, "model": vision_model, "mode": mode}


def crop_image_bytes(
    image_bytes: bytes, *, x: int, y: int, width: int, height: int
) -> ScreenCaptureResult:
    """Non-interactive crop helper (useful for tests & programmatic region OCR)."""
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as img:
        cropped = img.crop((x, y, x + width, y + height))
        return _encode_pil_image(cropped, max_side=1600, quality=90, backend="crop")


def _main() -> None:
    parser = argparse.ArgumentParser(description="AIFriend interactive screen region picker")
    parser.add_argument("--out", required=True)
    parser.add_argument("--hint", default="AIFriend: выделите область экрана (Esc — отмена)")
    args = parser.parse_args()
    code = _run_picker_gui(Path(args.out), args.hint)
    raise SystemExit(code)


if __name__ == "__main__":
    _main()
