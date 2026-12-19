"""Cross-platform screen capture, Vision intent detection, and Ollama vision model resolver."""

from __future__ import annotations

import base64
import io
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from aifriend.config import Settings

_VISION_INTENT_RE = re.compile(
    r"(?:"
    r"посмотри\s+на\s+экран|"
    r"глянь\s+на\s+экран|"
    r"что\s+(?:у\s+меня\s+)?на\s+экране|"
    r"что\s+сейчас\s+на\s+экране|"
    r"прочитай\s+(?:с\s+экрана|что\s+на\s+экране)|"
    r"покажи\s+что\s+видишь|"
    r"что\s+ты\s+видишь\s+на\s+экране|"
    r"что\s+я\s+(?:сейчас\s+)?открыл|"
    r"помоги\s+с\s+(?:этим\s+)?экраном|"
    r"сделай\s+скриншот|"
    r"look\s+at\s+(?:my\s+)?screen|"
    r"what(?:'s|\s+is)\s+on\s+(?:my\s+)?screen"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ScreenCaptureResult:
    image_base64: str
    data_url: str
    width: int
    height: int
    backend: str
    byte_size: int

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "backend": self.backend,
            "byte_size": self.byte_size,
            "data_url": self.data_url,
        }


def is_vision_request(text: str) -> bool:
    """Return True if the user asks the assistant to look at the screen."""
    return bool(_VISION_INTENT_RE.search(text or ""))


def _encode_pil_image(
    img: Any,
    *,
    max_side: int = 1280,
    quality: int = 82,
    backend: str = "pillow",
) -> ScreenCaptureResult:
    from PIL import Image

    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    elif img.mode == "L":
        img = img.convert("RGB")

    w, h = img.size
    if max(w, h) > max_side > 0:
        scale = max_side / float(max(w, h))
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
        w, h = img.size

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    return ScreenCaptureResult(
        image_base64=b64,
        data_url=f"data:image/jpeg;base64,{b64}",
        width=w,
        height=h,
        backend=backend,
        byte_size=len(raw),
    )


def _capture_linux_cli() -> tuple[Any, str] | None:
    """Fallback screen capture for Linux Wayland/X11 desktop environments."""
    from PIL import Image

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    candidates: list[tuple[str, list[str]]] = [
        ("grim", ["grim", str(tmp_path)]),
        ("gnome-screenshot", ["gnome-screenshot", "-f", str(tmp_path)]),
        ("spectacle", ["spectacle", "-b", "-n", "-o", str(tmp_path)]),
        ("scrot", ["scrot", str(tmp_path)]),
        ("import", ["import", "-window", "root", str(tmp_path)]),
    ]
    try:
        for tool_name, cmd in candidates:
            if not shutil.which(tool_name):
                continue
            res = subprocess.run(cmd, capture_output=True, timeout=8, check=False)
            if res.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
                with Image.open(tmp_path) as loaded:
                    return loaded.copy(), tool_name
    finally:
        tmp_path.unlink(missing_ok=True)
    return None


def capture_screen(
    *,
    max_side: int = 1280,
    quality: int = 82,
    monitor: int = 1,
) -> ScreenCaptureResult:
    """
    Capture the current desktop screen cleanly on Windows and Linux.
    Tries mss -> PIL.ImageGrab -> Linux CLI tools (grim/gnome-screenshot/scrot).
    """
    errors: list[str] = []

    # 1. Try mss (fast cross-platform X11/Windows capture if installed)
    try:
        import mss
        from PIL import Image

        with mss.mss() as sct:
            idx = monitor if monitor < len(sct.monitors) else 0
            shot = sct.grab(sct.monitors[idx])
            img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            return _encode_pil_image(img, max_side=max_side, quality=quality, backend="mss")
    except Exception as exc:
        errors.append(f"mss: {exc}")

    # 2. Try Pillow ImageGrab (works natively on Windows & macOS, X11 on Linux)
    try:
        from PIL import ImageGrab

        img = ImageGrab.grab(all_screens=False)
        return _encode_pil_image(
            img, max_side=max_side, quality=quality, backend="pillow_imagegrab"
        )
    except Exception as exc:
        errors.append(f"ImageGrab: {exc}")

    # 3. Try Linux Wayland/X11 CLI screenshot utilities
    try:
        cli_res = _capture_linux_cli()
        if cli_res is not None:
            img, tool_name = cli_res
            return _encode_pil_image(
                img, max_side=max_side, quality=quality, backend=f"linux_{tool_name}"
            )
    except Exception as exc:
        errors.append(f"linux_cli: {exc}")

    raise RuntimeError(
        "Не удалось сделать скриншот экрана. "
        f"Подробности: {'; '.join(errors)}"
    )


async def inspect_ollama_vision_models(base_url: str) -> list[dict[str, Any]]:
    """Query Ollama for installed models and detect which ones support Vision."""
    url = base_url.rstrip("/")
    results: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            tags_resp = await client.get(f"{url}/api/tags")
            if tags_resp.status_code != 200:
                return []
            models = tags_resp.json().get("models", [])
            for m in models:
                name = str(m.get("name", "")).strip()
                if not name:
                    continue
                caps: list[str] = []
                try:
                    show_resp = await client.post(f"{url}/api/show", json={"name": name})
                    if show_resp.status_code == 200:
                        caps = [str(c).lower() for c in show_resp.json().get("capabilities", [])]
                except httpx.HTTPError:
                    pass
                has_vision = "vision" in caps or any(
                    hint in name.lower() for hint in ("vl", "vision", "llava", "minicpm-v")
                )
                results.append({"name": name, "capabilities": caps, "vision": has_vision})
    except httpx.HTTPError:
        return []
    return results


async def resolve_vision_model(
    settings: Settings,
    *,
    preferred_model: str | None = None,
) -> tuple[str | None, list[str]]:
    """
    Pick the best available Vision-capable Ollama model.
    Returns ``(selected_model_name_or_None, list_of_vision_models)``.
    """
    inspected = await inspect_ollama_vision_models(settings.ollama.base_url)
    vision_models = [m["name"] for m in inspected if m["vision"]]
    if not vision_models:
        return None, []

    candidates = [
        (preferred_model or "").strip(),
        settings.ollama.vision_model.strip(),
        settings.ollama.default_model.strip(),
    ]
    for cand in candidates:
        if not cand:
            continue
        for vm in vision_models:
            if vm == cand or vm.split(":")[0] == cand.split(":")[0]:
                return vm, vision_models
    return vision_models[0], vision_models
