"""Music Lab configuration, track gallery, AI lyrics helper, and ACE-Step 1.5 API client."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import httpx

from aifriend.config import Settings
from aifriend.platform import detect_nvidia_gpu
from aifriend.portable import configure_portable_env

SUPPORTED_MUSIC_LANGUAGES: tuple[tuple[str, str], ...] = (
    ("auto", "Автоопределение (по тексту/промпту)"),
    ("ru", "Русский (ru)"),
    ("en", "English (en)"),
    ("ja", "日本語 / Japanese (ja)"),
    ("de", "Deutsch / German (de)"),
    ("es", "Español / Spanish (es)"),
    ("fr", "Français / French (fr)"),
    ("zh", "中文 / Chinese (zh)"),
    ("ko", "한국어 / Korean (ko)"),
    ("it", "Italiano / Italian (it)"),
    ("instrumental", "Инструментал (без вокала)"),
)

_RE_CYRILLIC = re.compile(r"[а-яА-ЯёЁ]")
_RE_KANA = re.compile(r"[\u3040-\u30ff]")
_RE_HANGUL = re.compile(r"[\uac00-\ud7af]")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]")


def detect_vocal_language(lyrics: str, prompt: str = "") -> str:
    """Fast heuristic script detection when user selects ``language='auto'``."""
    sample = (lyrics or "").strip() or (prompt or "").strip()
    if not sample:
        return "en"
    if _RE_CYRILLIC.search(sample):
        return "ru"
    if _RE_KANA.search(sample):
        return "ja"
    if _RE_HANGUL.search(sample):
        return "ko"
    if _RE_CJK.search(sample):
        return "zh"
    return "en"


def _parse_acestep_result_item(raw_res: Any) -> dict[str, Any]:
    """Safely parse ACE-Step's ``result`` field (JSON array string or list)."""
    if isinstance(raw_res, str):
        try:
            parsed = json.loads(raw_res)
        except json.JSONDecodeError:
            return {"error": raw_res} if raw_res.strip() else {}
    else:
        parsed = raw_res
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        return parsed[0]
    if isinstance(parsed, dict):
        return parsed
    return {}


@dataclass
class MusicTrack:
    id: str
    title: str
    prompt: str
    lyrics: str
    language: str
    duration_sec: float
    bpm: int | None
    audio_filename: str
    created_at: float
    model: str = "acestep-v15-turbo"
    seed: int | None = None
    inference_steps: int = 8
    thinking: bool = False
    key_scale: str = ""
    time_signature: str = ""
    shift: float = 3.0
    infer_method: str = "ode"
    vocal_language: str = ""
    audio_format: str = "mp3"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def recipe_dict(self) -> dict[str, Any]:
        """Minimal reproducible generation recipe for backup or remixing."""
        return {
            "title": self.title,
            "prompt": self.prompt,
            "lyrics": self.lyrics,
            "language": self.language,
            "vocal_language": self.vocal_language,
            "duration_sec": self.duration_sec,
            "bpm": self.bpm,
            "seed": self.seed,
            "key_scale": self.key_scale,
            "time_signature": self.time_signature,
            "inference_steps": self.inference_steps,
            "shift": self.shift,
            "infer_method": self.infer_method,
            "thinking": self.thinking,
            "model": self.model,
        }


_TRACK_FIELD_NAMES = {f.name for f in fields(MusicTrack)}


class MusicTrackGallery:
    """Stores generated songs and metadata inside portable `data/music/`."""

    def __init__(self, music_dir: Path) -> None:
        self.music_dir = music_dir
        self.music_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _from_raw(raw: dict[str, Any]) -> MusicTrack:
        filtered = {k: v for k, v in raw.items() if k in _TRACK_FIELD_NAMES}
        return MusicTrack(**filtered)

    def list_tracks(self) -> list[MusicTrack]:
        tracks: list[MusicTrack] = []
        for meta_path in sorted(
            self.music_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                tracks.append(self._from_raw(raw))
            except Exception:
                continue
        return tracks

    def get_track(self, track_id: str) -> MusicTrack | None:
        meta_path = self.music_dir / f"{track_id}.json"
        if not meta_path.exists():
            return None
        try:
            return self._from_raw(json.loads(meta_path.read_text(encoding="utf-8")))
        except Exception:
            return None

    def get_audio_path(self, track_id: str) -> Path | None:
        track = self.get_track(track_id)
        if not track:
            return None
        audio_path = self.music_dir / track.audio_filename
        return audio_path if audio_path.is_file() else None

    def save_track(
        self,
        *,
        audio_bytes: bytes,
        ext: str,
        title: str,
        prompt: str,
        lyrics: str,
        language: str,
        duration_sec: float,
        bpm: int | None = None,
        model: str = "acestep-v15-turbo",
        seed: int | None = None,
        inference_steps: int = 8,
        thinking: bool = False,
        key_scale: str = "",
        time_signature: str = "",
        shift: float = 3.0,
        infer_method: str = "ode",
        vocal_language: str = "",
    ) -> MusicTrack:
        track_id = f"song_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        clean_ext = ext if ext.startswith(".") else f".{ext}"
        audio_filename = f"{track_id}{clean_ext}"
        (self.music_dir / audio_filename).write_bytes(audio_bytes)

        track = MusicTrack(
            id=track_id,
            title=title.strip() or prompt[:48].strip() or "Без названия",
            prompt=prompt,
            lyrics=lyrics,
            language=language,
            duration_sec=duration_sec,
            bpm=bpm,
            audio_filename=audio_filename,
            created_at=time.time(),
            model=model,
            seed=seed,
            inference_steps=inference_steps,
            thinking=thinking,
            key_scale=key_scale,
            time_signature=time_signature,
            shift=shift,
            infer_method=infer_method,
            vocal_language=vocal_language,
            audio_format=clean_ext.lstrip("."),
        )
        (self.music_dir / f"{track_id}.json").write_text(
            json.dumps(track.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return track

    def delete_track(self, track_id: str) -> bool:
        track = self.get_track(track_id)
        if not track:
            return False
        audio_path = self.music_dir / track.audio_filename
        meta_path = self.music_dir / f"{track_id}.json"
        audio_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        return True


class AceStepClient:
    """Async HTTP client + sidecar manager for ACE-Step 1.5 REST API."""

    def __init__(self, settings: Settings, *, base_url: str = "http://127.0.0.1:8001") -> None:
        self.settings = settings
        self.base_url = base_url.rstrip("/")
        self.paths = configure_portable_env(settings)
        self.install_dir = settings.resolve_path(settings.app.data_dir) / "ace-step"
        self.checkpoints_dir = self.paths["hf_home"].parent / "ace-step"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self._proc: subprocess.Popen[bytes] | None = None
        self._pending_meta: dict[str, dict[str, Any]] = {}

    def is_installed(self) -> bool:
        return (self.install_dir / "acestep" / "api_server.py").is_file()

    def has_venv(self) -> bool:
        win_py = self.install_dir / ".venv" / "Scripts" / "python.exe"
        lin_py = self.install_dir / ".venv" / "bin" / "python"
        return win_py.is_file() or lin_py.is_file()

    async def is_running(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{self.base_url}/health")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def _venv_python(self) -> Path | None:
        for candidate in (
            self.install_dir / ".venv" / "Scripts" / "python.exe",
            self.install_dir / ".venv" / "bin" / "python",
        ):
            if candidate.is_file():
                return candidate
        return None

    def start_sidecar(self) -> bool:
        """Start the isolated ACE-Step 1.5 API server (cross-platform Windows + Linux)."""
        if not self.is_installed():
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True

        env = os.environ.copy()
        env["HF_HOME"] = str(self.paths["hf_home"])
        env["HF_HUB_DISABLE_XET"] = "1"
        env["ACESTEP_PROJECT_ROOT"] = str(self.install_dir)
        env["ACESTEP_CHECKPOINT_DIR"] = str(self.checkpoints_dir)
        env["ACESTEP_LM_BACKEND"] = "pt"
        env["ACESTEP_INIT_LLM"] = "auto"
        # Turing (RTX 2080 Ti, sm_75, 11 GB): PyTorch 2.7+ CUDA bfloat16 avoids FP16 NaN
        # overflow while keeping DiT at ~4.5 GB VRAM (vs ~9 GB in float32).
        gpu = detect_nvidia_gpu()
        is_pre_ampere = gpu is not None and not gpu.supports_bf16
        env["ACESTEP_DTYPE"] = "bfloat16"
        env["ACESTEP_USE_FLASH_ATTENTION"] = "false" if is_pre_ampere else "true"
        env["ACESTEP_OFFLOAD_TO_CPU"] = "true"
        env["ACESTEP_CONFIG_PATH"] = "acestep-v15-turbo"

        runner_script = str(Path(__file__).with_name("acestep_runner.py"))
        venv_py = self._venv_python()
        if venv_py is not None:
            cmd = [str(venv_py), runner_script, "--host", "127.0.0.1", "--port", "8001"]
        else:
            uv_bin = shutil.which("uv") or "uv"
            cmd = [
                uv_bin,
                "run",
                "--no-sync",
                "python",
                runner_script,
                "--host",
                "127.0.0.1",
                "--port",
                "8001",
            ]

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.install_dir),
            env=env,
        )
        return True

    def stop_sidecar(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def build_release_payload(
        self,
        *,
        prompt: str,
        lyrics: str = "",
        language: str = "auto",
        duration_sec: float = 45.0,
        bpm: int | None = None,
        seed: int | None = None,
        key_scale: str = "",
        time_signature: str = "",
        shift: float = 3.0,
        infer_method: str = "ode",
        thinking: bool = False,
        inference_steps: int = 8,
        audio_format: str = "mp3",
    ) -> dict[str, Any]:
        """Build a deterministic ACE-Step 1.5 `/release_task` payload."""
        lang = (language or "auto").strip().lower()
        resolved_seed = (
            int(seed)
            if seed is not None and int(seed) >= 0
            else random.randint(1, 2_147_483_647)
        )
        method = infer_method.strip().lower() if infer_method else "ode"
        if method not in {"ode", "sde"}:
            method = "ode"

        payload: dict[str, Any] = {
            "prompt": prompt.strip(),
            "lyrics": lyrics.strip(),
            "audio_duration": float(duration_sec),
            "inference_steps": int(inference_steps),
            "batch_size": 1,
            "audio_format": audio_format,
            "use_random_seed": False,
            "seed": resolved_seed,
            "shift": float(shift),
            "infer_method": method,
            "thinking": bool(thinking),
            "use_cot_caption": bool(thinking),
            "use_cot_metas": bool(thinking),
            "lm_backend": "pt",
        }
        if bpm is not None and 30 <= bpm <= 300:
            payload["bpm"] = int(bpm)
        if key_scale and key_scale.strip():
            payload["key_scale"] = key_scale.strip()
        if time_signature and time_signature.strip():
            payload["time_signature"] = time_signature.strip()

        if lang == "instrumental":
            payload["lyrics"] = "[Instrumental]"
            payload["vocal_language"] = "unknown"
            payload["use_cot_language"] = False
        elif lang == "auto":
            payload["vocal_language"] = detect_vocal_language(lyrics, prompt)
            payload["use_cot_language"] = bool(thinking)
        else:
            payload["vocal_language"] = lang
            payload["use_cot_language"] = False

        return payload

    async def submit_task(
        self,
        *,
        title: str,
        prompt: str,
        lyrics: str = "",
        language: str = "auto",
        duration_sec: float = 45.0,
        bpm: int | None = None,
        seed: int | None = None,
        key_scale: str = "",
        time_signature: str = "",
        shift: float = 3.0,
        infer_method: str = "ode",
        thinking: bool = False,
        inference_steps: int = 8,
        audio_format: str = "mp3",
    ) -> dict[str, Any]:
        payload = self.build_release_payload(
            prompt=prompt,
            lyrics=lyrics,
            language=language,
            duration_sec=duration_sec,
            bpm=bpm,
            seed=seed,
            key_scale=key_scale,
            time_signature=time_signature,
            shift=shift,
            infer_method=infer_method,
            thinking=thinking,
            inference_steps=inference_steps,
            audio_format=audio_format,
        )
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{self.base_url}/release_task", json=payload)
            resp.raise_for_status()
            body = resp.json()

        data = body.get("data") or {}
        task_id = str(data.get("task_id") or "")
        if not task_id:
            raise RuntimeError(f"ACE-Step did not return task_id: {body}")

        self._pending_meta[task_id] = {
            "title": title,
            "prompt": prompt.strip(),
            "lyrics": payload["lyrics"],
            "language": language,
            "vocal_language": str(payload.get("vocal_language") or ""),
            "duration_sec": float(duration_sec),
            "bpm": bpm,
            "seed": int(payload["seed"]),
            "key_scale": key_scale.strip(),
            "time_signature": time_signature.strip(),
            "shift": float(payload["shift"]),
            "infer_method": str(payload["infer_method"]),
            "thinking": bool(thinking),
            "inference_steps": int(inference_steps),
            "audio_format": audio_format,
        }
        return {
            "task_id": task_id,
            "status": data.get("status", "queued"),
            "seed": int(payload["seed"]),
        }

    async def poll_task(
        self,
        task_id: str,
        gallery: MusicTrackGallery,
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.base_url}/query_result",
                json={"task_id_list": [task_id]},
            )
            resp.raise_for_status()
            body = resp.json()

        items = body.get("data") or []
        if not items:
            return {"task_id": task_id, "status": "running"}

        item = items[0]
        status_code = int(item.get("status", 0))
        first = _parse_acestep_result_item(item.get("result"))
        progress_text = str(item.get("progress_text") or "").strip()

        if status_code == 0:
            raw_prog = first.get("progress")
            progress_pct: float | None = None
            if isinstance(raw_prog, (int, float)):
                progress_pct = round(max(0.0, min(1.0, float(raw_prog))) * 100.0, 1)
            return {
                "task_id": task_id,
                "status": "running",
                "progress_pct": progress_pct,
                "stage": str(first.get("stage") or "running"),
                "progress_text": progress_text,
            }
        if status_code == 2:
            err_msg = (
                first.get("error")
                or body.get("error")
                or progress_text
                or f"Генерация завершилась с ошибкой (stage={first.get('stage', 'failed')})"
            )
            return {
                "task_id": task_id,
                "status": "failed",
                "error": str(err_msg).strip(),
            }

        # status == 1 -> succeeded! Parse result JSON string and download audio to gallery
        file_url = str(first.get("file") or "")
        if not file_url:
            return {"task_id": task_id, "status": "failed", "error": "Empty audio path in result"}

        full_url = file_url if file_url.startswith("http") else f"{self.base_url}{file_url}"
        async with httpx.AsyncClient(timeout=60.0) as client:
            audio_resp = await client.get(full_url)
            audio_resp.raise_for_status()
            audio_bytes = audio_resp.content

        meta = self._pending_meta.pop(task_id, {})
        metas = first.get("metas") or {}
        track = gallery.save_track(
            audio_bytes=audio_bytes,
            ext=str(meta.get("audio_format") or "mp3"),
            title=str(meta.get("title") or meta.get("prompt") or "AI Track"),
            prompt=str(meta.get("prompt") or first.get("prompt") or ""),
            lyrics=str(meta.get("lyrics") or first.get("lyrics") or ""),
            language=str(meta.get("language") or "auto"),
            duration_sec=float(metas.get("duration") or meta.get("duration_sec") or 0.0),
            bpm=int(metas["bpm"]) if metas.get("bpm") else meta.get("bpm"),
            model=str(first.get("dit_model") or "acestep-v15-turbo"),
            seed=meta.get("seed"),
            inference_steps=int(meta.get("inference_steps") or 8),
            thinking=bool(meta.get("thinking", False)),
            key_scale=str(meta.get("key_scale") or metas.get("keyscale") or ""),
            time_signature=str(meta.get("time_signature") or metas.get("timesignature") or ""),
            shift=float(meta.get("shift") or 3.0),
            infer_method=str(meta.get("infer_method") or "ode"),
            vocal_language=str(meta.get("vocal_language") or ""),
        )
        return {"task_id": task_id, "status": "succeeded", "track": track.to_dict()}


async def generate_song_lyrics_with_ollama(
    settings: Settings,
    *,
    idea: str,
    language: str = "ru",
    style: str = "",
) -> dict[str, str]:
    """Use local Ollama LLM to draft structured [verse]/[chorus] lyrics and an English style tag."""
    lang_hint = (
        "на русском языке"
        if language == "ru"
        else ("in English" if language == "en" else f"in language '{language}' (or match the idea)")
    )
    sys_msg = (
        "Ты профессиональный сонграйтер. Ответь СТРОГО в JSON формате без markdown-обёрток: "
        '{"title": "...", "style": "genre, mood, instruments, vocal type in English", '
        '"lyrics": "[verse]\\n...\\n\\n[chorus]\\n..."}'
    )
    user_msg = (
        f"Напиши полноценную душевную песню на 3–4 минуты "
        f"(вступление, 2 куплета, припев, 3-й куплет, бридж и финальный припев "
        f"— либо 4 развёрнутые строфы сплошных стихов, если лучше подходит к жанру) {lang_hint} "
        f"по идее: «{idea}». Предпочтительный стиль: {style or 'подбери сам'}."
    )
    async with httpx.AsyncClient(timeout=90.0) as client:
        resp = await client.post(
            f"{settings.ollama.base_url.rstrip('/')}/api/chat",
            json={
                "model": settings.ollama.default_model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                "think": False,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.85, "num_predict": 1024},
            },
        )
        resp.raise_for_status()
        content = str(resp.json().get("message", {}).get("content", "")).strip()

    try:
        parsed = json.loads(content)
        return {
            "title": str(parsed.get("title") or idea[:40]),
            "style": str(parsed.get("style") or style),
            "lyrics": str(parsed.get("lyrics") or content),
        }
    except json.JSONDecodeError:
        return {"title": idea[:40], "style": style, "lyrics": content}
