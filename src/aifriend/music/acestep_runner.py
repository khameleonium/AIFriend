"""Cross-platform bootstrap wrapper for ACE-Step 1.5 API server.

Runs inside the isolated ``data/ace-step`` virtual environment (must not import
``aifriend``). Ensures ``ACESTEP_DTYPE`` (``bfloat16`` / ``float32`` / ``float16``)
is actually respected on pre-Ampere NVIDIA GPUs (such as RTX 2080 Ti Turing
``sm_75``), where upstream ACE-Step 1.5 hardcodes ``float16`` and overflows to
NaN latents.
"""

from __future__ import annotations

import os
import sys
from typing import Any


def _apply_dtype_override() -> None:
    raw = os.environ.get("ACESTEP_DTYPE", "").strip().lower()
    if raw not in {"bfloat16", "float32", "float16"}:
        return

    import torch

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float16": torch.float16,
    }
    target_dtype = dtype_map[raw]

    from acestep import gpu_config
    from acestep.core.generation.handler import (
        init_service_loader,
        init_service_orchestrator,
        memory_utils,
    )

    if target_dtype is torch.bfloat16:
        # Allow PyTorch 2.7+ CUDA bfloat16 emulation on Turing (sm_75), which
        # preserves FP32 exponent range (no NaN overflow) at half the VRAM of FP32.
        def _bf16_true(device_index: int | None = None) -> bool:
            return torch.cuda.is_available()

        gpu_config.cuda_supports_bfloat16 = _bf16_true
        init_service_orchestrator._cuda_supports_bfloat16 = lambda: torch.cuda.is_available()
        memory_utils.cuda_supports_bfloat16 = _bf16_true
    else:
        orig_load_main = init_service_loader.InitServiceLoaderMixin._load_main_model_from_checkpoint

        def _patched_load_main(self: Any, *args: Any, **kwargs: Any) -> Any:
            if getattr(self, "device", "") == "cuda":
                self.dtype = target_dtype
            return orig_load_main(self, *args, **kwargs)

        init_service_loader.InitServiceLoaderMixin._load_main_model_from_checkpoint = (
            _patched_load_main
        )

        orig_get_vae_dtype = memory_utils.MemoryUtilsMixin._get_vae_dtype

        def _patched_vae_dtype(self: Any, device: str | None = None) -> torch.dtype:
            target_dev = device or getattr(self, "device", "cpu")
            if str(target_dev).startswith("cuda"):
                return target_dtype
            return orig_get_vae_dtype(self, device)

        memory_utils.MemoryUtilsMixin._get_vae_dtype = _patched_vae_dtype

    print(
        f"[AIFriend ACE-Step Runner] Applied ACESTEP_DTYPE={raw} ({target_dtype})",
        flush=True,
    )


def _register_vram_routes() -> None:
    """Attach lightweight VRAM inspection & unload routes to ACE-Step FastAPI app."""
    import gc

    import torch
    from acestep import api_server

    app = api_server.app

    @app.get("/aifriend/vram")
    async def aifriend_vram_stats() -> dict[str, Any]:
        alloc_mb = 0
        reserved_mb = 0
        if torch.cuda.is_available():
            alloc_mb = int(torch.cuda.memory_allocated() / (1024 * 1024))
            reserved_mb = int(torch.cuda.memory_reserved() / (1024 * 1024))
        handler = getattr(app.state, "handler", None)
        loaded = bool(handler is not None and getattr(handler, "model", None) is not None)
        return {
            "pid": os.getpid(),
            "models_loaded": loaded,
            "allocated_mb": alloc_mb,
            "reserved_mb": reserved_mb,
        }

    @app.post("/aifriend/unload")
    async def aifriend_unload_vram() -> dict[str, Any]:
        before_mb = (
            int(torch.cuda.memory_reserved() / (1024 * 1024))
            if torch.cuda.is_available()
            else 0
        )
        llm_handler = getattr(app.state, "llm_handler", None)
        if llm_handler is not None:
            try:
                if hasattr(llm_handler, "unload"):
                    llm_handler.unload()
            except Exception:
                pass
        for attr in ("handler", "handler2", "handler3"):
            h = getattr(app.state, attr, None)
            if h is None:
                continue
            for part in ("model", "vae", "text_encoder", "silence_latent"):
                obj = getattr(h, part, None)
                if obj is not None:
                    try:
                        if hasattr(obj, "to"):
                            obj.to("cpu")
                    except Exception:
                        pass
                    setattr(h, part, None)
        for flag in ("_initialized", "_initialized2", "_initialized3", "_llm_initialized"):
            if hasattr(app.state, flag):
                setattr(app.state, flag, False)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        after_mb = (
            int(torch.cuda.memory_reserved() / (1024 * 1024))
            if torch.cuda.is_available()
            else 0
        )
        print(
            f"[AIFriend ACE-Step Runner] Unloaded VRAM: {before_mb} MB -> {after_mb} MB",
            flush=True,
        )
        return {
            "unloaded": True,
            "before_mb": before_mb,
            "after_mb": after_mb,
            "freed_mb": max(0, before_mb - after_mb),
        }


def main() -> None:
    cwd = os.getcwd()
    if cwd and cwd not in sys.path:
        sys.path.insert(0, cwd)
    _apply_dtype_override()
    _register_vram_routes()
    from acestep.api_server import main as api_main

    api_main()


if __name__ == "__main__":
    sys.exit(main())
