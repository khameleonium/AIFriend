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


def main() -> None:
    cwd = os.getcwd()
    if cwd and cwd not in sys.path:
        sys.path.insert(0, cwd)
    _apply_dtype_override()
    from acestep.api_server import main as api_main

    api_main()


if __name__ == "__main__":
    sys.exit(main())
