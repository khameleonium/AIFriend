"""Unified cross-platform CLI for AIFriend v2."""

from __future__ import annotations

import asyncio
import importlib.util
import platform
import sys

import httpx
import typer
from rich.console import Console
from rich.table import Table

from aifriend import __version__
from aifriend.config import load_settings
from aifriend.platform import detect_nvidia_gpu, get_platform_adapter
from aifriend.vram import OllamaVRAMManager

app = typer.Typer(
    name="aifriend",
    help="AIFriend v2 — Cross-platform local Voice & Vision AI Assistant (Windows + Linux).",
    no_args_is_help=True,
)
console = Console()


async def _check_http(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            resp = await client.get(url)
            return resp.status_code < 500
    except httpx.HTTPError:
        return False


@app.command()
def version() -> None:
    """Print AIFriend v2 version."""
    console.print(f"AIFriend v{__version__}")


@app.command()
def doctor() -> None:
    """Inspect OS, GPU/VRAM precision, Ollama, OpenJarvis, Node/MCP, and config."""
    settings = load_settings()
    plat = get_platform_adapter()
    gpu = detect_nvidia_gpu()
    vram_mgr = OllamaVRAMManager(base_url=settings.ollama.base_url)

    async def _probe() -> tuple[bool, list[str], bool]:
        ollama_ok = await vram_mgr.is_running()
        models = await vram_mgr.list_installed_models() if ollama_ok else []
        jarvis_ok = await _check_http(f"{settings.openjarvis.base_url.rstrip('/')}/health")
        return ollama_ok, models, jarvis_ok

    ollama_ok, ollama_models, jarvis_running = asyncio.run(_probe())
    openjarvis_installed = importlib.util.find_spec("openjarvis") is not None
    ollama_bin = plat.find_executable("ollama")
    node_bin = plat.find_executable("node")
    npx_bin = plat.find_executable(plat.npx_executable)

    table = Table(title=f"AIFriend v{__version__} — Environment Doctor", show_lines=True)
    table.add_column("Component", style="bold cyan")
    table.add_column("Status")
    table.add_column("Details")

    table.add_row("OS / Platform", "[green]OK[/green]", f"{plat.os_name} ({platform.platform()})")
    table.add_row(
        "Python",
        "[green]OK[/green]",
        f"{sys.version.split()[0]} ({sys.executable})",
    )

    if gpu:
        bf16_note = "BF16+FP16" if gpu.supports_bf16 else "FP16/INT8 only (NO native BF16)"
        table.add_row(
            "GPU / VRAM",
            "[green]OK[/green]",
            f"{gpu.name} | {gpu.total_vram_mb} MiB | driver {gpu.driver_version} | {bf16_note}",
        )
    else:
        table.add_row("GPU / VRAM", "[yellow]CPU ONLY[/yellow]", "nvidia-smi not found")

    if ollama_ok:
        model_list = ", ".join(ollama_models[:5]) if ollama_models else "no models pulled yet"
        table.add_row(
            "Ollama Server",
            "[green]RUNNING[/green]",
            f"{settings.ollama.base_url} ({model_list})",
        )
    elif ollama_bin:
        table.add_row("Ollama Server", "[yellow]STOPPED[/yellow]", f"Binary found at {ollama_bin}")
    else:
        table.add_row("Ollama Server", "[red]MISSING[/red]", "Install Ollama: https://ollama.com/download")

    if openjarvis_installed:
        j_state = "RUNNING" if jarvis_running else "INSTALLED (server stopped)"
        table.add_row(
            "OpenJarvis",
            "[green]OK[/green]",
            f"{j_state} ({settings.openjarvis.base_url})",
        )
    else:
        table.add_row(
            "OpenJarvis",
            "[yellow]PENDING (Phase 1)[/yellow]",
            "Not installed in .venv yet",
        )

    if node_bin and npx_bin:
        table.add_row("Node / Playwright MCP", "[green]OK[/green]", f"node={node_bin}")
    else:
        table.add_row(
            "Node / Playwright MCP",
            "[yellow]CHECK[/yellow]",
            f"node={node_bin}, npx={npx_bin}",
        )

    table.add_row("Desktop Automation", "[cyan]PLANNED[/cyan]", plat.desktop_mcp_hint)
    table.add_row("Audio Backend", "[cyan]PLANNED[/cyan]", plat.audio_backend_hint)
    table.add_row(
        "Configured Stack",
        "[green]LOADED[/green]",
        (
            f"LLM={settings.ollama.default_model} | "
            f"STT={settings.speech_server.stt.engine} | "
            f"TTS={settings.speech_server.tts.engine} ({settings.speech_server.tts.dtype})"
        ),
    )

    console.print(table)


@app.command("vram-unload")
def vram_unload() -> None:
    """Unload all active Ollama models from VRAM (prepares GPU for heavy Voice Lab TTS)."""
    settings = load_settings()
    mgr = OllamaVRAMManager(base_url=settings.ollama.base_url)

    async def _run() -> list[str]:
        if not await mgr.is_running():
            return []
        return await mgr.unload_all()

    unloaded = asyncio.run(_run())
    if unloaded:
        console.print(f"[green]Unloaded from Ollama VRAM:[/green] {', '.join(unloaded)}")
    else:
        console.print("[yellow]No loaded Ollama models found (or Ollama is not running).[/yellow]")
