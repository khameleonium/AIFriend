"""Unified cross-platform CLI for AIFriend v2."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aifriend import __version__
from aifriend.config import load_settings
from aifriend.jarvis_bridge import JarvisBridge, sync_openjarvis_config
from aifriend.mcp_hub import DEFAULT_WEB_CHAT_URLS, sync_mcp_configuration
from aifriend.platform import detect_nvidia_gpu, get_platform_adapter
from aifriend.portable import configure_portable_env
from aifriend.ui import open_web_ui, wait_and_start_tray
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


def _find_ollama_binary() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    if sys.platform.startswith("win"):
        from pathlib import Path

        candidate = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
        if candidate.is_file():
            return str(candidate)
    return None


@app.command()
def version() -> None:
    """Print AIFriend v2 version."""
    console.print(f"AIFriend v{__version__}")


@app.command()
def doctor() -> None:
    """Inspect OS, GPU/VRAM precision, portability paths, Ollama, OpenJarvis, and Node/MCP."""
    settings = load_settings()
    paths = configure_portable_env(settings)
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
    ollama_bin = _find_ollama_binary()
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
    table.add_row(
        "Portable Mode",
        "[green]ON[/green]" if settings.app.portable_mode else "[yellow]OFF[/yellow]",
        f"openjarvis={paths['openjarvis_home']}\nmodels={paths['hf_home'].parent}",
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
        table.add_row(
            "Ollama Server",
            "[yellow]STOPPED[/yellow]",
            f"Binary found at {ollama_bin}",
        )
    else:
        table.add_row(
            "Ollama Server",
            "[red]MISSING[/red]",
            "Install Ollama: https://ollama.com/download",
        )

    if openjarvis_installed:
        j_state = "RUNNING" if jarvis_running else "INSTALLED (server stopped)"
        cfg_exists = (paths["openjarvis_home"] / "config.toml").exists()
        cfg_note = "config synced" if cfg_exists else "run `aifriend jarvis-init`"
        table.add_row(
            "OpenJarvis",
            "[green]OK[/green]",
            f"{j_state} | {cfg_note} ({settings.openjarvis.base_url})",
        )
    else:
        table.add_row(
            "OpenJarvis",
            "[yellow]MISSING[/yellow]",
            "Run `uv sync` to install openjarvis",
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


@app.command("jarvis-init")
def jarvis_init() -> None:
    """Generate/sync portable OpenJarvis config.toml inside data/openjarvis/."""
    settings = load_settings()
    cfg_path = sync_openjarvis_config(settings)
    tools = JarvisBridge.list_tools()
    console.print(f"[green]Synced portable OpenJarvis config:[/green] {cfg_path}")
    console.print(f"[cyan]Registered built-in tools ({len(tools)}):[/cyan] {', '.join(tools[:12])}")


@app.command("web-search")
def web_search(
    query: str = typer.Argument(..., help="Search query to run via OpenJarvis web_search tool."),
    max_results: int = typer.Option(5, "--max-results", "-n", help="Maximum search results."),
) -> None:
    """Run a quick web search using OpenJarvis built-in web_search tool."""
    settings = load_settings()
    configure_portable_env(settings)
    res = JarvisBridge.run_web_search(query, max_results=max_results)
    style = "green" if res["success"] else "red"
    console.print(Panel(res["content"], title=f"web_search: {query}", border_style=style))


@app.command()
def ask(
    prompt: str = typer.Argument(..., help="Question or task for the assistant."),
    agent: str = typer.Option("orchestrator", "--agent", "-a", help="OpenJarvis agent key."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override Ollama model name."),
    web: bool = typer.Option(False, "--web", help="Explicitly allow web_search tool."),
) -> None:
    """Ask AIFriend (via OpenJarvis + Ollama) a single question."""
    settings = load_settings()
    tools = ["web_search", "http_request", "calculator"] if web else None
    with JarvisBridge(settings) as bridge:
        result = bridge.ask(prompt, model=model, agent=agent, tools=tools)
    answer = result.get("content") or str(result)
    console.print(Panel(answer, title=f"AIFriend ({agent})", border_style="cyan"))


@app.command()
def chat(
    agent: str = typer.Option("orchestrator", "--agent", "-a", help="OpenJarvis agent key."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override Ollama model name."),
) -> None:
    """Start an interactive console chat session via OpenJarvis + Ollama."""
    settings = load_settings()
    console.print(
        "[bold cyan]AIFriend v2 Chat[/bold cyan] — введите [bold]exit[/bold] для выхода."
    )
    with JarvisBridge(settings) as bridge:
        while True:
            try:
                user_input = console.input("\n[bold green]Вы:[/bold green] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input or user_input.lower() in {"exit", "quit", "выход"}:
                break
            result = bridge.ask(user_input, model=model, agent=agent)
            answer = result.get("content") or str(result)
            console.print(f"\n[bold cyan]AIFriend:[/bold cyan] {answer}")


@app.command("jarvis-serve")
def jarvis_serve() -> None:
    """Launch OpenJarvis HTTP API server using the portable config."""
    settings = load_settings()
    cfg_path = sync_openjarvis_config(settings)
    console.print(f"[cyan]Starting OpenJarvis server with portable config:[/cyan] {cfg_path}")
    subprocess.run([sys.executable, "-m", "openjarvis.cli", "serve"], check=True)


@app.command("mcp-setup")
def mcp_setup() -> None:
    """Generate portable MCP server manifest (Windows-MCP / Linux + Playwright web chats)."""
    settings = load_settings()
    manifest_path, servers = sync_mcp_configuration(settings)
    console.print(f"[green]Synced MCP manifest:[/green] {manifest_path}")
    for srv in servers:
        state = "[green]ENABLED[/green]" if srv.enabled else "[yellow]DISABLED[/yellow]"
        console.print(f"  • {srv.id} ({srv.platform}) {state}: {srv.description}")


@app.command("browser-login")
def browser_login(
    url: str = typer.Option(
        DEFAULT_WEB_CHAT_URLS[0],
        "--url",
        help="Initial web chat URL (e.g. https://web.telegram.org/a/ or https://web.whatsapp.com/).",
    ),
) -> None:
    """Open persistent Playwright browser profile to sign into web chats once."""
    settings = load_settings()
    paths = configure_portable_env(settings)
    plat = get_platform_adapter()
    console.print(
        f"[cyan]Opening persistent profile:[/cyan] {paths['browser_profile']}\n"
        f"[cyan]URL:[/cyan] {url}\n"
        "Войдите в нужные веб-чаты (Telegram Web, WhatsApp Web и т.д.) и закройте окно браузера."
    )
    subprocess.run(
        [
            plat.npx_executable,
            "-y",
            "playwright",
            "open",
            "--user-data-dir",
            str(paths["browser_profile"]),
            url,
        ],
        check=False,
    )


@app.command("voice-loop")
def voice_loop(
    no_wake_word: bool = typer.Option(
        False,
        "--no-wake-word",
        help="Process every VAD utterance without requiring a wake word.",
    ),
) -> None:
    """Run the cross-platform full-duplex voice assistant loop."""
    from aifriend.audio import VoiceAssistantLoop, VoiceEvent

    settings = load_settings()
    configure_portable_env(settings)

    def _on_event(ev: VoiceEvent) -> None:
        console.print(f"[bold cyan][{ev.state}][/bold cyan] {ev.detail}")
        if ev.user_text:
            console.print(f"  [green]Вы:[/green] {ev.user_text}")
        if ev.assistant_text:
            console.print(f"  [magenta]AIFriend:[/magenta] {ev.assistant_text}")

    loop = VoiceAssistantLoop(settings, on_event=_on_event)
    try:
        asyncio.run(loop.run_forever(require_wake_word=not no_wake_word))
    except KeyboardInterrupt:
        loop.stop()


def _is_http_healthy(url: str, timeout: float = 1.5) -> bool:
    try:
        resp = httpx.get(url, timeout=timeout)
        return resp.status_code == 200
    except httpx.HTTPError:
        return False


def _open_ui_when_ready(base_url: str, path: str = "/", timeout_sec: float = 15.0) -> None:
    """Wait until the local server responds to /health, then open the browser."""
    health_url = f"{base_url.rstrip('/')}/health"

    def _worker() -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if _is_http_healthy(health_url, timeout=0.8):
                open_web_ui(base_url, path)
                return
            time.sleep(0.25)
        open_web_ui(base_url, path)

    threading.Thread(target=_worker, daemon=True, name="aifriend-open-ui").start()


def _ensure_ollama_running(settings: object) -> subprocess.Popen[bytes] | None:
    """Auto-start local Ollama with portable paths if installed and not already running."""
    from aifriend.config import Settings

    assert isinstance(settings, Settings)
    ollama_url = settings.ollama.base_url.rstrip("/")
    if _is_http_healthy(f"{ollama_url}/api/tags", timeout=1.5):
        console.print(f"[green]✓ Ollama уже работает:[/green] {ollama_url}")
        return None

    ollama_bin = _find_ollama_binary()
    if not ollama_bin:
        console.print(
            "[yellow]ℹ Ollama не установлена.[/yellow] "
            "Её можно установить в 1 клик во вкладке «🛠️ Мастер настройки» в браузере."
        )
        return None

    paths = configure_portable_env(settings)
    env = os.environ.copy()
    env["OLLAMA_MODELS"] = str(paths["ollama_models"])
    parsed = urlparse(ollama_url)
    host_port = f"{parsed.hostname or '127.0.0.1'}:{parsed.port or 11434}"
    env["OLLAMA_HOST"] = host_port
    gpu = detect_nvidia_gpu()
    if gpu is not None and not gpu.supports_bf16:
        env["OLLAMA_FLASH_ATTENTION"] = "0"

    console.print(f"[cyan]• Запускаю локальный сервер Ollama ({host_port})...[/cyan]")
    proc = subprocess.Popen(
        [ollama_bin, "serve"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            console.print("[yellow]⚠ Не удалось автоматически запустить Ollama.[/yellow]")
            return None
        if _is_http_healthy(f"{ollama_url}/api/tags", timeout=1.0):
            console.print(f"[green]✓ Ollama готова:[/green] {ollama_url}")
            return proc
        time.sleep(0.4)
    console.print("[yellow]• Ollama запускается в фоне...[/yellow]")
    return proc


@app.command("run")
def run_all(
    open_ui: bool = typer.Option(
        False,
        "--open-ui",
        help="Automatically open Voice Lab & HUD in the default browser.",
    ),
    no_ollama: bool = typer.Option(
        False,
        "--no-ollama",
        help="Skip auto-starting local Ollama if it is currently stopped.",
    ),
    no_tray: bool = typer.Option(
        False,
        "--no-tray",
        help="Disable the desktop system tray icon.",
    ),
) -> None:
    """Sync portable OpenJarvis + MCP configs and run Speech Server, Voice Lab, Live HUD & Tray."""
    import uvicorn

    from aifriend.speech import create_speech_app

    settings = load_settings()
    host = settings.speech_server.host
    port = settings.speech_server.port
    base_url = f"http://{host}:{port}"

    if _is_http_healthy(f"{base_url}/health", timeout=1.5):
        console.print(
            Panel(
                f"[bold green]AIFriend уже запущен![/bold green]\n"
                f"Студия и Live HUD: [bold]{base_url}/[/bold]\n"
                f"Открываю страницу в браузере...",
                title=f"AIFriend v{__version__}",
                border_style="green",
            )
        )
        if open_ui:
            open_web_ui(base_url, "/")
        return

    sync_mcp_configuration(settings)
    ollama_proc = None if no_ollama else _ensure_ollama_running(settings)

    console.print(
        Panel(
            f"[bold green]Веб-студия и Живой ассистент:[/bold green] {base_url}/\n"
            f"[bold cyan]Отдельный Live HUD:[/bold cyan]           {base_url}/hud\n"
            f"[bold]OpenAI Speech API:[/bold]            {base_url}/v1/audio/speech\n"
            f"[bold]Системный трей:[/bold]               "
            f"{'выкл (--no-tray)' if no_tray else 'активен (иконка в трее ОС)'}\n\n"
            f"[dim]Чтобы остановить программу, выберите «Выход» в трее или нажмите Ctrl+C.[/dim]",
            title=f"AIFriend v{__version__} (Portable)",
            border_style="green",
        )
    )
    if open_ui:
        _open_ui_when_ready(base_url, "/")

    uv_config = uvicorn.Config(
        create_speech_app(settings),
        host=host,
        port=port,
        timeout_graceful_shutdown=5,
    )
    uv_server = uvicorn.Server(uv_config)
    restart_requested = {"value": False}
    tray_quit_requested = {"value": False}

    def _arm_hard_exit_watchdog(delay_sec: float = 8.0, exit_code: int = 0) -> None:
        """Ensure stray PyTorch/CUDA worker threads can never keep START.bat console hung."""

        def _watchdog() -> None:
            time.sleep(delay_sec)
            if ollama_proc is not None and ollama_proc.poll() is None:
                from aifriend.pc_control.mcp_client import terminate_process_tree

                terminate_process_tree(ollama_proc.pid)
            os._exit(exit_code)

        threading.Thread(target=_watchdog, daemon=True, name="aifriend-exit-watchdog").start()

    def _request_shutdown() -> None:
        tray_quit_requested["value"] = True
        # Signal TTS/active tasks to abort immediately without waiting on uvicorn shutdown
        try:
            app_inst = uv_config.app
            if hasattr(app_inst, "state") and hasattr(app_inst.state, "tts_mgr"):
                app_inst.state.tts_mgr.request_cancel_all()
        except Exception:
            pass
        _arm_hard_exit_watchdog(8.0, exit_code=0)
        uv_server.should_exit = True

    def _request_restart() -> None:
        restart_requested["value"] = True
        try:
            app_inst = uv_config.app
            if hasattr(app_inst, "state") and hasattr(app_inst.state, "tts_mgr"):
                app_inst.state.tts_mgr.request_cancel_all()
        except Exception:
            pass
        if os.environ.get("AIFRIEND_LAUNCHER") == "1":
            _arm_hard_exit_watchdog(8.0, exit_code=42)
        uv_server.should_exit = True

    tray = (
        None
        if no_tray
        else wait_and_start_tray(
            base_url,
            on_quit=_request_shutdown,
            on_restart=_request_restart,
        )
    )
    try:
        uv_server.run()
    finally:
        if tray is not None:
            tray.stop()
        if ollama_proc is not None and ollama_proc.poll() is None:
            from aifriend.pc_control.mcp_client import terminate_process_tree

            terminate_process_tree(ollama_proc.pid)
            if ollama_proc.poll() is None:
                try:
                    ollama_proc.terminate()
                except Exception:
                    pass
            try:
                ollama_proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                ollama_proc.kill()
        if restart_requested["value"]:
            if os.environ.get("AIFRIEND_LAUNCHER") == "1":
                os._exit(42)
            cmd = [sys.executable, "-m", "aifriend.cli", "run"]
            if no_ollama:
                cmd.append("--no-ollama")
            if no_tray:
                cmd.append("--no-tray")
            popen_kwargs: dict[str, object] = {}
            if sys.platform.startswith("win"):
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
            else:
                popen_kwargs["start_new_session"] = True
            subprocess.Popen(cmd, **popen_kwargs)
            os._exit(0)
        if tray_quit_requested["value"]:
            os._exit(0)


@app.command("speech-server")
def speech_server(
    host: str | None = typer.Option(None, "--host", help="Bind host (default from config)."),
    port: int | None = typer.Option(None, "--port", help="Bind port (default from config)."),
) -> None:
    """Run local OpenAI-compatible STT/TTS Speech Server and Voice Lab Web UI."""
    import uvicorn

    from aifriend.speech import create_speech_app

    settings = load_settings()
    bind_host = host or settings.speech_server.host
    bind_port = port or settings.speech_server.port
    console.print(
        f"[bold green]AIFriend Speech Server & Voice Lab[/bold green] "
        f"-> http://{bind_host}:{bind_port}"
    )
    uvicorn.run(create_speech_app(settings), host=bind_host, port=bind_port)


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


@app.command("setup")
def setup_wizard(
    auto: bool = typer.Option(
        False,
        "--auto",
        help="Automatically install/start all missing components without prompts.",
    ),
    required_only: bool = typer.Option(
        False,
        "--required-only",
        help="With --auto, install only core/required components (skip optional Music/Cloning).",
    ),
) -> None:
    """Beginner-friendly diagnostics & 1-click automatic installer for all components."""
    from aifriend.setup_center import SetupManager

    settings = load_settings()
    mgr = SetupManager(settings)
    report = asyncio.run(mgr.inspect_all())

    console.print(
        Panel(
            f"[bold]ОС:[/bold] {report['os']}\n"
            f"[bold]Папка моделей:[/bold] {report['models_dir']}\n"
            f"[bold]Свободно на диске:[/bold] {report['disk_free_gb']} ГБ\n"
            f"[bold]Готово компонентов:[/bold] {report['ready_count']} из {report['total_count']}",
            title="AIFriend v2 — Мастер диагностики и установки",
            border_style="cyan",
        )
    )

    icons = {
        "ready": "[green]✅[/green]",
        "stopped": "[yellow]🟡[/yellow]",
        "warning": "[yellow]⚠️[/yellow]",
        "missing": "[red]❌[/red]",
    }
    for it in report["items"]:
        icon = icons.get(it["status"], "•")
        console.print(f"{icon} [bold]{it['title']}[/bold] ({it['disk_hint']})")
        console.print(f"    Статус: {it['summary']}")
        if it["status"] != "ready":
            console.print(f"    [dim]Зачем нужно: {it['why_needed']}[/dim]")
            console.print(f"    [dim]Вручную: {it['manual_guide'].splitlines()[0]}[/dim]")

    if not auto:
        console.print(
            "\n[cyan]Совет:[/cyan] запустите [bold]aifriend setup --auto[/bold] "
            "или откройте веб-студию ([bold]aifriend run[/bold]) -> вкладка «🛠️ Мастер настройки»."
        )
        return

    targets = [
        it["id"]
        for it in report["items"]
        if it["can_auto_install"]
        and it["status"] != "ready"
        and (not required_only or it["required"])
    ]
    if not targets:
        console.print("\n[bold green]Все компоненты уже установлены и готовы![/bold green]")
        return

    async def _install_all() -> None:
        for cid in targets:
            console.print(f"\n[bold cyan]>>> Устанавливаю: {cid}...[/bold cyan]")
            res = await mgr.run_install_action(
                cid, on_progress=lambda m, p: console.print(f"  • {m}")
            )
            if res.get("ok"):
                console.print(f"  [green]✅ {res.get('message')}[/green]")
            else:
                diag = res.get("diagnosis") or {}
                console.print(f"  [red]❌ {diag.get('summary')}[/red]")
                for c in diag.get("causes", []):
                    console.print(f"     Причина: {c}")
                for s in diag.get("steps", []):
                    console.print(f"     Решение: {s}")

    asyncio.run(_install_all())


if __name__ == "__main__":
    app()
