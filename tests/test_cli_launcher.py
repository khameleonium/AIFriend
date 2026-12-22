"""Tests for beginner-friendly root launchers (START.bat / START.sh) and smart `aifriend run`."""

from __future__ import annotations

from pathlib import Path

from aifriend import cli


def test_root_launchers_exist_and_linux_script_uses_lf() -> None:
    root = Path(__file__).resolve().parents[1]
    start_bat = root / "START.bat"
    start_sh = root / "START.sh"
    assert start_bat.is_file(), "START.bat must exist in the project root"
    assert start_sh.is_file(), "START.sh must exist in the project root"

    bat_bytes = start_bat.read_bytes()
    assert b"\r\n" in bat_bytes, "START.bat must use CRLF line endings for Windows"
    bat_text = bat_bytes.decode("utf-8")
    assert "aifriend.exe" in bat_text and "--open-ui" in bat_text and "42" in bat_text

    sh_bytes = start_sh.read_bytes()
    assert b"\r\n" not in sh_bytes, "START.sh must use LF line endings for Linux"
    assert b"aifriend run" in sh_bytes and b"--open-ui" in sh_bytes and b"42" in sh_bytes


def test_run_all_when_already_running_opens_ui_without_rebinding(monkeypatch) -> None:
    opened: list[tuple[str, str]] = []
    uvicorn_called = False

    monkeypatch.setattr(cli, "_is_http_healthy", lambda url, timeout=1.5: True)
    monkeypatch.setattr(
        cli,
        "open_web_ui",
        lambda base_url, path="/": opened.append((base_url, path)),
    )

    import uvicorn

    def _fail_run(*args, **kwargs):
        nonlocal uvicorn_called
        uvicorn_called = True
        raise AssertionError("uvicorn.run should not be called when server is already healthy")

    monkeypatch.setattr(uvicorn, "run", _fail_run)

    cli.run_all(open_ui=True, no_ollama=True)
    assert not uvicorn_called
    assert len(opened) == 1
    assert opened[0][1] == "/"
