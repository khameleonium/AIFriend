"""Lightweight cross-platform MCP stdio JSON-RPC 2.0 client (Windows-MCP / Linux / Playwright)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aifriend.config import Settings
from aifriend.mcp_hub.registry import MCPServerSpec, build_mcp_servers


def terminate_process_tree(pid: int | None) -> None:
    """
    Cross-platform process-tree terminator so no orphan child browsers (Playwright/Chromium),
    Node.js wrappers (npx), or Python sidecars survive after AIFriend exits.
    """
    if not pid or pid <= 4:
        return
    if sys.platform.startswith("win"):
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=6,
                check=False,
            )
        except Exception:
            pass
    else:
        try:
            pgid = os.getpgid(pid)
            os.killpg(pgid, signal.SIGTERM)
        except Exception:
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass


@dataclass(frozen=True)
class MCPToolInfo:
    server_id: str
    name: str
    description: str
    input_schema: dict[str, Any]


class MCPStdioClient:
    """Minimal async JSON-RPC 2.0 over stdio client for any standard MCP server."""

    def __init__(self, spec: MCPServerSpec, *, timeout_sec: float = 25.0) -> None:
        self.spec = spec
        self.timeout_sec = timeout_sec
        self._proc: asyncio.subprocess.Process | None = None
        self._req_id = 0
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        cmd_path = shutil.which(self.spec.command)
        if not cmd_path:
            raise FileNotFoundError(
                f"Команда «{self.spec.command}» для MCP-сервера «{self.spec.id}» не найдена в PATH."
            )
        env = os.environ.copy()
        env.update(self.spec.env)
        spawn_kwargs: dict[str, Any] = {}
        if not sys.platform.startswith("win"):
            spawn_kwargs["start_new_session"] = True
        self._proc = await asyncio.create_subprocess_exec(
            cmd_path,
            *self.spec.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            **spawn_kwargs,
        )
        await self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "AIFriend", "version": "2.0.0"},
            },
        )
        await self._notify("notifications/initialized", {})

    async def close(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            pid = self._proc.pid
            # Kill the ENTIRE process tree FIRST (before terminate() detaches children on Windows!)
            await asyncio.to_thread(terminate_process_tree, pid)
            if self._proc.returncode is None:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3.0)
            except (TimeoutError, Exception):
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        if not self._proc or not self._proc.stdin:
            return
        msg = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        self._proc.stdin.write(msg.encode("utf-8"))
        await self._proc.stdin.drain()

    async def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self._proc or not self._proc.stdin or not self._proc.stdout:
            raise RuntimeError(f"MCP-сервер «{self.spec.id}» не запущен.")
        self._req_id += 1
        req_id = self._req_id
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        self._proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
        await self._proc.stdin.drain()

        deadline = asyncio.get_running_loop().time() + self.timeout_sec
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError(
                    f"MCP «{self.spec.id}» не ответил на {method} за {self.timeout_sec:.0f}с."
                )
            raw_line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=remaining)
            if not raw_line:
                err_tail = ""
                if self._proc.stderr:
                    err_bytes = await self._proc.stderr.read(800)
                    err_tail = err_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"MCP-сервер «{self.spec.id}» неожиданно завершился. {err_tail}"
                )
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("{"):
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") != req_id:
                continue
            if "error" in msg and msg["error"]:
                raise RuntimeError(f"MCP error ({self.spec.id}/{method}): {msg['error']}")
            return dict(msg.get("result") or {})

    async def list_tools(self) -> list[MCPToolInfo]:
        async with self._lock:
            await self.start()
            res = await self._rpc("tools/list", {})
            tools: list[MCPToolInfo] = []
            for item in res.get("tools", []):
                tools.append(
                    MCPToolInfo(
                        server_id=self.spec.id,
                        name=str(item.get("name", "")),
                        description=str(item.get("description", "")),
                        input_schema=dict(item.get("inputSchema") or {}),
                    )
                )
            return tools

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        async with self._lock:
            await self.start()
            res = await self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
            blocks = res.get("content") or []
            texts: list[str] = []
            for blk in blocks:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    texts.append(str(blk.get("text", "")))
                elif isinstance(blk, dict):
                    texts.append(json.dumps(blk, ensure_ascii=False)[:400])
            return "\n".join(t for t in texts if t).strip() or json.dumps(res, ensure_ascii=False)


class MCPToolHub:
    """Manages configured external MCP servers (Windows-MCP / Linux / Playwright)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._clients: dict[str, MCPStdioClient] = {}

    def get_specs(self) -> list[MCPServerSpec]:
        return build_mcp_servers(self.settings)

    def status_snapshot(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for spec in self.get_specs():
            cmd_found = shutil.which(spec.command)
            client = self._clients.get(spec.id)
            running = bool(client and client._proc and client._proc.returncode is None)
            out.append(
                {
                    "id": spec.id,
                    "platform": spec.platform,
                    "enabled": spec.enabled,
                    "command": spec.command,
                    "args": list(spec.args),
                    "command_available": bool(cmd_found),
                    "running": running,
                    "description": spec.description,
                }
            )
        return out

    def _get_or_create(self, server_id: str) -> MCPStdioClient:
        if server_id in self._clients:
            return self._clients[server_id]
        for spec in self.get_specs():
            if spec.id == server_id:
                client = MCPStdioClient(spec)
                self._clients[server_id] = client
                return client
        raise KeyError(f"MCP-сервер «{server_id}» не настроен.")

    async def list_server_tools(self, server_id: str) -> list[dict[str, Any]]:
        client = self._get_or_create(server_id)
        tools = await client.list_tools()
        return [
            {
                "server_id": t.server_id,
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in tools
        ]

    async def call_server_tool(
        self, server_id: str, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> str:
        client = self._get_or_create(server_id)
        return await client.call_tool(tool_name, arguments or {})

    async def close_server(self, server_id: str) -> None:
        client = self._clients.pop(server_id, None)
        if client is not None:
            await client.close()

    async def close_all(self) -> None:
        for client in list(self._clients.values()):
            await client.close()
        self._clients.clear()

    def manifest_path(self) -> Path:
        return self.settings.resolve_path(self.settings.app.data_dir) / "mcp_servers.json"
