"""Синхронний міст до MCP-сервера з однією довгоживучою stdio-сесією.

CrewAI викликає інструменти синхронно. Запуск нового процесу mcp_server.py на кожен виклик
(asyncio.run + stdio_client) дорогий і псує порівняння часу. Міст тримає одну сесію у фоновому потоці
з власним event loop і переспрямовує в неї виклики з будь-якого потоку.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MCP_SERVER_PATH = Path(__file__).resolve().parent / "mcp_server.py"


class MCPBridge:
    """Одна stdio-сесія MCP у фоновому потоці; безпечно викликається з синхронного коду."""

    def __init__(
        self,
        server_path: Path = MCP_SERVER_PATH,
        startup_timeout: float = 30.0,
        call_timeout: float = 60.0,
    ) -> None:
        self._params = StdioServerParameters(command=sys.executable, args=[str(server_path)])
        self._startup_timeout = startup_timeout
        self._call_timeout = call_timeout
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._session: Optional[ClientSession] = None
        self._stop: Optional[asyncio.Event] = None
        self._ready = threading.Event()
        self._error: Optional[BaseException] = None

    # --- життєвий цикл ---
    def start(self) -> "MCPBridge":
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._thread_main, name="mcp-bridge", daemon=True)
        self._thread.start()
        if not self._ready.wait(self._startup_timeout):
            raise TimeoutError("MCP-сервер не запустився за відведений час.")
        if self._error is not None:
            raise RuntimeError(f"Не вдалося запустити MCP-сервер: {self._error}") from self._error
        return self

    def _thread_main(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._session_main())
        finally:
            self._loop.close()

    async def _session_main(self) -> None:
        """Відкриває й закриває контексти в одному task: цього вимагає anyio для stdio_client."""
        self._stop = asyncio.Event()
        try:
            async with stdio_client(self._params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self._ready.set()
                    await self._stop.wait()
        except BaseException as exc:  # помилку запуску передаємо в start()
            if not self._ready.is_set():
                self._error = exc
        finally:
            self._ready.set()

    def close(self) -> None:
        if self._loop is None or self._thread is None:
            return
        if self._stop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(timeout=15)
        self._thread = None
        self._session = None

    def __enter__(self) -> "MCPBridge":
        return self.start()

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # --- виклики ---
    async def _call(self, tool_name: str, arguments: dict[str, Any]) -> str:
        assert self._session is not None
        res = await self._session.call_tool(tool_name, arguments)
        parts = [getattr(item, "text", "") for item in getattr(res, "content", [])]
        text = "\n".join(p for p in parts if p)
        return text or json.dumps({"status": "error", "error": "Порожня відповідь MCP"}, ensure_ascii=False)

    def call(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Синхронний виклик MCP-інструмента; повертає JSON-рядок {status, data|error}."""
        if self._loop is None or self._session is None:
            raise RuntimeError("MCPBridge не запущено: викличте start() або використайте контекстний менеджер.")
        future: Future[str] = asyncio.run_coroutine_threadsafe(self._call(tool_name, arguments), self._loop)
        return future.result(timeout=self._call_timeout)
