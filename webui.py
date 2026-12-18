"""로컬 웹 UI: 채팅 입력창 + 승인카드 실시간 표시.

표준 라이브러리(asyncio)만으로 만든 작은 HTTP 서버다. 127.0.0.1 에서만 연다.

경로
- GET  /             화면(static/index.html)
- GET  /api/state    지금까지의 메시지·카드·메시지 상태(새로고침/재접속 때 사용)
- POST /api/messages {"sender": "...", "text": "..."} → 채팅 입력
- GET  /events       SSE(Server-Sent Events): message / status / card 이벤트를 실시간 전송
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from schemas import ChatMessage

log = logging.getLogger("web")

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY = 64 * 1024
HEARTBEAT_SECONDS = 15.0

_REASONS = {200: "OK", 204: "No Content", 400: "Bad Request", 403: "Forbidden",
            404: "Not Found", 405: "Method Not Allowed", 413: "Payload Too Large",
            415: "Unsupported Media Type", 500: "Internal Server Error"}


class WebHub:
    """화면에 보낼 상태를 모아 두고, 연결된 브라우저들에 이벤트를 뿌린다."""

    def __init__(self, info: dict | None = None) -> None:
        self.info = info or {}
        self.messages: list[dict] = []
        self.statuses: dict[str, str] = {}
        self.cards: dict[str, dict] = {}  # card_id → 최신 revision
        self._clients: set[asyncio.Queue] = set()

    # ---------------------------------------------------------------- 발행

    def add_message(self, msg: ChatMessage) -> None:
        data = msg.model_dump()
        self.messages.append(data)
        self._publish("message", data)

    def set_status(self, message_id: str, status: str) -> None:
        self.statuses[message_id] = status
        self._publish("status", {"id": message_id, "status": status})

    def set_translation(self, message_id: str, translated_text: str, target_lang: str) -> None:
        for m in self.messages:
            if m.get("id") == message_id:
                m["translated_text"] = translated_text
                m["target_lang"] = target_lang
                break
        self._publish(
            "translation",
            {"id": message_id, "translated_text": translated_text, "target_lang": target_lang},
        )

    def set_target_lang(self, target_lang: str) -> None:
        self.info["target_lang"] = target_lang
        self._publish("config", {"target_lang": target_lang})

    def add_card(self, card: dict) -> None:
        self.cards[card["card_id"]] = card
        self._publish("card", card)

    def snapshot(self) -> dict:
        return {
            "info": self.info,
            "messages": self.messages,
            "statuses": self.statuses,
            "cards": list(self.cards.values()),
        }

    # ---------------------------------------------------------------- 구독

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._clients.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._clients.discard(q)

    def _publish(self, event: str, data: dict) -> None:
        for q in list(self._clients):
            q.put_nowait((event, data))


class WebServer:
    def __init__(
        self,
        hub: WebHub,
        on_message: Callable[[str, str], None],
        host: str = "127.0.0.1",
        port: int = 8000,
        on_config: Callable[[dict], dict] | None = None,
    ) -> None:
        self.hub = hub
        self.on_message = on_message
        self.on_config = on_config
        self.host = host
        self.port = port
        self._server: asyncio.base_events.Server | None = None
        self._streams: set[asyncio.Task] = set()

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, self.host, self.port)
        self.port = self._server.sockets[0].getsockname()[1]  # port=0 이면 실제 포트

    async def close(self) -> None:
        if self._server is None:
            return
        self._server.close()
        for t in list(self._streams):
            t.cancel()
        await asyncio.gather(*self._streams, return_exceptions=True)
        await self._server.wait_closed()

    # ---------------------------------------------------------------- HTTP

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            try:
                head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
                return
            lines = head.decode("latin-1").split("\r\n")
            try:
                method, target, _ = lines[0].split(" ", 2)
            except ValueError:
                await self._send(writer, 400, b"bad request")
                return
            headers = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            path = urlsplit(target).path

            if path == "/events" and method == "GET":
                task = asyncio.current_task()
                if task is not None:
                    self._streams.add(task)
                try:
                    await self._sse(writer)
                finally:
                    if task is not None:
                        self._streams.discard(task)
                return

            length = int(headers.get("content-length") or 0)
            if length > MAX_BODY:
                await self._send(writer, 413, b"too large")
                return
            body = await reader.readexactly(length) if length else b""
            await self._route(writer, method, path, headers, body)
        except (ConnectionError, asyncio.CancelledError):
            pass
        except Exception as e:  # noqa: BLE001
            log.exception("웹 요청 처리 실패: %s", e)
            try:
                await self._send(writer, 500, b"error")
            except Exception:  # noqa: BLE001
                pass
        finally:
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass

    async def _route(self, writer, method: str, path: str, headers: dict, body: bytes) -> None:
        if path in ("/", "/index.html"):
            if method != "GET":
                await self._send(writer, 405, b"method not allowed")
                return
            html = (STATIC_DIR / "index.html").read_bytes()
            await self._send(writer, 200, html, "text/html; charset=utf-8")
            return

        if path == "/api/state" and method == "GET":
            await self._json(writer, 200, self.hub.snapshot())
            return

        if path == "/api/messages":
            data = await self._read_json_post(writer, method, headers, body)
            if data is None:
                return
            sender = str(data.get("sender") or "").strip()[:30] or "나"
            text = str(data.get("text") or "").strip()[:2000]
            if not text:
                await self._json(writer, 400, {"error": "empty text"})
                return
            self.on_message(sender, text)
            await self._json(writer, 200, {"ok": True})
            return

        if path == "/api/config":
            data = await self._read_json_post(writer, method, headers, body)
            if data is None:
                return
            res = self.on_config(data) if self.on_config is not None else {}
            await self._json(writer, 200, {"ok": True, **res})
            return

        await self._send(writer, 404, b"not found")

    async def _read_json_post(self, writer, method: str, headers: dict, body: bytes) -> dict | None:
        if method != "POST":
            await self._send(writer, 405, b"method not allowed")
            return None
        # 다른 사이트에서 이 로컬 서버로 요청을 보내지 못하게 막는다.
        origin = headers.get("origin")
        if origin and urlsplit(origin).hostname not in ("127.0.0.1", "localhost"):
            await self._send(writer, 403, b"forbidden origin")
            return None
        if not headers.get("content-type", "").startswith("application/json"):
            await self._send(writer, 415, b"json only")
            return None
        try:
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("object expected")
            return data
        except (ValueError, AttributeError):
            await self._json(writer, 400, {"error": "invalid json"})
            return None

    async def _sse(self, writer: asyncio.StreamWriter) -> None:
        writer.write(
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream; charset=utf-8\r\n"
            b"Cache-Control: no-store\r\n"
            b"Connection: keep-alive\r\n\r\n"
            b": connected\n\n"
        )
        await writer.drain()
        q = self.hub.subscribe()
        try:
            while True:
                try:
                    event, data = await asyncio.wait_for(q.get(), HEARTBEAT_SECONDS)
                except asyncio.TimeoutError:
                    writer.write(b": ping\n\n")
                else:
                    payload = json.dumps(data, ensure_ascii=False)
                    writer.write(f"event: {event}\ndata: {payload}\n\n".encode("utf-8"))
                await writer.drain()
        finally:
            self.hub.unsubscribe(q)

    @staticmethod
    async def _send(writer, status: int, body: bytes, ctype: str = "text/plain; charset=utf-8") -> None:
        head = (
            f"HTTP/1.1 {status} {_REASONS.get(status, '')}\r\n"
            f"Content-Type: {ctype}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Cache-Control: no-store\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(head + body)
        await writer.drain()

    async def _json(self, writer, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        await self._send(writer, status, body, "application/json; charset=utf-8")
