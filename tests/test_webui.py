"""로컬 웹 서버 테스트(실제 HTTP, 임의 포트)."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx  # noqa: E402

from schemas import ChatMessage  # noqa: E402
from webui import WebHub, WebServer  # noqa: E402

CARD = {"card_id": "card_1", "revision": 1, "status": "draft", "card_text": "x",
        "event": {"title": "정기회의"}}


class WebUITests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.hub = WebHub({"mode": "realtime"})
        self.received: list[tuple[str, str]] = []
        self.server = WebServer(self.hub, lambda s, t: self.received.append((s, t)), port=0)
        await self.server.start()
        self.client = httpx.AsyncClient(base_url=self.server.url, timeout=5)

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        await self.server.close()

    async def test_index_page(self):
        r = await self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/html", r.headers["content-type"])
        self.assertIn("일정 추출 테스트", r.text)

    async def test_post_message(self):
        r = await self.client.post("/api/messages", json={"sender": "지영", "text": "20일 회의"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.received, [("지영", "20일 회의")])

    async def test_post_message_defaults_sender(self):
        await self.client.post("/api/messages", json={"sender": "  ", "text": "안녕"})
        self.assertEqual(self.received, [("나", "안녕")])

    async def test_post_rejects_bad_input(self):
        r = await self.client.post("/api/messages", json={"sender": "a", "text": "  "})
        self.assertEqual(r.status_code, 400)
        r = await self.client.post("/api/messages", content=b"text=hi",
                                   headers={"Content-Type": "application/x-www-form-urlencoded"})
        self.assertEqual(r.status_code, 415)
        r = await self.client.post("/api/messages", json={"text": "hi"},
                                   headers={"Origin": "https://evil.example"})
        self.assertEqual(r.status_code, 403)
        self.assertEqual(self.received, [])

    async def test_state_snapshot(self):
        self.hub.add_message(ChatMessage(id="m1", sender="민수", ts="t", text="안녕"))
        self.hub.set_status("m1", "chat")
        self.hub.set_translation("m1", {"status": "done", "translation": "Hi"})
        self.hub.add_card(CARD)
        self.hub.add_card({**CARD, "revision": 2, "status": "pending_approval"})
        s = (await self.client.get("/api/state")).json()
        self.assertEqual(s["info"]["mode"], "realtime")
        self.assertEqual([m["id"] for m in s["messages"]], ["m1"])
        self.assertEqual(s["statuses"], {"m1": "chat"})
        self.assertEqual(s["translations"]["m1"]["translation"], "Hi")
        self.assertEqual(len(s["cards"]), 1)  # 같은 card_id 는 최신 revision 하나
        self.assertEqual(s["cards"][0]["revision"], 2)

    async def test_sse_streams_events(self):
        events: list[tuple[str, dict]] = []

        async def read():
            async with self.client.stream("GET", "/events") as r:
                self.assertIn("text/event-stream", r.headers["content-type"])
                event = None
                async for line in r.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        events.append((event, json.loads(line[6:])))
                        if len(events) == 3:
                            return

        reader = asyncio.create_task(read())
        for _ in range(100):  # 구독될 때까지
            if self.hub._clients:
                break
            await asyncio.sleep(0.01)
        self.hub.add_message(ChatMessage(id="m1", sender="민수", ts="t", text="안녕"))
        self.hub.set_status("m1", "schedule")
        self.hub.add_card(CARD)
        await asyncio.wait_for(reader, 5)
        self.assertEqual([e for e, _ in events], ["message", "status", "card"])
        self.assertEqual(events[2][1]["card_id"], "card_1")

    async def test_unknown_path(self):
        r = await self.client.get("/nope")
        self.assertEqual(r.status_code, 404)


if __name__ == "__main__":
    unittest.main()
