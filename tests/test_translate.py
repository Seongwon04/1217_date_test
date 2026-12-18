import asyncio
import json
import unittest

import httpx

from llm import LLMClient
from realtime import RealtimePipeline
from schemas import ChatMessage
from translator import Translator
from webui import WebHub, WebServer


class FakePC1:
    def __init__(self):
        self.seen_texts: list[str] = []

    async def complete_json(self, system, user, schema_name, schema, model_cls):
        payload = json.loads(user) if isinstance(user, str) else user
        for m in payload.get("messages", []):
            self.seen_texts.append(m["text"])
        return model_cls.model_validate({"has_event": False, "groups": []}), "{}"

    def get_label(self, message_id: str) -> str:
        return "chitchat"


class FakePC2:
    async def complete_json(self, system, user, schema_name, schema, model_cls):
        raise AssertionError("chitchat 에서는 PC2 가 호출되지 않아야 한다")


class TranslatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_translate_and_fallback(self):
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if "fail" in body["messages"][1]["content"]:
                return httpx.Response(500, text="server error")
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "  내일 3시에 회의합시다  "}}]},
            )

        client = LLMClient("http://127.0.0.1:8081/v1", model="hy-mt2-1.8b", retries=0)
        client._client = httpx.AsyncClient(base_url="http://127.0.0.1:8081/v1", transport=httpx.MockTransport(handler))
        try:
            tr = Translator(client, target_lang="ko")
            out = await tr.translate("Let's meet tomorrow at 3pm")
            self.assertEqual(out, "내일 3시에 회의합시다")

            fallback = await tr.translate("fail message")
            self.assertEqual(fallback, "fail message")
        finally:
            await client.aclose()

    async def test_realtime_option_b_ko_and_non_ko(self):
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            sys_prompt = body["messages"][0]["content"]
            if "Korean" in sys_prompt:
                return httpx.Response(200, json={"choices": [{"message": {"content": "안녕"}}]})
            return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})

        client = LLMClient("http://127.0.0.1:8081/v1", model="hy-mt2-1.8b", retries=0)
        client._client = httpx.AsyncClient(base_url="http://127.0.0.1:8081/v1", transport=httpx.MockTransport(handler))
        pc1 = FakePC1()
        pc2 = FakePC2()
        translations: list[tuple[str, str, str]] = []
        statuses: list[tuple[str, str]] = []

        rt = RealtimePipeline(
            pc1,
            pc2,
            emit=lambda card: None,
            notify=lambda mid, st: statuses.append((mid, st)),
            translator=Translator(client, target_lang="ko"),
            on_translation=lambda mid, text, lang: translations.append((mid, text, lang)),
        )
        rt.start()
        try:
            rt.submit(ChatMessage(id="m1", sender="Alice", ts="2026-12-18T14:00:00+09:00", text="Hello"))
            await rt.wait_idle()
            self.assertEqual(translations[0], ("m1", "안녕", "ko"))
            self.assertEqual(pc1.seen_texts[0], "안녕")
            self.assertIn(("m1", "translating"), statuses)

            rt.translator.set_target_lang("en")
            rt.submit(ChatMessage(id="m2", sender="Bob", ts="2026-12-18T14:01:00+09:00", text="안녕하세요"))
            await rt.wait_idle()
            self.assertEqual(translations[1], ("m2", "Hello", "en"))
            self.assertEqual(pc1.seen_texts[1], "안녕하세요")
        finally:
            await rt.close()
            await client.aclose()

    async def test_webui_translation_and_config(self):
        hub = WebHub(info={"mode": "realtime", "translate_enabled": True, "target_lang": "ko"})
        msg = ChatMessage(id="m1", sender="나", ts="2026-12-18T14:00:00+09:00", text="Hello")
        hub.add_message(msg)
        hub.set_translation("m1", "안녕", "ko")

        snap = hub.snapshot()
        self.assertEqual(snap["messages"][0]["translated_text"], "안녕")
        self.assertEqual(snap["messages"][0]["target_lang"], "ko")

        def on_config(cfg):
            hub.set_target_lang(cfg["target_lang"])
            return {"target_lang": cfg["target_lang"]}

        srv = WebServer(hub, on_message=lambda s, t: None, port=0, on_config=on_config)
        await srv.start()
        try:
            async with httpx.AsyncClient() as hc:
                r = await hc.post(f"{srv.url}api/config", json={"target_lang": "ja"})
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["target_lang"], "ja")
                self.assertEqual(hub.info["target_lang"], "ja")
        finally:
            await srv.close()
