"""번역 테스트(서버 없음, httpx.MockTransport)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx  # noqa: E402

from llm import LLMClient  # noqa: E402
from main import build_settings, make_translator, parse_args  # noqa: E402
from schemas import ChatMessage  # noqa: E402
from translator import Translator  # noqa: E402


def completion(obj: dict) -> httpx.Response:
    content = json.dumps(obj, ensure_ascii=False)
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def msg(i: int, text: str, sender: str = "민수") -> ChatMessage:
    return ChatMessage(id=f"m{i}", sender=sender, ts="2026-12-17T10:00:00+09:00", text=text)


class TranslatorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests: list[dict] = []
        self.status = 200
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = os.path.join(self.tmp.name, "tr.jsonl")

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.requests.append(body)
            if self.status != 200:
                return httpx.Response(self.status, text="bad")
            payload = json.loads(body["messages"][1]["content"])
            text = payload["message"]["text"]
            if text.isascii():
                return completion({"source_lang": "en", "same_language": True, "translation": text})
            return completion({"source_lang": "ko", "same_language": False,
                               "translation": f" EN({text}) "})

        self.client = LLMClient("http://pc1.test/v1", "qwen3.5-4b", name="PC1", backoff=0,
                                retries=0, transport=httpx.MockTransport(handler))
        self.results: list[tuple[str, dict]] = []
        self.tr = Translator(self.client, lambda i, r: self.results.append((i, r)),
                             backend="pc1", target_lang="English", context_size=2,
                             log_path=self.log_path)
        self.tr.start()

    async def asyncTearDown(self) -> None:
        await self.tr.close()
        await self.client.aclose()
        self.tmp.cleanup()

    def done(self) -> dict[str, dict]:
        return {i: r for i, r in self.results if r["status"] != "translating"}

    async def test_translates_with_context_and_logs(self):
        for i, text in enumerate(["안녕", "20일 회의 맞죠?", "네 오후 2시요"], 1):
            self.tr.submit(msg(i, text))
        await self.tr.wait_idle()

        # 진행 상태 → 결과 순서로 알린다
        self.assertEqual(self.results[0], ("m1", {"status": "translating", "backend": "pc1"}))
        r = self.done()["m3"]
        self.assertEqual(r["translation"], "EN(네 오후 2시요)")  # 앞뒤 공백 제거
        self.assertEqual((r["source_lang"], r["same_language"]), ("ko", False))
        self.assertEqual((r["backend"], r["model"]), ("pc1", "qwen3.5-4b"))
        self.assertIsInstance(r["elapsed_ms"], int)

        # 같은 스키마/설정으로 요청하고, context 는 직전 2개만
        body = self.requests[2]
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["response_format"]["json_schema"]["name"], "translate")
        payload = json.loads(body["messages"][1]["content"])
        self.assertEqual(payload["target_lang"], "English")
        self.assertEqual([c["text"] for c in payload["context"]], ["안녕", "20일 회의 맞죠?"])

        with open(self.log_path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual([row["message_id"] for row in rows], ["m1", "m2", "m3"])
        self.assertEqual(rows[2]["text"], "네 오후 2시요")
        self.assertIn("ts", rows[2])

    async def test_same_language(self):
        self.tr.submit(msg(1, "see you at 3"))
        await self.tr.wait_idle()
        r = self.done()["m1"]
        self.assertTrue(r["same_language"])
        self.assertEqual(r["translation"], "see you at 3")

    async def test_error_is_reported_and_worker_keeps_going(self):
        self.status = 400
        self.tr.submit(msg(1, "안녕"))
        await self.tr.wait_idle()
        self.assertEqual(self.done()["m1"]["status"], "error")
        self.status = 200
        self.tr.submit(msg(2, "반가워"))
        await self.tr.wait_idle()
        self.assertEqual(self.done()["m2"]["status"], "done")


class SettingsTests(unittest.TestCase):
    def test_backend_selection(self):
        pc1 = LLMClient("http://pc1.test/v1", "a", name="PC1")
        pc2 = LLMClient("http://pc2.test/v1", "b", name="PC2")
        noop = lambda _i, _r: None  # noqa: E731
        s = build_settings(parse_args([]))
        self.assertEqual(s.translate_backend, "pc2")  # v4 기본값
        self.assertIs(make_translator(s, pc1, pc2, noop, False).client, pc2)
        s = build_settings(parse_args(["--translate", "pc1", "--lang", "日本語"]))
        t = make_translator(s, pc1, pc2, noop, False)
        self.assertIs(t.client, pc1)
        self.assertEqual(t.target_lang, "日本語")
        s = build_settings(parse_args(["--translate", "off"]))
        self.assertIsNone(make_translator(s, pc1, pc2, noop, False))


if __name__ == "__main__":
    unittest.main()
