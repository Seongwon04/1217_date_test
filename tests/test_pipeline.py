"""서버 없이 돌아가는 테스트. httpx.MockTransport 로 PC1/PC2 응답을 흉내 낸다.

실행: python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx  # noqa: E402

from batcher import Batcher  # noqa: E402
from config import KST  # noqa: E402
from llm import LLMClient, LLMError, extract_json  # noqa: E402
from pipeline import ACTION_CREATE, ACTION_UPDATE, Pipeline  # noqa: E402
from schemas import ChatMessage  # noqa: E402

NOW = datetime(2026, 12, 17, 10, 0, 0, tzinfo=KST)
PC1_URL = "http://pc1.test/v1"
PC2_URL = "http://pc2.test/v1"


def msg(i: int, sender: str, text: str) -> ChatMessage:
    return ChatMessage(id=f"m{i}", sender=sender, ts=f"2026-12-17T09:{i:02d}:00+09:00", text=text)


def completion(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": content}}]})


def classify(*groups: tuple[list[str], str]) -> str:
    return json.dumps(
        {
            "has_event": bool(groups),
            "groups": [{"label": "schedule", "message_ids": ids, "evidence": ev} for ids, ev in groups],
        },
        ensure_ascii=False,
    )


def extract(**kw) -> str:
    base = {
        "is_event": True,
        "title": None,
        "date": None,
        "start_time": None,
        "end_time": None,
        "location": None,
        "raw_time_text": None,
    }
    base.update(kw)
    return json.dumps(base, ensure_ascii=False)


class FakeServers:
    """host 로 PC1/PC2 를 구분하고, 미리 넣어 둔 응답을 순서대로 돌려준다."""

    def __init__(self) -> None:
        self.pc1_responses: list = []
        self.pc2_responses: list = []
        self.pc1_requests: list[dict] = []
        self.pc2_requests: list[dict] = []
        self.pc2_models: list[str] = ["qwen4-35b-a3b"]
        self.models_calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            self.models_calls += 1
            return httpx.Response(200, json={"object": "list",
                                             "data": [{"id": m} for m in self.pc2_models]})
        body = json.loads(request.content)
        if request.url.host == "pc1.test":
            self.pc1_requests.append(body)
            item = self.pc1_responses.pop(0)
        else:
            self.pc2_requests.append(body)
            item = self.pc2_responses.pop(0)
        return item if isinstance(item, httpx.Response) else completion(item)

    def pipeline(self, pc2_model: str | None = "strata") -> Pipeline:
        transport = httpx.MockTransport(self.handler)
        pc1 = LLMClient(PC1_URL, "qwen3.5-4b", name="PC1", backoff=0, transport=transport)
        pc2 = LLMClient(PC2_URL, pc2_model, name="PC2", backoff=0, transport=transport)
        return Pipeline(pc1, pc2, context_size=5, now_fn=lambda: NOW)


DEMO = [
    msg(1, "민수", "점심 뭐 먹지"),
    msg(2, "지영", "김치찌개 어때요"),
    msg(3, "지영", "20일에 정기회의 하는 거 맞죠?"),
    msg(4, "민수", "네 오후 2시요, 3층 회의실"),
    msg(5, "지영", "어제 본 영화 진짜 재밌더라"),
]

MEETING = dict(title="정기회의", date="2026-12-20", start_time="14:00",
               location="3층 회의실", raw_time_text="20일 오후 2시")


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.fake = FakeServers()
        self.pipe = self.fake.pipeline()

    async def asyncTearDown(self) -> None:
        await self.pipe.pc1.aclose()
        await self.pipe.pc2.aclose()

    # 1
    async def test_chitchat_only_skips_pc2(self):
        self.fake.pc1_responses = [classify()]
        cards = await self.pipe.process_batch([msg(1, "민수", "점심 뭐 먹지"), msg(2, "지영", "김치찌개")])
        self.assertEqual(cards, [])
        self.assertEqual(len(self.fake.pc1_requests), 1)
        self.assertEqual(self.fake.pc2_requests, [])

    # 2
    async def test_schedule_batch_makes_one_card(self):
        self.fake.pc1_responses = [classify((["m3", "m4"], "20일에 정기회의 / 오후 2시"))]
        self.fake.pc2_responses = [extract(**MEETING)]
        cards = await self.pipe.process_batch(DEMO)

        self.assertEqual(len(cards), 1)
        card = cards[0]
        self.assertEqual(card["status"], "pending_approval")
        self.assertEqual(card["action"], ACTION_CREATE)
        self.assertIsNone(card["replaces_card_id"])
        self.assertEqual(card["card_id"], "card_20261217_100000_01")
        self.assertEqual(card["created_at"], "2026-12-17T10:00:00+09:00")
        self.assertEqual(card["event"], {
            "title": "정기회의",
            "start": "2026-12-20T14:00:00+09:00",
            "end": "2026-12-20T15:00:00+09:00",
            "all_day": False,
            "location": "3층 회의실",
            "timezone": "Asia/Seoul",
        })
        self.assertEqual(card["missing_fields"], ["end_time"])
        self.assertEqual(card["warnings"], [])
        self.assertEqual(card["source"]["message_ids"], ["m3", "m4"])
        self.assertEqual(card["source"]["raw_time_text"], "20일 오후 2시")
        self.assertEqual(
            card["card_text"],
            "해당 대화에서 일정을 추출했습니다. [12월 20일(일) 14:00 정기회의] 구글 캘린더에 추가하시겠습니까?",
        )
        self.assertEqual(card["buttons"], ["approve", "edit", "dismiss"])

        # PC1 요청: 동적 enum 스키마, thinking 끔
        req = self.fake.pc1_requests[0]
        schema = req["response_format"]["json_schema"]["schema"]
        enum = schema["properties"]["groups"]["items"]["properties"]["message_ids"]["items"]["enum"]
        self.assertEqual(enum, ["m1", "m2", "m3", "m4", "m5"])
        self.assertEqual(req["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(req["temperature"], 0)
        # PC2 요청: 그룹 메시지만 시간순으로
        pc2_input = json.loads(self.fake.pc2_requests[0]["messages"][1]["content"])
        self.assertEqual([m["id"] for m in pc2_input["messages"]], ["m3", "m4"])
        self.assertEqual(pc2_input["now"], "2026-12-17T10:00:00+09:00")

    # 3
    async def test_strata_502_retries_then_succeeds(self):
        self.fake.pc1_responses = [classify((["m3", "m4"], "정기회의"))]
        self.fake.pc2_responses = [
            httpx.Response(502, json={"error": {"code": "structured_output_failed"}}),
            extract(**MEETING),
        ]
        cards = await self.pipe.process_batch(DEMO)
        self.assertEqual(len(self.fake.pc2_requests), 2)
        self.assertEqual(len(cards), 1)

    async def test_non_retryable_status_fails_immediately(self):
        self.fake.pc1_responses = [httpx.Response(404, text="model not found")]
        with self.assertRaises(LLMError):
            await self.pipe.process_batch(DEMO)
        self.assertEqual(len(self.fake.pc1_requests), 1)

    async def test_retries_exhausted_raises(self):
        self.fake.pc1_responses = [httpx.Response(500, text="boom")] * 3
        with self.assertRaises(LLMError):
            await self.pipe.process_batch(DEMO)
        self.assertEqual(len(self.fake.pc1_requests), 3)  # 1회 + 재시도 2회

    # 4
    async def test_think_block_and_fence_are_stripped(self):
        content = (
            "<think>\n음... {\"is_event\": false} 일까?\n</think>\n"
            "```json\n" + extract(**MEETING) + "\n```\n"
        )
        self.fake.pc1_responses = [classify((["m3", "m4"], "정기회의"))]
        self.fake.pc2_responses = [content]
        cards = await self.pipe.process_batch(DEMO)
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["event"]["start"], "2026-12-20T14:00:00+09:00")

    def test_extract_json_fallback_slices_braces(self):
        self.assertEqual(extract_json('결과는 다음과 같습니다: {"a": 1} 끝'), {"a": 1})
        self.assertEqual(extract_json("</think>\n{\"a\": 2}"), {"a": 2})

    # 5
    async def test_same_event_again_is_not_duplicated(self):
        self.fake.pc1_responses = [
            classify((["m3", "m4"], "정기회의")),
            classify((["m7"], "정기회의 20일 2시")),
        ]
        self.fake.pc2_responses = [extract(**MEETING), extract(**MEETING)]
        first = await self.pipe.process_batch(DEMO)
        second = await self.pipe.process_batch([msg(6, "철수", "ㅋㅋ"), msg(7, "철수", "20일 2시 정기 회의 잊지 마세요")])
        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])

    # 6
    async def test_time_change_makes_update_card(self):
        self.fake.pc1_responses = [
            classify((["m3", "m4"], "정기회의")),
            classify((["m4", "m6"], "3시로 미뤄요")),
        ]
        self.fake.pc2_responses = [
            extract(**MEETING),
            extract(**{**MEETING, "start_time": "15:00", "raw_time_text": "3시로"}),
        ]
        first = await self.pipe.process_batch(DEMO)
        second = await self.pipe.process_batch([msg(6, "민수", "정기회의 3시로 미뤄요")])

        self.assertEqual(len(second), 1)
        card = second[0]
        self.assertEqual(card["action"], ACTION_UPDATE)
        self.assertEqual(card["replaces_card_id"], first[0]["card_id"])
        self.assertEqual(card["event"]["start"], "2026-12-20T15:00:00+09:00")
        self.assertTrue(card["card_text"].endswith("기존 일정을 이 내용으로 변경하시겠습니까?"))
        self.assertIn("[12월 20일(일) 15:00 정기회의]", card["card_text"])

    async def test_date_change_with_overlapping_ids_makes_update_card(self):
        self.fake.pc1_responses = [
            classify((["m3", "m4"], "정기회의")),
            classify((["m3", "m6"], "21일로")),
        ]
        self.fake.pc2_responses = [extract(**MEETING), extract(**{**MEETING, "date": "2026-12-21"})]
        first = await self.pipe.process_batch(DEMO)
        second = await self.pipe.process_batch([msg(6, "지영", "정기회의 21일로 바꿔요")])
        self.assertEqual(second[0]["action"], ACTION_UPDATE)
        self.assertEqual(second[0]["replaces_card_id"], first[0]["card_id"])

        # 원래 날짜로 되돌리면 A 기록은 지워졌으므로 B 를 대체하는 update 가 다시 나온다.
        self.fake.pc1_responses = [classify((["m6", "m7"], "다시 20일"))]
        self.fake.pc2_responses = [extract(**MEETING)]
        third = await self.pipe.process_batch([msg(7, "지영", "아 그냥 20일에 해요")])
        self.assertEqual(len(third), 1)
        self.assertEqual(third[0]["action"], ACTION_UPDATE)
        self.assertEqual(third[0]["replaces_card_id"], second[0]["card_id"])

    # 7
    async def test_missing_date_needs_info(self):
        self.fake.pc1_responses = [classify((["m1"], "정기회의 해요"))]
        self.fake.pc2_responses = [extract(title="정기회의")]
        cards = await self.pipe.process_batch([msg(1, "민수", "정기회의 언제 한번 해요")])
        card = cards[0]
        self.assertEqual(card["status"], "needs_info")
        self.assertIn("date", card["missing_fields"])
        self.assertEqual(card["card_text"], "일정을 찾았지만 날짜를 확인하지 못했습니다. [정기회의] 날짜를 입력해 주세요.")

    # 8
    async def test_group_with_only_context_ids_is_dropped(self):
        self.fake.pc1_responses = [
            classify((["m3", "m4"], "정기회의")),
            classify((["m3", "m4"], "정기회의")),  # context 만 참조
        ]
        self.fake.pc2_responses = [extract(**MEETING)]
        await self.pipe.process_batch(DEMO)
        cards = await self.pipe.process_batch([msg(6, "철수", "배고프다")])
        self.assertEqual(cards, [])
        self.assertEqual(len(self.fake.pc2_requests), 1)
        # 두 번째 요청의 context 는 직전 묶음의 마지막 5개
        ctx = json.loads(self.fake.pc1_requests[1]["messages"][1]["content"])["context"]
        self.assertEqual([m["id"] for m in ctx], ["m1", "m2", "m3", "m4", "m5"])

    # 카드 조립 세부 규칙
    async def test_all_day_and_missing_title_and_past_date(self):
        self.fake.pc1_responses = [classify((["m1"], "15일"))]
        self.fake.pc2_responses = [extract(date="2026-12-15")]
        card = (await self.pipe.process_batch([msg(1, "민수", "15일 일정")]))[0]
        self.assertTrue(card["event"]["all_day"])
        self.assertEqual(card["event"]["start"], "2026-12-15")
        self.assertEqual(card["event"]["end"], "2026-12-16")
        self.assertEqual(card["event"]["title"], "일정")
        self.assertIn("title", card["missing_fields"])
        self.assertIn("past_date", card["warnings"])
        self.assertEqual(card["card_text"], "해당 대화에서 일정을 추출했습니다. [12월 15일(화) 일정] 구글 캘린더에 추가하시겠습니까?")

    async def test_end_before_start_and_bad_time_format(self):
        self.fake.pc1_responses = [classify((["m1"], "a"), (["m1"], "b"))]
        self.fake.pc2_responses = [
            extract(title="A", date="2026-12-20", start_time="14:00", end_time="13:00"),
            extract(title="B", date="2026-12-20", start_time="오후 2시"),
        ]
        a, b = await self.pipe.process_batch([msg(1, "민수", "x")])
        self.assertEqual(a["event"]["end"], "2026-12-20T15:00:00+09:00")
        self.assertIn("end_before_start", a["warnings"])
        self.assertIn("end_time", a["missing_fields"])
        self.assertTrue(b["event"]["all_day"])  # 형식이 틀린 시간은 null 취급


class ModelAutoSelectTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.fake = FakeServers()

    async def _run(self, pc2_model):
        pipe = self.fake.pipeline(pc2_model=pc2_model)
        self.fake.pc1_responses = [classify((["m3", "m4"], "정기회의"))]
        self.fake.pc2_responses = [extract(**MEETING)]
        try:
            cards = await pipe.process_batch(DEMO)
        finally:
            await pipe.pc1.aclose()
            await pipe.pc2.aclose()
        return pipe, cards

    async def test_empty_model_uses_first_server_model(self):
        self.fake.pc2_models = ["qwen4-35b-a3b", "other-model"]
        pipe, cards = await self._run(pc2_model="")
        self.assertEqual(len(cards), 1)
        self.assertEqual(pipe.pc2.model, "qwen4-35b-a3b")
        self.assertEqual(self.fake.pc2_requests[0]["model"], "qwen4-35b-a3b")
        self.assertEqual(self.fake.models_calls, 1)

    async def test_explicit_model_skips_lookup(self):
        _, _ = await self._run(pc2_model="my-model")
        self.assertEqual(self.fake.pc2_requests[0]["model"], "my-model")
        self.assertEqual(self.fake.models_calls, 0)

    async def test_empty_model_list_fails_group(self):
        self.fake.pc2_models = []
        pipe, cards = await self._run(pc2_model=None)
        self.assertEqual(cards, [])  # PC2 실패 → 해당 그룹만 실패 로그
        self.assertIsNone(pipe.pc2.model)
        self.assertEqual(self.fake.pc2_requests, [])


class EnvFileTests(unittest.TestCase):
    KEYS = ["PC1_BASE_URL", "PC2_BASE_URL", "PC2_MODEL", "PC1_API_KEY", "IDLE_SECONDS"]

    def setUp(self) -> None:
        self._saved = {k: os.environ.pop(k, None) for k in self.KEYS}

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

    def test_env_file_loaded_and_real_env_wins(self):
        import tempfile

        from config import Settings

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, ".env")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "# 주석\n"
                    "PC1_BASE_URL=http://10.0.0.1:8081/v1\n"
                    'PC2_BASE_URL="http://10.0.0.2:8080/v1"\n'
                    "PC2_MODEL=qwen4 # 인라인 주석\n"
                    "PC1_API_KEY=\n"
                    "IDLE_SECONDS=5\n"
                )
            os.environ["PC2_BASE_URL"] = "http://real-env:8080/v1"
            s = Settings.from_env(path)

        self.assertEqual(s.pc1_base_url, "http://10.0.0.1:8081/v1")
        self.assertEqual(s.pc2_base_url, "http://real-env:8080/v1")  # 실제 환경변수 우선
        self.assertEqual(s.pc2_model, "qwen4")
        self.assertIsNone(s.pc1_api_key)  # 빈 값은 기본값(None)
        self.assertEqual(s.idle_seconds, 5.0)


class BatcherTests(unittest.IsolatedAsyncioTestCase):
    async def test_idle_timer_flushes_once(self):
        q: asyncio.Queue = asyncio.Queue()
        b = Batcher(q, idle_seconds=0.05, max_messages=50, max_seconds=10)
        b.add(msg(1, "a", "x"))
        await asyncio.sleep(0.03)
        b.add(msg(2, "a", "y"))  # 타이머 재시작
        await asyncio.sleep(0.03)
        self.assertTrue(q.empty())
        batch = await asyncio.wait_for(q.get(), 1)
        self.assertEqual([m.id for m in batch], ["m1", "m2"])

    async def test_max_messages_flushes_immediately(self):
        q: asyncio.Queue = asyncio.Queue()
        b = Batcher(q, idle_seconds=10, max_messages=2, max_seconds=100)
        b.add(msg(1, "a", "x"))
        b.add(msg(2, "a", "y"))
        self.assertEqual([m.id for m in q.get_nowait()], ["m1", "m2"])
        self.assertEqual(b.pending, 0)

    async def test_max_seconds_caps_wait(self):
        q: asyncio.Queue = asyncio.Queue()
        b = Batcher(q, idle_seconds=10, max_messages=50, max_seconds=0.05)
        b.add(msg(1, "a", "x"))
        batch = await asyncio.wait_for(q.get(), 1)
        self.assertEqual(len(batch), 1)

    async def test_flush_now(self):
        q: asyncio.Queue = asyncio.Queue()
        b = Batcher(q, idle_seconds=10)
        b.flush_now()
        self.assertTrue(q.empty())
        b.add(msg(1, "a", "x"))
        b.flush_now()
        self.assertEqual(len(q.get_nowait()), 1)


if __name__ == "__main__":
    unittest.main()
