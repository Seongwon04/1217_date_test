"""실시간 모드 테스트(서버 없음, httpx.MockTransport).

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

from config import KST  # noqa: E402
from llm import LLMClient  # noqa: E402
from pipeline import ACTION_CREATE, ACTION_UPDATE  # noqa: E402
from realtime import RealtimePipeline  # noqa: E402
from schemas import ChatMessage  # noqa: E402

NOW = datetime(2026, 12, 17, 10, 0, 0, tzinfo=KST)
FINALIZE = 0.15


def completion(obj: dict) -> httpx.Response:
    content = json.dumps(obj, ensure_ascii=False)
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def event(**kw) -> dict:
    base = {"is_event": True, "title": None, "date": None, "start_time": None,
            "end_time": None, "location": None, "raw_time_text": None}
    base.update(kw)
    return base


class FakeServers:
    """PC1/PC2 를 메시지 내용으로 흉내 낸다.

    pc1_rules: 판단 대상 메시지 text → 같은 그룹에 넣을 context 메시지 text 목록.
               (규칙에 없으면 잡담)
    pc2_fn: 그룹 메시지 text 목록 → 추출 결과 dict
    """

    def __init__(self, pc1_rules: dict[str, list[str]], pc2_fn, pc2_delay: float = 0.0):
        self.pc1_rules = pc1_rules
        self.pc2_fn = pc2_fn
        self.pc2_delay = pc2_delay
        self.pc1_inputs: list[dict] = []
        self.pc2_inputs: list[list[str]] = []

    async def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        payload = json.loads(body["messages"][1]["content"])
        if request.url.host == "pc1.test":
            self.pc1_inputs.append(payload)
            target = payload["messages"][0]
            if target["text"] not in self.pc1_rules:
                return completion({"has_event": False, "groups": []})
            by_text = {m["text"]: m["id"] for m in payload["context"]}
            ids = [by_text[t] for t in self.pc1_rules[target["text"]] if t in by_text]
            return completion({"has_event": True, "groups": [
                {"label": "schedule", "message_ids": ids + [target["id"]], "evidence": target["text"]}]})
        texts = [m["text"] for m in payload["messages"]]
        self.pc2_inputs.append(texts)
        if self.pc2_delay:
            await asyncio.sleep(self.pc2_delay)
        return completion(self.pc2_fn(texts))


class RealtimeTests(unittest.IsolatedAsyncioTestCase):
    def make(self, fake: FakeServers, **kw) -> RealtimePipeline:
        transport = httpx.MockTransport(fake.handler)
        self.pc1 = LLMClient("http://pc1.test/v1", "m", name="PC1", backoff=0, transport=transport)
        self.pc2 = LLMClient("http://pc2.test/v1", "m", name="PC2", backoff=0, transport=transport)
        self.cards: list[dict] = []
        opts = dict(context_size=5, finalize_seconds=FINALIZE, now_fn=lambda: NOW)
        opts.update(kw)
        rt = RealtimePipeline(self.pc1, self.pc2, self.cards.append, **opts)
        rt.start()
        self._n = 0
        return rt

    async def asyncTearDown(self) -> None:
        await self.pc1.aclose()
        await self.pc2.aclose()

    def send(self, rt: RealtimePipeline, text: str, sender: str = "민수") -> str:
        self._n += 1
        mid = f"m{self._n}"
        rt.submit(ChatMessage(id=mid, sender=sender, ts=NOW.isoformat(), text=text))
        return mid

    async def settle(self, rt: RealtimePipeline) -> None:
        """입력 처리 + PC2 + 확정 타이머까지 끝날 때까지 기다린다."""
        await rt.wait_idle()
        await asyncio.sleep(FINALIZE * 2)
        await rt.wait_idle()

    @staticmethod
    def meeting(texts: list[str]) -> dict:
        joined = " ".join(texts)
        if "취소" in joined.split("회의")[-1]:
            return event(is_event=False)
        start = "15:00" if "3시로" in joined else ("14:00" if "2시" in joined else None)
        loc = "3층 회의실" if "3층" in joined else None
        return event(title="정기회의", date="2026-12-20", start_time=start, location=loc,
                     raw_time_text="20일")

    # ------------------------------------------------------------------

    async def test_chitchat_no_pc2_no_card(self):
        fake = FakeServers({}, self.meeting)
        rt = self.make(fake)
        self.send(rt, "점심 뭐 먹지")
        self.send(rt, "김치찌개 어때요")
        await self.settle(rt)
        self.assertEqual(len(fake.pc1_inputs), 2)  # 메시지마다 PC1
        self.assertEqual(fake.pc2_inputs, [])
        self.assertEqual(self.cards, [])

    async def test_draft_then_revision_then_final(self):
        rules = {"20일에 정기회의 하죠": [], "네 오후 2시요, 3층 회의실": ["20일에 정기회의 하죠"]}
        fake = FakeServers(rules, self.meeting)
        rt = self.make(fake)
        self.send(rt, "20일에 정기회의 하죠")
        await rt.wait_idle()
        self.send(rt, "네 오후 2시요, 3층 회의실")
        await self.settle(rt)

        statuses = [(c["status"], c["revision"]) for c in self.cards]
        self.assertEqual(statuses, [("draft", 1), ("draft", 2), ("pending_approval", 3)])
        self.assertEqual(len({c["card_id"] for c in self.cards}), 1)  # 같은 카드
        first, final = self.cards[0], self.cards[-1]
        self.assertTrue(first["event"]["all_day"])
        self.assertEqual(first["buttons"], ["edit", "dismiss"])  # 초안은 승인 불가
        self.assertEqual(final["event"]["start"], "2026-12-20T14:00:00+09:00")
        self.assertEqual(final["event"]["location"], "3층 회의실")
        self.assertEqual(final["action"], ACTION_CREATE)
        self.assertEqual(final["source"]["message_ids"], ["m1", "m2"])
        self.assertEqual(final["buttons"], ["approve", "edit", "dismiss"])
        self.assertEqual(final["schema_version"], "1.1")
        self.assertEqual(
            final["card_text"],
            "해당 대화에서 일정을 추출했습니다. [12월 20일(일) 14:00 정기회의] 구글 캘린더에 추가하시겠습니까?",
        )

    async def test_source_ids_match_messages_sent_to_pc2(self):
        rules = {"20일에 정기회의 하죠": [], "네 오후 2시요, 3층 회의실": ["20일에 정기회의 하죠"]}
        fake = FakeServers(rules, self.meeting, pc2_delay=0.1)
        rt = self.make(fake)
        self.send(rt, "20일에 정기회의 하죠")
        while not fake.pc2_inputs:  # 첫 PC2 호출이 시작될 때까지
            await asyncio.sleep(0.005)
        self.send(rt, "네 오후 2시요, 3층 회의실")  # 첫 PC2 가 도는 동안 스레드에 합류
        await self.settle(rt)
        self.assertEqual(fake.pc2_inputs[0], ["20일에 정기회의 하죠"])
        self.assertEqual(self.cards[0]["source"]["message_ids"], ["m1"])
        self.assertEqual(self.cards[-1]["source"]["message_ids"], ["m1", "m2"])

    async def test_unchanged_result_does_not_reemit(self):
        rules = {"20일 2시 정기회의": [], "좋아요": ["20일 2시 정기회의"]}
        fake = FakeServers(rules, self.meeting)
        rt = self.make(fake)
        self.send(rt, "20일 2시 정기회의")
        await rt.wait_idle()
        self.send(rt, "좋아요")
        await self.settle(rt)
        self.assertEqual([c["status"] for c in self.cards], ["draft", "pending_approval"])
        self.assertEqual(len(fake.pc2_inputs), 2)

    async def test_pc2_calls_are_coalesced_while_busy(self):
        texts = ["20일 정기회의", "2시 어때요", "좋아요", "3층에서 해요"]
        rules = {t: texts[:i] for i, t in enumerate(texts)}
        fake = FakeServers(rules, self.meeting, pc2_delay=0.1)
        rt = self.make(fake, finalize_seconds=0.05)
        for t in texts:
            self.send(rt, t)
        await self.settle(rt)
        self.assertLess(len(fake.pc2_inputs), len(texts))  # 밀린 요청은 합쳐짐
        self.assertEqual(fake.pc2_inputs[-1], texts)  # 마지막 호출은 최신 전체
        final = self.cards[-1]
        self.assertEqual(final["status"], "pending_approval")
        self.assertEqual(final["event"]["start"], "2026-12-20T14:00:00+09:00")
        self.assertEqual(final["event"]["location"], "3층 회의실")

    async def test_finalize_waits_for_quiet_period(self):
        rules = {"20일 2시 정기회의": [], "좋아요": ["20일 2시 정기회의"]}
        fake = FakeServers(rules, self.meeting)
        rt = self.make(fake, finalize_seconds=0.3)
        self.send(rt, "20일 2시 정기회의")
        await rt.wait_idle()
        await asyncio.sleep(0.2)
        self.send(rt, "좋아요")  # 타이머 재시작
        await rt.wait_idle()
        await asyncio.sleep(0.2)
        self.assertEqual([c["status"] for c in self.cards], ["draft"])  # 아직 확정 전
        await asyncio.sleep(0.25)
        self.assertEqual([c["status"] for c in self.cards], ["draft", "pending_approval"])

    async def test_change_after_final_makes_update_card(self):
        rules = {"20일 2시 정기회의": [], "정기회의 3시로 미뤄요": ["20일 2시 정기회의"]}
        fake = FakeServers(rules, self.meeting)
        rt = self.make(fake)
        self.send(rt, "20일 2시 정기회의")
        await self.settle(rt)
        original = self.cards[-1]
        self.assertEqual(original["status"], "pending_approval")

        self.send(rt, "정기회의 3시로 미뤄요")
        await self.settle(rt)
        update = self.cards[-1]
        self.assertEqual(update["status"], "pending_approval")
        self.assertEqual(update["action"], ACTION_UPDATE)
        self.assertEqual(update["replaces_card_id"], original["card_id"])
        self.assertNotEqual(update["card_id"], original["card_id"])
        self.assertEqual(update["event"]["start"], "2026-12-20T15:00:00+09:00")
        self.assertTrue(update["card_text"].endswith("기존 일정을 이 내용으로 변경하시겠습니까?"))

    async def test_draft_withdrawn_when_cancelled(self):
        rules = {"20일 2시 정기회의": [], "아 회의 취소래요": ["20일 2시 정기회의"]}
        fake = FakeServers(rules, self.meeting)
        rt = self.make(fake, finalize_seconds=1.0)
        self.send(rt, "20일 2시 정기회의")
        await rt.wait_idle()
        self.send(rt, "아 회의 취소래요")
        await rt.wait_idle()
        self.assertEqual([c["status"] for c in self.cards], ["draft", "withdrawn"])
        self.assertEqual(self.cards[-1]["buttons"], [])
        await rt.close()
        self.assertEqual(len(self.cards), 2)  # 철회된 초안은 확정하지 않음

    async def test_thread_messages_kept_in_context_beyond_recent_window(self):
        rules = {"20일 2시 정기회의": [], "정기회의 3시로 미뤄요": ["20일 2시 정기회의"]}
        fake = FakeServers(rules, self.meeting)
        rt = self.make(fake, context_size=2)
        self.send(rt, "20일 2시 정기회의")
        for i in range(4):
            self.send(rt, f"잡담 {i}")
        self.send(rt, "정기회의 3시로 미뤄요")
        await self.settle(rt)
        last_ctx = [m["text"] for m in fake.pc1_inputs[-1]["context"]]
        self.assertIn("20일 2시 정기회의", last_ctx)  # 최근 2개 밖이지만 스레드라서 포함
        self.assertEqual(fake.pc2_inputs[-1], ["20일 2시 정기회의", "정기회의 3시로 미뤄요"])

    async def test_same_event_in_new_thread_is_merged_not_duplicated(self):
        rules = {"20일 2시 정기회의": [], "20일 2시 정기회의 잊지 마세요": []}  # PC1 이 연결 못 함
        fake = FakeServers(rules, self.meeting)
        rt = self.make(fake)
        self.send(rt, "20일 2시 정기회의")
        await self.settle(rt)
        self.send(rt, "20일 2시 정기회의 잊지 마세요")
        await self.settle(rt)
        self.assertEqual([c["status"] for c in self.cards], ["draft", "pending_approval"])
        self.assertEqual(len(rt.threads), 1)

    async def test_close_finalizes_pending_drafts(self):
        fake = FakeServers({"20일 2시 정기회의": []}, self.meeting)
        rt = self.make(fake, finalize_seconds=60)
        self.send(rt, "20일 2시 정기회의")
        await rt.close()
        self.assertEqual([c["status"] for c in self.cards], ["draft", "pending_approval"])

    async def test_flush_now_finalizes_immediately(self):
        fake = FakeServers({"20일 2시 정기회의": []}, self.meeting)
        rt = self.make(fake, finalize_seconds=60)
        self.send(rt, "20일 2시 정기회의")
        await rt.wait_idle()
        rt.flush_now()
        self.assertEqual(self.cards[-1]["status"], "pending_approval")

    async def test_missing_date_final_status_needs_info(self):
        fake = FakeServers({"정기회의 언제 해요": []}, lambda texts: event(title="정기회의"))
        rt = self.make(fake)
        self.send(rt, "정기회의 언제 해요")
        await self.settle(rt)
        self.assertEqual([c["status"] for c in self.cards], ["draft", "needs_info"])
        self.assertIn("date", self.cards[-1]["missing_fields"])

    async def test_pc1_error_does_not_stop_pipeline(self):
        calls = {"n": 0}
        fake = FakeServers({"20일 2시 정기회의": []}, self.meeting)
        inner = fake.handler

        async def flaky(request):
            if request.url.host == "pc1.test":
                calls["n"] += 1
                if calls["n"] <= 3:  # 첫 메시지: 1회 + 재시도 2회 모두 실패
                    return httpx.Response(500, text="down")
            return await inner(request)

        fake.handler = flaky
        rt = self.make(fake)
        self.send(rt, "첫 메시지")
        self.send(rt, "20일 2시 정기회의")
        await self.settle(rt)
        self.assertEqual(self.cards[-1]["status"], "pending_approval")


if __name__ == "__main__":
    unittest.main()
