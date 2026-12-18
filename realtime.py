"""실시간 모드: 메시지마다 PC1 분류 → 일정 스레드 → PC2 추출 → 초안 카드 갱신 → 확정.

흐름
- 메시지가 들어올 때마다 PC1 에 바로 보낸다(대기열 하나, 순서대로).
  context 는 최근 메시지 CONTEXT_SIZE 개 + 열려 있는 일정 스레드의 메시지다.
- PC1 이 일정이라고 한 그룹은 메시지 ID 가 겹치는 스레드에 붙이고, 없으면 새 스레드를 연다.
- PC2 는 스레드별로 별도 태스크에서 돈다(PC1 을 막지 않음). PC2 가 도는 동안 메시지가 더
  붙으면 끝난 뒤 최신 상태로 한 번만 다시 부른다.
- 첫 추출 결과가 나오면 status="draft" 카드를 출력하고, 내용이 바뀔 때마다 같은 card_id 로
  revision 을 올려 다시 출력한다.
- 스레드에 FINALIZE_SECONDS 동안 새 메시지가 없고 PC2 도 끝났으면 확정한다
  (status="pending_approval", 날짜가 없으면 "needs_info").
- 확정된 카드의 내용이 나중에 바뀌면 update_event 카드(새 card_id, replaces_card_id)를
  초안부터 다시 시작한다.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from config import KST
from llm import LLMClient
from pipeline import (
    ACTION_CREATE,
    ACTION_UPDATE,
    CardRegistry,
    DraftEvent,
    date_label,
    make_card_text,
    normalize_extract,
    run_classify,
    run_extract,
    run_verify_action,
    title_key,
)
from schemas import ChatMessage, ExtractResult, Group
from translator import Translator

log = logging.getLogger("realtime")

# 묶음 모드(1.0) 카드에 revision, updated_at 이 추가되고 status 에 draft/withdrawn 이 생겼다.
SCHEMA_VERSION = "1.1"
STATUS_DRAFT = "draft"
STATUS_WITHDRAWN = "withdrawn"
BUTTONS_FINAL = ["approve", "edit", "dismiss"]
BUTTONS_DRAFT = ["edit", "dismiss"]


def draft_card_text(d: DraftEvent) -> str:
    if d.date is None:
        return f"일정을 정리하는 중입니다. [{d.title}] 아직 날짜가 없습니다."
    when = date_label(d.date)
    if not d.event["all_day"] and d.start_time is not None:
        when = f"{when} {d.start_time:%H:%M}"
    return f"일정을 정리하는 중입니다. [{when} {d.title}] 대화가 끝나면 확정됩니다."


@dataclass
class Thread:
    tid: int
    messages: dict[str, ChatMessage] = field(default_factory=dict)
    evidence: str = ""
    last_activity: float = 0.0

    # 현재 카드
    card_id: str | None = None
    created_at: str | None = None
    revision: int = 0
    action: str = ACTION_CREATE
    replaces_card_id: str | None = None
    draft: DraftEvent | None = None
    raw_time_text: str | None = None
    source_ids: list[str] = field(default_factory=list)  # 카드 내용을 만든 PC2 입력 메시지
    key: tuple | None = None
    signature: tuple | None = None
    final: bool = False  # 현재 카드가 확정됐는지

    # 비동기 상태
    pc2_task: asyncio.Task | None = None
    dirty: bool = False
    finalize_task: asyncio.Task | None = None
    finalize_due: bool = False

    @property
    def pc2_busy(self) -> bool:
        return self.pc2_task is not None and not self.pc2_task.done()


class RealtimePipeline:
    def __init__(
        self,
        pc1: LLMClient,
        pc2: LLMClient,
        emit: Callable[[dict], None],
        *,
        context_size: int = 5,
        finalize_seconds: float = 5.0,
        thread_ttl: float = 600.0,
        thread_context_max: int = 10,
        now_fn: Callable[[], datetime] = lambda: datetime.now(KST),
        clock: Callable[[], float] = time.monotonic,
        verbose: bool = False,
        notify: Callable[[str, str], None] | None = None,
        translator: Translator | None = None,
        on_translation: Callable[[str, str, str], None] | None = None,
    ):
        self.pc1 = pc1
        self.pc2 = pc2
        self.emit = emit
        self.finalize_seconds = finalize_seconds
        self.thread_ttl = thread_ttl
        self.thread_context_max = thread_context_max
        self.now_fn = now_fn
        self.clock = clock
        self.verbose = verbose
        # (message_id, status) 알림. status: translating / classifying / chat / schedule / error
        self.notify = notify
        self.translator = translator
        self.on_translation = on_translation

        self.registry = CardRegistry()
        self.threads: list[Thread] = []
        self._recent: deque[ChatMessage] = deque(maxlen=max(context_size, 0))
        self._order: dict[str, int] = {}
        self._queue: asyncio.Queue = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._pc2_lock = asyncio.Lock()  # PC2 는 한 번에 한 요청만
        self._verify_tasks: set[asyncio.Task] = set()
        self._next_tid = 0
        self._card_counter = 0

    # ================================================================ 외부 API

    def start(self) -> None:
        self._worker = asyncio.get_running_loop().create_task(self._pc1_loop())

    def submit(self, msg: ChatMessage) -> None:
        self._order.setdefault(msg.id, len(self._order))
        self._queue.put_nowait(msg)

    def flush_now(self) -> None:
        """대기 시간과 관계없이 초안 카드를 지금 확정한다(PC2 가 돌고 있으면 끝난 뒤)."""
        for t in self.threads:
            self._cancel_finalize_timer(t)
            if t.pc2_busy:
                t.finalize_due = True
            else:
                self._finalize(t)

    async def close(self) -> None:
        """남은 메시지를 모두 처리하고, 초안을 확정한 뒤 끝낸다."""
        if self._worker is not None:
            await self._queue.put(None)
            await self._worker
        while True:
            tasks = [t.pc2_task for t in self.threads if t.pc2_busy] + list(self._verify_tasks)
            if not tasks:
                break
            await asyncio.gather(*tasks, return_exceptions=True)
        self.flush_now()

    async def wait_idle(self) -> None:
        """(테스트용) 입력 대기열과 PC2 태스크가 모두 끝날 때까지 기다린다."""
        await self._queue.join()
        while True:
            tasks = [t.pc2_task for t in self.threads if t.pc2_busy] + list(self._verify_tasks)
            if not tasks:
                return
            await asyncio.gather(*tasks, return_exceptions=True)

    # ================================================================ PC1 단계

    async def _pc1_loop(self) -> None:
        while True:
            msg = await self._queue.get()
            try:
                if msg is None:
                    return
                await self._handle_message(msg)
            except Exception as e:  # noqa: BLE001 - 메시지 하나 실패로 멈추지 않는다
                log.error("메시지 처리 실패 [%s]: %s", getattr(msg, "id", "?"), e)
                self._notify(getattr(msg, "id", ""), "error")
            finally:
                self._queue.task_done()

    def _context_for(self, msg: ChatMessage) -> list[ChatMessage]:
        """최근 메시지 + 열린 스레드의 메시지(스레드당 최근 N개). 시간순."""
        picked: dict[str, ChatMessage] = {m.id: m for m in self._recent}
        for t in self.threads:
            for m in self._sorted(t.messages.values())[-self.thread_context_max :]:
                picked.setdefault(m.id, m)
        picked.pop(msg.id, None)
        return self._sorted(picked.values())

    def _sorted(self, msgs) -> list[ChatMessage]:
        return sorted(msgs, key=lambda m: self._order.get(m.id, 0))

    async def _handle_message(self, msg: ChatMessage) -> None:
        self._close_stale_threads()
        work_msg = msg
        if self.translator is not None:
            self._notify(msg.id, "translating")
            target = self.translator.target_lang
            translated = await self.translator.translate(msg.text, target)
            if self.on_translation is not None:
                self.on_translation(msg.id, translated, target)
            # MLPC1Client/PC2 는 한국어 기준이므로 타겟이 한국어일 때 번역문을 파이프라인 입력으로 쓴다.
            pipeline_text = translated if target == "ko" else msg.text
            work_msg = msg.model_copy(
                update={
                    "original_text": msg.text,
                    "translated_text": translated,
                    "target_lang": target,
                    "text": pipeline_text,
                }
            )

        context = self._context_for(work_msg)
        self._notify(work_msg.id, "classifying")
        if self.verbose:
            log.info("PC1 입력: %s %s: %s (context %d개: %s)", work_msg.id, work_msg.sender, work_msg.text,
                     len(context), ", ".join(m.id for m in context))
        try:
            groups = await run_classify(self.pc1, context, [work_msg], self._now_iso(), self.verbose)
        finally:
            self._recent.append(work_msg)

        if not groups:
            lbl = self.pc1.get_label(work_msg.id) if hasattr(self.pc1, "get_label") else None
            status = lbl if lbl and lbl != "schedule" else "chat"
            log.info("%s: %s", status, work_msg.id)
            self._notify(work_msg.id, status)
            if status in ("task", "decision", "issue"):
                self._request_verify_action(context, work_msg, status)
            return
        self._notify(work_msg.id, "schedule")

        by_id = {m.id: m for m in context + [work_msg]}
        for g in groups:
            t = self._assign(g, by_id)
            log.info("일정 메시지 %s → 스레드 #%d (메시지 %s)", work_msg.id, t.tid,
                     ", ".join(m.id for m in self._sorted(t.messages.values())))
            self._touch(t)
            self._request_extract(t)

    def _assign(self, group: Group, by_id: dict[str, ChatMessage]) -> Thread:
        ids = set(group.message_ids)
        candidates = [t for t in self.threads if ids & t.messages.keys()]
        if candidates:
            t = max(candidates, key=lambda x: x.last_activity)
        else:
            self._next_tid += 1
            t = Thread(tid=self._next_tid)
            self.threads.append(t)
        for i in group.message_ids:
            t.messages[i] = by_id[i]
        if group.evidence:
            t.evidence = group.evidence
        return t

    def _close_stale_threads(self) -> None:
        now = self.clock()
        keep = []
        for t in self.threads:
            idle = now - t.last_activity
            if idle >= self.thread_ttl and not t.pc2_busy and (t.final or t.card_id is None):
                log.info("스레드 #%d 닫음(%.0f초 동안 활동 없음)", t.tid, idle)
                continue
            keep.append(t)
        self.threads = keep

    # ================================================================ 확정 타이머

    def _touch(self, t: Thread) -> None:
        t.last_activity = self.clock()
        self._cancel_finalize_timer(t)
        t.finalize_due = False
        t.finalize_task = asyncio.get_running_loop().create_task(self._finalize_later(t))

    def _cancel_finalize_timer(self, t: Thread) -> None:
        task, t.finalize_task = t.finalize_task, None
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    async def _finalize_later(self, t: Thread) -> None:
        await asyncio.sleep(self.finalize_seconds)
        t.finalize_task = None
        if t.pc2_busy:
            t.finalize_due = True  # PC2 가 끝나면 확정
        else:
            self._finalize(t)

    def _finalize(self, t: Thread) -> None:
        t.finalize_due = False
        if t.card_id is None or t.final or t.draft is None:
            return
        t.final = True
        t.revision += 1
        self._emit(t, t.draft.status)
        log.info("확정: %s (스레드 #%d)", t.card_id, t.tid)

    # ================================================================ PC2 단계

    def _request_extract(self, t: Thread) -> None:
        t.dirty = True
        if not t.pc2_busy:
            t.pc2_task = asyncio.get_running_loop().create_task(self._extract_loop(t))

    def _request_verify_action(
        self, context: list[ChatMessage], msg: ChatMessage, candidate_label: str
    ) -> None:
        """PC1이 task/decision/issue로 감지한 메시지를 PC2로 2차 검증하고 오탐이면 UI를 잡담으로 정정한다."""
        task = asyncio.get_running_loop().create_task(
            self._verify_action_task(list(context), msg, candidate_label)
        )
        self._verify_tasks.add(task)
        task.add_done_callback(self._verify_tasks.discard)

    async def _verify_action_task(
        self, context: list[ChatMessage], msg: ChatMessage, candidate_label: str
    ) -> None:
        try:
            async with self._pc2_lock:
                res = await run_verify_action(self.pc2, context, msg, candidate_label, self.verbose)
        except Exception as e:  # noqa: BLE001
            log.error("PC2 2차 검증 실패 [%s]: %s", msg.id, e)
            return
        final_status = res.label if res.is_valid else "chat"
        if final_status != candidate_label:
            log.info("PC2 2차 정정 [%s]: %s -> %s (%s)", msg.id, candidate_label, final_status, res.reason)
            self._notify(msg.id, final_status)

    async def _extract_loop(self, t: Thread) -> None:
        while t.dirty:
            t.dirty = False
            msgs = self._sorted(t.messages.values())
            try:
                async with self._pc2_lock:
                    if t.dirty:  # 기다리는 동안 메시지가 더 붙었으면 최신 상태로
                        t.dirty = False
                        msgs = self._sorted(t.messages.values())
                    ex = await run_extract(self.pc2, msgs, self._now_iso(), self.verbose)
            except Exception as e:  # noqa: BLE001 - 스레드 하나 실패로 멈추지 않는다
                log.error("PC2 추출 실패 (스레드 #%d): %s", t.tid, e)
                continue
            try:
                self._apply(t, ex, [m.id for m in msgs])
            except Exception as e:  # noqa: BLE001
                log.exception("카드 갱신 실패 (스레드 #%d): %s", t.tid, e)
        if t.finalize_due:
            self._finalize(t)

    def _apply(self, t: Thread, ex: ExtractResult, sent_ids: list[str]) -> None:
        if t not in self.threads:  # 다른 스레드에 합쳐진 뒤 도착한 결과
            return
        ids = set(t.messages)
        # 카드의 source.message_ids 는 이번 PC2 호출에 실제로 보낸 메시지 기준
        t.source_ids = list(sent_ids)

        if not ex.is_event:
            self._handle_not_event(t)
            return

        draft = normalize_extract(ex, self.now_fn().date())
        key = (draft.date.isoformat() if draft.date else None, title_key(draft.title))
        ev = draft.event
        signature = (ev["start"], ev["end"], ev["all_day"], ev["location"])
        unchanged = (key, signature) == (t.key, t.signature)

        if t.card_id is not None and not t.final:
            # 초안 수정
            if unchanged:
                self.registry.revise(t.card_id, key, ids, signature)
                return
            self._set_content(t, draft, ex, key, signature)
            self.registry.revise(t.card_id, key, ids, signature)
            t.revision += 1
            self._emit(t, STATUS_DRAFT)
            return

        if t.card_id is not None and t.final:
            # 확정 후 변경 → update_event 초안
            if unchanged:
                self.registry.revise(t.card_id, key, ids, signature)
                return
            prev = t.card_id
            self._new_card(t, ACTION_UPDATE, prev)
            self._set_content(t, draft, ex, key, signature)
            self.registry.commit(t.card_id, key, ids, signature, replaces=self.registry.find(prev))
            self._emit(t, STATUS_DRAFT)
            return

        # 스레드에 아직 카드가 없음 → 다른 카드와 같은 일정인지 확인
        decision, rec = self.registry.decide(key, ids, signature)
        if rec is not None:
            owner = self._owner_of(rec.card_id)
            if owner is not None and owner is not t:
                log.info("스레드 #%d 를 같은 일정의 스레드 #%d 에 합침", t.tid, owner.tid)
                self._merge_into(t, owner)
                self._request_extract(owner)  # 합친 메시지 전체로 다시 추출
                return
            if decision == "duplicate":
                # 이미 닫힌 스레드의 확정 카드와 같음 → 출력하지 않고 그 카드를 이어받는다
                self.registry.merge_ids(rec, ids)
                t.card_id, t.key, t.signature, t.final = rec.card_id, key, signature, True
                log.info("중복 일정이라 출력하지 않음: %s (기존 %s)", key, rec.card_id)
                return
            # 닫힌 스레드의 카드를 변경
            self._new_card(t, ACTION_UPDATE, rec.card_id)
            self._set_content(t, draft, ex, key, signature)
            self.registry.commit(t.card_id, key, ids, signature, replaces=rec)
            self._emit(t, STATUS_DRAFT)
            return

        self._new_card(t, ACTION_CREATE, None)
        self._set_content(t, draft, ex, key, signature)
        self.registry.commit(t.card_id, key, ids, signature)
        self._emit(t, STATUS_DRAFT)

    def _handle_not_event(self, t: Thread) -> None:
        if t.card_id is not None and not t.final and t.draft is not None:
            t.revision += 1
            self._emit(t, STATUS_WITHDRAWN)
            log.info("초안 철회: %s (일정 아님/취소)", t.card_id)
            self.registry.remove(t.card_id)
            replaced = t.replaces_card_id
            t.card_id = t.created_at = t.draft = t.key = t.signature = None
            t.replaces_card_id = None
            t.revision = 0
            t.final = False
            # update 초안이었다면 원래 확정 카드로 되돌린다
            rec = self.registry.find(replaced) if replaced else None
            if rec is not None:
                t.card_id, t.key, t.signature, t.final = rec.card_id, rec.key, rec.signature, True
            return
        if t.card_id is not None and t.final:
            log.warning("확정된 일정 %s 이 취소/미확정으로 보입니다(카드 변경 없음, 직접 확인 필요)",
                        t.card_id)
            return
        log.info("일정 아님(is_event=false): 스레드 #%d → UI 잡담 정정", t.tid)
        for mid in list(t.messages):
            self._notify(mid, "chat")

    # ================================================================ 카드

    def _new_card(self, t: Thread, action: str, replaces: str | None) -> None:
        now = self.now_fn()
        self._card_counter += 1
        t.card_id = f"card_{now:%Y%m%d_%H%M%S}_{self._card_counter:02d}"
        t.created_at = now.isoformat(timespec="seconds")
        t.revision = 1
        t.action = action
        t.replaces_card_id = replaces
        t.final = False

    @staticmethod
    def _set_content(t: Thread, draft: DraftEvent, ex: ExtractResult, key, signature) -> None:
        t.draft = draft
        t.raw_time_text = ex.raw_time_text
        t.key, t.signature = key, signature

    def _owner_of(self, card_id: str) -> Thread | None:
        for t in self.threads:
            if t.card_id == card_id:
                return t
        return None

    def _merge_into(self, src: Thread, dst: Thread) -> None:
        dst.messages.update(src.messages)
        if src.evidence:
            dst.evidence = src.evidence
        self._cancel_finalize_timer(src)
        self.threads = [x for x in self.threads if x is not src]
        self._touch(dst)

    def render(self, t: Thread, status: str) -> dict:
        assert t.draft is not None and t.card_id is not None
        d = t.draft
        is_update = t.action == ACTION_UPDATE
        if status == STATUS_DRAFT:
            text, buttons = draft_card_text(d), list(BUTTONS_DRAFT)
        elif status == STATUS_WITHDRAWN:
            text, buttons = f"일정이 아니거나 취소되어 초안을 철회합니다. [{d.title}]", []
        else:
            text = make_card_text(d.title, d.date, d.start_time, d.event["all_day"], is_update)
            buttons = list(BUTTONS_FINAL)
        return {
            "schema_version": SCHEMA_VERSION,
            "card_id": t.card_id,
            "revision": t.revision,
            "created_at": t.created_at,
            "updated_at": self._now_iso(),
            "status": status,
            "action": t.action,
            "replaces_card_id": t.replaces_card_id,
            "event": dict(d.event),
            "missing_fields": list(d.missing_fields),
            "warnings": list(d.warnings),
            "source": {
                "message_ids": list(t.source_ids),
                "evidence": t.evidence,
                "raw_time_text": t.raw_time_text,
            },
            "card_text": text,
            "buttons": buttons,
        }

    def _emit(self, t: Thread, status: str) -> None:
        card = self.render(t, status)
        try:
            self.emit(card)
        except Exception as e:  # noqa: BLE001
            log.error("카드 출력 실패: %s", e)

    def _notify(self, message_id: str, status: str) -> None:
        if self.notify is None or not message_id:
            return
        try:
            self.notify(message_id, status)
        except Exception as e:  # noqa: BLE001
            log.debug("상태 알림 실패: %s", e)

    def _now_iso(self) -> str:
        return self.now_fn().isoformat(timespec="seconds")
