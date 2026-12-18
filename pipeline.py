"""PC1 분류 → PC2 추출 → 승인카드 조립."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Callable

from config import KST, TIMEZONE_NAME
from llm import LLMClient
from prompts import PC1_SYSTEM_PROMPT, PC2_SYSTEM_PROMPT, PC2_VERIFY_ACTION_PROMPT
from schemas import (
    EXTRACT_SCHEMA,
    VERIFY_ACTION_SCHEMA,
    ChatMessage,
    ClassifyResult,
    ExtractResult,
    Group,
    VerifyActionResult,
    classify_schema,
)

__all__ = [
    "CardRegistry", "DraftEvent", "Pipeline", "filter_groups", "make_card_text",
    "normalize_extract", "run_classify", "run_extract", "run_worker",
]

log = logging.getLogger("pipeline")

SCHEMA_VERSION = "1.0"
WEEKDAYS = "월화수목금토일"
DEFAULT_TITLE = "일정"
ACTION_CREATE = "google_calendar.create_event"
ACTION_UPDATE = "google_calendar.update_event"


# ====================================================================== 중복/변경 기록


@dataclass
class CardRecord:
    card_id: str
    key: tuple[str | None, str]
    message_ids: set[str]
    signature: tuple
    created_seq: int = 0


@dataclass
class CardRegistry:
    """만든 카드의 (날짜, 공백 제거한 제목) 키와 메시지 ID 를 기록한다."""

    records: list[CardRecord] = field(default_factory=list)
    _seq: int = 0

    def decide(
        self, key: tuple[str | None, str], message_ids: set[str], signature: tuple
    ) -> tuple[str, CardRecord | None]:
        """("duplicate" | "update" | "create", 기존 기록) 을 돌려준다.

        - 키가 같고 내용(시작/종료/종일/장소)도 같으면 duplicate
        - 키가 같은데 내용이 다르면 update
        - 키는 다르지만 메시지 ID 가 겹치면 update
        - 그 외 create
        """
        for rec in reversed(self.records):
            if rec.key == key:
                return ("duplicate" if rec.signature == signature else "update"), rec
        for rec in reversed(self.records):
            if rec.message_ids & message_ids:
                return "update", rec
        return "create", None

    def merge_ids(self, rec: CardRecord, message_ids: set[str]) -> None:
        rec.message_ids |= message_ids

    def find(self, card_id: str) -> CardRecord | None:
        return next((r for r in self.records if r.card_id == card_id), None)

    def revise(
        self, card_id: str, key: tuple[str | None, str], message_ids: set[str], signature: tuple
    ) -> None:
        """같은 카드의 내용이 바뀌었을 때(실시간 초안 수정) 기록을 갱신한다."""
        rec = self.find(card_id)
        if rec is None:
            self.commit(card_id, key, message_ids, signature)
            return
        rec.key, rec.signature = key, signature
        rec.message_ids |= message_ids

    def remove(self, card_id: str) -> None:
        self.records = [r for r in self.records if r.card_id != card_id]

    def commit(
        self,
        card_id: str,
        key: tuple[str | None, str],
        message_ids: set[str],
        signature: tuple,
        replaces: CardRecord | None = None,
    ) -> None:
        """새 카드를 기록한다. 대체되는 카드의 기록은 지운다."""
        if replaces is not None:
            self.records = [r for r in self.records if r is not replaces]
            message_ids = message_ids | replaces.message_ids
        self._seq += 1
        self.records.append(CardRecord(card_id, key, set(message_ids), signature, self._seq))


# ====================================================================== 카드 조립 도우미


def parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def parse_time(value: str | None) -> time | None:
    if not value:
        return None
    try:
        t = time.fromisoformat(value.strip())
    except ValueError:
        return None
    return t.replace(second=0, microsecond=0, tzinfo=None)


def title_key(title: str) -> str:
    return re.sub(r"\s+", "", title)


def date_label(d: date) -> str:
    return f"{d.month}월 {d.day}일({WEEKDAYS[d.weekday()]})"


def make_card_text(
    title: str, d: date | None, start: time | None, all_day: bool, is_update: bool
) -> str:
    if d is None:
        return f"일정을 찾았지만 날짜를 확인하지 못했습니다. [{title}] 날짜를 입력해 주세요."
    when = date_label(d) if all_day or start is None else f"{date_label(d)} {start:%H:%M}"
    head = f"해당 대화에서 일정을 추출했습니다. [{when} {title}]"
    if is_update:
        return f"{head} 기존 일정을 이 내용으로 변경하시겠습니까?"
    return f"{head} 구글 캘린더에 추가하시겠습니까?"


@dataclass
class DraftEvent:
    """LLM 추출 결과를 검증/정규화한 중간 결과."""

    title: str
    date: date | None
    start_time: time | None
    status: str
    event: dict
    missing_fields: list[str]
    warnings: list[str]


def normalize_extract(ex: ExtractResult, today: date) -> DraftEvent:
    missing: list[str] = []
    warnings: list[str] = []

    title = (ex.title or "").strip()
    if not title:
        title = DEFAULT_TITLE
        missing.append("title")

    d = parse_date(ex.date)
    st = parse_time(ex.start_time)
    et = parse_time(ex.end_time)
    location = (ex.location or "").strip() or None

    status = "pending_approval"
    if d is None:
        status = "needs_info"
        missing.append("date")
        start_value = end_value = None
        all_day = st is None
    elif st is None:
        all_day = True
        # 구글 캘린더 규칙: 종일 일정의 end 는 다음 날(배타적 종료일)
        start_value = d.isoformat()
        end_value = (d + timedelta(days=1)).isoformat()
    else:
        all_day = False
        start_dt = datetime.combine(d, st, tzinfo=KST)
        if et is None:
            end_dt = start_dt + timedelta(minutes=60)
            missing.append("end_time")
        else:
            end_dt = datetime.combine(d, et, tzinfo=KST)
            if end_dt < start_dt:
                end_dt = start_dt + timedelta(minutes=60)
                missing.append("end_time")
                warnings.append("end_before_start")
        start_value = start_dt.isoformat()
        end_value = end_dt.isoformat()

    if d is not None and d < today:
        warnings.append("past_date")

    event = {
        "title": title,
        "start": start_value,
        "end": end_value,
        "all_day": all_day,
        "location": location,
        "timezone": TIMEZONE_NAME,
    }
    return DraftEvent(title, d, st, status, event, missing, warnings)


# ====================================================================== PC1/PC2 호출 (묶음·실시간 공용)


def filter_groups(
    result: ClassifyResult, known_ids: set[str], target_ids: set[str]
) -> list[Group]:
    """판단 대상(messages) ID 를 하나도 포함하지 않는 그룹은 버린다.

    has_event 는 남은 그룹이 있는지로 다시 계산한다(= 반환 목록이 비었는지).
    """
    kept: list[Group] = []
    for g in result.groups:
        ids = list(dict.fromkeys(i for i in g.message_ids if i in known_ids))
        if not target_ids.intersection(ids):
            log.info("그룹 버림(판단 대상 메시지 없음): %s", g.message_ids)
            continue
        kept.append(g.model_copy(update={"message_ids": ids}))
    if result.has_event != bool(kept):
        log.debug("has_event 재계산: %s -> %s", result.has_event, bool(kept))
    return kept


async def run_classify(
    pc1: LLMClient,
    context: list[ChatMessage],
    messages: list[ChatMessage],
    now_iso: str,
    verbose: bool = False,
) -> list[Group]:
    all_ids = [m.id for m in context + messages]
    # 로컬 경량 ML PC1 클라이언트 지원 (hasattr 덕 타이핑으로 기존 LLMClient 100% 호환)
    if hasattr(pc1, "classify"):
        import time as _time

        t0 = _time.perf_counter()
        groups = pc1.classify(context, messages)
        ms = (_time.perf_counter() - t0) * 1000.0
        if verbose:
            log.info("PC1-ML 응답 (%.2fms): %s", ms, [g.model_dump() for g in groups])
        result = ClassifyResult(has_event=bool(groups), groups=groups)
        return filter_groups(result, set(all_ids), {m.id for m in messages})

    payload = {
        "now": now_iso,
        "context": [m.model_dump() for m in context],
        "messages": [m.model_dump() for m in messages],
    }
    result, raw = await pc1.complete_json(
        PC1_SYSTEM_PROMPT, payload, "classify", classify_schema(all_ids), ClassifyResult
    )
    if verbose:
        log.info("PC1 원본 응답: %s", raw)
    return filter_groups(result, set(all_ids), {m.id for m in messages})


async def run_extract(
    pc2: LLMClient, messages: list[ChatMessage], now_iso: str, verbose: bool = False
) -> ExtractResult:
    payload = {"now": now_iso, "messages": [m.model_dump() for m in messages]}
    ex, raw = await pc2.complete_json(
        PC2_SYSTEM_PROMPT, payload, "extract_event", EXTRACT_SCHEMA, ExtractResult
    )
    if verbose:
        log.info("PC2 원본 응답: %s", raw)
    return ex


async def run_verify_action(
    pc2: LLMClient,
    context: list[ChatMessage],
    message: ChatMessage,
    candidate_label: str,
    verbose: bool = False,
) -> VerifyActionResult:
    payload = {
        "context": [m.model_dump() for m in context[-4:]],
        "message": message.model_dump(),
        "candidate_label": candidate_label,
    }
    res, raw = await pc2.complete_json(
        PC2_VERIFY_ACTION_PROMPT, payload, "verify_action", VERIFY_ACTION_SCHEMA, VerifyActionResult
    )
    if verbose:
        log.info("PC2 2차 검증 응답 [%s]: %s", message.id, raw)
    return res


# ====================================================================== 묶음 파이프라인


class Pipeline:
    def __init__(
        self,
        pc1: LLMClient,
        pc2: LLMClient,
        *,
        context_size: int = 5,
        now_fn: Callable[[], datetime] = lambda: datetime.now(KST),
        verbose: bool = False,
    ):
        self.pc1 = pc1
        self.pc2 = pc2
        self.context_size = context_size
        self.now_fn = now_fn
        self.verbose = verbose
        self.context: list[ChatMessage] = []
        self.registry = CardRegistry()
        self._card_counter = 0

    # ------------------------------------------------------------------ 묶음

    async def process_batch(self, messages: list[ChatMessage]) -> list[dict]:
        """묶음 하나를 처리해 출력할 카드 목록을 돌려준다.

        PC1 오류는 그대로 올린다(호출하는 쪽에서 묶음 실패로 기록).
        PC2 오류는 해당 그룹만 실패로 기록하고 나머지 그룹은 계속 처리한다.
        """
        if not messages:
            return []
        context = list(self.context)
        # 성공/실패와 관계없이 다음 묶음의 context 를 갱신한다(순서 보장).
        self.context = messages[-self.context_size :] if self.context_size > 0 else []

        if self.verbose:
            lines = [f"  [ctx] {m.id} {m.sender}: {m.text}" for m in context]
            lines += [f"  {m.id} {m.sender}: {m.text}" for m in messages]
            log.info("묶음 %d개 (context %d개)\n%s", len(messages), len(context), "\n".join(lines))

        groups = await self.classify(context, messages)
        if not groups:
            log.info("잡담: %s", ", ".join(m.id for m in messages))
            return []

        by_id = {m.id: m for m in context + messages}
        order = {m.id: i for i, m in enumerate(context + messages)}
        cards: list[dict] = []
        for group in groups:
            group_msgs = sorted((by_id[i] for i in group.message_ids), key=lambda m: order[m.id])
            try:
                card = await self.extract_and_build(group, group_msgs)
            except Exception as e:  # noqa: BLE001 - 그룹 하나 실패로 묶음 전체를 죽이지 않는다
                log.error("PC2 추출 실패 (그룹 %s): %s", group.message_ids, e)
                continue
            if card is not None:
                cards.append(card)
        return cards

    # ------------------------------------------------------------------ PC1

    async def classify(
        self, context: list[ChatMessage], messages: list[ChatMessage]
    ) -> list[Group]:
        return await run_classify(self.pc1, context, messages, self._now_iso(), self.verbose)

    # ------------------------------------------------------------------ PC2

    async def extract_and_build(
        self, group: Group, group_msgs: list[ChatMessage]
    ) -> dict | None:
        ex = await run_extract(self.pc2, group_msgs, self._now_iso(), self.verbose)
        if not ex.is_event:
            log.info("일정 아님(is_event=false): %s", group.message_ids)
            return None
        return self.build_card(ex, group)

    # ------------------------------------------------------------------ 카드

    def build_card(self, ex: ExtractResult, group: Group) -> dict | None:
        now = self.now_fn()
        draft = normalize_extract(ex, now.date())

        key = (draft.date.isoformat() if draft.date else None, title_key(draft.title))
        ids = set(group.message_ids)
        ev = draft.event
        signature = (ev["start"], ev["end"], ev["all_day"], ev["location"])

        decision, existing = self.registry.decide(key, ids, signature)
        if decision == "duplicate":
            assert existing is not None
            self.registry.merge_ids(existing, ids)
            log.info("중복 일정이라 출력하지 않음: %s (기존 %s)", key, existing.card_id)
            return None

        is_update = decision == "update"
        self._card_counter += 1
        card_id = f"card_{now:%Y%m%d_%H%M%S}_{self._card_counter:02d}"
        self.registry.commit(card_id, key, ids, signature, replaces=existing if is_update else None)

        return {
            "schema_version": SCHEMA_VERSION,
            "card_id": card_id,
            "created_at": now.isoformat(timespec="seconds"),
            "status": draft.status,
            "action": ACTION_UPDATE if is_update else ACTION_CREATE,
            "replaces_card_id": existing.card_id if is_update and existing else None,
            "event": ev,
            "missing_fields": draft.missing_fields,
            "warnings": draft.warnings,
            "source": {
                "message_ids": list(group.message_ids),
                "evidence": group.evidence,
                "raw_time_text": ex.raw_time_text,
            },
            "card_text": make_card_text(
                draft.title, draft.date, draft.start_time, ev["all_day"], is_update
            ),
            "buttons": ["approve", "edit", "dismiss"],
        }

    def _now_iso(self) -> str:
        return self.now_fn().isoformat(timespec="seconds")


# ====================================================================== 워커


async def run_worker(
    queue: asyncio.Queue, pipeline: Pipeline, emit: Callable[[dict], None]
) -> None:
    """큐에서 묶음을 하나씩 꺼내 순서대로 처리한다. None 을 받으면 끝낸다."""
    while True:
        batch = await queue.get()
        try:
            if batch is None:
                return
            try:
                cards = await pipeline.process_batch(batch)
            except Exception as e:  # noqa: BLE001 - 묶음 하나 실패로 프로그램을 죽이지 않는다
                ids = ", ".join(m.id for m in batch)
                log.error("묶음 처리 실패 [%s]: %s", ids, e)
                continue
            for card in cards:
                try:
                    emit(card)
                except Exception as e:  # noqa: BLE001
                    log.error("카드 출력 실패: %s\n%s", e, json.dumps(card, ensure_ascii=False))
        finally:
            queue.task_done()
