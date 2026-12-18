"""채팅 메시지 번역(원문 언어 자동 감지 → TRANSLATE_TARGET_LANG).

분류/추출 파이프라인과 따로 도는 대기열 하나로 메시지를 순서대로 번역한다.
번역이 느리거나 실패해도 PC1 분류와 PC2 추출은 영향을 받지 않는다.

v3 는 PC1(Qwen3.5-4B), v4 는 PC2(Qwen4-35B-A3B) 로 번역해 비교한다.
같은 프롬프트·스키마·context 를 쓰고 백엔드만 다르므로, TRANSLATE_LOG(JSONL)에 남는
원문·번역문·소요 시간을 그대로 비교하면 된다.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable

from config import KST
from llm import LLMClient
from prompts import TRANSLATE_SYSTEM_PROMPT
from schemas import TRANSLATE_SCHEMA, ChatMessage, TranslateResult

log = logging.getLogger("translate")

BACKENDS = ("pc1", "pc2", "off")


class Translator:
    def __init__(
        self,
        client: LLMClient,
        on_result: Callable[[str, dict], None],
        *,
        backend: str,
        target_lang: str = "English",
        context_size: int = 3,
        log_path: str | Path | None = None,
        verbose: bool = False,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.client = client
        self.on_result = on_result  # (message_id, 결과 dict)
        self.backend = backend
        self.target_lang = target_lang
        self.log_path = Path(log_path) if log_path else None
        self.verbose = verbose
        self.clock = clock
        self._recent: deque[ChatMessage] = deque(maxlen=max(context_size, 0))
        self._queue: asyncio.Queue = asyncio.Queue()
        self._worker: asyncio.Task | None = None

    # ---------------------------------------------------------------- 외부 API

    def start(self) -> None:
        self._worker = asyncio.get_running_loop().create_task(self._loop())

    def submit(self, msg: ChatMessage) -> None:
        self._queue.put_nowait(msg)

    async def close(self) -> None:
        """남은 메시지를 모두 번역하고 끝낸다."""
        if self._worker is not None:
            await self._queue.put(None)
            await self._worker
            self._worker = None

    async def wait_idle(self) -> None:
        """(테스트용) 대기열이 빌 때까지 기다린다."""
        await self._queue.join()

    # ---------------------------------------------------------------- 내부

    async def _loop(self) -> None:
        while True:
            msg = await self._queue.get()
            try:
                if msg is None:
                    return
                await self._handle(msg)
            except Exception as e:  # noqa: BLE001 - 메시지 하나 실패로 멈추지 않는다
                log.error("번역 처리 실패 [%s]: %s", getattr(msg, "id", "?"), e)
            finally:
                self._queue.task_done()

    async def _handle(self, msg: ChatMessage) -> None:
        context = list(self._recent)
        self._recent.append(msg)
        self._publish(msg.id, {"status": "translating", "backend": self.backend})

        payload = {
            "target_lang": self.target_lang,
            "context": [{"sender": m.sender, "text": m.text} for m in context],
            "message": {"sender": msg.sender, "text": msg.text},
        }
        started = self.clock()
        try:
            res, raw = await self.client.complete_json(
                TRANSLATE_SYSTEM_PROMPT, payload, "translate", TRANSLATE_SCHEMA, TranslateResult
            )
        except Exception as e:  # noqa: BLE001
            elapsed_ms = round((self.clock() - started) * 1000)
            log.error("번역 실패 %s [%s %dms]: %s", msg.id, self.client.name, elapsed_ms, e)
            result = self._base(msg, elapsed_ms) | {"status": "error", "error": str(e)[:300]}
            self._record(result)
            self._publish(msg.id, result)
            return

        elapsed_ms = round((self.clock() - started) * 1000)
        if self.verbose:
            log.info("번역 원본 응답 %s: %s", msg.id, raw)
        translation = res.translation.strip()
        result = self._base(msg, elapsed_ms) | {
            "status": "done",
            "source_lang": res.source_lang,
            "same_language": res.same_language,
            "translation": translation,
        }
        if res.same_language:
            log.info("번역 %s [%s %dms] (%s, 이미 %s)", msg.id, self.client.name, elapsed_ms,
                     res.source_lang, self.target_lang)
        else:
            log.info("번역 %s [%s %dms] (%s→%s) %s", msg.id, self.client.name, elapsed_ms,
                     res.source_lang, self.target_lang, translation)
        self._record(result)
        self._publish(msg.id, result)

    def _base(self, msg: ChatMessage, elapsed_ms: int) -> dict:
        return {
            "backend": self.backend,
            "model": self.client.model,
            "target_lang": self.target_lang,
            "elapsed_ms": elapsed_ms,
            "message_id": msg.id,
            "sender": msg.sender,
            "text": msg.text,
        }

    def _record(self, result: dict) -> None:
        if self.log_path is None:
            return
        row = {"ts": datetime.now(KST).isoformat(timespec="seconds"), **result}
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as e:
            log.warning("번역 기록 실패(%s): %s", self.log_path, e)

    def _publish(self, message_id: str, result: dict) -> None:
        try:
            self.on_result(message_id, result)
        except Exception as e:  # noqa: BLE001
            log.debug("번역 결과 전달 실패: %s", e)
