"""20초 묶음 처리.

메시지가 들어오면 버퍼에 넣고 idle 타이머를 다시 시작한다. 타이머가 끝나거나
최대 메시지 수/최대 길이를 넘으면 버퍼 전체를 하나의 묶음으로 큐에 넣는다.
"""
from __future__ import annotations

import asyncio
import time
from typing import Callable

from schemas import ChatMessage


class Batcher:
    def __init__(
        self,
        queue: asyncio.Queue,
        idle_seconds: float = 20.0,
        max_messages: int = 50,
        max_seconds: float = 180.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.queue = queue
        self.idle_seconds = idle_seconds
        self.max_messages = max_messages
        self.max_seconds = max_seconds
        self._clock = clock
        self._buffer: list[ChatMessage] = []
        self._first_at: float | None = None
        self._timer: asyncio.Task | None = None

    @property
    def pending(self) -> int:
        return len(self._buffer)

    def add(self, msg: ChatMessage) -> None:
        """실행 중인 이벤트 루프 안에서 호출해야 한다."""
        now = self._clock()
        if not self._buffer:
            self._first_at = now
        self._buffer.append(msg)

        elapsed = now - (self._first_at or now)
        if len(self._buffer) >= self.max_messages or elapsed >= self.max_seconds:
            self.flush_now()
            return
        self._restart_timer(elapsed)

    def flush_now(self) -> None:
        """버퍼를 즉시 묶음으로 내보낸다(비어 있으면 아무것도 하지 않는다)."""
        self._cancel_timer()
        self._emit()

    # ------------------------------------------------------------------ 내부

    def _restart_timer(self, elapsed: float) -> None:
        self._cancel_timer()
        wait = max(0.0, min(self.idle_seconds, self.max_seconds - elapsed))
        self._timer = asyncio.get_running_loop().create_task(self._wait_and_flush(wait))

    def _cancel_timer(self) -> None:
        timer, self._timer = self._timer, None
        if timer is not None and timer is not asyncio.current_task() and not timer.done():
            timer.cancel()

    async def _wait_and_flush(self, wait: float) -> None:
        await asyncio.sleep(wait)
        self._timer = None
        self._emit()

    def _emit(self) -> None:
        if not self._buffer:
            return
        batch, self._buffer = self._buffer, []
        self._first_at = None
        self.queue.put_nowait(batch)
