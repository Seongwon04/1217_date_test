"""OpenAI 호환 /chat/completions 클라이언트(PC1/PC2 공용)."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

log = logging.getLogger("llm")

T = TypeVar("T", bound=BaseModel)

# 재시도하지 않고 바로 실패시키는 HTTP 상태 코드
NON_RETRYABLE_STATUS = {400, 401, 403, 404, 422}

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json|JSON)?")


class LLMError(Exception):
    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


def extract_json(content: str) -> Any:
    """<think> 블록과 ```json 펜스를 제거하고 JSON 을 파싱한다.

    실패하면 첫 '{' 부터 마지막 '}' 까지 잘라 한 번 더 시도한다.
    """
    text = _THINK_RE.sub("", content)
    # 닫는 태그만 남은 경우(템플릿이 <think> 를 프롬프트에 넣는 모델) 앞부분을 버린다.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = _FENCE_RE.sub("", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


class LLMClient:
    def __init__(
        self,
        base_url: str,
        model: str | None,
        *,
        name: str = "LLM",
        api_key: str | None = None,
        timeout: float = 60.0,
        retries: int = 2,
        backoff: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.name = name
        # None(또는 빈 값)이면 첫 요청 전에 서버의 /models 목록에서 자동으로 고른다.
        self.model = model or None
        self.auto_model = self.model is None
        self.retries = retries
        self.backoff = backoff
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            # 응답 대기는 길게, 연결은 짧게: 서버가 꺼져 있을 때 메시지마다 오래 막히지 않도록
            timeout=httpx.Timeout(timeout, connect=min(5.0, timeout)),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def ping(self) -> dict:
        """GET /models 로 서버 상태와 모델 ID 를 확인한다."""
        try:
            resp = await self._client.get("models", timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
            ids = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
            return {"ok": True, "models": ids}
        except Exception as e:  # noqa: BLE001 - 상태 확인용
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def choose_model(self, models: list[str]) -> str | None:
        """모델이 지정되지 않았으면 서버 목록의 첫 번째 모델을 쓴다. 고른 ID 를 돌려준다."""
        if self.model is not None or not models:
            return None
        self.model = models[0]
        if len(models) > 1:
            log.warning("[%s] 서버에 모델이 %d개 있어 첫 번째 '%s' 를 씁니다. 다른 모델은 "
                        "모델 ID 를 직접 지정하세요: %s", self.name, len(models), self.model,
                        ", ".join(models))
        else:
            log.info("[%s] 모델 자동 선택: %s", self.name, self.model)
        return self.model

    async def _ensure_model(self) -> None:
        if self.model is not None:
            return
        info = await self.ping()
        if not info["ok"]:
            raise LLMError(f"모델 자동 선택 실패(GET /models): {info['error']}")
        if not self.choose_model(info["models"]):
            raise LLMError("모델 자동 선택 실패: 서버의 /models 목록이 비어 있음")

    async def _post_with_retry(self, body: dict) -> str:
        attempts = self.retries + 1
        last_error: LLMError | None = None
        for attempt in range(1, attempts + 1):
            try:
                return await self._once_raw(body)
            except LLMError as e:
                last_error = e
                if not e.retryable or attempt == attempts:
                    break
                log.warning("[%s] 시도 %d/%d 실패, 재시도: %s", self.name, attempt, attempts, e)
                if self.backoff:
                    await asyncio.sleep(self.backoff * attempt)
        assert last_error is not None
        raise LLMError(f"[{self.name}] {last_error}", retryable=last_error.retryable)

    async def complete_text(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
    ) -> str:
        """일반 텍스트 응답을 받아 문자열로 돌려준다(번역 등 비-JSON 모델용)."""
        body = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return (await self._post_with_retry(body)).strip()

    async def complete_json(
        self,
        system: str,
        user: dict | str,
        schema_name: str,
        schema: dict,
        model_cls: type[T],
    ) -> tuple[T, str]:
        """요청 → JSON 파싱 → Pydantic 검증. (검증된 객체, 원본 content) 를 돌려준다."""
        user_content = user if isinstance(user, str) else json.dumps(user, ensure_ascii=False)
        body = {
            "model": self.model,  # 자동 선택이면 _once_raw 에서 채운다
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
            "chat_template_kwargs": {"enable_thinking": False},
        }

        attempts = self.retries + 1
        last_error: LLMError | None = None
        for attempt in range(1, attempts + 1):
            try:
                return await self._once(body, model_cls)
            except LLMError as e:
                last_error = e
                if not e.retryable or attempt == attempts:
                    break
                log.warning("[%s] 시도 %d/%d 실패, 재시도: %s", self.name, attempt, attempts, e)
                if self.backoff:
                    await asyncio.sleep(self.backoff * attempt)
        assert last_error is not None
        raise LLMError(f"[{self.name}] {last_error}", retryable=last_error.retryable)

    async def _once_raw(self, body: dict) -> str:
        await self._ensure_model()
        body["model"] = self.model
        try:
            resp = await self._client.post("chat/completions", json=body)
        except httpx.HTTPError as e:
            raise LLMError(f"네트워크 오류: {type(e).__name__}: {e}") from e

        if resp.status_code >= 400:
            detail = resp.text[:300]
            raise LLMError(
                f"HTTP {resp.status_code}: {detail}",
                retryable=resp.status_code not in NON_RETRYABLE_STATUS,
            )

        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError(f"응답 형식 오류: {resp.text[:300]}") from e
        if not isinstance(content, str):
            raise LLMError(f"content 가 문자열이 아님: {content!r}")
        return content

    async def _once(self, body: dict, model_cls: type[T]) -> tuple[T, str]:
        content = await self._once_raw(body)

        try:
            data = extract_json(content)
        except json.JSONDecodeError as e:
            raise LLMError(f"JSON 파싱 실패: {e}; content={content[:300]!r}") from e

        try:
            return model_cls.model_validate(data), content
        except ValidationError as e:
            raise LLMError(f"스키마 검증 실패: {e.errors()[:3]}") from e
