"""설정. 모든 값은 같은 이름의 환경변수로 덮어쓸 수 있다.

우선순위: 명령행 인자 > 실제 환경변수 > .env 파일 > 기본값
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta, timezone
from pathlib import Path

# Windows 에서 tzdata 없이 동작하도록 zoneinfo 대신 고정 오프셋을 쓴다.
KST = timezone(timedelta(hours=9), "KST")
TIMEZONE_NAME = "Asia/Seoul"

DEFAULT_ENV_FILE = Path(__file__).resolve().parent / ".env"


def load_env_file(path: str | os.PathLike = DEFAULT_ENV_FILE) -> dict[str, str]:
    """간단한 .env 로더(python-dotenv 없이).

    `KEY=VALUE` 줄만 읽는다. 빈 줄과 `#` 주석은 무시하고, 값의 앞뒤 따옴표는 벗긴다.
    이미 설정된 환경변수는 덮어쓰지 않는다. 읽은 값을 돌려준다.
    """
    p = Path(path)
    if not p.is_file():
        return {}
    loaded: dict[str, str] = {}
    for raw in p.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:  # 따옴표 없는 값 뒤의 인라인 주석
            value = value.split(" #", 1)[0].rstrip()
        if key:
            loaded[key] = value
            os.environ.setdefault(key, value)
    return loaded


def _str(name: str, default: str | None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else default


def _int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


@dataclass
class Settings:
    pc1_base_url: str = "http://127.0.0.1:8081/v1"
    pc1_model: str = "qwen3.5-4b"
    pc1_api_key: str | None = None
    pc1_timeout: float = 60.0

    pc2_base_url: str = "http://127.0.0.1:8080/v1"
    pc2_model: str | None = None  # None 이면 서버의 /v1/models 목록에서 자동 선택
    pc2_api_key: str | None = None
    pc2_timeout: float = 180.0

    retries: int = 2

    # realtime: 메시지마다 바로 처리(기본) / batch: 20초 묶음
    mode: str = "realtime"
    finalize_seconds: float = 5.0  # 실시간: 스레드가 이만큼 조용하면 초안 확정
    thread_ttl_seconds: float = 600.0  # 실시간: 확정 후 이만큼 활동 없으면 스레드 닫음
    thread_context_max: int = 10  # 실시간: PC1 context 에 넣을 스레드당 메시지 수

    idle_seconds: float = 20.0
    max_batch_messages: int = 50
    max_batch_seconds: float = 180.0
    context_size: int = 5

    web_port: int = 8000

    # 번역: 채팅 메시지를 TRANSLATE_TARGET_LANG 으로 번역한다(원문 언어는 자동 감지).
    # pc1 / pc2 / off. 모델 비교용으로 같은 코드·프롬프트에서 백엔드만 바꾼다.
    translate_backend: str = "pc1"
    translate_target_lang: str = "English"
    translate_context: int = 3  # 번역 참고용으로 함께 보낼 직전 메시지 수
    translate_log: str | None = "translations.jsonl"  # 비교용 기록(빈 값이면 끔)

    @classmethod
    def from_env(cls, env_file: str | os.PathLike | None = DEFAULT_ENV_FILE) -> "Settings":
        if env_file is not None:
            load_env_file(env_file)
        d = cls()
        return cls(
            pc1_base_url=_str("PC1_BASE_URL", d.pc1_base_url),
            pc1_model=_str("PC1_MODEL", d.pc1_model),
            pc1_api_key=_str("PC1_API_KEY", None),
            pc1_timeout=_float("PC1_TIMEOUT", d.pc1_timeout),
            pc2_base_url=_str("PC2_BASE_URL", d.pc2_base_url),
            pc2_model=_str("PC2_MODEL", None),
            pc2_api_key=_str("PC2_API_KEY", None),
            pc2_timeout=_float("PC2_TIMEOUT", d.pc2_timeout),
            retries=_int("LLM_RETRIES", d.retries),
            mode=(_str("PIPELINE_MODE", d.mode) or d.mode).lower(),
            finalize_seconds=_float("FINALIZE_SECONDS", d.finalize_seconds),
            thread_ttl_seconds=_float("THREAD_TTL_SECONDS", d.thread_ttl_seconds),
            thread_context_max=_int("THREAD_CONTEXT_MAX", d.thread_context_max),
            idle_seconds=_float("IDLE_SECONDS", d.idle_seconds),
            max_batch_messages=_int("MAX_BATCH_MESSAGES", d.max_batch_messages),
            max_batch_seconds=_float("MAX_BATCH_SECONDS", d.max_batch_seconds),
            context_size=_int("CONTEXT_SIZE", d.context_size),
            web_port=_int("WEB_PORT", d.web_port),
            translate_backend=(_str("TRANSLATE_BACKEND", d.translate_backend)
                               or d.translate_backend).lower(),
            translate_target_lang=_str("TRANSLATE_TARGET_LANG", d.translate_target_lang)
            or d.translate_target_lang,
            translate_context=_int("TRANSLATE_CONTEXT", d.translate_context),
            # 빈 값(TRANSLATE_LOG=)이면 기록을 끈다.
            translate_log=os.environ.get("TRANSLATE_LOG", d.translate_log) or None,
        )
