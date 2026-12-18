"""터미널 실행부.

입력 형식: `이름: 내용` (콜론이 없으면 보낸 사람은 `나`)
명령어: /flush (묶음: 즉시 처리 / 실시간: 초안 즉시 확정), /quit 또는 EOF (남은 것 처리 후 종료)
모드: --mode realtime (기본, 메시지마다 처리) | --mode batch (20초 묶음)
웹: --web 을 붙이면 http://127.0.0.1:8000 에서 채팅 입력창과 카드를 볼 수 있다(터미널 입력도 계속 가능).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime

from batcher import Batcher
from config import KST, Settings
from llm import LLMClient
from pipeline import Pipeline, run_worker
from realtime import RealtimePipeline
from schemas import ChatMessage
from webui import WebHub, WebServer

log = logging.getLogger("main")

DEMO_LINES = [
    "민수: 점심 뭐 먹지",
    "지영: 김치찌개 어때요",
    "지영: 20일에 정기회의 하는 거 맞죠?",
    "민수: 네 오후 2시요, 3층 회의실",
    "지영: 어제 본 영화 진짜 재밌더라",
]


def emit(card: dict) -> None:
    """카드 출력(터미널 JSON)."""
    print(json.dumps(card, ensure_ascii=False, indent=2), flush=True)


def make_web_emit(hub: WebHub):
    """웹 모드 카드 출력: 브라우저로 보내고 터미널에는 한 줄만 남긴다."""

    def _emit(card: dict) -> None:
        hub.add_card(card)
        rev = f" r{card['revision']}" if card.get("revision") else ""
        log.info("카드 %s%s [%s] %s", card["card_id"], rev, card["status"], card["card_text"])

    return _emit


class MessageFactory:
    def __init__(self) -> None:
        self._n = 0

    def make(self, line: str) -> ChatMessage:
        sender, sep, text = line.partition(":")
        if not sep:
            sender, text = "나", line
        return self.make_from(sender, text)

    def make_from(self, sender: str, text: str) -> ChatMessage:
        sender = sender.strip() or "나"
        self._n += 1
        return ChatMessage(
            id=f"m{self._n}",
            sender=sender,
            ts=datetime.now(KST).isoformat(timespec="seconds"),
            text=text.strip(),
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="채팅 → 일정 추출 → 승인카드 JSON 테스트 파이프라인")
    p.add_argument("--mode", choices=["realtime", "batch"],
                   help="realtime: 메시지마다 바로 처리(기본) / batch: 묶음 처리")
    p.add_argument("--finalize", type=float, help="실시간: 스레드가 조용하면 확정할 시간(초, 기본 5)")
    p.add_argument("--idle", type=float, help="묶음: 마지막 채팅 후 대기 시간(초, 기본 20)")
    p.add_argument("--pc1-url", help="PC1 base URL (예: http://127.0.0.1:8081/v1)")
    p.add_argument("--pc1-ml", action="store_true", help="PC1을 로컬 CPU 경량 ML 모델로 실행")
    p.add_argument("--pc1-ml-model", default="ml_pc1/best_ml_pc1_v2.joblib",
                   help="ML PC1 모델 파일 경로 (기본: ml_pc1/best_ml_pc1_v2.joblib)")
    p.add_argument("--pc1-ml-threshold", type=float, default=0.38,
                   help="ML PC1 일정 감지 임계치 (기본: 0.38)")
    p.add_argument("--translate", action="store_true", default=None,
                   help="PC1 번역 서버 사용 (--pc1-ml 사용 시 기본 활성화)")
    p.add_argument("--no-translate", dest="translate", action="store_false",
                   help="번역 비활성화")
    p.add_argument("--translate-url", help="번역 서버 base URL (기본: PC1 base URL)")
    p.add_argument("--translate-model", help="번역 모델 ID (생략하면 서버 목록에서 자동 선택)")
    p.add_argument("--target-lang", help="번역 타겟 언어 (ko, en, ja, zh, es, fr, de, vi / 기본: ko)")
    p.add_argument("--pc2-url", help="PC2 base URL (예: http://127.0.0.1:8080/v1)")
    p.add_argument("--pc2-model", help="PC2 모델 ID (생략하면 서버 목록에서 자동 선택)")
    p.add_argument("--verbose", action="store_true", help="PC1 입력과 PC1/PC2 원본 응답 출력")
    p.add_argument("--demo", action="store_true",
                   help="예시 대화를 넣고 처리한 뒤 종료(--web 과 함께 쓰면 종료하지 않음)")
    p.add_argument("--web", action="store_true", help="로컬 웹 화면에 채팅 입력창과 카드 표시")
    p.add_argument("--port", type=int, help="웹 화면 포트(기본 8000)")
    return p.parse_args(argv)


def build_settings(args: argparse.Namespace) -> Settings:
    s = Settings.from_env()
    if args.mode:
        s.mode = args.mode
    if s.mode not in ("realtime", "batch"):
        raise SystemExit(f"알 수 없는 모드: {s.mode} (realtime 또는 batch)")
    if args.finalize is not None:
        s.finalize_seconds = args.finalize
    if args.idle is not None:
        s.idle_seconds = args.idle
    if args.pc1_url:
        s.pc1_base_url = args.pc1_url
    if args.translate is not None:
        s.translate_enabled = args.translate
    if args.translate_url:
        s.translate_base_url = args.translate_url
    if args.translate_model:
        s.translate_model = args.translate_model
    if args.target_lang:
        s.target_lang = args.target_lang.lower()
    if args.pc2_url:
        s.pc2_base_url = args.pc2_url
    if args.pc2_model:
        s.pc2_model = args.pc2_model
    if args.port is not None:
        s.web_port = args.port
    return s


class BatchRunner:
    """묶음 모드: 20초 묶음 → PC1 → PC2 → 카드."""

    def __init__(self, s: Settings, pc1: LLMClient, pc2: LLMClient, verbose: bool,
                 emit=emit, notify=None, translator=None, on_translation=None):
        self.queue: asyncio.Queue = asyncio.Queue()
        self.batcher = Batcher(self.queue, s.idle_seconds, s.max_batch_messages, s.max_batch_seconds)
        pipeline = Pipeline(pc1, pc2, context_size=s.context_size, verbose=verbose)
        self.worker = asyncio.create_task(run_worker(self.queue, pipeline, emit))
        self.mode = "batch"
        self.describe = f"묶음 모드, 대기 {s.idle_seconds:g}초"

    def add(self, msg: ChatMessage) -> None:
        self.batcher.add(msg)

    def flush(self) -> None:
        self.batcher.flush_now()

    async def close(self) -> None:
        self.batcher.flush_now()
        await self.queue.put(None)
        await self.worker


class RealtimeRunner:
    """실시간 모드: 메시지마다 PC1 → 일정 스레드 → PC2 → 초안 카드 → 확정."""

    def __init__(self, s: Settings, pc1: LLMClient, pc2: LLMClient, verbose: bool,
                 emit=emit, notify=None, translator=None, on_translation=None):
        self.rt = RealtimePipeline(
            pc1, pc2, emit,
            notify=notify,
            translator=translator,
            on_translation=on_translation,
            context_size=s.context_size,
            finalize_seconds=s.finalize_seconds,
            thread_ttl=s.thread_ttl_seconds,
            thread_context_max=s.thread_context_max,
            verbose=verbose,
        )
        self.rt.start()
        self.mode = "realtime"
        self.describe = f"실시간 모드, {s.finalize_seconds:g}초 조용하면 확정"

    def add(self, msg: ChatMessage) -> None:
        self.rt.submit(msg)

    def flush(self) -> None:
        self.rt.flush_now()

    async def close(self) -> None:
        await self.rt.close()


def make_runner(s: Settings, pc1: LLMClient, pc2: LLMClient, verbose: bool,
                emit=emit, notify=None, translator=None, on_translation=None):
    cls = RealtimeRunner if s.mode == "realtime" else BatchRunner
    return cls(s, pc1, pc2, verbose, emit=emit, notify=notify,
               translator=translator, on_translation=on_translation)


async def check_servers(*clients: LLMClient) -> None:
    for c in clients:
        info = await c.ping()
        if info["ok"]:
            c.choose_model(info["models"])  # 모델 미지정이면 여기서 자동 선택
            models = ", ".join(info["models"]) or "(없음)"
            requested = c.model or "(자동 선택 실패: 목록 비어 있음)"
            log.info("%s 연결됨 | 요청 모델=%s | 서버 모델=%s", c.name, requested, models)
            if c.model and info["models"] and c.model not in info["models"]:
                log.warning("%s: 모델 ID '%s' 가 서버 목록에 없습니다.", c.name, c.model)
        else:
            later = " 모델은 첫 요청 때 자동으로 고릅니다." if c.model is None else ""
            log.warning("%s 연결 실패(계속 진행): %s.%s", c.name, info["error"], later)


async def input_loop(runner, factory: MessageFactory, submit, describe: str, web: bool) -> None:
    print(f"[{describe}] 채팅을 입력하세요. 형식 '이름: 내용' | /flush 즉시 처리 | /quit 종료",
          flush=True)
    while True:
        try:
            line = await asyncio.to_thread(input)
        except EOFError:
            if web:
                # 터미널 입력이 없어도(백그라운드 실행 등) 웹 화면은 계속 쓸 수 있게 둔다.
                log.info("터미널 입력이 닫혔습니다. 웹 화면은 계속 동작합니다(종료: Ctrl+C).")
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    print("\n중단됨", flush=True)
                    os._exit(130)
            return
        except asyncio.CancelledError:
            # Ctrl+C: input() 을 기다리는 스레드 때문에 asyncio.run 종료가 막히므로 바로 끝낸다.
            print("\n중단됨", flush=True)
            os._exit(130)
        line = line.strip()
        if not line:
            continue
        if line == "/quit":
            return
        if line == "/flush":
            runner.flush()
            continue
        submit(factory.make(line))


async def amain(args: argparse.Namespace) -> None:
    s = build_settings(args)
    if args.pc1_ml:
        from pathlib import Path
        from ml_pc1.classifier import MLPC1Client

        model_path = Path(args.pc1_ml_model)
        if not model_path.is_absolute():
            model_path = Path(__file__).resolve().parent / model_path
        pc1 = MLPC1Client(model_path, threshold=args.pc1_ml_threshold)
    else:
        pc1 = LLMClient(s.pc1_base_url, s.pc1_model, name="PC1", api_key=s.pc1_api_key,
                        timeout=s.pc1_timeout, retries=s.retries)
    pc2 = LLMClient(s.pc2_base_url, s.pc2_model, name="PC2", api_key=s.pc2_api_key,
                    timeout=s.pc2_timeout, retries=s.retries)

    use_translate = s.translate_enabled if s.translate_enabled is not None else args.pc1_ml
    translate_client: LLMClient | None = None
    translator = None
    if use_translate:
        from translator import LANGUAGE_LABELS, Translator

        translate_client = LLMClient(
            s.translate_base_url or s.pc1_base_url,
            s.translate_model,
            name="Translate",
            api_key=s.translate_api_key or s.pc1_api_key,
            timeout=s.translate_timeout or s.pc1_timeout,
            retries=s.retries,
        )
        translator = Translator(translate_client, target_lang=s.target_lang)

    try:
        servers = [pc1, pc2] + ([translate_client] if translate_client is not None else [])
        await check_servers(*servers)

        hub: WebHub | None = None
        server: WebServer | None = None
        if args.web:
            hub = WebHub()
            runner = make_runner(
                s, pc1, pc2, args.verbose,
                emit=make_web_emit(hub),
                notify=hub.set_status,
                translator=translator,
                on_translation=hub.set_translation,
            )
        else:
            runner = make_runner(s, pc1, pc2, args.verbose, translator=translator)
        factory = MessageFactory()

        def submit(msg: ChatMessage) -> None:
            if hub is not None:
                hub.add_message(msg)
            runner.add(msg)

        if hub is not None:
            pc1_tag = f"PC1: {pc1.model}" if args.pc1_ml else f"PC1: {s.pc1_model}"
            hub.info = {
                "mode": runner.mode,
                "detail": f"{runner.describe.split(', ', 1)[-1]} · {pc1_tag}",
                "translate_enabled": translator is not None,
                "target_lang": translator.target_lang if translator is not None else s.target_lang,
            }
            if translator is not None:
                hub.info["languages"] = LANGUAGE_LABELS

            def on_config(cfg: dict) -> dict:
                if translator is not None and "target_lang" in cfg:
                    lang = translator.set_target_lang(str(cfg["target_lang"]))
                    hub.set_target_lang(lang)
                return {"target_lang": hub.info.get("target_lang", "ko")}

            server = WebServer(
                hub,
                lambda sender, text: submit(factory.make_from(sender, text)),
                port=s.web_port,
                on_config=on_config,
            )
            try:
                await server.start()
            except OSError as e:
                raise SystemExit(f"웹 서버를 열 수 없습니다(포트 {s.web_port}): {e}. "
                                 f"--port 로 다른 포트를 지정하세요.")
            log.info("웹 화면: %s", server.url)

        try:
            if args.demo:
                for line in DEMO_LINES:
                    msg = factory.make(line)
                    print(f"{msg.id} {msg.sender}: {msg.text}")
                    submit(msg)
            if not args.demo or hub is not None:
                await input_loop(runner, factory, submit, runner.describe, web=hub is not None)
            # 남은 메시지를 처리하고 종료한다.
            await runner.close()
        finally:
            if server is not None:
                await server.close()
    finally:
        await pc1.aclose()
        await pc2.aclose()
        if translate_client is not None:
            await translate_client.aclose()


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    # 파이프 입력은 Windows 에서 cp949 로 읽히므로 UTF-8 로 맞춘다(콘솔 입력은 원래 UTF-8).
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        print("\n중단됨", flush=True)
        sys.exit(130)


if __name__ == "__main__":
    main()
