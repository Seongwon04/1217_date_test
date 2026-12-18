# 채팅 → 일정 추출 → 승인카드 JSON 파이프라인 (테스트용)

두 가지 모드가 있습니다.

**실시간 모드 (기본, `--mode realtime`)**
```
메시지 입력 ─▶ PC1 분류 (메시지마다 즉시, llama.cpp Qwen3.5-4B)
                 │ 일정이면
                 ▼
           일정 스레드 (같은 일정의 메시지를 계속 모음)
                 │
                 ▼
           PC2 추출 (스레드별, PC1 과 병렬, Strata Qwen4-35B-A3B)
                 │
                 ▼
           초안 카드(draft) 즉시 출력 → 바뀌면 같은 카드 revision 갱신
                 → 5초 동안 새 일정 메시지가 없으면 확정(pending_approval)
```

**묶음 모드 (`--mode batch`)**
```
터미널 채팅 입력 → 20초 묶음(+직전 묶음 context 5개)
 → PC1 분류 → has_event=false 면 종료
 → PC2 추출 → Pydantic 검증 / 날짜 정규화 / 중복 체크
 → 코드가 승인카드 JSON 조립 → 터미널에 출력
```

Python 3.12, 의존성은 `httpx`, `pydantic`(v2)만 사용합니다. 시간대는 KST(+09:00) 고정입니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `config.py` | 설정(환경변수로 덮어쓰기 가능) |
| `schemas.py` | Pydantic 모델, LLM 에 넘길 JSON 스키마(PC1 은 메시지 ID enum 동적 스키마) |
| `prompts.py` | PC1/PC2 시스템 프롬프트 |
| `llm.py` | OpenAI 호환 클라이언트(재시도, `<think>`/펜스 제거, 검증) |
| `batcher.py` | 20초 묶음 처리(묶음 모드) |
| `translator.py` | 채팅 메시지 번역(별도 대기열, 결과 JSONL 기록) |
| `realtime.py` | 실시간 모드: 일정 스레드, 초안 카드, 확정 타이머 |
| `webui.py` | 로컬 웹 서버(표준 라이브러리, 127.0.0.1 전용) |
| `static/index.html` | 웹 화면: 채팅 입력창 + 카드 |
| `pipeline.py` | PC1/PC2 호출, 카드 조립, 중복/변경 판단, 묶음 모드 워커 |
| `main.py` | 터미널 실행부 (`emit(card)` 를 바꾸면 출력 방식 교체) |
| `tests/` | 서버 없이 도는 테스트 (`httpx.MockTransport`) |

## 1. PC1 — llama.cpp (분류, Qwen3.5-4B)

```
llama-server -m <qwen3.5-4b gguf> --jinja --host 0.0.0.0 --port 8081 -c 8192
```

- `--jinja` 가 없으면 `chat_template_kwargs`(`enable_thinking: false`)가 무시됩니다.
- llama.cpp 는 `response_format` 의 JSON 스키마를 문법으로 강제하므로 형식이 깨지지 않고,
  스키마의 메시지 ID enum 덕분에 없는 ID 를 지어낼 수 없습니다.

## 2. PC2 — Strata (추출, Qwen4-35B-A3B)

- `strata launch` 로 실행합니다(기본 포트 8080).
- 다른 PC 에서 접속하려면 외부 접속 옵션, API 키, 방화벽 규칙을 설정해야 합니다.
  옵션 이름은 `strata launch --help` 로 확인하세요.
- 모델 ID 를 지정하지 않으면 `GET /v1/models` 목록의 첫 번째 모델을 자동으로 씁니다.
  모델이 여러 개라 특정 모델을 써야 하면 `PC2_MODEL` 또는 `--pc2-model` 로 지정합니다.
  ```
  curl http://<PC2 주소>:8080/v1/models
  ```
- Strata 는 프롬프트와 서버 검증 방식이라 형식이 깨지면 502 `structured_output_failed` 를 반환합니다.
  이 경우 클라이언트가 자동으로 재시도합니다(기본 2회).

## 3. 실행

```
pip install -r requirements.txt
python main.py --demo
python main.py
python main.py --web          # 웹 화면: http://127.0.0.1:8000
```

다른 PC 의 서버를 쓰는 예:

```
python main.py --pc1-url http://192.168.0.11:8081/v1 --pc2-url http://192.168.0.12:8080/v1
```

### 인자

| 인자 | 설명 |
|---|---|
| `--mode realtime\|batch` | 실시간(기본) / 묶음 모드 |
| `--finalize 초` | 실시간: 스레드가 조용하면 확정할 시간(기본 5초) |
| `--idle 초` | 묶음: 마지막 채팅 후 대기 시간(기본 20초) |
| `--pc1-url`, `--pc2-url` | 서버 base URL (`.../v1` 까지) |
| `--pc2-model` | PC2 모델 ID (생략하면 서버 목록에서 자동 선택) |
| `--verbose` | PC1 입력(묶음 내용)과 PC1/PC2 원본 응답 출력 |
| `--demo` | 예시 대화를 넣고 바로 처리한 뒤 종료(`--web` 과 함께면 계속 실행) |
| `--web` | 로컬 웹 화면 켜기(채팅 입력창 + 카드) |
| `--port` | 웹 화면 포트(기본 8000) |
| `--translate pc1\|pc2\|off` | 번역에 쓸 서버(기본 `pc2`) / `off` 는 번역 끔 |
| `--lang 언어` | 번역할 언어(기본 `English`) |

### 입력과 명령어

- `이름: 내용` 형식으로 입력합니다. 콜론이 없으면 보낸 사람은 `나` 입니다.
- 메시지 ID 는 `m1, m2, ...` 로 자동 부여되고, 시각은 입력 시각(KST)입니다.
- `/flush`: 실시간 모드는 초안 카드를 즉시 확정, 묶음 모드는 버퍼를 즉시 처리
- `/quit` 또는 EOF(Windows 는 `Ctrl+Z` 후 Enter): 남은 메시지를 처리하고 초안을 확정한 뒤 종료
- `Ctrl+C`: 남은 버퍼를 처리하지 않고 바로 종료

서버가 꺼져 있어도 시작 시 경고만 출력하고, LLM 오류가 난 묶음은 실패 로그만 남긴 뒤 계속 동작합니다.

### 환경변수 / .env

프로젝트 폴더의 `.env` 파일에 서버 주소를 적어 두면 실행할 때 자동으로 읽습니다.

```
PC1_BASE_URL=http://192.168.0.11:8081/v1
PC2_BASE_URL=http://192.168.0.12:8080/v1
PC2_MODEL=          # 비워 두면 서버 목록에서 자동 선택
```

우선순위는 `명령행 인자 > 실제 환경변수 > .env > 기본값` 입니다. 값을 비워 두면 기본값을 씁니다.
API 키를 적는다면 `.env` 를 git 등에 올리지 않도록 주의하세요.

| 이름 | 기본값 |
|---|---|
| `PC1_BASE_URL` | `http://127.0.0.1:8081/v1` |
| `PC1_MODEL` | `qwen3.5-4b` |
| `PC2_BASE_URL` | `http://127.0.0.1:8080/v1` |
| `PC2_MODEL` | 없음 (서버의 `/v1/models` 첫 번째 모델 자동 선택) |
| `PC1_API_KEY`, `PC2_API_KEY` | 없음 (있으면 `Authorization: Bearer`) |
| `PC1_TIMEOUT`, `PC2_TIMEOUT` | 60, 180 (초) |
| `LLM_RETRIES` | 2 |
| `PIPELINE_MODE` | `realtime` (`batch` 가능) |
| `FINALIZE_SECONDS` | 5 (실시간) |
| `THREAD_TTL_SECONDS` | 600 (실시간: 확정 후 활동 없으면 스레드 닫음) |
| `THREAD_CONTEXT_MAX` | 10 (실시간: PC1 context 에 넣을 스레드당 메시지 수) |
| `IDLE_SECONDS` | 20 (묶음) |
| `MAX_BATCH_MESSAGES` | 50 |
| `MAX_BATCH_SECONDS` | 180 |
| `WEB_PORT` | 8000 |
| `CONTEXT_SIZE` | 5 (실시간: 최근 메시지 수 / 묶음: 직전 묶음에서 가져올 수) |
| `TRANSLATE_BACKEND` | `pc2` (`pc1`, `off` 가능) |
| `TRANSLATE_TARGET_LANG` | `English` |
| `TRANSLATE_CONTEXT` | 3 (번역 참고용 직전 메시지 수) |
| `TRANSLATE_LOG` | `translations.jsonl` (빈 값이면 기록 안 함) |

PowerShell 예: `$env:PC2_MODEL = "qwen4-35b-a3b"; python main.py`

## 4. 테스트

```
python -m unittest discover -s tests -t . -v
```

서버 없이 `httpx.MockTransport` 로 PC1/PC2 응답을 흉내 냅니다. pytest 가 있으면 `pytest tests` 로도 실행됩니다.

## 5. 카드 규칙 요약

- `is_event=false` → 카드 없음(로그만)
- `date` 없음 → `status="needs_info"`, `missing_fields` 에 `date`
- `start_time` 없음 → 종일 일정(`all_day=true`, start/end 는 `YYYY-MM-DD`, end 는 다음 날 — 구글 캘린더의 배타적 종료일 규칙)
- `end_time` 없음 → start + 60분, `missing_fields` 에 `end_time`
- end 가 start 보다 이름 → start + 60분, `warnings` 에 `end_before_start`
- 오늘보다 과거 날짜 → `warnings` 에 `past_date`
- 중복/변경 (키 = `(날짜, 공백 제거한 제목)`)
  - 키가 같고 시작/종료/종일/장소도 같으면 → 출력하지 않음(중복)
  - 키가 같은데 시간·장소가 다르면 → `update_event`, `replaces_card_id` = 기존 카드
  - 키는 다르지만 메시지 ID 가 기존 카드와 겹치면 → `update_event`
  - 대체된 카드의 기록은 지웁니다. 원래 값으로 되돌리면 새 카드를 대체하는 `update_event` 가 다시 나옵니다.

## 6. 실시간 모드 동작

- **PC1**: 메시지마다 바로 보냅니다. context 는 최근 메시지 `CONTEXT_SIZE` 개와
  열린 일정 스레드의 메시지(스레드당 최근 `THREAD_CONTEXT_MAX` 개)입니다.
  그래서 일정 이야기가 한참 전에 나왔어도 PC1 이 같은 일정으로 묶을 수 있습니다.
- **일정 스레드**: PC1 그룹의 메시지 ID 가 기존 스레드와 겹치면 그 스레드에 붙고, 아니면 새 스레드가 됩니다.
  PC2 결과가 다른 스레드의 카드와 같은 일정(같은 날짜·제목)이면 그 스레드에 합칩니다.
- **PC2**: 스레드별로 따로 돌아 PC1 을 막지 않습니다. PC2 가 도는 동안 메시지가 더 붙으면
  끝난 뒤 최신 상태로 한 번만 다시 부릅니다(요청이 쌓이지 않음).
- **카드 상태 (`status`)**
  - `draft`: 첫 추출 결과. 내용이 바뀌면 같은 `card_id` 로 `revision` 을 올려 다시 출력합니다.
    결과가 같으면 다시 출력하지 않습니다. 버튼은 `edit`, `dismiss` 만 있습니다.
  - `pending_approval` / `needs_info`: 스레드에 `FINALIZE_SECONDS` 동안 새 일정 메시지가 없고
    PC2 도 끝났을 때 확정합니다(날짜가 없으면 `needs_info`).
  - `withdrawn`: 초안 단계에서 PC2 가 일정이 아니라고(취소 등) 판단하면 철회합니다.
- **확정 후 변경**: 새 `card_id` 의 `update_event` 초안(`replaces_card_id` = 이전 카드)으로 다시 시작합니다.
  확정된 카드가 취소로 보이면 경고 로그만 남깁니다(삭제 카드는 아직 없음).
- 실시간 카드는 `schema_version` `1.1` 이고, 묶음 카드에 `revision`, `updated_at` 이 추가됩니다.
- 서버 연결 시도는 5초까지만 기다립니다. 서버가 꺼져 있어도 메시지마다 오래 막히지 않습니다.

## 7. 웹 화면 (`--web`)

```
python main.py --web
```

브라우저에서 `http://127.0.0.1:8000` 을 엽니다(이 PC 에서만 접속 가능).

- **왼쪽 채팅**: 웹 입력창이나 터미널에서 보낸 메시지가 모두 보입니다.
  각 메시지에 `분류 중… / 잡담 / 일정` 표시가 붙습니다(실시간 모드).
  이름 칸을 비우면 보낸 사람은 `나` 입니다.
- **오른쪽 카드**: 같은 카드는 한 장으로 보이고 revision 이 오면 그 자리에서 갱신됩니다.
  `작성 중`(점선) → `승인 대기` / `정보 필요`, 철회된 초안은 흐리게, 변경으로 대체된 카드도 흐리게 표시됩니다.
  카드에 마우스를 올리면 근거 메시지가 왼쪽에서 강조됩니다.
- 승인 / 수정 / 무시 버튼은 **테스트용(기능 없음)** 입니다.
- 터미널 입력(`/flush`, `/quit` 포함)도 그대로 쓸 수 있고, 터미널에는 카드가 한 줄 요약으로 출력됩니다.
- 새로고침하거나 연결이 끊겼다 다시 붙어도 지금까지의 메시지와 카드를 다시 불러옵니다.
  (프로그램을 끄면 기록은 사라집니다.)

## 번역 (v4)

채팅 메시지마다 원문 언어를 자동으로 감지해 `TRANSLATE_TARGET_LANG`(기본 `English`)으로 번역합니다.
분류/추출과는 별도 대기열에서 돌기 때문에 번역이 느리거나 실패해도 일정 카드는 영향을 받지 않습니다.
웹 화면에서는 메시지 아래에 번역문과 `원문 언어 → 대상 언어 · 서버 · 소요 시간` 이 표시되고,
이미 대상 언어인 메시지는 번역을 표시하지 않습니다.

```
python main.py --web                          # PC2(Qwen4-35B-A3B) 로 번역 (v4 기본)
python main.py --web --translate pc1          # PC1(Qwen3.5-4B) 로 번역 (v3 방식)
python main.py --web --lang 日本語             # 일본어로 번역
```

### 모델 비교

두 백엔드는 같은 프롬프트(`prompts.TRANSLATE_SYSTEM_PROMPT`), 스키마, context(직전 3개)를 쓰고
서버만 다릅니다. 번역 결과는 `translations.jsonl` 에 한 줄씩 쌓입니다.

```json
{"ts": "...", "backend": "pc1", "model": "qwen3.5-4b", "target_lang": "English", "elapsed_ms": 412,
 "message_id": "m3", "sender": "지영", "text": "20일에 정기회의 하는 거 맞죠?", "status": "done",
 "source_lang": "ko", "same_language": false, "translation": "..."}
```

같은 대화를 `--translate pc1` 과 `--translate pc2` 로 각각 넣고 `backend` 별로 `text` 가 같은 줄끼리
비교하면 됩니다.

- `elapsed_ms` 는 서버 대기 시간까지 포함한 전체 응답 시간입니다. PC1 은 같은 llama-server 에서
  분류도 처리하므로, `-np`(병렬 슬롯)가 1 이면 분류와 번역이 서로 기다립니다.
- PC1 과 PC2 는 하드웨어가 다르므로 속도는 품질과 따로 보세요.
