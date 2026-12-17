# 채팅 → 일정 추출 → 승인카드 JSON 파이프라인 (테스트용)

```
터미널 채팅 입력 → 20초 묶음(+직전 묶음 context 5개)
 → PC1 분류 (llama.cpp, Qwen3.5-4B) → has_event=false 면 종료
 → PC2 추출 (Strata, Qwen4-35B-A3B) → Pydantic 검증 / 날짜 정규화 / 중복 체크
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
| `batcher.py` | 20초 묶음 처리 |
| `pipeline.py` | PC1 → PC2 → 카드 조립, 중복/변경 판단, 워커 |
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
```

다른 PC 의 서버를 쓰는 예:

```
python main.py --pc1-url http://192.168.0.11:8081/v1 --pc2-url http://192.168.0.12:8080/v1
```

### 인자

| 인자 | 설명 |
|---|---|
| `--idle 초` | 마지막 채팅 후 대기 시간(기본 20초) |
| `--pc1-url`, `--pc2-url` | 서버 base URL (`.../v1` 까지) |
| `--pc2-model` | PC2 모델 ID (생략하면 서버 목록에서 자동 선택) |
| `--verbose` | 묶음 내용과 PC1/PC2 원본 응답 출력 |
| `--demo` | 예시 대화를 넣고 바로 처리한 뒤 종료 |

### 입력과 명령어

- `이름: 내용` 형식으로 입력합니다. 콜론이 없으면 보낸 사람은 `나` 입니다.
- 메시지 ID 는 `m1, m2, ...` 로 자동 부여되고, 시각은 입력 시각(KST)입니다.
- `/flush`: 지금까지의 버퍼를 즉시 처리
- `/quit` 또는 EOF(Windows 는 `Ctrl+Z` 후 Enter): 남은 버퍼를 처리한 뒤 종료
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
| `IDLE_SECONDS` | 20 |
| `MAX_BATCH_MESSAGES` | 50 |
| `MAX_BATCH_SECONDS` | 180 |
| `CONTEXT_SIZE` | 5 |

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
