# 채팅 → 일정 추출 → 승인카드 JSON 파이프라인 구현 요청

Python 3.12 로 터미널에서 동작하는 테스트용 파이프라인을 만들어 줘. 의존성은 `httpx`, `pydantic`(v2)만 사용한다. 시간대는 KST(+09:00) 고정이며, Windows 에서 tzdata 없이 동작하도록 `zoneinfo` 대신 `timezone(timedelta(hours=9))` 를 쓴다.

## 전체 흐름

```
터미널 채팅 입력 → 20초 묶음(+직전 묶음 context 5개)
 → PC1 분류 (llama.cpp, Qwen3.5-4B) → has_event=false 면 종료
 → PC2 추출 (Strata, Qwen4-35B-A3B) → Pydantic 검증 / 날짜 정규화 / 중복 체크
 → 코드가 승인카드 JSON 조립 → 터미널에 출력
```

테스트 단계라서 분류 대상은 "잡담"과 "일정" 두 가지뿐이다. 카드는 터미널에 JSON 으로만 출력하고, 나중에 웹 UI 로 바꿀 것이므로 출력 함수는 교체하기 쉽게 분리한다.

## 파일 구성

- `config.py`: 설정(환경변수로 덮어쓰기 가능)
- `schemas.py`: Pydantic 모델과 LLM 에 넘길 JSON 스키마
- `prompts.py`: PC1/PC2 시스템 프롬프트(아래 원문 그대로 사용)
- `llm.py`: OpenAI 호환 클라이언트(PC1/PC2 공용)
- `batcher.py`: 20초 묶음 처리
- `pipeline.py`: PC1 → PC2 → 카드 조립
- `main.py`: 터미널 실행부
- `requirements.txt`, `README.md`(실행 방법 한국어)

## 1. 설정 (config.py)

| 이름 | 기본값 | 설명 |
|---|---|---|
| PC1_BASE_URL | `http://127.0.0.1:8081/v1` | llama.cpp llama-server |
| PC1_MODEL | `qwen3.5-4b` | |
| PC2_BASE_URL | `http://127.0.0.1:8080/v1` | Strata 기본 포트 8080 |
| PC2_MODEL | `strata` | 실제 ID 는 `GET /v1/models` 로 확인 |
| PC1_API_KEY / PC2_API_KEY | 없음 | 있으면 `Authorization: Bearer` |
| IDLE_SECONDS | 20 | 마지막 채팅 후 대기 시간 |
| MAX_BATCH_MESSAGES | 50 | 묶음 최대 메시지 수(초과 시 즉시 전송) |
| MAX_BATCH_SECONDS | 180 | 묶음 최대 길이(초과 시 즉시 전송) |
| CONTEXT_SIZE | 5 | 직전 묶음에서 함께 보낼 메시지 수 |
| 타임아웃 | PC1 60초, PC2 180초 | |
| 재시도 | 2회 | |

## 2. 묶음 처리 (batcher.py)

- 메시지가 들어오면 버퍼에 넣고 20초 타이머를 다시 시작한다.
- 타이머가 끝나면 버퍼 전체를 하나의 묶음으로 큐에 넣고 버퍼를 비운다.
- 메시지 수가 MAX_BATCH_MESSAGES 이상이거나 첫 메시지 후 MAX_BATCH_SECONDS 가 지나면 즉시 내보낸다. 타이머 대기 시간은 `min(idle, max_seconds - 경과시간)` 으로 잡는다.
- 묶음은 asyncio.Queue 를 거쳐 워커 하나가 순서대로 처리한다(context 순서 보장).
- `flush_now()` 로 즉시 내보낼 수 있어야 한다.

## 3. LLM 클라이언트 (llm.py)

`POST {base_url}/chat/completions` 에 아래 형식으로 요청한다.

```json
{
  "model": "...",
  "temperature": 0,
  "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "<입력 JSON 문자열>"}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "...", "strict": true, "schema": {}}},
  "chat_template_kwargs": {"enable_thinking": false}
}
```

- 응답 `choices[0].message.content` 에서 `<think>...</think>` 블록과 ```json 펜스를 제거한 뒤 JSON 을 파싱한다. 파싱이 안 되면 첫 `{` 부터 마지막 `}` 까지 잘라 다시 시도한다.
- Pydantic 으로 검증한다.
- 재시도 조건: 네트워크 오류, HTTP 5xx(Strata 는 JSON 형식 실패 시 502 `structured_output_failed` 를 반환), JSON 파싱 실패, 검증 실패.
- 400/401/403/404/422 는 재시도하지 않고 바로 오류를 낸다.
- `ping()`: `GET /models` 로 서버 상태와 모델 ID 를 확인한다(타임아웃 5초).
- 참고: llama.cpp 는 스키마를 문법으로 강제하므로 형식이 깨지지 않는다. Strata 는 프롬프트와 서버 검증 방식이라 실패할 수 있다.

## 4. PC1 분류

입력(user 메시지로 JSON 문자열 전달):
```json
{
  "now": "2026-12-17T10:00:00+09:00",
  "context": [{"id": "m10", "sender": "지영", "ts": "...", "text": "회의 언제 해요?"}],
  "messages": [{"id": "m11", "sender": "민수", "ts": "...", "text": "금요일 3시 어때요"}]
}
```

출력 스키마:
```json
{
  "has_event": true,
  "groups": [{"label": "schedule", "message_ids": ["m10", "m11"], "evidence": "금요일 3시"}]
}
```

- `message_ids.items` 는 **context + messages 의 실제 ID 를 enum 으로 넣은 동적 스키마**로 만든다. llama.cpp 문법이 강제하므로 없는 ID 를 지어낼 수 없다.
- `label` 은 enum `["schedule"]`. 나중에 값을 추가할 수 있게 둔다.
- 후처리:
  - 이번 묶음(messages)의 ID 를 하나도 포함하지 않는 그룹은 버린다.
  - `has_event` 는 남은 그룹이 있는지로 다시 계산한다.
  - 그룹이 없으면 "잡담"으로 로그만 남기고 끝낸다.
- 처리 후 이번 묶음의 마지막 CONTEXT_SIZE 개를 다음 묶음의 context 로 보관한다.

## 5. PC2 추출

그룹마다 한 번 호출한다. 입력은 `now` 와 그룹 메시지(시간순)다.

출력 스키마(모든 필드 required, 문자열 필드는 `"type": ["string", "null"]`):
```json
{
  "is_event": true,
  "title": "정기회의",
  "date": "2026-12-20",
  "start_time": "14:00",
  "end_time": null,
  "location": null,
  "raw_time_text": "20일 오후 2시"
}
```

날짜와 시간을 나눠 받는 이유는 LLM 이 ISO 형식과 시간대를 직접 만들다 틀리는 일을 줄이기 위해서다. ISO 조립은 코드가 한다.

## 6. 승인카드 조립 (pipeline.py, 코드가 생성)

- `is_event=false` 면 카드를 만들지 않고 로그만 남긴다.
- `date` 는 `date.fromisoformat`, 시간은 `time.fromisoformat` 으로 검증한다. 형식이 틀리면 null 로 취급한다.
- `title` 이 없으면 `"일정"` 을 쓰고 `missing_fields` 에 `"title"` 을 넣는다.
- `date` 가 없으면 `status="needs_info"`, `missing_fields` 에 `"date"` 를 넣는다.
- `start_time` 이 없으면 종일 일정(`all_day=true`, start/end 는 `YYYY-MM-DD`)으로 만든다.
- `start_time` 은 있고 `end_time` 이 없으면 end 를 start + 60분으로 하고 `missing_fields` 에 `"end_time"` 을 넣는다. end 가 start 보다 이르면 같은 방식으로 처리하고 `warnings` 에 `"end_before_start"` 를 넣는다.
- 날짜가 오늘보다 과거면 `warnings` 에 `"past_date"` 를 넣는다.
- 중복과 변경 처리:
  - 카드를 만들 때마다 `(날짜, 공백 제거한 제목)` 키와 메시지 ID 들을 기록한다.
  - 키가 같은 카드가 이미 있으면 출력하지 않는다.
  - 키는 다르지만 메시지 ID 가 기존 카드와 겹치면 `action="google_calendar.update_event"`, `replaces_card_id=<기존 카드 ID>` 로 만든다.
- `card_text` 템플릿:
  - 생성: `해당 대화에서 일정을 추출했습니다. [12월 20일(일) 14:00 정기회의] 구글 캘린더에 추가하시겠습니까?`
  - 종일: 시간 부분 생략
  - 변경: `... 기존 일정을 이 내용으로 변경하시겠습니까?`
  - 날짜 없음: `일정을 찾았지만 날짜를 확인하지 못했습니다. [정기회의] 날짜를 입력해 주세요.`
  - 요일은 `월화수목금토일` 로 직접 계산한다.

최종 카드 형식:
```json
{
  "schema_version": "1.0",
  "card_id": "card_20261217_100512_01",
  "created_at": "2026-12-17T10:05:12+09:00",
  "status": "pending_approval",
  "action": "google_calendar.create_event",
  "replaces_card_id": null,
  "event": {
    "title": "정기회의",
    "start": "2026-12-20T14:00:00+09:00",
    "end": "2026-12-20T15:00:00+09:00",
    "all_day": false,
    "location": null,
    "timezone": "Asia/Seoul"
  },
  "missing_fields": ["end_time"],
  "warnings": [],
  "source": {"message_ids": ["m2", "m3"], "evidence": "20일에 정기회의 / 오후 2시", "raw_time_text": "20일 오후 2시"},
  "card_text": "해당 대화에서 일정을 추출했습니다. [12월 20일(일) 14:00 정기회의] 구글 캘린더에 추가하시겠습니까?",
  "buttons": ["approve", "edit", "dismiss"]
}
```

## 7. 터미널 실행부 (main.py)

- 시작할 때 `sys.stdout.reconfigure(encoding="utf-8")` 를 실행하고, PC1/PC2 에 `ping()` 을 보내 상태를 출력한다. 실패해도 경고만 하고 계속 진행한다.
- 입력은 `await asyncio.to_thread(input)` 으로 받는다.
  - 형식은 `이름: 내용`. 콜론이 없으면 보낸 사람을 `나` 로 한다.
  - 메시지 ID 는 `m1, m2, ...` 로 자동 부여하고, ts 는 입력 시각(KST)으로 한다.
- 명령어:
  - `/flush`: 즉시 묶음 처리
  - `/quit` 또는 EOF: 남은 버퍼를 처리한 뒤 종료
- 인자:
  - `--idle 초`, `--pc1-url`, `--pc2-url`, `--pc2-model`
  - `--verbose`: PC1 원본 응답과 묶음 내용을 출력
  - `--demo`: 아래 예시 대화를 넣고 바로 flush 한 뒤 종료
- 카드 출력: `json.dumps(card, ensure_ascii=False, indent=2)`. 출력 함수 `emit(card)` 는 분리해 둔다.
- LLM 오류가 나도 프로그램은 죽지 않고 해당 묶음만 실패로 로그를 남긴다.

`--demo` 예시 대화:
```
민수: 점심 뭐 먹지
지영: 김치찌개 어때요
지영: 20일에 정기회의 하는 거 맞죠?
민수: 네 오후 2시요, 3층 회의실
지영: 어제 본 영화 진짜 재밌더라
```
기대 결과: 정기회의 카드 1개(12월 20일 14:00, 장소 3층 회의실). 나머지는 잡담.

## 8. 테스트

`tests/` 에 서버 없이 돌아가는 테스트를 만든다. `httpx.MockTransport` 로 PC1/PC2 응답을 흉내 낸다. 다음 경우를 확인한다.

1. 잡담만 있는 묶음 → PC2 호출 없음
2. 일정 묶음 → 카드 1개, ISO 시간 정확
3. Strata 502 한 번 → 재시도 후 성공
4. `<think>` 블록과 ```json 펜스가 섞인 응답 파싱
5. 같은 일정 재언급 → 중복 카드 없음
6. 시간 변경 → `update_event` 와 `replaces_card_id`
7. 날짜 없음 → `needs_info`
8. 이번 묶음 ID 가 없는 그룹(context 만 참조) → 버려짐

## 9. README 에 넣을 실행 방법

- PC1:
  ```
  llama-server -m <qwen3.5-4b gguf> --jinja --host 0.0.0.0 --port 8081 -c 8192
  ```
  `--jinja` 가 없으면 `chat_template_kwargs` 가 무시된다.
- PC2:
  - `strata launch` 로 실행한다.
  - 다른 PC 에서 접속하려면 외부 접속 옵션, API 키, 방화벽 규칙을 설정해야 한다(`strata launch --help` 로 확인).
  - 모델 ID 는 `GET /v1/models` 로 확인한다.
- 실행:
  ```
  pip install -r requirements.txt
  python main.py --demo
  python main.py
  ```

## 10. PC1 시스템 프롬프트 (그대로 사용)

```
너는 채팅 메시지 분류기다. 출력은 JSON 하나만 한다.

입력:
- now: 현재 시각
- context: 직전 대화(참고용). 판단 대상이 아니다.
- messages: 판단 대상 메시지

할 일: messages 중 "일정"에 관한 메시지를 찾아 같은 일정끼리 묶는다.

일정(schedule)으로 본다:
- 회의, 약속, 모임, 마감, 행사 등을 잡거나, 시간을 제안하거나, 확정·변경·취소하는 메시지
- 시간 제안에 대한 동의/반대("좋아요", "그날은 안 돼요")도 같은 일정 묶음에 넣는다

일정이 아니다(잡담):
- 인사, 감정, 음식, 일상 이야기
- 이미 지난 일을 말하는 것("어제 영화 봤어")
- 날짜·시간 표현이 있어도 약속이 아닌 것("오늘 날씨 좋다", "3시인데 배고파")

규칙:
- 하나의 일정에 관한 메시지는 한 그룹으로 묶는다. 서로 다른 일정이면 그룹을 나눈다.
- context 메시지가 같은 일정의 일부면 그 ID 도 message_ids 에 넣을 수 있다.
- 각 그룹에는 messages 의 메시지가 최소 하나 있어야 한다.
- evidence 에는 판단 근거가 된 원문 표현을 짧게 적는다.
- 일정이 없으면 {"has_event": false, "groups": []}
```

## 11. PC2 시스템 프롬프트 (그대로 사용)

```
너는 채팅에서 캘린더 일정 정보를 추출하는 도우미다. 출력은 JSON 하나만 한다.

입력:
- now: 현재 시각(Asia/Seoul)
- messages: 하나의 일정에 관한 메시지들(시간순)

출력 필드:
- is_event: 실제로 캘린더에 넣을 일정이면 true. 취소됐거나 확정되지 않은 단순 질문뿐이면 false
- title: 짧은 일정 이름(예: "정기회의", "팀 점심"). 모르면 null
- date: YYYY-MM-DD. "20일", "내일", "다음주 화요일" 같은 상대 표현은 now 기준으로 계산. 모르면 null
- start_time: HH:MM 24시간제. "오후 2시" → "14:00". 업무 맥락에서 오전/오후 없이 1~7시면 오후로 본다. 모르면 null
- end_time: HH:MM. 언급이 없으면 null
- location: 장소. 없으면 null
- raw_time_text: 날짜·시간을 판단한 원문 표현

규칙:
- 대화 중 시간이 바뀌었으면 마지막으로 합의된 값을 쓴다.
- 추측하지 말고 모르는 값은 null 로 둔다.
```

## 완료 기준

- `python main.py --demo` 가 서버 없이 실행돼도 ping 경고 후 LLM 오류 로그만 남기고 정상 종료한다.
- 서버가 있으면 위 예시에서 카드 1개를 출력한다.
- `tests/` 의 테스트가 모두 통과한다.
