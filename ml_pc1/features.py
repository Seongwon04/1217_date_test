"""5-Class (schedule/task/decision/issue/chitchat) 문맥 + 도메인 규칙 피처 추출기."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# ===================================================================== 정규식 패턴

RE_ABS_DATE = re.compile(
    r"(?:\d{4}년\s*)?\d{1,2}월\s*\d{1,2}일|\b\d{1,2}/\d{1,2}\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}일\b"
)
RE_REL_DATE = re.compile(
    r"내일모레|내일|모레|글피|오늘|이번\s*주|다음\s*주|다다음\s*주|돌아오는|"
    r"(?:월|화|수|목|금|토|일)요일"
)
RE_TIME = re.compile(
    r"(?:오전|오후|저녁|밤|낮|아침)\s*\d{1,2}시(?:\s*(?:\d{1,2}분|반))?|"
    r"\b\d{1,2}:\d{2}\b|\b\d{1,2}시(?:\s*(?:\d{1,2}분|반))?|"
    r"\d{1,2}시\s*(?:부터|~|-)\s*\d{1,2}시"
)
RE_ALL_DAY = re.compile(
    r"연차|반차|휴가|출장|워크샵|워크숍|재택|휴무|건강검진|해커톤|컨퍼런스|외부\s*교육|"
    r"예비군|하루\s*종일|종일|자리\s*비울|오프|off"
)
RE_SCHED_KW = re.compile(
    r"회의|미팅|리뷰|회식|발표|시연|데모|면접|세미나|킥오프|스탠드업|트리아지|온보딩|"
    r"점검|약속|모임|타운홀|오리엔테이션|커피챗|브런치|회고|플래닝|보고|인터뷰|스터디|"
    r"일정|캘린더|회의실|미팅룸|대회의실|소회의실|대강당|줌|구글밋|팀즈|허들|교육장"
)
RE_SCHED_ACTION = re.compile(
    r"참석|참여|들어가겠|들어가요|비워둘|확정|잡았|잡을|잡혔|잡아야|진행합|진행할|진행해|"
    r"변경|옮기|미루|바꿀|취소|보류|패스|어때요|어떠세요|괜찮으|가능하|시간\s*되|조율|"
    r"때\s*봬요|때\s*봐요|때\s*만나요|예정|있어요|있습니다|열립니다|열려요|합니다|합시다|논의"
)
RE_TASK_KW = re.compile(
    r"부탁|해주세|해줘|해주세요|할게요|할게|만들게요|해야|처리|수정|작성|업데이트|올려둘|올려주|"
    r"마무리|작업|PR|코드\s*리뷰|배포|티켓|체크리스트|할\s*일|우선순위|담당|착수|태스크|"
    r"명세서|문서|스크립트|패치|검수|회신|리포트|보고서|커버리지|권한|발급|로테이션|"
    r"보강|통일|최적화|초기화|초안|분석|정리|맡아서|끝내|기한|스프린트|고쳐서"
)
RE_DEADLINE = re.compile(
    r"까지|전까지|안으로|중으로|퇴근\s*전|출근\s*전|점심\s*전"
)
RE_DECISION_KW = re.compile(
    r"로\s*가죠|로\s*하죠|로\s*확정|로\s*결정|로\s*갈까요|최종\s*결정|그걸로\s*확정|그걸로\s*결정|"
    r"이견\s*없|동의합니다|동의하시면|도입|선택|방식|전략|스택|프레임워크|아키텍처|브로커|러닝커브|확장성|유리할"
)
RE_DECISION_COMPARE = re.compile(
    r"\bvs\b|중에|중\s*뭐|보다|어느\s*쪽|어떤\s*걸로|PostgreSQL|MySQL|Zustand|Redux|Kafka|RabbitMQ|"
    r"Next\.js|Vite|Redis|Blue-Green|gRPC|Grafana|ELK|Kubernetes|OpenSearch|Flutter|토스페이먼츠"
)
RE_ISSUE_KW = re.compile(
    r"에러|버그|오류|안\s*돼요|안\s*넘어가|안\s*보여|안\s*뜨|멈춰|깨져|느려요|무한\s*로딩|"
    r"재현|스택트레이스|콘솔|핫픽스|심각도|GitHub\s*이슈|이슈\s*등록|이슈화|제보|고객\s*문의|개선"
)
RE_ISSUE_TECH = re.compile(
    r"\b[45]\d\d\b|Exception|Error|Timeout|Unauthorized|Gateway|Not\s*Found|TypeError|NullPointer"
)
RE_ISSUE_REPRO = re.compile(
    r"누르면|할\s*때|입력하면|클릭\s*시|넘기면|바꾸면|전환하면|새로고침하면|호출\s*시|접근\s*시|실행할\s*때"
)
RE_ACK_REPLY = re.compile(
    r"^(?:네|넵|네네|오케이|ok|알겠|확인|좋아요|좋죠|좋습니다|참석|가능|어려|안\s*돼|안돼|"
    r"앗|아\s|저는|저도|그럼|그날|죄송|고생|감사|넵!|네!|오\s좋아|동의합니다|찬성)"
)
RE_CANCEL_OR_UPDATE = re.compile(
    r"취소|보류|패스|안\s*돼|어려울|어렵|못\s*온|변경|옮기|미루|바꿀|대신|없는\s*거"
)
RE_PAST_OR_NEG = re.compile(
    r"어제|지난주|지난번|저번주|저번달|지난달|작년|했던|했더니|했어|봤는데|봤어|갔다\s*왔|먹은|"
    r"도착했|야근했|시켰|시킨|실패했|매진됐|걸리셔|고쳐졌|안\s*뜨더라|터졌을\s*때|잡았네요|"
    r"정했던|그때\s*결정|선택이었죠|빨래|설거지|장\s*봐야|대청소|집안일|"
    r"뭔\s+\S+(?:여|야|소리)|무슨\s+\S+(?:야|여)|같은\s*소리|은\s*무슨|이나\s*먹자|나\s*먹자|"
    r"이나\s*마시자|나\s*마시자|이나\s*시켜|먹으러\s*가자|밥부터\s*먹고|밥\s*먹고\s*얘기|"
    r"짬뽕|짜장면|탕수육|치킨|국밥|순두부|제육|"
    r"영하|날씨|춥겠|눈\s*소식|눈발|눈도|배고프|배고파|출출|간식|편의점|택배|언박싱|"
    r"키보드|마우스|영화|넷플릭스|유튜브|드라마|고양이|러닝|등산|붕어빵|탕비실|원두|"
    r"콘서트|티켓팅|연휴|달력|칼퇴|정시\s*퇴근|점심\s*뭐|점심\s*식사|점심\s*맛있게|저녁\s*메뉴|"
    r"감기\s*조심|화이팅|좋은\s*아침|굿모닝|수고하셨|잘\s*주무셨|고생\s*많으셨|좋겠네요|언젠가"
)
RE_QUESTION = re.compile(r"\?|까요|나요|세요|어때|언제")
RE_FUTURE_TENSE = re.compile(r"할게요|하겠습니다|할까요|합시다|합니다|예정|잡겠|잡을|가야|갑니다|있어요|있습니다")


@dataclass
class SampleRecord:
    """분류기 입력 단위: 현재 메시지 + 직전 문맥 + multi-label/5-class 정답."""
    msg_id: str
    conv_id: str
    category: str
    sender: str
    text: str
    prev_texts: list[str]
    prev_senders: list[str]
    gt_label: str = "chitchat"       # chitchat | schedule | task | decision | issue
    gt_is_schedule: bool = False
    is_schedule: bool = False
    is_task: bool = False
    is_decision: bool = False
    is_issue: bool = False
    thread_key: str | None = None


def _has(pattern: re.Pattern, text: str) -> float:
    return 1.0 if pattern.search(text) else 0.0


def _count(pattern: re.Pattern, text: str) -> float:
    return float(len(pattern.findall(text)))


def extract_single_rule_vector(
    text: str, prev_texts: Sequence[str], sender: str = "", prev_senders: Sequence[str] = ()
) -> list[float]:
    """단일 메시지 + 직전 문맥에서 42차원 도메인 규칙 피처를 추출한다."""
    t = text.strip()
    prev1 = prev_texts[-1].strip() if len(prev_texts) >= 1 else ""
    prev_join = " ".join(prev_texts[-3:])

    # 현재 메시지 시그널
    cur_abs_date = _has(RE_ABS_DATE, t)
    cur_rel_date = _has(RE_REL_DATE, t)
    cur_any_date = max(cur_abs_date, cur_rel_date)
    cur_time = _has(RE_TIME, t)
    cur_all_day = _has(RE_ALL_DAY, t)
    cur_sched_kw = _count(RE_SCHED_KW, t)
    cur_sched_act = _count(RE_SCHED_ACTION, t)
    cur_task_kw = _count(RE_TASK_KW, t)
    cur_deadline = _has(RE_DEADLINE, t)
    cur_dec_kw = _count(RE_DECISION_KW, t)
    cur_dec_cmp = _count(RE_DECISION_COMPARE, t)
    cur_issue_kw = _count(RE_ISSUE_KW, t)
    cur_issue_tech = _count(RE_ISSUE_TECH, t)
    cur_issue_repro = _has(RE_ISSUE_REPRO, t)
    cur_ack = _has(RE_ACK_REPLY, t)
    cur_cancel_upd = _has(RE_CANCEL_OR_UPDATE, t)
    cur_past_neg = _count(RE_PAST_OR_NEG, t)
    cur_question = _has(RE_QUESTION, t)
    cur_future = _has(RE_FUTURE_TENSE, t)
    cur_len = min(len(t), 120) / 120.0
    cur_is_short = 1.0 if len(t) <= 24 else 0.0

    # 직전 문맥 시그널
    p1_neg = _has(RE_PAST_OR_NEG, prev1)
    p1_sched = 1.0 if ((_has(RE_SCHED_KW, prev1) or _has(RE_ALL_DAY, prev1) or _has(RE_TIME, prev1)) and p1_neg == 0) else 0.0
    p1_task = 1.0 if ((_has(RE_TASK_KW, prev1) or _has(RE_DEADLINE, prev1)) and p1_neg == 0) else 0.0
    p1_dec = 1.0 if ((_has(RE_DECISION_KW, prev1) or _has(RE_DECISION_COMPARE, prev1)) and p1_neg == 0) else 0.0
    p1_issue = 1.0 if ((_has(RE_ISSUE_KW, prev1) or _has(RE_ISSUE_TECH, prev1)) and p1_neg == 0) else 0.0

    p_ctx_sched = 1.0 if (_has(RE_SCHED_KW, prev_join) or _has(RE_ALL_DAY, prev_join)) else 0.0
    p_ctx_dec = 1.0 if (_has(RE_DECISION_COMPARE, prev_join) or _has(RE_DECISION_KW, prev_join)) else 0.0
    p_ctx_issue = 1.0 if (_has(RE_ISSUE_KW, prev_join) or _has(RE_ISSUE_TECH, prev_join)) else 0.0
    p_ctx_neg = _has(RE_PAST_OR_NEG, prev_join)

    # 핵심 교호작용 피처
    sched_combo = 1.0 if ((cur_any_date or cur_time) and (cur_sched_kw > 0 or cur_all_day > 0) and cur_past_neg == 0) else 0.0
    task_combo = 1.0 if (cur_task_kw > 0 and (cur_deadline > 0 or cur_future > 0 or cur_question > 0) and cur_sched_kw == 0 and cur_past_neg == 0) else 0.0
    dec_combo = 1.0 if ((cur_dec_kw > 0 or cur_dec_cmp > 0) and cur_sched_kw == 0 and cur_past_neg == 0) else 0.0
    issue_combo = 1.0 if (
        cur_past_neg == 0
        and (cur_issue_tech > 0 or cur_issue_repro > 0 or cur_issue_kw >= 2 or (cur_issue_kw == 1 and cur_len >= 0.08))
    ) else 0.0

    ack_after_sched = 1.0 if (cur_ack > 0 and p1_sched > 0 and cur_past_neg == 0) else 0.0
    ack_after_task = 1.0 if (cur_ack > 0 and p1_task > 0 and p1_sched == 0 and cur_past_neg == 0) else 0.0
    ack_after_dec = 1.0 if (cur_ack > 0 and p1_dec > 0 and p1_sched == 0 and cur_past_neg == 0) else 0.0
    ack_after_issue = 1.0 if (cur_ack > 0 and p1_issue > 0 and p1_sched == 0 and cur_past_neg == 0) else 0.0
    short_after_sched = 1.0 if (cur_is_short > 0 and p1_sched > 0 and cur_past_neg == 0) else 0.0
    time_without_neg = 1.0 if ((cur_any_date > 0 or cur_time > 0) and cur_past_neg == 0) else 0.0
    sched_topic_opener = 1.0 if (cur_sched_kw > 0 and cur_sched_act > 0 and cur_past_neg == 0) else 0.0
    same_sender_as_prev = 1.0 if (sender and prev_senders and sender == prev_senders[-1]) else 0.0

    return [
        cur_abs_date, cur_rel_date, cur_any_date, cur_time, cur_all_day,
        min(cur_sched_kw, 5.0), min(cur_sched_act, 5.0), min(cur_task_kw, 5.0), cur_deadline,
        min(cur_dec_kw, 5.0), min(cur_dec_cmp, 5.0),
        min(cur_issue_kw, 5.0), min(cur_issue_tech, 5.0), cur_issue_repro,
        cur_ack, cur_cancel_upd, min(cur_past_neg, 5.0), cur_question, cur_future,
        cur_len, cur_is_short,
        p1_neg, p1_sched, p1_task, p1_dec, p1_issue,
        p_ctx_sched, p_ctx_dec, p_ctx_issue, p_ctx_neg,
        sched_combo, task_combo, dec_combo, issue_combo,
        ack_after_sched, ack_after_task, ack_after_dec, ack_after_issue,
        short_after_sched, time_without_neg, sched_topic_opener, same_sender_as_prev,
    ]


class RuleFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X: Sequence[SampleRecord], y=None):
        return self

    def transform(self, X: Sequence[SampleRecord]) -> np.ndarray:
        rows = [
            extract_single_rule_vector(r.text, r.prev_texts, r.sender, r.prev_senders)
            for r in X
        ]
        return np.asarray(rows, dtype=np.float32)


class CurrentTextExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X: Sequence[SampleRecord], y=None):
        return self

    def transform(self, X: Sequence[SampleRecord]) -> list[str]:
        return [r.text for r in X]


class ContextTextExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X: Sequence[SampleRecord], y=None):
        return self

    def transform(self, X: Sequence[SampleRecord]) -> list[str]:
        return [" ".join(r.prev_texts[-2:]) if r.prev_texts else "" for r in X]


def rule_only_predict_proba(rec: SampleRecord) -> dict[str, float]:
    """M1: 순수 규칙 기반 5-class 베이스라인."""
    v = extract_single_rule_vector(rec.text, rec.prev_texts, rec.sender, rec.prev_senders)
    cur_any_date, cur_time, cur_all_day = v[2], v[3], v[4]
    cur_sched_kw, cur_sched_act, cur_task_kw, cur_deadline = v[5], v[6], v[7], v[8]
    cur_dec_kw, cur_dec_cmp = v[9], v[10]
    cur_issue_kw, cur_issue_tech, cur_issue_repro = v[11], v[12], v[13]
    cur_cancel_upd, cur_past_neg = v[15], v[16]
    p_ctx_sched = v[26]
    sched_combo, task_combo, dec_combo, issue_combo = v[30], v[31], v[32], v[33]
    ack_sched, ack_task, ack_dec, ack_issue = v[34], v[35], v[36], v[37]
    sched_opener = v[40]

    sched_s = (
        2.6 * sched_combo + 1.9 * cur_all_day + 1.2 * min(cur_sched_kw, 2.0)
        + 0.8 * cur_time + 0.6 * cur_any_date + 0.9 * cur_cancel_upd
        + 1.6 * ack_sched + 1.2 * sched_opener + 0.5 * cur_sched_act * p_ctx_sched
        - 2.4 * min(cur_past_neg, 2.0)
    )
    task_s = (
        2.5 * task_combo + 1.3 * min(cur_task_kw, 2.0) + 1.2 * cur_deadline
        + 1.6 * ack_task - 1.0 * cur_sched_kw - 2.0 * min(cur_past_neg, 2.0)
    )
    dec_s = (
        2.5 * dec_combo + 1.4 * min(cur_dec_kw, 2.0) + 1.2 * min(cur_dec_cmp, 2.0)
        + 1.6 * ack_dec - 1.0 * cur_sched_kw - 2.0 * min(cur_past_neg, 2.0)
    )
    issue_s = (
        2.6 * issue_combo + 1.4 * min(cur_issue_kw, 2.0) + 1.5 * min(cur_issue_tech, 2.0)
        + 1.2 * cur_issue_repro + 1.5 * ack_issue - 2.2 * min(cur_past_neg, 2.0)
    )
    chat_s = 1.6 + 1.6 * min(cur_past_neg, 2.0) - 0.5 * max(sched_s, task_s, dec_s, issue_s)

    arr = np.array([chat_s, sched_s, task_s, dec_s, issue_s], dtype=np.float64)
    arr -= arr.max()
    ex = np.exp(arr)
    probs = ex / ex.sum()
    return {
        "chitchat": float(probs[0]),
        "schedule": float(probs[1]),
        "task": float(probs[2]),
        "decision": float(probs[3]),
        "issue": float(probs[4]),
    }
