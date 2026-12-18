"""14개 카테고리 5,000개 메시지 ML 학습/평가 데이터셋 생성기 (수정 계획서 v2 준수).

- 14개 카테고리, 정확히 1,000대화 / 5,000메시지
- 원천 multi-label: is_schedule, is_task, is_decision, is_issue (모두 0이면 chitchat)
- 5-class 단일 라벨 변환 우선순위: schedule > issue > task > decision > chitchat
- 대화(conv_id) 단위 Stratified Split: Train 700 / Val 150 / Test 150 (70/15/15%)
- 기존 dummy_chats_500.json과 Zero-Overlap (완전 일치 0건 & 3-gram Jaccard >= 0.8 0건) 자동 검증/회피
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

SEED = 42
BASE_NOW = "2026-12-17T10:00:00+09:00"
HOLDOUT_500_PATH = Path(__file__).resolve().parent / "dummy_chats_500.json"

SENDERS = [
    "민준", "서윤", "도현", "지아", "시우", "하린", "주원", "채원", "예준", "소율",
    "건우", "윤서", "우진", "다은", "준서", "유나", "선우", "지민", "연우", "수아",
]

EVENT_TITLES = [
    "스프린트 플래닝", "백엔드 기술 회의", "프론트엔드 동기화 미팅", "인프라 점검 회의",
    "제품 리뷰", "OKR 중간 점검", "DB 마이그레이션 논의", "API 스펙 협의",
    "신규 기능 시연", "보안 감사 미팅", "파트너사 미팅", "외부 업체 협의",
    "팀 타운홀", "분기 회고 미팅", "UX 사용성 테스트", "모바일 릴리즈 회의",
    "장애 회고 미팅", "성능 튜닝 워크샵", "채용 면접", "신입 오리엔테이션",
    "팀 점심 모임", "송년 저녁 식사", "커피챗", "사내 기술 세미나",
    "데이터 분석 공유회", "클라우드 비용 리뷰", "디자인 시스템 논의", "QA 테스트 킥오프",
    "고객 인터뷰", "경영진 보고",
]

ALL_DAY_TITLES = [
    "연차", "반차", "여름 휴가", "겨울 휴가", "부산 출장", "대전 출장", "제주 워크샵",
    "강원도 팀 워크샵", "사내 해커톤", "개발자 컨퍼런스", "창립기념일 휴무",
    "재택근무", "건강검진", "외부 교육", "예비군 훈련", "가족 행사 휴가",
]

LOCATIONS = [
    "1층 라운지", "2층 소회의실", "3층 중회의실", "4층 대회의실", "6층 미팅룸 B",
    "회의실 1", "회의실 2", "회의실 3", "본사 세미나실", "판교 오피스",
    "강남 공유오피스", "구글밋", "줌", "슬랙 허들", "팀즈",
    "역삼역 카페", "선릉 고깃집", "을지로 식당", "여의도 컨퍼런스홀", "코엑스",
    "시청 인근 카페", "성수 스튜디오", "광화문 오피스",
]

TASK_ITEMS = [
    "로그인 토큰 만료 로직 수정", "API 명세서 Swagger 업데이트", "PR #142 코드 리뷰",
    "배포 스크립트 환경변수 정리", "테스트 커버리지 누락 케이스 보강", "DB 인덱스 마이그레이션 스크립트 작성",
    "로깅 포맷 통일 작업", "결제 모듈 예외 처리 보완", "프론트엔드 반응형 레이아웃 보정",
    "성능 프로파일링 결과 정리", "고객사 문의 메일 회신", "주간 업무 보고서 작성",
    "AWS 비용 리포트 공유", "도커 이미지 용량 최적화", "CI 빌드 캐시 설정 추가",
    "신규 입사자 계정 권한 발급", "피그마 시안 피드백 남기기", "QA 티켓 우선순위 분류",
    "알림톡 템플릿 문구 검수", "보안 취약점 패치 적용", "README 설치 가이드 갱신",
    "모니터링 알람 임계치 조정", "스테이징 서버 데이터 초기화", "릴리즈 노트 초안 작성",
    "외부 API 키 로테이션", "검색 쿼리 슬로우 로그 분석", "사용자 권한 매트릭스 정리",
    "웹훅 재시도 로직 검증", "모바일 푸시 테스트 진행", "데이터 백업 주기 확인",
]

DECISION_PAIRS = [
    ("메인 DB", "PostgreSQL", "MySQL"),
    ("상태관리 라이브러리", "Zustand", "Redux Toolkit"),
    ("인증 방식", "JWT + Refresh Cookie", "세션 기반 인증"),
    ("메시지 브로커", "Kafka", "RabbitMQ"),
    ("프론트 프레임워크", "Next.js", "Vite + React"),
    ("캐시 전략", "Redis Write-Through", "인메모리 로컬 캐시"),
    ("배포 전략", "Blue-Green 무중단 배포", "Rolling 배포"),
    ("API 프로토콜", "REST JSON", "gRPC"),
    ("로그 수집 스택", "Loki + Grafana", "ELK 스택"),
    ("브랜치 전략", "Trunk-Based Development", "Git-Flow"),
    ("컨테이너 오케스트레이션", "Kubernetes", "Docker Compose"),
    ("검색 엔진", "OpenSearch", "pgvector 하이브리드"),
    ("파일 스토리지", "S3 호환 오브젝트 스토리지", "로컬 NFS 볼륨"),
    ("모바일 아키텍처", "Flutter 단일 코드베이스", "네이티브 이원화"),
    ("결제 PG사", "토스페이먼츠", "포트원 멀티 PG"),
]

ISSUE_SYMPTOMS = [
    ("회원가입 버튼 누르면", "500 에러가 발생해요"),
    ("결제 완료 화면에서", "무한 로딩에 걸려서 안 넘어가요"),
    ("모바일 사파리에서 로그인할 때", "401 Unauthorized 에러가 반복돼요"),
    ("파일 업로드 10MB 넘기면", "502 Bad Gateway 뜨면서 멈춰요"),
    ("검색창에 특수문자 입력하면", "NullPointerException 나면서 페이지가 깨져요"),
    ("알림 목록 스크롤할 때", "중복 항목이 계속 렌더링되는 버그가 있어요"),
    ("대시보드 차트 필터 바꾸면", "응답이 8초 넘게 걸려서 너무 느려요"),
    ("비밀번호 재설정 메일 링크 클릭 시", "404 Not Found 화면으로 이동해요"),
    ("채팅방 이미지 붙여넣기 하면", "미리보기가 안 뜨고 콘솔에 TypeError가 찍혀요"),
    ("엑셀 내보내기 실행할 때", "한글 인코딩이 깨져서 다운로드돼요"),
    ("권한 없는 사용자가 관리자 URL 접근 시", "403 대신 500 Internal Server Error가 떨어져요"),
    ("다크모드 전환하면", "모달 텍스트 색상이 배경이랑 겹쳐서 안 보여요"),
    ("프로필 사진 변경 후 새로고침하면", "이전 이미지가 캐시돼서 반영이 안 돼요"),
    ("대량 데이터 조회 API 호출 시", "TimeoutException으로 요청이 끊겨요"),
    ("사이드바 메뉴 접기 버튼이", "태블릿 해상도에서 아예 클릭이 안 돼요"),
]

DATE_ABS = [
    "12월 18일", "12월 19일", "12월 21일", "12월 22일", "12월 23일",
    "12월 24일", "12월 26일", "12월 28일", "12월 29일", "12월 30일",
    "1월 4일", "1월 5일", "1월 6일", "1월 8일", "1월 12일",
    "12/18", "12/21", "12/22", "12/23", "12/29", "1/5",
]

DATE_REL = [
    "내일", "모레", "글피", "이번주 금요일", "이번주 토요일",
    "다음주 월요일", "다음주 화요일", "다음주 수요일", "다음주 목요일", "다음주 금요일",
    "다다음주 월요일", "돌아오는 화요일", "이번 금요일", "내일모레",
]

TIMES_FULL = [
    "오전 9시", "오전 9시 30분", "오전 10시", "오전 10시 30분", "오전 11시",
    "낮 12시", "오후 1시", "오후 1시 30분", "오후 2시", "오후 2시 30분",
    "오후 3시", "오후 3시 30분", "오후 4시", "오후 4시 30분", "오후 5시",
    "저녁 6시", "저녁 6시 30분", "저녁 7시", "밤 9시", "14시", "15시 30분", "10:30", "16:00",
]

TIMES_BIZ = ["1시", "1시 반", "2시", "2시 반", "3시", "3시 반", "4시", "4시 반", "5시", "10시", "11시"]

TIME_RANGES = [
    "오전 10시부터 11시까지", "오전 10시 30분부터 12시까지", "오후 1시부터 2시까지",
    "오후 2시부터 3시까지", "오후 2시부터 3시 30분까지", "오후 3시부터 4시까지",
    "오후 4시부터 5시 30분까지", "14:00~15:00", "10:00~11:30", "저녁 6시 반부터 8시까지",
]

DEADLINES = [
    "오늘 퇴근 전까지", "내일 오전까지", "내일 오후 5시까지", "이번주 금요일까지",
    "수요일 오전까지", "월요일 출근 전까지", "이번주 안으로", "금요일 오후 3시까지",
    "목요일 점심 전까지", "모레까지", "오늘 중으로", "내일 점심 전까지",
]

OPENERS_CHITCHAT = [
    "안녕하세요 다들 오전에 힘내봅시다!",
    "오늘 사무실 공기가 좀 건조하네요",
    "다들 오전 커피 마셨어요?",
    "방금 점심 먹고 산책 좀 하고 왔어요",
    "오늘 바깥 바람이 꽤 매섭네요",
    "벌써 오후 시간대네요 시간 정말 빨라요",
    "다들 오늘 컨디션 어떠세요?",
    "오전 업무 정리하느라 수고 많으셨어요",
    "오늘 사무실 난방이 꽤 따뜻하네요",
    "주말 동안 푹 쉬셨나요?",
    "잠깐 눈 좀 쉬고 스트레칭 해야겠어요",
    "방금 내려온 드립커피 향이 좋네요",
]

CLOSERS_CHITCHAT = [
    "오늘 저녁 메뉴 추천 좀 해주세요!",
    "환절기라 목 관리 잘하세요~",
    "오후 시간도 힘내봅시다!",
    "다들 수고 많으셔요 ㅎㅎ",
    "점심 식사 맛있게 하세요~",
    "잠시 뒤에 라운지에서 커피 한 잔 해요",
    "오늘 정시 퇴근 기원합니다!",
    "퇴근길 추우니까 겉옷 꼭 챙기세요",
    "남은 하루도 화이팅입니다~",
    "감사해요 좋은 오후 보내세요",
    "벌써 출출해지네요 ㅋㅋ",
    "참고 링크는 나중에 스레드에 달아둘게요",
]

SCHED_ACKS = [
    "네 알겠습니다! 그때 참석하겠습니다.",
    "확인했어요~ 제 일정표에 바로 등록할게요.",
    "좋습니다 그때 회의실로 들어가겠습니다.",
    "네 그 시간대 비워두겠습니다!",
    "알겠습니다 저도 참석 가능해요.",
    "넵 일정 확인했습니다!",
    "오 좋아요 그때 뵙겠습니다.",
    "네네 캘린더에 메모해두겠습니다.",
    "참석할게요 일정 공유 감사드려요!",
    "저도 그 시간 괜찮습니다~",
]

TASK_ACKS = [
    "네 제가 담당해서 마무리 후 올려둘게요.",
    "알겠습니다 작업 끝나는 대로 공유드릴게요!",
    "넵 확인했습니다 바로 착수하겠습니다.",
    "오케이 그건 제가 맡아서 처리해둘게요.",
    "알겠어요 완료되면 채팅으로 말씀드릴게요.",
    "네 수정해서 PR 올려두겠습니다.",
    "확인했어요 기한 맞춰서 끝내놓겠습니다!",
]


@dataclass
class MsgItem:
    msg_id: str
    sender: str
    text: str
    is_schedule: bool
    is_task: bool
    is_decision: bool
    is_issue: bool
    gt_label: str  # schedule | issue | task | decision | chitchat
    gt_is_schedule: bool
    thread_key: str | None = None


@dataclass
class ConvItem:
    conv_id: str
    category: str
    split: str  # train | val | test
    messages: list[MsgItem] = field(default_factory=list)


def to_single_label(is_s: bool, is_t: bool, is_d: bool, is_i: bool) -> str:
    """5-class 단일 라벨 우선순위: schedule > issue > task > decision > chitchat."""
    if is_s:
        return "schedule"
    if is_i:
        return "issue"
    if is_t:
        return "task"
    if is_d:
        return "decision"
    return "chitchat"


def _mk(sender: str, text: str, s: bool = False, t: bool = False, d: bool = False, i: bool = False, tk: str | None = None):
    return (sender, text, s, t, d, i, tk)


def _pick_senders(rng: random.Random, k: int = 3) -> list[str]:
    return rng.sample(SENDERS, k)


def _add_noise(rng: random.Random, text: str) -> str:
    r = rng.random()
    if r < 0.12 and text.endswith("."):
        return text[:-1]
    if r < 0.22 and text.endswith("."):
        return text[:-1] + "~"
    if r < 0.30 and text.endswith("."):
        return text[:-1] + "!"
    return text


# ===================================================================== 14개 카테고리 생성기

def _gen_simple_single(rng: random.Random):
    s1, s2 = _pick_senders(rng, 2)
    title = rng.choice(EVENT_TITLES)
    dt = rng.choice(DATE_ABS)
    tm = rng.choice(TIME_RANGES if rng.random() < 0.5 else TIMES_FULL)
    loc = rng.choice(LOCATIONS)
    templates = [
        f"{dt} {tm}에 {loc}에서 {title} 합니다.",
        f"{title} 일정 공유드려요. {dt} {tm}, 장소는 {loc}입니다.",
        f"{dt} {tm} {loc}에서 {title} 진행할게요.",
        f"다들 {dt} {tm}에 {title} 있는 거 기억하시죠? {loc}에서 만나요.",
        f"{title} 잡혔습니다! {dt} {tm} ({loc})",
    ]
    return [
        _mk(s1, rng.choice(OPENERS_CHITCHAT)),
        _mk(s1, _add_noise(rng, rng.choice(templates)), s=True, tk="sched_1"),
        _mk(s2, rng.choice(SCHED_ACKS), s=True, tk="sched_1"),
        _mk(s2, rng.choice(CLOSERS_CHITCHAT)),
    ]


def _gen_multiturn_negotiation(rng: random.Random):
    s1, s2, s3 = _pick_senders(rng, 3)
    title = rng.choice(EVENT_TITLES)
    dt = rng.choice(DATE_REL + DATE_ABS)
    t1, t2 = rng.sample(TIMES_BIZ, 2)
    loc = rng.choice(LOCATIONS)
    if rng.random() < 0.35:
        # 날짜 없는 첫 화두 던지기 패턴 포함
        opener = rng.choice([
            f"우리 {title} 시간 한번 잡아야 해요",
            f"이번에 {title} 논의 좀 같이 해야죠",
            f"{title} 일정 조율할까요?",
        ])
        first = _mk(s1, _add_noise(rng, opener), s=True, tk="sched_1")
    else:
        first = _mk(s1, rng.choice(OPENERS_CHITCHAT))

    ask = rng.choice([
        f"{title} 언제 할까요? {dt} {t1} 어때요?",
        f"{dt} 오후 {t1}에 {title} 괜찮으세요?",
        f"{dt} {t1}에 {title} 하려고 하는데 다들 시간 되시나요?",
    ])
    reject = rng.choice([
        f"{t1}는 다른 미팅이 있어서 {t2}는 어떠세요?",
        f"저는 {t1}에 외근이라 {t2}로 옮길 수 있을까요?",
        f"앗 {t1}는 좀 빠듯해요. {t2} 괜찮나요?",
    ])
    agree = rng.choice([
        f"저는 {t2} 괜찮습니다!",
        f"{t2} 좋아요 가능합니다~",
        f"네 저도 {t2}가 더 편해요.",
    ])
    confirm = rng.choice([
        f"그럼 {dt} {t2}, {loc}에서 {title} 하는 걸로 확정할게요.",
        f"좋습니다! {dt} {t2} {loc}으로 확정합니다.",
        f"오케이 그럼 {dt} {t2}에 {loc}에서 봬요.",
    ])
    return [
        first,
        _mk(s1, _add_noise(rng, ask), s=True, tk="sched_1"),
        _mk(s2, _add_noise(rng, reject), s=True, tk="sched_1"),
        _mk(s3, _add_noise(rng, agree), s=True, tk="sched_1"),
        _mk(s1, _add_noise(rng, confirm), s=True, tk="sched_1"),
        _mk(s2, rng.choice(CLOSERS_CHITCHAT)),
    ]


def _gen_time_or_loc_update(rng: random.Random):
    s1, s2, s3 = _pick_senders(rng, 3)
    title = rng.choice(EVENT_TITLES)
    dt = rng.choice(DATE_ABS + DATE_REL)
    t1, t2 = rng.sample(TIMES_FULL, 2)
    l1, l2 = rng.sample(LOCATIONS, 2)
    if rng.random() < 0.5:
        upd = f"죄송한데 급한 일정이 생겨서 {title} 시간을 {t2}로 변경해도 될까요?"
        confirm = f"네 {t2}로 바꿀게요. 장소는 그대로 {l1}입니다."
    else:
        upd = f"앗 {l1} 예약이 겹쳤네요. {title} 장소를 {l2}로 옮기겠습니다!"
        confirm = f"네 {l2}로 변경된 거 확인했어요."
    return [
        _mk(s1, f"{dt} {t1}에 {l1}에서 {title} 있습니다.", s=True, tk="sched_1"),
        _mk(s2, rng.choice(SCHED_ACKS), s=True, tk="sched_1"),
        _mk(s1, _add_noise(rng, upd), s=True, tk="sched_1"),
        _mk(s3, _add_noise(rng, confirm), s=True, tk="sched_1"),
        _mk(s2, "알겠습니다 수정된 내용으로 일정 바꿔둘게요!", s=True, tk="sched_1"),
        _mk(s3, rng.choice(CLOSERS_CHITCHAT)),
    ]


def _gen_all_day(rng: random.Random):
    s1, s2 = _pick_senders(rng, 2)
    title = rng.choice(ALL_DAY_TITLES)
    dt = rng.choice(DATE_ABS + DATE_REL)
    templates = [
        f"저 {dt}에 {title}입니다. 급한 일 있으면 메시지로 남겨주세요!",
        f"{dt} 하루 종일 {title} 일정 잡혀있어요.",
        f"공지드려요~ {dt}는 팀 전체 {title} 날입니다.",
        f"{dt}에 {title} 갑니다. 자리 비울 예정이에요.",
        f"참고로 저 {dt} {title} 신청했어요!",
    ]
    acks = [
        "네 확인했습니다 푹 쉬세요!",
        "알겠습니다~ 일정표에 적어둘게요.",
        "넵 잘 다녀오세요!",
        "확인했어요 공유 감사합니다.",
    ]
    return [
        _mk(s1, rng.choice(OPENERS_CHITCHAT)),
        _mk(s1, _add_noise(rng, rng.choice(templates)), s=True, tk="sched_1"),
        _mk(s2, rng.choice(acks), s=True, tk="sched_1"),
        _mk(s2, rng.choice(CLOSERS_CHITCHAT)),
    ]


def _gen_missing_date(rng: random.Random):
    s1, s2 = _pick_senders(rng, 2)
    title = rng.choice(EVENT_TITLES)
    tm = rng.choice(TIMES_FULL)
    loc = rng.choice(LOCATIONS)
    templates = [
        f"우리 {title} {tm}에 {loc}에서 하기로 한 거 맞죠?",
        f"{title}은 {tm}에 {loc}에서 진행할게요. 날짜는 곧 정하죠.",
        f"{tm}에 {title} 잡아야 하는데 요일은 언제가 좋을까요?",
        f"{title} 시간은 {tm}으로 맞췄고 장소는 {loc}입니다.",
    ]
    return [
        _mk(s1, rng.choice(OPENERS_CHITCHAT)),
        _mk(s1, _add_noise(rng, rng.choice(templates)), s=True, tk="sched_1"),
        _mk(s2, "네 시간은 괜찮은데 날짜 확정되면 알려주세요!", s=True, tk="sched_1"),
        _mk(s2, rng.choice(CLOSERS_CHITCHAT)),
    ]


def _gen_relative_and_biz(rng: random.Random):
    s1, s2, s3 = _pick_senders(rng, 3)
    title = rng.choice(EVENT_TITLES)
    dt = rng.choice(DATE_REL)
    tm = rng.choice(TIMES_BIZ)
    loc = rng.choice(LOCATIONS)
    templates = [
        f"{dt} {tm}에 {loc}에서 {title} 합시다.",
        f"{title} {dt} {tm}으로 잡았어요 ({loc}).",
        f"다들 {dt} {tm}에 {title} 괜찮으시죠?",
        f"{dt} {tm}에 잠깐 {title} 해요~ {loc}입니다.",
    ]
    return [
        _mk(s1, rng.choice(OPENERS_CHITCHAT)),
        _mk(s1, _add_noise(rng, rng.choice(templates)), s=True, tk="sched_1"),
        _mk(s2, rng.choice(SCHED_ACKS), s=True, tk="sched_1"),
        _mk(s3, "저도 참석할게요!", s=True, tk="sched_1"),
        _mk(s2, rng.choice(CLOSERS_CHITCHAT)),
    ]


def _gen_cancelled(rng: random.Random):
    s1, s2 = _pick_senders(rng, 2)
    title = rng.choice(EVENT_TITLES)
    dt = rng.choice(DATE_ABS + DATE_REL)
    tm = rng.choice(TIMES_FULL)
    if rng.random() < 0.6:
        return [
            _mk(s1, f"{dt} {tm}에 {title} 예정이었죠?", s=True, tk="sched_1"),
            _mk(s2, "네 맞아요 준비하고 있었어요.", s=True, tk="sched_1"),
            _mk(s1, f"방금 사정이 생겨서 이번 {title}은 취소하기로 했습니다.", s=True, tk="sched_1"),
            _mk(s2, "아 취소됐군요 알겠습니다!", s=True, tk="sched_1"),
            _mk(s1, rng.choice(CLOSERS_CHITCHAT)),
        ]
    return [
        _mk(s1, f"{dt}쯤에 {title} 한번 하면 어떨까요?", s=True, tk="sched_1"),
        _mk(s2, "그날은 다들 일정이 빡빡해서 어려울 것 같아요 ㅠㅠ", s=True, tk="sched_1"),
        _mk(s1, "아 그럼 이번엔 보류하고 나중에 다시 잡아요.", s=True, tk="sched_1"),
        _mk(s2, "네 여유될 때 다시 얘기해요!", s=True, tk="sched_1"),
        _mk(s1, rng.choice(CLOSERS_CHITCHAT)),
    ]


def _gen_multi_event(rng: random.Random):
    s1, s2, s3 = _pick_senders(rng, 3)
    t1, t2 = rng.sample(EVENT_TITLES, 2)
    d1, d2 = rng.sample(DATE_ABS + DATE_REL, 2)
    tm1, tm2 = rng.sample(TIMES_FULL, 2)
    l1, l2 = rng.sample(LOCATIONS, 2)
    return [
        _mk(s1, "이번 주 주요 행사 두 가지 안내드립니다!"),
        _mk(s1, f"먼저 {d1} {tm1}에 {l1}에서 {t1} 진행합니다.", s=True, tk="sched_1"),
        _mk(s2, f"네 {t1} 참석할게요.", s=True, tk="sched_1"),
        _mk(s3, f"그리고 {d2} {tm2}에는 {l2}에서 {t2} 잡혀있어요.", s=True, tk="sched_2"),
        _mk(s2, f"{t2}도 확인했습니다!", s=True, tk="sched_2"),
        _mk(s1, rng.choice(CLOSERS_CHITCHAT)),
    ]


def _gen_task(rng: random.Random):
    s1, s2, s3 = _pick_senders(rng, 3)
    item = rng.choice(TASK_ITEMS)
    has_dl = rng.random() < 0.7
    dl = rng.choice(DEADLINES)
    if has_dl:
        ask = rng.choice([
            f"{s2}님, {dl} {item} 부탁드려요.",
            f"{item}은 제가 {dl} 만들게요.",
            f"혹시 {item} 확인 좀 해주실 수 있나요? {dl} 필요해요.",
            f"제가 {dl} {item} 마무리해서 공유드릴게요.",
            f"{item} 잊지 말고 {dl} 올려주세요!",
        ])
    else:
        ask = rng.choice([
            f"이번 스프린트에 {item} 꼭 처리해야 해요.",
            f"{s2}님 {item} 담당해주실 수 있나요?",
            f"할 일 추가합니다: {item} 진행 부탁해요.",
            f"제가 {item} 맡아서 작업해둘게요.",
        ])
    followup = rng.choice([
        "체크리스트에 추가해두겠습니다!",
        "진행하면서 막히는 부분 있으면 공유할게요.",
        "우선순위 높음으로 태스크 올려둘게요.",
    ])
    return [
        _mk(s1, rng.choice(OPENERS_CHITCHAT)),
        _mk(s1, _add_noise(rng, ask), t=True, tk="task_1"),
        _mk(s2, rng.choice(TASK_ACKS), t=True, tk="task_1"),
        _mk(s3, _add_noise(rng, followup), t=True, tk="task_1"),
        _mk(s1, rng.choice(CLOSERS_CHITCHAT)),
    ]


def _gen_decision(rng: random.Random):
    s1, s2, s3 = _pick_senders(rng, 3)
    topic, opt_a, opt_b = rng.choice(DECISION_PAIRS)
    propose = rng.choice([
        f"{topic}은 {opt_a} vs {opt_b} 중에 어떤 걸로 갈까요?",
        f"이번 프로젝트 {topic} 선택해야 하는데 {opt_a}랑 {opt_b} 중 뭐가 나을까요?",
        f"{topic} 관련해서 {opt_a}로 도입할지 {opt_b}로 할지 의견 주세요.",
    ])
    opinion = rng.choice([
        f"운영 안정성 생각하면 {opt_a} 쪽이 훨씬 유리할 것 같아요.",
        f"팀 러닝커브 고려하면 {opt_a}로 가는 게 맞다고 봅니다.",
        f"{opt_b}보다 {opt_a}가 확장성 면에서 좋아 보여요.",
    ])
    decide = rng.choice([
        f"그럼 {topic}은 {opt_a}로 가죠!",
        f"좋아요 {topic}은 {opt_a}로 확정합시다.",
        f"다들 동의하시면 {opt_a}로 최종 결정할게요.",
    ])
    confirm = rng.choice([
        "좋아요 그걸로 확정!",
        "네 이견 없습니다 그걸로 결정하죠.",
        "동의합니다 그대로 진행해요!",
        "넵 확정된 내용 문서에 기록해둘게요.",
    ])
    return [
        _mk(s1, _add_noise(rng, propose), d=True, tk="dec_1"),
        _mk(s2, _add_noise(rng, opinion), d=True, tk="dec_1"),
        _mk(s3, _add_noise(rng, decide), d=True, tk="dec_1"),
        _mk(s1, _add_noise(rng, confirm), d=True, tk="dec_1"),
        _mk(s2, rng.choice(CLOSERS_CHITCHAT)),
    ]


def _gen_issue(rng: random.Random):
    s1, s2, s3 = _pick_senders(rng, 3)
    cond, sym = rng.choice(ISSUE_SYMPTOMS)
    report = rng.choice([
        f"운영 환경에서 {cond} {sym}",
        f"방금 테스트하다 발견했는데 {cond} {sym}",
        f"버그 제보합니다! {cond} {sym}",
        f"고객 문의 들어왔는데 {cond} {sym}",
    ])
    repro = rng.choice([
        "저도 방금 재현해보니 똑같은 에러 로그가 찍히네요.",
        "크롬 최신 버전에서도 동일하게 재현됩니다.",
        "서버 로그 보니까 스택트레이스가 계속 쌓이고 있어요.",
    ])
    triage = rng.choice([
        "심각도 높음으로 GitHub 이슈 등록해야겠네요.",
        "재현 조건 정리해서 이슈 티켓 올려둘게요!",
        "이건 핫픽스 대상이라 바로 이슈화합시다.",
    ])
    return [
        _mk(s1, rng.choice(OPENERS_CHITCHAT)),
        _mk(s1, _add_noise(rng, report), i=True, tk="issue_1"),
        _mk(s2, _add_noise(rng, repro), i=True, tk="issue_1"),
        _mk(s3, _add_noise(rng, triage), i=True, tk="issue_1"),
        _mk(s1, rng.choice(CLOSERS_CHITCHAT)),
    ]


def _gen_mixed_work_items(rng: random.Random):
    """일정 + Task + Decision + Issue가 섞이고 multi-label 메시지도 포함."""
    s1, s2, s3 = _pick_senders(rng, 3)
    ev = rng.choice(EVENT_TITLES)
    dt = rng.choice(DATE_ABS + DATE_REL)
    tm = rng.choice(TIMES_FULL)
    loc = rng.choice(LOCATIONS)
    item = rng.choice(TASK_ITEMS)
    dl = rng.choice(DEADLINES)
    topic, opt_a, _ = rng.choice(DECISION_PAIRS)
    cond, sym = rng.choice(ISSUE_SYMPTOMS)

    mode = rng.random()
    if mode < 0.5:
        # issue + task multi-label 포함
        return [
            _mk(s1, f"{dt} {tm}에 {loc}에서 {ev} 진행합니다.", s=True, tk="sched_1"),
            _mk(s2, rng.choice(SCHED_ACKS), s=True, tk="sched_1"),
            _mk(s3, f"아 참고로 {cond} {sym}", i=True, tk="issue_1"),
            _mk(s1, f"그 에러 나는 거 제가 {dl} 고쳐서 PR 올릴게요!", t=True, i=True, tk="task_1"),
            _mk(s2, f"그리고 {topic}은 논의대로 {opt_a}로 확정할게요.", d=True, tk="dec_1"),
        ]
    else:
        return [
            _mk(s1, f"{topic}은 성능 때문에 {opt_a}로 가기로 결정했습니다.", d=True, tk="dec_1"),
            _mk(s2, "좋아요 그걸로 확정합시다!", d=True, tk="dec_1"),
            _mk(s1, f"관련해서 {s3}님은 {dl} {item} 부탁드려요.", t=True, tk="task_1"),
            _mk(s3, f"네 {item} 진행할게요. 그리고 {dt} {tm}에 {loc}에서 {ev}도 잊지 마세요!", s=True, t=True, tk="sched_1"),
            _mk(s2, rng.choice(CLOSERS_CHITCHAT)),
        ]


def _gen_hard_negative(rng: random.Random):
    """날짜·시간·과거 시제·이미 해결된 에러 회고·과거 결정 언급·사적 할 일 함정."""
    s1, s2 = _pick_senders(rng, 2)
    ev = rng.choice(EVENT_TITLES)
    tm = rng.choice(TIMES_FULL)
    dt = rng.choice(DATE_ABS)
    topic, opt_a, _ = rng.choice(DECISION_PAIRS)
    patterns = [
        [
            _mk(s1, f"지난번 {tm}에 했던 {ev} 진짜 길었죠"),
            _mk(s2, "맞아요 예상보다 훨씬 오래 걸렸어요"),
            _mk(s1, "그래도 마무리는 깔끔하게 돼서 다행이에요"),
            _mk(s2, "정리하느라 애쓰셨어요 ㅎㅎ"),
            _mk(s1, "이따가 따뜻한 차 한 잔 하시죠"),
        ],
        [
            _mk(s1, "내일 새벽 기온이 영하 9도까지 내려간대요!"),
            _mk(s2, "와 엄청 춥겠네요 두꺼운 패딩 꺼내야겠다"),
            _mk(s1, "모레 오전엔 눈발도 날린다고 하더라고요"),
            _mk(s2, "아침 길 미끄럽지 않았으면 좋겠네요"),
            _mk(s1, "다들 목도리 꼭 챙겨 다니세요~"),
        ],
        [
            _mk(s1, f"어제 500 에러 났었던 거 다행히 깔끔하게 고쳐졌어요"),
            _mk(s2, "오 맞아요 로그 보니까 이제 에러 하나도 안 뜨더라고요"),
            _mk(s1, "작년에 비슷한 버그 터졌을 때보다 훨씬 빨리 잡았네요"),
            _mk(s2, "모니터링 덕분에 안심이 됩니다 ㅎㅎ"),
            _mk(s1, "고생 많으셨어요!"),
        ],
        [
            _mk(s1, f"작년에 {topic}을 {opt_a}로 정했던 게 지금 보니 신의 한 수였네요"),
            _mk(s2, "맞아요 그때 결정 덕분에 유지보수가 편해졌어요"),
            _mk(s1, "당시엔 고민 많았는데 결과적으로 대만족이에요"),
            _mk(s2, "확실히 좋은 선택이었죠 ㅎㅎ"),
            _mk(s1, "시간 참 빠르네요"),
        ],
        [
            _mk(s1, "퇴근하고 집에 가서 밀린 빨래랑 설거지 해야지 ㅠㅠ"),
            _mk(s2, "저도 오늘 마트 들러서 장 봐야 해요"),
            _mk(s1, "집안일은 해도 해도 끝이 없네요 ㅋㅋ"),
            _mk(s2, "주말에 대청소 한번 싹 해야겠어요"),
            _mk(s1, "화이팅입니다!"),
        ],
        [
            _mk(s1, f"벌써 {tm}인데 왜 이렇게 출출할까요 ㅋㅋ"),
            _mk(s2, "아침을 걸러서 그런가 봐요"),
            _mk(s1, "잠깐 내려가서 간식 좀 사올까 고민 중이에요"),
            _mk(s2, "저도 달달한 쿠키 땡기네요"),
            _mk(s1, "다녀올게요 ㅎㅎ"),
        ],
        [
            _mk(s1, f"올해 {dt}이 마침 연휴랑 이어지더라고요"),
            _mk(s2, "오 진짜 꿀같은 달력 배치네요!"),
            _mk(s1, "작년에도 이맘때쯤 국내 여행 다녀왔는데 좋았어요"),
            _mk(s2, "부럽네요 올해도 금방 지나가네요"),
            _mk(s1, "벌써 연말 분위기 나네요 ㅎㅎ"),
        ],
        [
            _mk(s1, f"나중에 여유 생기면 {ev} 같은 것도 해보면 좋겠네요"),
            _mk(s2, "맞아요 언젠가 한번 해보면 재밌을 것 같아요"),
            _mk(s1, "요즘 일정이 많아서 꿈도 못 꾸지만요 ㅋㅋ"),
            _mk(s2, "그러게요 ㅎㅎ 오후도 힘냅시다"),
            _mk(s1, "네 화이팅해요!"),
        ],
        [
            _mk(s1, "뭔 오류여 짬뽕이나 먹자"),
            _mk(s2, "ㅋㅋㅋ 인정 일단 밥부터 먹고 생각해요"),
            _mk(s1, "배고파서 코드가 눈에 안 들어와요"),
            _mk(s2, "탕수육도 하나 시킬까요?"),
            _mk(s1, "무조건이죠!"),
        ],
        [
            _mk(s1, "무슨 회의야 점심이나 먹으러 가자"),
            _mk(s2, "오 좋아요 오늘 국밥 어때요?"),
            _mk(s1, "버그 같은 소리 하네 커피나 한 잔 합시다"),
            _mk(s2, "ㅋㅋㅋ 잠깐 쉬었다가 하죠"),
            _mk(s1, "갑시다~"),
        ],
        [
            _mk(s1, "뭔 에러여 일단 밥 먹고 얘기해"),
            _mk(s2, "맞아 배고프면 일도 안 돼요"),
            _mk(s1, "할 일은 무슨 오늘은 치킨이나 시켜먹자"),
            _mk(s2, "오 야식 치킨 찬성입니다 ㅋㅋ"),
            _mk(s1, "퇴근하고 한잔해요~"),
        ],
    ]
    return rng.choice(patterns)


def _gen_pure_chitchat(rng: random.Random):
    s1, s2, s3 = _pick_senders(rng, 3)
    topics = [
        [
            _mk(s1, "다들 점심 식사 뭐 드실 계획이세요?"),
            _mk(s2, "저는 따끈한 순두부찌개 땡기네요"),
            _mk(s3, "오 순두부 좋죠! 계란 추가해서 먹으면 최고예요"),
            _mk(s1, "저는 오늘 닭가슴살 샐러드 싸왔어요"),
            _mk(s2, "식단 관리 대단하시네요~"),
        ],
        [
            _mk(s1, "라운지에 새로 들어온 원두 마셔보셨나요?"),
            _mk(s2, "방금 내려 마셨는데 산미가 적당하고 고소하더라고요"),
            _mk(s3, "오 저도 이따가 한 잔 뽑아 마셔야겠네요"),
            _mk(s1, "이번 원두 선택 아주 성공적인 듯해요 ㅎㅎ"),
            _mk(s2, "동의합니다 커피 맛집이네요"),
        ],
        [
            _mk(s1, "요즘 재미있게 보시는 유튜브 채널 있나요?"),
            _mk(s2, "최근에 요리 브이로그 채널 하나 빠져서 정주행 중이에요"),
            _mk(s3, "저는 여행 다큐멘터리 영상 틀어놓고 쉬는 게 좋더라고요"),
            _mk(s1, "오 둘 다 힐링되겠네요 저도 찾아봐야겠어요"),
            _mk(s2, "퇴근하고 보기 딱 좋아요~"),
        ],
        [
            _mk(s1, "손목 편한 버티컬 마우스 써보신 분 계신가요?"),
            _mk(s2, "처음 이틀만 어색하고 적응되면 손목 부담이 확 줄어요"),
            _mk(s3, "맞아요 장시간 코딩할 때 확실히 덜 피로하더라고요"),
            _mk(s1, "오 후기 감사합니다 이번 주에 하나 주문해봐야겠네요"),
            _mk(s2, "만족하실 거예요!"),
        ],
        [
            _mk(s1, "주말에 등산 다녀왔는데 단풍이 아직 조금 남아있더라고요"),
            _mk(s2, "우와 체력이 대단하시네요 어느 산 다녀오셨어요?"),
            _mk(s3, "공기 맑고 엄청 상쾌했겠어요!"),
            _mk(s1, "북한산 둘레길 천천히 걸었는데 기분 전환 최고였어요"),
            _mk(s2, "저도 날 풀리면 가보고 싶네요 ㅎㅎ"),
        ],
    ]
    return rng.choice(topics)


# 계획서 2절 테이블과 정확히 일치: 14개 카테고리, 1,000대화, 정확히 5,000메시지
CATEGORY_PLAN = [
    ("simple_single_event", 90, _gen_simple_single),                 #  90 * 4 = 360
    ("multiturn_negotiation", 90, _gen_multiturn_negotiation),       #  90 * 6 = 540
    ("time_or_location_update", 70, _gen_time_or_loc_update),        #  70 * 6 = 420
    ("all_day_event", 60, _gen_all_day),                             #  60 * 4 = 240
    ("missing_date_needs_info", 50, _gen_missing_date),              #  50 * 4 = 200
    ("relative_date_and_business_time", 70, _gen_relative_and_biz),  #  70 * 5 = 350
    ("cancelled_or_unconfirmed", 50, _gen_cancelled),                #  50 * 5 = 250
    ("multi_event_conversation", 40, _gen_multi_event),              #  40 * 6 = 240
    ("task_action_item", 100, _gen_task),                            # 100 * 5 = 500
    ("decision_record", 80, _gen_decision),                          #  80 * 5 = 400
    ("issue_report", 80, _gen_issue),                                #  80 * 5 = 400
    ("mixed_work_items", 80, _gen_mixed_work_items),                 #  80 * 5 = 400
    ("hard_negative_chitchat", 80, _gen_hard_negative),              #  80 * 5 = 400
    ("pure_chitchat", 60, _gen_pure_chitchat),                       #  60 * 5 = 300
]


def _norm_text(s: str) -> str:
    return re.sub(r"[^가-힣a-z0-9]", "", s.lower())


def _char_3grams(s: str) -> set[str]:
    n = _norm_text(s)
    if len(n) < 3:
        return {n} if n else set()
    return {n[i : i + 3] for i in range(len(n) - 2)}


def _load_holdout_index() -> tuple[set[str], list[set[str]]]:
    if not HOLDOUT_500_PATH.is_file():
        return set(), []
    raw = json.loads(HOLDOUT_500_PATH.read_text(encoding="utf-8"))
    exact: set[str] = set()
    grams: list[set[str]] = []
    for c in raw["conversations"]:
        for m in c["messages"]:
            nt = _norm_text(m["text"])
            exact.add(nt)
            grams.append(_char_3grams(m["text"]))
    return exact, grams


def _has_overlap(raw_msgs, exact_set: set[str], holdout_grams: list[set[str]]) -> bool:
    for item in raw_msgs:
        text = item[1]
        nt = _norm_text(text)
        if nt in exact_set:
            return True
        g = _char_3grams(text)
        if not g:
            continue
        for hg in holdout_grams:
            if not hg:
                continue
            inter = len(g & hg)
            if inter == 0:
                continue
            jac = inter / len(g | hg)
            if jac >= 0.8:
                return True
    return False


def build_dataset_5000(seed: int = SEED) -> list[ConvItem]:
    rng = random.Random(seed)
    exact_set, holdout_grams = _load_holdout_index()

    conversations: list[ConvItem] = []
    conv_seq = 0
    regenerated = 0

    for category, n_convs, gen_fn in CATEGORY_PLAN:
        n_train = round(n_convs * 0.70)
        n_val = round(n_convs * 0.15)
        n_test = n_convs - n_train - n_val
        splits = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        rng.shuffle(splits)

        for sp in splits:
            conv_seq += 1
            conv_id = f"d5k_{conv_seq:04d}"
            for _attempt in range(30):
                raw_msgs = gen_fn(rng)
                if not _has_overlap(raw_msgs, exact_set, holdout_grams):
                    break
                regenerated += 1
            msgs: list[MsgItem] = []
            for m_idx, (sender, text, is_s, is_t, is_d, is_i, tk) in enumerate(raw_msgs, start=1):
                lbl = to_single_label(is_s, is_t, is_d, is_i)
                msgs.append(
                    MsgItem(
                        msg_id=f"{conv_id}_m{m_idx}",
                        sender=sender,
                        text=text,
                        is_schedule=is_s,
                        is_task=is_t,
                        is_decision=is_d,
                        is_issue=is_i,
                        gt_label=lbl,
                        gt_is_schedule=is_s,
                        thread_key=tk,
                    )
                )
            conversations.append(
                ConvItem(conv_id=conv_id, category=category, split=sp, messages=msgs)
            )

    total_msgs = sum(len(c.messages) for c in conversations)
    assert len(conversations) == 1000, f"Expected 1000 convs, got {len(conversations)}"
    assert total_msgs == 5000, f"Expected 5000 msgs, got {total_msgs}"
    print(f"Zero-overlap guard regenerated {regenerated} conversations during generation.")
    return conversations


def main() -> None:
    convs = build_dataset_5000()
    out_path = Path(__file__).resolve().parent / "dataset_5000.json"

    label_counts: dict[str, int] = {}
    multi_counts = {"is_schedule": 0, "is_task": 0, "is_decision": 0, "is_issue": 0, "multi_label_msgs": 0}
    split_conv_counts: dict[str, int] = {}
    split_msg_counts: dict[str, int] = {}

    for c in convs:
        split_conv_counts[c.split] = split_conv_counts.get(c.split, 0) + 1
        split_msg_counts[c.split] = split_msg_counts.get(c.split, 0) + len(c.messages)
        for m in c.messages:
            label_counts[m.gt_label] = label_counts.get(m.gt_label, 0) + 1
            k = int(m.is_schedule) + int(m.is_task) + int(m.is_decision) + int(m.is_issue)
            if m.is_schedule:
                multi_counts["is_schedule"] += 1
            if m.is_task:
                multi_counts["is_task"] += 1
            if m.is_decision:
                multi_counts["is_decision"] += 1
            if m.is_issue:
                multi_counts["is_issue"] += 1
            if k >= 2:
                multi_counts["multi_label_msgs"] += 1

    payload = {
        "base_now": BASE_NOW,
        "seed": SEED,
        "total_conversations": len(convs),
        "total_messages": sum(len(c.messages) for c in convs),
        "label_distribution_5class": label_counts,
        "multilabel_counts": multi_counts,
        "split_conversations": split_conv_counts,
        "split_messages": split_msg_counts,
        "conversations": [asdict(c) for c in convs],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated {out_path}")
    print(f"  Total: {payload['total_conversations']} convs, {payload['total_messages']} msgs")
    print(f"  5-class: {label_counts}")
    print(f"  Multi-label: {multi_counts}")
    print(f"  Split convs: {split_conv_counts} | msgs: {split_msg_counts}")


if __name__ == "__main__":
    main()
