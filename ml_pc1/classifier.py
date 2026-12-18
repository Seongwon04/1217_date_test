"""5-Class & Multi-Label 경량 CPU 기반 PC1 분류기 및 스레드 매칭 어댑터."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ml_pc1.features import (
    RE_ABS_DATE,
    RE_ALL_DAY,
    RE_REL_DATE,
    RE_SCHED_KW,
    RE_TIME,
    ContextTextExtractor,
    CurrentTextExtractor,
    RuleFeatureExtractor,
    SampleRecord,
    rule_only_predict_proba,
)
from schemas import ChatMessage, Group

CLASSES = ["chitchat", "schedule", "task", "decision", "issue"]
ACTION_CLASSES = ["schedule", "task", "decision", "issue"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def build_text_rule_features() -> FeatureUnion:
    return FeatureUnion([
        (
            "cur_char",
            Pipeline([
                ("extract", CurrentTextExtractor()),
                ("tfidf", TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    max_features=12000,
                    sublinear_tf=True,
                )),
            ]),
        ),
        (
            "cur_word",
            Pipeline([
                ("extract", CurrentTextExtractor()),
                ("tfidf", TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=6000,
                    sublinear_tf=True,
                )),
            ]),
        ),
        (
            "ctx_char",
            Pipeline([
                ("extract", ContextTextExtractor()),
                ("tfidf", TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 4),
                    max_features=4000,
                    sublinear_tf=True,
                )),
            ]),
        ),
        (
            "rules",
            Pipeline([
                ("extract", RuleFeatureExtractor()),
                ("scale", StandardScaler(with_mean=False)),
            ]),
        ),
    ])


class RuleOnlyModel(BaseEstimator, ClassifierMixin):
    classes_ = np.array(CLASSES)

    def fit(self, X: Sequence[SampleRecord], y=None):
        return self

    def predict_proba(self, X: Sequence[SampleRecord]) -> np.ndarray:
        rows = []
        for rec in X:
            p = rule_only_predict_proba(rec)
            rows.append([p[c] for c in CLASSES])
        return np.asarray(rows, dtype=np.float64)

    def predict(self, X: Sequence[SampleRecord]) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class SVDLightGBMModel(BaseEstimator, ClassifierMixin):
    """M4: TF-IDF -> TruncatedSVD + 원본 규칙 피처 -> LightGBM (단일 스레드 추론 지원)."""

    def __init__(self, n_components: int = 96, random_state: int = 42, n_jobs: int = 1):
        self.n_components = n_components
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.text_union: FeatureUnion | None = None
        self.svd: TruncatedSVD | None = None
        self.rule_ext = RuleFeatureExtractor()
        self.lgbm: LGBMClassifier | None = None
        self.classes_ = np.array(CLASSES)

    def _make_dense(self, X: Sequence[SampleRecord], fit: bool = False) -> np.ndarray:
        assert self.text_union is not None and self.svd is not None
        if fit:
            sparse_mat = self.text_union.fit_transform(X)
            svd_mat = self.svd.fit_transform(sparse_mat)
        else:
            sparse_mat = self.text_union.transform(X)
            svd_mat = self.svd.transform(sparse_mat)
        rule_mat = self.rule_ext.transform(X)
        return np.hstack([svd_mat.astype(np.float32), rule_mat])

    def fit(self, X: Sequence[SampleRecord], y: Sequence[str]):
        self.text_union = FeatureUnion([
            (
                "cur_char",
                Pipeline([
                    ("extract", CurrentTextExtractor()),
                    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=8000, sublinear_tf=True)),
                ]),
            ),
            (
                "ctx_char",
                Pipeline([
                    ("extract", ContextTextExtractor()),
                    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=3000, sublinear_tf=True)),
                ]),
            ),
        ])
        self.svd = TruncatedSVD(n_components=self.n_components, random_state=self.random_state)
        X_dense = self._make_dense(X, fit=True)
        y_idx = np.array([CLASS_TO_IDX[lbl] for lbl in y], dtype=np.int32)
        self.lgbm = LGBMClassifier(
            objective="multiclass",
            num_class=len(CLASSES),
            n_estimators=220,
            learning_rate=0.06,
            num_leaves=31,
            subsample_for_bin=5000,
            colsample_bytree=0.8,
            subsample=0.8,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=-1,
        )
        self.lgbm.fit(X_dense, y_idx)
        return self

    def predict_proba(self, X: Sequence[SampleRecord]) -> np.ndarray:
        assert self.lgbm is not None
        X_dense = self._make_dense(X, fit=False)
        return self.lgbm.predict_proba(X_dense)

    def predict(self, X: Sequence[SampleRecord]) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class SoftVotingEnsemble(BaseEstimator, ClassifierMixin):
    def __init__(self, models: list[tuple[str, Any, float]]):
        self.models = models
        self.classes_ = np.array(CLASSES)

    def predict_proba(self, X: Sequence[SampleRecord]) -> np.ndarray:
        total_w = sum(w for _, _, w in self.models)
        acc = None
        for _, model, w in self.models:
            p = align_proba(model, X)
            acc = p * (w / total_w) if acc is None else acc + p * (w / total_w)
        assert acc is not None
        return acc

    def predict(self, X: Sequence[SampleRecord]) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def build_candidate_models() -> dict[str, Any]:
    m1 = RuleOnlyModel()
    m2 = Pipeline([
        ("features", build_text_rule_features()),
        ("clf", LogisticRegression(C=2.5, max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    m3 = Pipeline([
        ("features", build_text_rule_features()),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=0.6, class_weight="balanced", random_state=42, max_iter=3000),
            cv=3,
        )),
    ])
    m4 = SVDLightGBMModel(n_components=96, random_state=42, n_jobs=1)
    return {
        "M1_RuleOnly": m1,
        "M2_TFIDF_LR": m2,
        "M3_TFIDF_LinearSVC": m3,
        "M4_SVD_Rule_LightGBM": m4,
    }


def build_multilabel_model() -> Pipeline:
    """보조 지표용 Multi-label (is_schedule, is_task, is_decision, is_issue) 분류기."""
    return Pipeline([
        ("features", build_text_rule_features()),
        ("clf", OneVsRestClassifier(
            LogisticRegression(C=2.5, max_iter=1000, class_weight="balanced", random_state=42)
        )),
    ])


def align_proba(model: Any, X: Sequence[SampleRecord]) -> np.ndarray:
    p = model.predict_proba(X)
    if hasattr(model, "classes_") and list(model.classes_) != CLASSES:
        order = [list(model.classes_).index(c) for c in CLASSES]
        p = p[:, order]
    return p


# ===================================================================== 파이프라인 어댑터 (Track 3)


def _extract_evidence(text: str) -> str:
    hits = []
    for pat in (RE_ABS_DATE, RE_REL_DATE, RE_TIME, RE_ALL_DAY, RE_SCHED_KW):
        m = pat.search(text)
        if m:
            hits.append(m.group(0))
    return ", ".join(dict.fromkeys(hits)) if hits else text[:24]


def _is_new_distinct_event(text: str, prev_sched_text: str) -> bool:
    """새 메시지가 직전 일정과 다른 별개 일정(multi_event)인지 판별."""
    has_date = bool(RE_ABS_DATE.search(text) or RE_REL_DATE.search(text))
    has_time = bool(RE_TIME.search(text))
    has_kw = bool(RE_SCHED_KW.search(text) or RE_ALL_DAY.search(text))
    # "그리고", "또한", "에는" + 새 시간/날짜 + 새 일정 키워드가 함께 나오면 새 이벤트
    explicit_add = any(tok in text for tok in ("그리고", "또한", "에는", "도 있어", "도 잡아", "도 잡"))
    if (has_date or has_time) and has_kw and explicit_add:
        return True
    # 날짜와 시간이 모두 새로 등장하면서 변경/취소 표현이 아니면 별개 일정
    is_change = any(tok in text for tok in ("변경", "옮기", "미루", "바꿀", "바꿨", "취소", "대신", "어때요", "어떠세요"))
    if has_date and has_time and has_kw and not is_change:
        prev_dates = set(RE_ABS_DATE.findall(prev_sched_text) + RE_REL_DATE.findall(prev_sched_text))
        cur_dates = set(RE_ABS_DATE.findall(text) + RE_REL_DATE.findall(text))
        prev_times = set(RE_TIME.findall(prev_sched_text))
        cur_times = set(RE_TIME.findall(text))
        if (cur_dates and prev_dates and cur_dates != prev_dates) or (cur_times and prev_times and cur_times != prev_times):
            return True
    return False


@dataclass
class MLPC1Adapter:
    """RealtimePipeline / Pipeline의 run_classify를 대체하는 경량 ML 어댑터."""

    model: Any
    schedule_threshold: float = 0.50

    def classify(self, context: list[ChatMessage], messages: list[ChatMessage]) -> list[Group]:
        groups: list[Group] = []
        history = list(context)

        for msg in messages:
            rec = SampleRecord(
                msg_id=msg.id,
                conv_id="",
                category="",
                sender=msg.sender,
                text=msg.text,
                prev_texts=[m.text for m in history[-3:]],
                prev_senders=[m.sender for m in history[-3:]],
            )
            probs = align_proba(self.model, [rec])[0]
            sched_p = float(probs[CLASS_TO_IDX["schedule"]])
            if sched_p >= self.schedule_threshold:
                linked_ids = [msg.id]
                # 직전 일정 메시지와 연결할지, 새 스레드로 분리할지 결정
                prev_sched = None
                for prev in reversed(history[-5:]):
                    if (
                        RE_SCHED_KW.search(prev.text)
                        or RE_ALL_DAY.search(prev.text)
                        or RE_ABS_DATE.search(prev.text)
                        or RE_TIME.search(prev.text)
                    ):
                        prev_sched = prev
                        break
                if prev_sched is not None and not _is_new_distinct_event(msg.text, prev_sched.text):
                    linked_ids.insert(0, prev_sched.id)

                groups.append(
                    Group(
                        label="schedule",
                        message_ids=linked_ids,
                        evidence=_extract_evidence(msg.text),
                    )
                )
            history.append(msg)
        return groups

    def save(self, path: str | Path) -> None:
        joblib.dump({"model": self.model, "schedule_threshold": self.schedule_threshold}, path)

    @classmethod
    def load(cls, path: str | Path) -> "MLPC1Adapter":
        data = joblib.load(path)
        return cls(model=data["model"], schedule_threshold=data["schedule_threshold"])


class MLPC1Client:
    """main.py / RealtimePipeline의 PC1 LLMClient를 대체하는 로컬 CPU ML 클라이언트."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        threshold: float | None = None,
        name: str = "PC1-ML",
    ) -> None:
        self.name = name
        self.model_path = Path(model_path)
        self.adapter = MLPC1Adapter.load(self.model_path)
        if threshold is not None:
            self.adapter.schedule_threshold = threshold
        self.model = f"ML:{self.model_path.stem}(th={self.adapter.schedule_threshold:.2f})"
        self._last_labels: dict[str, str] = {}

    async def ping(self) -> dict[str, Any]:
        return {"ok": True, "models": [self.model], "error": None}

    def choose_model(self, available: list[str]) -> str | None:
        return self.model

    def get_label(self, msg_id: str) -> str | None:
        return self._last_labels.get(msg_id)

    def classify(self, context: list[ChatMessage], messages: list[ChatMessage]) -> list[Group]:
        history = list(context)
        for msg in messages:
            rec = SampleRecord(
                msg_id=msg.id,
                conv_id="",
                category="",
                sender=msg.sender,
                text=msg.text,
                prev_texts=[m.text for m in history[-3:]],
                prev_senders=[m.sender for m in history[-3:]],
            )
            probs = align_proba(self.adapter.model, [rec])[0]
            if float(probs[CLASS_TO_IDX["schedule"]]) >= self.adapter.schedule_threshold:
                self._last_labels[msg.id] = "schedule"
            else:
                top_lbl = CLASSES[int(np.argmax(probs))]
                self._last_labels[msg.id] = "chat" if top_lbl == "chitchat" else top_lbl
            history.append(msg)
        return self.adapter.classify(context, messages)

    async def aclose(self) -> None:
        return None

