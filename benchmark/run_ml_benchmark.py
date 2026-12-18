"""수정 계획서(v2) 준수 5,000건 5-Class/Multi-label + 500건 Zero-Overlap 벤치마크 실행기.

평가 무결성 규칙:
- 모델 및 임계치 선택은 오직 Val 셋으로만 수행한다.
- 500건 Holdout 평가는 확정된 최종 모델 1개에 대해 Bootstrap 1,000회 95% CI + McNemar exact test를 적용한다.
- M1~M5 전체의 Holdout 점수는 참고용으로만 기록하며 모델 선택에 사용하지 않는다.
- 지연시간: in-process, 단일 스레드, batch=1, warm-up 50회 후 500건 x 3회 반복 측정.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

# 단일 스레드 추론 고정
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_pc1.classifier import (
    ACTION_CLASSES,
    CLASS_TO_IDX,
    CLASSES,
    MLPC1Adapter,
    SoftVotingEnsemble,
    align_proba,
    build_candidate_models,
    build_multilabel_model,
)
from ml_pc1.features import SampleRecord
from schemas import ChatMessage

BENCH_DIR = Path(__file__).resolve().parent
DATA_5000 = BENCH_DIR / "dataset_5000.json"
DATA_500 = BENCH_DIR / "dummy_chats_500.json"
MSG_DETAILS_500 = BENCH_DIR / "csv" / "Message_Details_500.csv"
BASELINE_CAT_CSV = BENCH_DIR / "csv" / "Category_Breakdown.csv"
OVERLAP_JSON = BENCH_DIR / "overlap_report.json"
OUT_JSON = BENCH_DIR / "ml_benchmark_results_v2.json"
OUT_MODEL = ROOT / "ml_pc1" / "best_ml_pc1_v2.joblib"


def _get_system_info() -> dict[str, Any]:
    cpu_name = platform.processor() or platform.machine()
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            cpu_name = out
    except Exception:
        pass
    ram_gb = None
    try:
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        ram_gb = round(mem_bytes / (1024 ** 3), 1)
    except Exception:
        pass
    git_hash = "unknown"
    try:
        git_hash = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        pass
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS ru_maxrss is in bytes; Linux is in KB
    rss_mb = round(rss_bytes / (1024 * 1024), 1) if sys.platform == "darwin" else round(rss_bytes / 1024, 1)
    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": cpu_name,
        "total_ram_gb": ram_gb,
        "process_peak_rss_mb": rss_mb,
        "git_commit": git_hash,
    }


def load_5000_splits() -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    raw = json.loads(DATA_5000.read_text(encoding="utf-8"))
    splits: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}
    for conv in raw["conversations"]:
        prev_texts: list[str] = []
        prev_senders: list[str] = []
        for m in conv["messages"]:
            rec = SampleRecord(
                msg_id=m["msg_id"],
                conv_id=conv["conv_id"],
                category=conv["category"],
                sender=m["sender"],
                text=m["text"],
                prev_texts=list(prev_texts[-3:]),
                prev_senders=list(prev_senders[-3:]),
                gt_label=m["gt_label"],
                gt_is_schedule=bool(m["gt_is_schedule"]),
                is_schedule=bool(m["is_schedule"]),
                is_task=bool(m["is_task"]),
                is_decision=bool(m["is_decision"]),
                is_issue=bool(m["is_issue"]),
                thread_key=m.get("thread_key"),
            )
            splits[conv["split"]].append(rec)
            prev_texts.append(m["text"])
            prev_senders.append(m["sender"])
    return splits["train"], splits["val"], splits["test"]


def load_500_holdout() -> tuple[list[SampleRecord], list[dict]]:
    raw = json.loads(DATA_500.read_text(encoding="utf-8"))
    recs: list[SampleRecord] = []
    for conv in raw["conversations"]:
        prev_texts: list[str] = []
        prev_senders: list[str] = []
        for m in conv["messages"]:
            is_sched = bool(m["gt_is_schedule"])
            recs.append(
                SampleRecord(
                    msg_id=m["msg_id"],
                    conv_id=conv["conv_id"],
                    category=conv["category"],
                    sender=m["sender"],
                    text=m["text"],
                    prev_texts=list(prev_texts[-3:]),
                    prev_senders=list(prev_senders[-3:]),
                    gt_label="schedule" if is_sched else "chitchat",
                    gt_is_schedule=is_sched,
                    is_schedule=is_sched,
                )
            )
            prev_texts.append(m["text"])
            prev_senders.append(m["sender"])
    return recs, raw["conversations"]


def load_qwen_per_message() -> dict[str, int]:
    """Message_Details_500.csv에서 qwen3.5-4b의 500건 건별 예측을 로드한다."""
    preds: dict[str, int] = {}
    with MSG_DETAILS_500.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            preds[row["Msg ID"]] = 1 if row["PC1 Pred Schedule"].strip().upper() == "TRUE" else 0
    return preds


def load_qwen_category_baseline() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with BASELINE_CAT_CSV.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            out[row["Category"]] = {
                "acc": float(row["PC1 Acc (%)"]),
                "prec": float(row["PC1 Prec (%)"]),
                "rec": float(row["PC1 Rec (%)"]),
                "f1": float(row["PC1 F1 (%)"]),
                "avg_ms": float(row["PC1 Avg (ms)"]),
            }
    return out


def tune_on_val(model: Any, val_recs: list[SampleRecord]) -> dict[str, Any]:
    """오직 Val 셋에서만 schedule 임계치 및 모델 선정 점수를 계산한다."""
    y_true_bin = np.array([1 if r.gt_is_schedule else 0 for r in val_recs])
    probs = align_proba(model, val_recs)
    sched_p = probs[:, CLASS_TO_IDX["schedule"]]

    best_f1 = -1.0
    tied_ths: list[float] = []
    for th in np.linspace(0.20, 0.75, 56):
        yp = (sched_p >= th).astype(int)
        f1 = f1_score(y_true_bin, yp, zero_division=0)
        if f1 > best_f1 + 1e-9:
            best_f1 = f1
            tied_ths = [float(round(th, 3))]
        elif abs(f1 - best_f1) <= 1e-9:
            tied_ths.append(float(round(th, 3)))
    # 동률 구간에서는 최솟값 편향을 피하기 위해 중앙값(median)을 선택한다
    best_th = float(round(statistics.median(tied_ths), 3)) if tied_ths else 0.50

    y_true_5c = [r.gt_label for r in val_recs]
    y_pred_5c = [CLASSES[int(np.argmax(p))] for p in probs]
    macro_f1 = f1_score(y_true_5c, y_pred_5c, labels=CLASSES, average="macro", zero_division=0)

    return {
        "threshold": best_th,
        "val_binary_f1": round(best_f1 * 100, 2),
        "val_5class_macro_f1": round(macro_f1 * 100, 2),
    }


def measure_latency_protocol(model: Any, recs_500: list[SampleRecord], warmup: int = 50, repeats: int = 3) -> dict[str, float]:
    """수정 계획서 4절 측정 조건: in-process, 단일 스레드, batch=1, warm-up 50회 후 500건 x 3회."""
    for i in range(warmup):
        align_proba(model, [recs_500[i % len(recs_500)]])

    latencies_ms: list[float] = []
    for _ in range(repeats):
        for r in recs_500:
            t0 = time.perf_counter()
            align_proba(model, [r])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_sorted = sorted(latencies_ms)
    return {
        "samples": len(lat_sorted),
        "avg_ms": round(statistics.mean(lat_sorted), 3),
        "p50_ms": round(statistics.median(lat_sorted), 3),
        "p95_ms": round(lat_sorted[int(len(lat_sorted) * 0.95)], 3),
        "p99_ms": round(lat_sorted[int(len(lat_sorted) * 0.99)], 3),
    }


def bootstrap_ci_and_mcnemar(
    recs_500: list[SampleRecord],
    y_ml: list[int],
    y_qwen: list[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """대화 단위 Bootstrap 1,000회 95% CI + 쌍대 McNemar exact test."""
    y_true = [1 if r.gt_is_schedule else 0 for r in recs_500]

    # 대화 단위 그룹핑
    by_conv: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(recs_500):
        by_conv[r.conv_id].append(idx)
    conv_ids = list(by_conv.keys())
    n_convs = len(conv_ids)

    rng = np.random.default_rng(seed)
    ml_f1s, ml_recs, qwen_f1s, delta_f1s = [], [], [], []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_convs, size=n_convs)
        idxs = []
        for ci in sampled:
            idxs.extend(by_conv[conv_ids[ci]])
        yt = [y_true[i] for i in idxs]
        ym = [y_ml[i] for i in idxs]
        yq = [y_qwen[i] for i in idxs]
        mf1 = f1_score(yt, ym, zero_division=0) * 100
        mrec = recall_score(yt, ym, zero_division=0) * 100
        qf1 = f1_score(yt, yq, zero_division=0) * 100
        ml_f1s.append(mf1)
        ml_recs.append(mrec)
        qwen_f1s.append(qf1)
        delta_f1s.append(mf1 - qf1)

    def _ci(arr: list[float]) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 2), round(float(hi), 2)]

    # McNemar exact test (정답 여부 기준 쌍대 비교)
    # b (n01): qwen 오답 & ML 정답 (ML 우위)
    # c (n10): qwen 정답 & ML 오답 (qwen 우위)
    n01 = sum(1 for yt, ym, yq in zip(y_true, y_ml, y_qwen) if (yq != yt) and (ym == yt))
    n10 = sum(1 for yt, ym, yq in zip(y_true, y_ml, y_qwen) if (yq == yt) and (ym != yt))
    n_disc = n01 + n10
    p_val = float(binomtest(min(n01, n10), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    delta_ci = _ci(delta_f1s)
    non_inferior = (delta_ci[0] >= -2.0) and (p_val >= 0.05 or n01 >= n10)

    return {
        "n_bootstrap": n_boot,
        "ml_f1_95ci": _ci(ml_f1s),
        "ml_recall_95ci": _ci(ml_recs),
        "qwen_f1_95ci": _ci(qwen_f1s),
        "delta_f1_mean": round(float(np.mean(delta_f1s)), 2),
        "delta_f1_95ci": delta_ci,
        "mcnemar": {
            "n01_ml_better": int(n01),
            "n10_qwen_better": int(n10),
            "discordant_total": int(n_disc),
            "exact_p_value": round(p_val, 4),
            "ml_superior_or_non_inferior": non_inferior,
        },
    }


def eval_holdout_500(
    model: Any,
    recs_500: list[SampleRecord],
    threshold: float,
    qwen_preds_map: dict[str, int],
    run_full_latency: bool = False,
) -> dict[str, Any]:
    y_true = [1 if r.gt_is_schedule else 0 for r in recs_500]
    y_qwen = [qwen_preds_map[r.msg_id] for r in recs_500]

    probs = align_proba(model, recs_500)
    sched_probs = probs[:, CLASS_TO_IDX["schedule"]]
    non_chat_probs = 1.0 - probs[:, CLASS_TO_IDX["chitchat"]]

    # Track 1 주 지표: schedule 예측만 양성
    y_pred_primary = [1 if float(p) >= threshold else 0 for p in sched_probs]
    # Track 1 보조 지표: 4개 액션 라벨 중 하나라도 예측되면 양성 (PC2 호출 기준)
    y_pred_action_any = [1 if (CLASSES[int(np.argmax(p))] != "chitchat" or float(p[CLASS_TO_IDX["schedule"]]) >= threshold) else 0 for p in probs]

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_primary, labels=[0, 1]).ravel()
    specificity = (tn / (tn + fp)) * 100 if (tn + fp) > 0 else 0.0
    pc2_call_rate = ((tp + fp) / len(y_true)) * 100

    # 보조 지표(4개 액션 라벨 기준)
    tn_a, fp_a, fn_a, tp_a = confusion_matrix(y_true, y_pred_action_any, labels=[0, 1]).ravel()
    aux_action_any = {
        "accuracy": round(accuracy_score(y_true, y_pred_action_any) * 100, 2),
        "precision": round(precision_score(y_true, y_pred_action_any, zero_division=0) * 100, 2),
        "recall": round(recall_score(y_true, y_pred_action_any, zero_division=0) * 100, 2),
        "f1": round(f1_score(y_true, y_pred_action_any, zero_division=0) * 100, 2),
        "specificity": round((tn_a / (tn_a + fp_a)) * 100, 2),
        "pc2_call_rate": round(((tp_a + fp_a) / len(y_true)) * 100, 2),
    }

    # 카테고리별 성능
    by_cat: dict[str, dict[str, float]] = {}
    for cat in list(dict.fromkeys(r.category for r in recs_500)):
        idxs = [i for i, r in enumerate(recs_500) if r.category == cat]
        ct = [y_true[i] for i in idxs]
        cp = [y_pred_primary[i] for i in idxs]
        by_cat[cat] = {
            "msgs": len(idxs),
            "acc": round(accuracy_score(ct, cp) * 100, 2),
            "prec": round(precision_score(ct, cp, zero_division=0) * 100, 2),
            "rec": round(recall_score(ct, cp, zero_division=0) * 100, 2),
            "f1": round(f1_score(ct, cp, zero_division=0) * 100, 2),
        }

    # 지연시간 측정
    lat = measure_latency_protocol(
        model, recs_500, warmup=50 if run_full_latency else 10, repeats=3 if run_full_latency else 1
    )

    # 통계 검정 (Bootstrap CI + McNemar)
    stats = bootstrap_ci_and_mcnemar(recs_500, y_pred_primary, y_qwen)

    # 오분류 샘플
    errors = []
    for r, yt, yp, sp in zip(recs_500, y_true, y_pred_primary, sched_probs):
        if yt != yp:
            errors.append({
                "msg_id": r.msg_id,
                "category": r.category,
                "text": r.text,
                "prev_1": r.prev_texts[-1] if r.prev_texts else "",
                "gt": "schedule" if yt else "chitchat",
                "pred": "schedule" if yp else "chitchat",
                "sched_prob": round(float(sp), 3),
            })

    return {
        "threshold": threshold,
        "accuracy": round(accuracy_score(y_true, y_pred_primary) * 100, 2),
        "precision": round(precision_score(y_true, y_pred_primary, zero_division=0) * 100, 2),
        "recall": round(recall_score(y_true, y_pred_primary, zero_division=0) * 100, 2),
        "f1": round(f1_score(y_true, y_pred_primary, zero_division=0) * 100, 2),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "specificity": round(specificity, 2),
        "pc2_call_rate": round(pc2_call_rate, 2),
        "aux_action_any": aux_action_any,
        "latency": lat,
        "stats": stats,
        "by_category": by_cat,
        "error_count": len(errors),
        "sample_errors": errors[:15],
    }


def eval_track2_5class(model: Any, test_recs: list[SampleRecord]) -> dict[str, Any]:
    y_true = [r.gt_label for r in test_recs]
    probs = align_proba(model, test_recs)
    y_pred = [CLASSES[int(np.argmax(p))] for p in probs]
    rep = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()
    return {
        "test_size": len(test_recs),
        "accuracy": round(rep["accuracy"] * 100, 2),
        "macro_f1": round(rep["macro avg"]["f1-score"] * 100, 2),
        "per_class": {
            c: {
                "precision": round(rep[c]["precision"] * 100, 2),
                "recall": round(rep[c]["recall"] * 100, 2),
                "f1": round(rep[c]["f1-score"] * 100, 2),
                "support": int(rep[c]["support"]),
            }
            for c in CLASSES
        },
        "confusion_matrix": cm,
    }


def eval_track2_multilabel(train_recs: list[SampleRecord], test_recs: list[SampleRecord]) -> dict[str, Any]:
    """보조 지표: 4개 액션 라벨(is_schedule, is_task, is_decision, is_issue) 독립 multi-label F1."""
    def _y_mat(recs: list[SampleRecord]) -> np.ndarray:
        return np.array(
            [[int(r.is_schedule), int(r.is_task), int(r.is_decision), int(r.is_issue)] for r in recs],
            dtype=np.int32,
        )

    ml_clf = build_multilabel_model()
    Y_tr = _y_mat(train_recs)
    Y_te = _y_mat(test_recs)
    ml_clf.fit(train_recs, Y_tr)
    Y_pred = ml_clf.predict(test_recs)

    per_label = {}
    for i, lbl in enumerate(ACTION_CLASSES):
        per_label[lbl] = {
            "precision": round(precision_score(Y_te[:, i], Y_pred[:, i], zero_division=0) * 100, 2),
            "recall": round(recall_score(Y_te[:, i], Y_pred[:, i], zero_division=0) * 100, 2),
            "f1": round(f1_score(Y_te[:, i], Y_pred[:, i], zero_division=0) * 100, 2),
            "support": int(Y_te[:, i].sum()),
        }
    return {
        "macro_f1": round(statistics.mean(v["f1"] for v in per_label.values()), 2),
        "per_label": per_label,
    }


def eval_track3_adapter(adapter: MLPC1Adapter, raw_convs_500: list[dict]) -> dict[str, Any]:
    """Track 3: run_classify 호환 어댑터 500건 전 건 오류 0건 + multi_event 스레드 분리율 검증."""
    errors = 0
    total_msgs = 0
    multi_convs = 0
    multi_matched = 0
    multi_details = []

    for conv in raw_convs_500:
        history: list[ChatMessage] = []
        threads: list[set[str]] = []

        for m_idx, m in enumerate(conv["messages"], start=1):
            total_msgs += 1
            cm = ChatMessage(
                id=m["msg_id"],
                sender=m["sender"],
                ts=f"2026-12-17T10:{m_idx:02d}:00+09:00",
                text=m["text"],
            )
            try:
                groups = adapter.classify(history[-5:], [cm])
                for g in groups:
                    ids = set(g.message_ids)
                    matched = [th for th in threads if th & ids]
                    if matched:
                        matched[-1].update(ids)
                    else:
                        threads.append(set(ids))
            except Exception:
                errors += 1
            history.append(cm)

        if conv["category"] == "multi_event_conversation":
            multi_convs += 1
            expected_n = len(conv["expected_events"])
            actual_n = len(threads)
            ok = actual_n == expected_n
            if ok:
                multi_matched += 1
            multi_details.append({
                "conv_id": conv["conv_id"],
                "expected_threads": expected_n,
                "actual_threads": actual_n,
                "matched": ok,
            })

    return {
        "total_messages_processed": total_msgs,
        "adapter_errors": errors,
        "multi_event_convs": multi_convs,
        "multi_event_thread_match_count": multi_matched,
        "multi_event_thread_match_rate": round((multi_matched / multi_convs) * 100, 2) if multi_convs else 0.0,
        "multi_event_details": multi_details,
    }


def main() -> None:
    print("=== 1. 데이터셋 & 기준선 로딩 ===")
    train_recs, val_recs, test_recs = load_5000_splits()
    recs_500, raw_convs_500 = load_500_holdout()
    qwen_preds_map = load_qwen_per_message()
    qwen_cat = load_qwen_category_baseline()
    overlap_rep = json.loads(OVERLAP_JSON.read_text(encoding="utf-8")) if OVERLAP_JSON.is_file() else {}
    print(f"  5,000건 분할: train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)}")
    print(f"  500건 Holdout: {len(recs_500)}건 | Zero-Overlap passed={overlap_rep.get('passed')}")

    y_train = [r.gt_label for r in train_recs]

    print("\n=== 2. M1 ~ M5 학습 및 Val 기반 모델/임계치 선택 ===")
    candidates = build_candidate_models()
    trained: dict[str, Any] = {}
    val_scores: dict[str, dict[str, Any]] = {}
    train_times: dict[str, float] = {}

    for name, model in candidates.items():
        t0 = time.perf_counter()
        model.fit(train_recs, y_train)
        train_times[name] = round(time.perf_counter() - t0, 2)
        trained[name] = model
        val_scores[name] = tune_on_val(model, val_recs)
        print(
            f"  [{name:22s}] train={train_times[name]:5.2f}s | "
            f"Val Bin-F1={val_scores[name]['val_binary_f1']:6.2f}% (th={val_scores[name]['threshold']:.2f}) | "
            f"Val 5c-MacroF1={val_scores[name]['val_5class_macro_f1']:6.2f}%"
        )

    # M5: Soft-Voting Ensemble
    ens = SoftVotingEnsemble([
        ("M2_TFIDF_LR", trained["M2_TFIDF_LR"], 0.40),
        ("M3_TFIDF_LinearSVC", trained["M3_TFIDF_LinearSVC"], 0.35),
        ("M4_SVD_Rule_LightGBM", trained["M4_SVD_Rule_LightGBM"], 0.25),
    ])
    trained["M5_SoftVoting_Ensemble"] = ens
    train_times["M5_SoftVoting_Ensemble"] = round(
        train_times["M2_TFIDF_LR"] + train_times["M3_TFIDF_LinearSVC"] + train_times["M4_SVD_Rule_LightGBM"], 2
    )
    val_scores["M5_SoftVoting_Ensemble"] = tune_on_val(ens, val_recs)
    print(
        f"  [{'M5_SoftVoting_Ensemble':22s}]               | "
        f"Val Bin-F1={val_scores['M5_SoftVoting_Ensemble']['val_binary_f1']:6.2f}% "
        f"(th={val_scores['M5_SoftVoting_Ensemble']['threshold']:.2f}) | "
        f"Val 5c-MacroF1={val_scores['M5_SoftVoting_Ensemble']['val_5class_macro_f1']:6.2f}%"
    )

    # Val 기준 최종 모델 확정 (동률 시 500건 보지 않고 일반화 균형이 좋은 M5 -> M4 -> M3 -> M2 순 tie-break)
    tie_priority = {
        "M5_SoftVoting_Ensemble": 5,
        "M4_SVD_Rule_LightGBM": 4,
        "M3_TFIDF_LinearSVC": 3,
        "M2_TFIDF_LR": 2,
        "M1_RuleOnly": 1,
    }
    selected_name = max(
        val_scores.keys(),
        key=lambda k: (val_scores[k]["val_5class_macro_f1"], val_scores[k]["val_binary_f1"], tie_priority[k]),
    )
    selected_th = val_scores[selected_name]["threshold"]
    print(f"\n  >> Val 기반 확정 모델: {selected_name} (threshold={selected_th})")

    print("\n=== 3. Track 1 / Track 1-b / Track 2 / Track 3 평가 ===")
    all_model_results: dict[str, Any] = {}
    for name, model in trained.items():
        th = val_scores[name]["threshold"]
        is_sel = name == selected_name
        res_500 = eval_holdout_500(model, recs_500, th, qwen_preds_map, run_full_latency=is_sel)
        res_t2 = eval_track2_5class(model, test_recs)
        all_model_results[name] = {
            "selected_by_val": is_sel,
            "train_sec": train_times[name],
            "val": val_scores[name],
            "track1_holdout_500": res_500,
            "track2_test_5class": res_t2,
        }
        tag = "*SELECTED*" if is_sel else "  (ref)   "
        print(
            f"  {tag} [{name:22s}] "
            f"500건 F1={res_500['f1']:5.2f}% (Rec={res_500['recall']:5.2f}%, Spec={res_500['specificity']:5.2f}%) "
            f"ΔF1={res_500['stats']['delta_f1_mean']:+5.2f}%p CI={res_500['stats']['delta_f1_95ci']} "
            f"McNemar p={res_500['stats']['mcnemar']['exact_p_value']:.4f} "
            f"Avg={res_500['latency']['avg_ms']:.2f}ms (P95={res_500['latency']['p95_ms']:.2f}ms)"
        )

    # Track 2 보조 Multi-label 평가
    multilabel_res = eval_track2_multilabel(train_recs, test_recs)
    print(f"\n  [Track 2 보조 Multi-Label] Macro-F1={multilabel_res['macro_f1']}% | {multilabel_res['per_label']}")

    # Track 3 어댑터 검증 + 모델 저장
    adapter = MLPC1Adapter(model=trained[selected_name], schedule_threshold=selected_th)
    adapter.save(OUT_MODEL)
    model_size_mb = round(OUT_MODEL.stat().st_size / (1024 * 1024), 2)
    track3_res = eval_track3_adapter(adapter, raw_convs_500)
    print(
        f"  [Track 3 어댑터] 500건 오류={track3_res['adapter_errors']}건 | "
        f"multi_event 스레드 일치={track3_res['multi_event_thread_match_count']}/{track3_res['multi_event_convs']} "
        f"({track3_res['multi_event_thread_match_rate']}%)"
    )

    sys_info = _get_system_info()
    print(f"  [시스템 정보] CPU={sys_info['cpu']}, RAM={sys_info['total_ram_gb']}GB, PeakRSS={sys_info['process_peak_rss_mb']}MB, Model={model_size_mb}MB")

    qwen_baseline = {
        "model": "qwen3.5-4b-Q8 (LLM)",
        "accuracy": 88.40,
        "precision": 86.23,
        "recall": 92.25,
        "f1": 89.14,
        "tp": 238,
        "tn": 204,
        "fp": 38,
        "fn": 20,
        "specificity": 84.30,
        "pc2_call_rate": 55.20,
        "avg_ms": 834.1,
        "p50_ms": 932.1,
        "p95_ms": 1541.8,
        "by_category": qwen_cat,
    }

    payload = {
        "plan_version": "v2 (5-class + multi-label + Bootstrap CI + McNemar)",
        "system_info": sys_info,
        "selected_model": selected_name,
        "selected_model_size_mb": model_size_mb,
        "overlap_check": overlap_rep,
        "qwen35_4b_baseline": qwen_baseline,
        "models": all_model_results,
        "track2_multilabel_aux": multilabel_res,
        "track3_adapter": track3_res,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved v2 benchmark results -> {OUT_JSON}")
    print(f"Saved v2 selected model    -> {OUT_MODEL} ({model_size_mb} MB)")


if __name__ == "__main__":
    main()
