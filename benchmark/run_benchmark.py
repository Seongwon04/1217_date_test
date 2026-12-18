"""RealtimePipeline 500-메시지 벤치마크 실행기.

실제 PC1(분류) / PC2(추출) 서버에 100개 대화(총 500개 메시지)를 realtime 모드로 흘려
PC1 분류 정확도, PC2 추출 정확도, 승인카드 E2E 정확도, 응답 지연시간을 측정한다.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

# 프로젝트 루트를 import 경로에 추가
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import KST, Settings
from llm import LLMClient
from realtime import RealtimePipeline
from schemas import ChatMessage

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("benchmark")
log.setLevel(logging.INFO)


class InstrumentedLLMClient(LLMClient):
    """LLMClient 호출 지연시간과 오류를 기록하는 래퍼."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.call_logs: list[dict[str, Any]] = []

    async def complete_json(self, system, user, schema_name, schema, model_cls):
        t0 = time.perf_counter()
        try:
            parsed, raw = await super().complete_json(system, user, schema_name, schema, model_cls)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            self.call_logs.append({
                "ok": True,
                "schema_name": schema_name,
                "latency_ms": ms,
                "parsed": parsed.model_dump(),
                "error": None,
            })
            return parsed, raw
        except Exception as e:
            ms = round((time.perf_counter() - t0) * 1000, 1)
            self.call_logs.append({
                "ok": False,
                "schema_name": schema_name,
                "latency_ms": ms,
                "parsed": None,
                "error": str(e),
            })
            raise


# ===================================================================== 평가 도우미


def _norm(s: str | None) -> str:
    if not s:
        return ""
    return "".join(s.lower().split())


def _extract_card_date(card: dict) -> str | None:
    start = card.get("event", {}).get("start")
    if not start:
        return None
    return str(start)[:10]


def _extract_card_time(card: dict, field: str = "start") -> str | None:
    ev = card.get("event", {})
    if ev.get("all_day"):
        return None
    val = ev.get(field)
    if not val or len(str(val)) < 16:
        return None
    return str(val)[11:16]


def _match_location(expected_loc: str | None, actual_loc: str | None) -> bool:
    if expected_loc is None:
        # 기대 장소가 없는데 모델이 장소를 안 뽑았으면 True (뽑았더라도 치명적이지 않을 수 있으나 엄격 비교)
        return actual_loc is None or actual_loc.strip() == ""
    if not actual_loc:
        return False
    en, an = _norm(expected_loc), _norm(actual_loc)
    return en == an or en in an or an in en


def _match_title(keywords: list[str], actual_title: str | None) -> bool:
    if not keywords:
        return True
    if not actual_title:
        return False
    an = _norm(actual_title)
    return any(_norm(kw) in an for kw in keywords)


def _score_pair(exp: dict, card: dict) -> dict[str, Any]:
    ev = card.get("event", {})
    act_date = _extract_card_date(card)
    act_start = _extract_card_time(card, "start")
    act_end = _extract_card_time(card, "end")
    act_all_day = bool(ev.get("all_day"))
    act_loc = ev.get("location")
    act_title = ev.get("title")
    act_status = card.get("status")

    exp_date = exp.get("date")
    exp_start = exp.get("start_time")
    exp_end = exp.get("end_time")
    exp_all_day = bool(exp.get("all_day"))
    exp_loc = exp.get("location")
    exp_status = exp.get("status", "pending_approval")

    date_match = act_date == exp_date
    status_match = act_status == exp_status
    all_day_match = act_all_day == exp_all_day

    if exp_status == "needs_info" and exp_date is None:
        # normalize_extract는 date=None일 때 start/end를 None으로 둠
        time_match = True
        end_time_match = True
    elif exp_all_day:
        time_match = act_all_day
        end_time_match = act_all_day
    else:
        time_match = act_start == exp_start
        if exp_end is not None:
            end_time_match = act_end == exp_end
        else:
            # 종료 시각 미언급 시 start + 60분 기본 규칙 확인
            if act_start and act_end:
                try:
                    t1 = datetime.strptime(act_start, "%H:%M")
                    t2 = datetime.strptime(act_end, "%H:%M")
                    end_time_match = (t2 - t1) == timedelta(minutes=60) or "end_time" in card.get("missing_fields", [])
                except ValueError:
                    end_time_match = False
            else:
                end_time_match = "end_time" in card.get("missing_fields", [])

    location_match = _match_location(exp_loc, act_loc)
    title_match = _match_title(exp.get("title_keywords", []), act_title)

    # 정렬용 매칭 점수
    score = (
        (4 if date_match else 0)
        + (3 if time_match else 0)
        + (2 if title_match else 0)
        + (1 if location_match else 0)
        + (1 if status_match else 0)
    )
    all_ok = all([date_match, time_match, end_time_match, all_day_match, location_match, title_match, status_match])
    reasons = []
    if not status_match:
        reasons.append(f"status({exp_status}!={act_status})")
    if not date_match:
        reasons.append(f"date({exp_date}!={act_date})")
    if not time_match:
        reasons.append(f"start({exp_start}!={act_start})")
    if not end_time_match:
        reasons.append(f"end({exp_end}!={act_end})")
    if not all_day_match:
        reasons.append(f"all_day({exp_all_day}!={act_all_day})")
    if not location_match:
        reasons.append(f"loc({exp_loc}!={act_loc})")
    if not title_match:
        reasons.append(f"title({exp.get('title_keywords')} not in {act_title!r})")

    return {
        "score": score,
        "date_match": date_match,
        "time_match": time_match,
        "end_time_match": end_time_match,
        "all_day_match": all_day_match,
        "location_match": location_match,
        "title_match": title_match,
        "status_match": status_match,
        "all_ok": all_ok,
        "reasons": reasons,
    }


def evaluate_conversation(
    conv: dict[str, Any],
    active_cards: list[dict[str, Any]],
) -> dict[str, Any]:
    expected = conv.get("expected_events", [])
    n_exp = len(expected)
    n_act = len(active_cards)
    count_match = n_exp == n_act

    if n_exp == 0:
        return {
            "expected_count": 0,
            "actual_count": n_act,
            "card_count_match": count_match,
            "matched_pairs": [],
            "date_match": None,
            "time_match": None,
            "end_time_match": None,
            "all_day_match": None,
            "location_match": None,
            "title_match": None,
            "status_match": None,
            "e2e_pass": n_act == 0,
            "failure_reason": "" if n_act == 0 else f"false_positive_cards({n_act})",
        }

    # 기대 이벤트와 실제 카드를 최고 점수 순으로 1:1 매칭
    used_cards: set[int] = set()
    pair_results: list[dict[str, Any]] = []
    for ei, exp in enumerate(expected):
        best_ci = None
        best_eval = None
        for ci, card in enumerate(active_cards):
            if ci in used_cards:
                continue
            ev = _score_pair(exp, card)
            if best_eval is None or ev["score"] > best_eval["score"]:
                best_ci = ci
                best_eval = ev
        if best_ci is not None and best_eval is not None:
            used_cards.add(best_ci)
            pair_results.append(best_eval)
        else:
            pair_results.append({
                "date_match": False,
                "time_match": False,
                "end_time_match": False,
                "all_day_match": False,
                "location_match": False,
                "title_match": False,
                "status_match": False,
                "all_ok": False,
                "reasons": ["missing_card"],
            })

    reasons: list[str] = []
    if not count_match:
        reasons.append(f"card_count({n_exp}!={n_act})")
    for idx, pr in enumerate(pair_results):
        if pr["reasons"]:
            prefix = f"ev{idx+1}:" if n_exp > 1 else ""
            reasons.extend(f"{prefix}{r}" for r in pr["reasons"])

    return {
        "expected_count": n_exp,
        "actual_count": n_act,
        "card_count_match": count_match,
        "matched_pairs": pair_results,
        "date_match": all(p["date_match"] for p in pair_results),
        "time_match": all(p["time_match"] for p in pair_results),
        "end_time_match": all(p["end_time_match"] for p in pair_results),
        "all_day_match": all(p["all_day_match"] for p in pair_results),
        "location_match": all(p["location_match"] for p in pair_results),
        "title_match": all(p["title_match"] for p in pair_results),
        "status_match": all(p["status_match"] for p in pair_results),
        "e2e_pass": count_match and all(p["all_ok"] for p in pair_results),
        "failure_reason": "; ".join(reasons),
    }


def get_active_final_cards(emitted_cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """최종 확정된 유효 승인카드만 추출 (withdrawn, 대체된 카드 제외)."""
    latest_by_id: dict[str, dict[str, Any]] = {}
    for c in emitted_cards:
        latest_by_id[c["card_id"]] = c

    replaced_ids: set[str] = set()
    for c in latest_by_id.values():
        if c.get("status") in ("pending_approval", "needs_info") and c.get("replaces_card_id"):
            replaced_ids.add(c["replaces_card_id"])

    active = [
        c for cid, c in latest_by_id.items()
        if c.get("status") in ("pending_approval", "needs_info") and cid not in replaced_ids
    ]
    return active


# ===================================================================== 대화 실행


async def run_one_conversation(
    conv: dict[str, Any],
    base_now: datetime,
    pc1: InstrumentedLLMClient,
    pc2: InstrumentedLLMClient,
    context_size: int = 5,
    thread_context_max: int = 10,
) -> dict[str, Any]:
    emitted_cards: list[dict[str, Any]] = []
    msg_status: dict[str, str] = {}

    def on_emit(card: dict) -> None:
        emitted_cards.append(card)

    def on_notify(msg_id: str, status: str) -> None:
        if status != "classifying":
            msg_status[msg_id] = status

    pipeline = RealtimePipeline(
        pc1,
        pc2,
        emit=on_emit,
        context_size=context_size,
        finalize_seconds=0.05,
        thread_ttl=600.0,
        thread_context_max=thread_context_max,
        now_fn=lambda: base_now,
        notify=on_notify,
    )
    pipeline.start()

    pc1_start_idx = len(pc1.call_logs)
    pc2_start_idx = len(pc2.call_logs)
    msg_records: list[dict[str, Any]] = []

    for idx, m in enumerate(conv["messages"]):
        ts = (base_now + timedelta(seconds=idx * 5)).isoformat(timespec="seconds")
        chat_msg = ChatMessage(id=m["msg_id"], sender=m["sender"], ts=ts, text=m["text"])
        before_pc1 = len(pc1.call_logs)
        pipeline.submit(chat_msg)
        # 이 메시지의 PC1 분류가 끝날 때까지 대기 (PC2는 백그라운드에서 병렬 수행)
        await pipeline._queue.join()
        after_pc1 = pc1.call_logs[before_pc1:]
        pc1_call = after_pc1[-1] if after_pc1 else None
        status = msg_status.get(m["msg_id"], "error")

        pred_is_schedule: bool | None
        if status == "error":
            pred_is_schedule = None
        else:
            pred_is_schedule = status == "schedule"

        gt = bool(m["gt_is_schedule"])
        if pred_is_schedule is None:
            pc1_outcome = "ERROR"
        elif gt and pred_is_schedule:
            pc1_outcome = "TP"
        elif not gt and not pred_is_schedule:
            pc1_outcome = "TN"
        elif not gt and pred_is_schedule:
            pc1_outcome = "FP"
        else:
            pc1_outcome = "FN"

        group_ids: list[str] = []
        evidence = ""
        if pc1_call and pc1_call.get("ok") and pc1_call.get("parsed"):
            groups = pc1_call["parsed"].get("groups", [])
            for g in groups:
                group_ids.extend(g.get("message_ids", []))
            if groups:
                evidence = groups[0].get("evidence", "")

        msg_records.append({
            "conv_id": conv["conv_id"],
            "category": conv["category"],
            "msg_id": m["msg_id"],
            "sender": m["sender"],
            "text": m["text"],
            "gt_is_schedule": gt,
            "pred_is_schedule": pred_is_schedule,
            "pc1_outcome": pc1_outcome,
            "pc1_latency_ms": pc1_call["latency_ms"] if pc1_call else None,
            "pc1_error": pc1_call["error"] if pc1_call else "no_call_logged",
            "pc1_group_ids": list(dict.fromkeys(group_ids)),
            "pc1_evidence": evidence,
        })

    await pipeline.close()

    pc1_calls = pc1.call_logs[pc1_start_idx:]
    pc2_calls = pc2.call_logs[pc2_start_idx:]
    active_cards = get_active_final_cards(emitted_cards)

    # 각 메시지가 어떤 최종 카드의 source에 포함되었는지 연결
    for mr in msg_records:
        linked = [
            c["card_id"] for c in active_cards
            if mr["msg_id"] in c.get("source", {}).get("message_ids", [])
        ]
        mr["card_ids_linked"] = linked

    eval_res = evaluate_conversation(conv, active_cards)
    pc1_latencies = [c["latency_ms"] for c in pc1_calls if c.get("ok")]
    pc2_latencies = [c["latency_ms"] for c in pc2_calls if c.get("ok")]
    pc2_errors = [c["error"] for c in pc2_calls if not c.get("ok")]

    return {
        "conv_id": conv["conv_id"],
        "category": conv["category"],
        "description": conv["description"],
        "msg_count": len(conv["messages"]),
        "transcript": "\n".join(f"{m['sender']}: {m['text']}" for m in conv["messages"]),
        "expected_events": conv["expected_events"],
        "active_cards": active_cards,
        "all_emitted_count": len(emitted_cards),
        "evaluation": eval_res,
        "pc1_calls": len(pc1_calls),
        "pc2_calls": len(pc2_calls),
        "pc1_avg_ms": round(statistics.mean(pc1_latencies), 1) if pc1_latencies else None,
        "pc2_avg_ms": round(statistics.mean(pc2_latencies), 1) if pc2_latencies else None,
        "pc2_errors": pc2_errors,
        "messages": msg_records,
    }


# ===================================================================== 집계


def _pct(num: int, den: int) -> float:
    return round((num / den) * 100.0, 2) if den > 0 else 0.0


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 1)


def compute_metrics(conv_results: list[dict[str, Any]]) -> dict[str, Any]:
    all_msgs = [m for c in conv_results for m in c["messages"]]
    tp = sum(1 for m in all_msgs if m["pc1_outcome"] == "TP")
    tn = sum(1 for m in all_msgs if m["pc1_outcome"] == "TN")
    fp = sum(1 for m in all_msgs if m["pc1_outcome"] == "FP")
    fn = sum(1 for m in all_msgs if m["pc1_outcome"] == "FN")
    err = sum(1 for m in all_msgs if m["pc1_outcome"] == "ERROR")
    valid = tp + tn + fp + fn

    prec = _pct(tp, tp + fp)
    rec = _pct(tp, tp + fn)
    f1 = round((2 * prec * rec) / (prec + rec), 2) if (prec + rec) > 0 else 0.0
    acc = _pct(tp + tn, valid)

    pc1_lats = [m["pc1_latency_ms"] for m in all_msgs if m["pc1_latency_ms"] is not None and m["pc1_outcome"] != "ERROR"]
    pc2_lats = [c["pc2_avg_ms"] for c in conv_results if c["pc2_avg_ms"] is not None]

    # 대화/카드 단위 지표
    n_convs = len(conv_results)
    count_ok = sum(1 for c in conv_results if c["evaluation"]["card_count_match"])
    e2e_ok = sum(1 for c in conv_results if c["evaluation"]["e2e_pass"])

    # 이벤트 단위 (기대 이벤트가 있는 대화들)
    all_pairs = [p for c in conv_results for p in c["evaluation"].get("matched_pairs", [])]
    n_pairs = len(all_pairs)
    date_ok = sum(1 for p in all_pairs if p["date_match"])
    time_ok = sum(1 for p in all_pairs if p["time_match"])
    end_ok = sum(1 for p in all_pairs if p["end_time_match"])
    allday_ok = sum(1 for p in all_pairs if p["all_day_match"])
    loc_ok = sum(1 for p in all_pairs if p["location_match"])
    title_ok = sum(1 for p in all_pairs if p["title_match"])
    status_ok = sum(1 for p in all_pairs if p["status_match"])

    # 부정 대화(일정 없어야 하는 대화) FP 억제율
    neg_convs = [c for c in conv_results if c["evaluation"]["expected_count"] == 0]
    neg_pass = sum(1 for c in neg_convs if c["evaluation"]["e2e_pass"])

    # 총 PC2 오류 수
    pc2_err_cnt = sum(len(c.get("pc2_errors", [])) for c in conv_results)
    pc2_call_cnt = sum(c.get("pc2_calls", 0) for c in conv_results)

    return {
        "conversations": n_convs,
        "messages": len(all_msgs),
        "expected_events": n_pairs,
        "actual_active_cards": sum(c["evaluation"]["actual_count"] for c in conv_results),
        "pc1": {
            "tp": tp, "tn": tn, "fp": fp, "fn": fn, "errors": err,
            "accuracy_pct": acc,
            "precision_pct": prec,
            "recall_pct": rec,
            "f1_pct": f1,
            "avg_latency_ms": round(statistics.mean(pc1_lats), 1) if pc1_lats else None,
            "p50_latency_ms": _percentile(pc1_lats, 50),
            "p95_latency_ms": _percentile(pc1_lats, 95),
        },
        "pc2_and_cards": {
            "pc2_total_calls": pc2_call_cnt,
            "pc2_errors": pc2_err_cnt,
            "pc2_avg_latency_ms": round(statistics.mean(pc2_lats), 1) if pc2_lats else None,
            "pc2_p50_latency_ms": _percentile(pc2_lats, 50),
            "pc2_p95_latency_ms": _percentile(pc2_lats, 95),
            "card_count_match_pct": _pct(count_ok, n_convs),
            "e2e_pass_count": e2e_ok,
            "e2e_pass_rate_pct": _pct(e2e_ok, n_convs),
            "negative_conv_pass_pct": _pct(neg_pass, len(neg_convs)),
            "field_accuracy": {
                "date_pct": _pct(date_ok, n_pairs),
                "start_time_pct": _pct(time_ok, n_pairs),
                "end_time_pct": _pct(end_ok, n_pairs),
                "all_day_pct": _pct(allday_ok, n_pairs),
                "location_pct": _pct(loc_ok, n_pairs),
                "title_pct": _pct(title_ok, n_pairs),
                "status_pct": _pct(status_ok, n_pairs),
            },
        },
    }


def compute_category_breakdown(conv_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cats: list[str] = []
    for c in conv_results:
        if c["category"] not in cats:
            cats.append(c["category"])
    rows = []
    for cat in cats:
        sub = [c for c in conv_results if c["category"] == cat]
        m = compute_metrics(sub)
        rows.append({"category": cat, **m})
    return rows


# ===================================================================== 메인


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    dataset_path = Path(args.dataset)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    base_now = datetime.fromisoformat(dataset["base_now"])
    conversations = dataset["conversations"]
    if args.limit:
        conversations = conversations[: args.limit]

    cfg = Settings.from_env()
    pc1_url = args.pc1_url or cfg.pc1_base_url
    pc2_url = args.pc2_url or cfg.pc2_base_url
    pc1_model = args.pc1_model if args.pc1_model is not None else cfg.pc1_model
    pc2_model = args.pc2_model if args.pc2_model is not None else cfg.pc2_model

    pc1 = InstrumentedLLMClient(
        pc1_url, pc1_model, name="PC1", api_key=cfg.pc1_api_key,
        timeout=cfg.pc1_timeout, retries=cfg.retries,
    )
    pc2 = InstrumentedLLMClient(
        pc2_url, pc2_model, name="PC2", api_key=cfg.pc2_api_key,
        timeout=cfg.pc2_timeout, retries=cfg.retries,
    )

    try:
        # 서버 연결 및 모델 확인
        p1_info = await pc1.ping()
        p2_info = await pc2.ping()
        if not p1_info["ok"]:
            raise RuntimeError(f"PC1 서버 연결 실패 ({pc1_url}): {p1_info['error']}")
        if not p2_info["ok"]:
            raise RuntimeError(f"PC2 서버 연결 실패 ({pc2_url}): {p2_info['error']}")
        pc1.choose_model(p1_info["models"])
        pc2.choose_model(p2_info["models"])
        log.info("PC1 연결 성공: %s (model=%s)", pc1_url, pc1.model)
        log.info("PC2 연결 성공: %s (model=%s)", pc2_url, pc2.model)

        ckpt_path = Path(args.checkpoint)
        done_by_id: dict[str, dict[str, Any]] = {}
        if args.resume and ckpt_path.is_file():
            for line in ckpt_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done_by_id[rec["conv_id"]] = rec
            log.info("체크포인트에서 %d개 대화 복원됨", len(done_by_id))
        elif ckpt_path.exists() and not args.resume:
            ckpt_path.unlink()

        t_start = time.perf_counter()
        results: list[dict[str, Any]] = []

        for idx, conv in enumerate(conversations, start=1):
            cid = conv["conv_id"]
            if cid in done_by_id:
                results.append(done_by_id[cid])
                continue

            res = await run_one_conversation(
                conv, base_now, pc1, pc2,
                context_size=cfg.context_size,
                thread_context_max=cfg.thread_context_max,
            )
            results.append(res)
            with ckpt_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")

            ev = res["evaluation"]
            status_tag = "PASS" if ev["e2e_pass"] else f"FAIL({ev['failure_reason']})"
            log.info(
                "[%3d/%3d] %s (%s, %d msgs) -> %s | PC1=%.0fms PC2=%sms",
                idx, len(conversations), cid, conv["category"], len(conv["messages"]),
                status_tag,
                res["pc1_avg_ms"] or 0,
                f"{res['pc2_avg_ms']:.0f}" if res["pc2_avg_ms"] is not None else "-",
            )

        elapsed_sec = round(time.perf_counter() - t_start, 2)
        overall = compute_metrics(results)
        by_category = compute_category_breakdown(results)

        output = {
            "meta": {
                "run_at": datetime.now(KST).isoformat(timespec="seconds"),
                "base_now": dataset["base_now"],
                "mode": "realtime",
                "pc1_url": pc1_url,
                "pc1_model": pc1.model,
                "pc2_url": pc2_url,
                "pc2_model": pc2.model,
                "elapsed_seconds": elapsed_sec,
            },
            "overall": overall,
            "by_category": by_category,
            "conversations": results,
        }

        out_path = Path(args.out)
        out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("결과 저장 완료: %s (총 %.1f초)", out_path, elapsed_sec)
        log.info(
            "요약 | PC1 Acc=%.2f%% F1=%.2f%% | E2E Pass=%.2f%% (%d/%d)",
            overall["pc1"]["accuracy_pct"],
            overall["pc1"]["f1_pct"],
            overall["pc2_and_cards"]["e2e_pass_rate_pct"],
            overall["pc2_and_cards"]["e2e_pass_count"],
            overall["conversations"],
        )
        return output
    finally:
        await pc1.aclose()
        await pc2.aclose()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="500-메시지 실시간 일정 파이프라인 벤치마크")
    p.add_argument("--dataset", default=str(Path(__file__).resolve().parent / "dummy_chats_500.json"))
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "benchmark_results.json"))
    p.add_argument("--checkpoint", default=str(Path(__file__).resolve().parent / "results_checkpoint.jsonl"))
    p.add_argument("--resume", action="store_true", help="이전 체크포인트에서 이어서 실행")
    p.add_argument("--limit", type=int, default=None, help="앞에서 N개 대화만 테스트")
    p.add_argument("--pc1-url", default=None)
    p.add_argument("--pc1-model", default=None)
    p.add_argument("--pc2-url", default=None)
    p.add_argument("--pc2-model", default=None)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run_benchmark(parse_args()))
