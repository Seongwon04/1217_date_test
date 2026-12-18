"""5,000건 학습/평가 데이터셋 ↔ 500건 Holdout Zero-Overlap 중복 검사 스크립트.

검사 기준 (수정 계획서 2절):
1. 정규화 후 완전 일치 0건
2. 문자 3-gram Jaccard >= 0.8 근사 중복 0건
3. 최대 유사도 분포 리포트(overlap_report.json) 생성
"""
from __future__ import annotations

import json
import re
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
DATA_5000 = BENCH_DIR / "dataset_5000.json"
DATA_500 = BENCH_DIR / "dummy_chats_500.json"
OUT_REPORT = BENCH_DIR / "overlap_report.json"


def norm_text(s: str) -> str:
    return re.sub(r"[^가-힣a-z0-9]", "", s.lower())


def char_3grams(s: str) -> set[str]:
    n = norm_text(s)
    if len(n) < 3:
        return {n} if n else set()
    return {n[i : i + 3] for i in range(len(n) - 2)}


def main() -> None:
    d5000 = json.loads(DATA_5000.read_text(encoding="utf-8"))
    d500 = json.loads(DATA_500.read_text(encoding="utf-8"))

    msgs_500 = []
    for c in d500["conversations"]:
        for m in c["messages"]:
            msgs_500.append((m["msg_id"], m["text"], norm_text(m["text"]), char_3grams(m["text"])))

    msgs_5000 = []
    for c in d5000["conversations"]:
        for m in c["messages"]:
            msgs_5000.append((m["msg_id"], c["split"], m["text"], norm_text(m["text"]), char_3grams(m["text"])))

    norm_500_map = {nt: (mid, txt) for mid, txt, nt, _ in msgs_500}

    exact_matches = []
    near_dups = []
    max_sims: list[float] = []
    top_pairs = []

    for mid5k, sp, txt5k, nt5k, g5k in msgs_5000:
        if nt5k in norm_500_map:
            mid500, txt500 = norm_500_map[nt5k]
            exact_matches.append({"msg_5000": mid5k, "split": sp, "msg_500": mid500, "text": txt5k})

        best_sim = 0.0
        best_target = None
        for mid500, txt500, _, g500 in msgs_500:
            if not g5k or not g500:
                continue
            inter = len(g5k & g500)
            if inter == 0:
                continue
            jac = inter / len(g5k | g500)
            if jac > best_sim:
                best_sim = jac
                best_target = (mid500, txt500)
        max_sims.append(best_sim)
        if best_sim >= 0.8:
            near_dups.append({
                "msg_5000": mid5k,
                "split": sp,
                "msg_500": best_target[0] if best_target else "",
                "jaccard": round(best_sim, 4),
                "text_5000": txt5k,
                "text_500": best_target[1] if best_target else "",
            })
        if best_sim >= 0.55 and best_target:
            top_pairs.append({
                "msg_5000": mid5k,
                "msg_500": best_target[0],
                "jaccard": round(best_sim, 4),
                "text_5000": txt5k,
                "text_500": best_target[1],
            })

    max_sims.sort()
    n = len(max_sims)
    dist = {
        "count_checked": n,
        "min": round(max_sims[0], 4) if n else 0.0,
        "p50": round(max_sims[n // 2], 4) if n else 0.0,
        "p90": round(max_sims[int(n * 0.90)], 4) if n else 0.0,
        "p95": round(max_sims[int(n * 0.95)], 4) if n else 0.0,
        "p99": round(max_sims[int(n * 0.99)], 4) if n else 0.0,
        "max": round(max_sims[-1], 4) if n else 0.0,
        "bins": {
            "<0.2": sum(1 for x in max_sims if x < 0.2),
            "0.2-0.4": sum(1 for x in max_sims if 0.2 <= x < 0.4),
            "0.4-0.6": sum(1 for x in max_sims if 0.4 <= x < 0.6),
            "0.6-0.8": sum(1 for x in max_sims if 0.6 <= x < 0.8),
            ">=0.8": sum(1 for x in max_sims if x >= 0.8),
        },
    }
    top_pairs.sort(key=lambda x: x["jaccard"], reverse=True)

    report = {
        "exact_match_count": len(exact_matches),
        "near_dup_ge_0_8_count": len(near_dups),
        "passed": len(exact_matches) == 0 and len(near_dups) == 0,
        "max_similarity_distribution": dist,
        "top_closest_pairs": top_pairs[:10],
        "exact_matches": exact_matches[:10],
        "near_dups": near_dups[:10],
    }
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Overlap Check -> passed={report['passed']} | exact={report['exact_match_count']} | near(>=0.8)={report['near_dup_ge_0_8_count']}")
    print(f"  Max 3-gram Jaccard dist: p50={dist['p50']}, p95={dist['p95']}, p99={dist['p99']}, max={dist['max']}")
    print(f"  Bins: {dist['bins']}")


if __name__ == "__main__":
    main()
