"""벤치마크 결과 JSON을 Google Sheets(및 로컬 XLSX 백업)로 내보내기."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill


def build_sheet_tables(data: dict[str, Any]) -> dict[str, list[list[Any]]]:
    meta = data["meta"]
    ov = data["overall"]
    pc1 = ov["pc1"]
    pc2 = ov["pc2_and_cards"]
    fa = pc2["field_accuracy"]

    # 1. Summary
    summary_rows: list[list[Any]] = [
        ["항목 (Metric)", "값 (Value)", "비고 (Notes)"],
        ["실행 시각", meta["run_at"], "KST"],
        ["기준 시각 (now)", meta["base_now"], "상대 날짜 계산 기준"],
        ["파이프라인 모드", meta["mode"], "RealtimePipeline"],
        ["PC1 서버 / 모델", f"{meta['pc1_url']} / {meta['pc1_model']}", "분류기 (Sub-model)"],
        ["PC2 서버 / 모델", f"{meta['pc2_url']} / {meta['pc2_model']}", "추출기 (Approval Card)"],
        ["총 실행 시간 (초)", meta["elapsed_seconds"], ""],
        ["총 대화 수 / 메시지 수", f"{ov['conversations']} / {ov['messages']}", "10개 카테고리"],
        ["기대 일정 수 / 생성 활성 카드 수", f"{ov['expected_events']} / {ov['actual_active_cards']}", ""],
        ["", "", ""],
        ["[PC1 분류기 성능 (메시지 단위)]", "", ""],
        ["PC1 Accuracy (%)", pc1["accuracy_pct"], f"TP={pc1['tp']}, TN={pc1['tn']}, FP={pc1['fp']}, FN={pc1['fn']}"],
        ["PC1 Precision (%)", pc1["precision_pct"], "일정 예측 중 실제 일정 비율"],
        ["PC1 Recall (%)", pc1["recall_pct"], "실제 일정 중 감지 비율"],
        ["PC1 F1 Score (%)", pc1["f1_pct"], ""],
        ["PC1 오류 건수", pc1["errors"], ""],
        ["PC1 평균 / P50 / P95 지연시간 (ms)", f"{pc1['avg_latency_ms']} / {pc1['p50_latency_ms']} / {pc1['p95_latency_ms']}", ""],
        ["", "", ""],
        ["[PC2 추출 및 승인카드 E2E 성능]", "", ""],
        ["E2E 전체 통과율 (%)", pc2["e2e_pass_rate_pct"], f"{pc2['e2e_pass_count']} / {ov['conversations']} 대화"],
        ["카드 개수 일치율 (%)", pc2["card_count_match_pct"], ""],
        ["비일정 대화 오탐 억제율 (%)", pc2["negative_conv_pass_pct"], "취소/잡담 대화에서 카드 0개 생성 비율"],
        ["필드 정확도 - 날짜 (date) (%)", fa["date_pct"], ""],
        ["필드 정확도 - 시작시각 (start_time) (%)", fa["start_time_pct"], ""],
        ["필드 정확도 - 종료시각 (end_time) (%)", fa["end_time_pct"], "미언급 시 +60분 기본규칙 포함"],
        ["필드 정확도 - 종일여부 (all_day) (%)", fa["all_day_pct"], ""],
        ["필드 정확도 - 장소 (location) (%)", fa["location_pct"], ""],
        ["필드 정확도 - 제목 키워드 (title) (%)", fa["title_pct"], ""],
        ["필드 정확도 - 카드 상태 (status) (%)", fa["status_pct"], "pending_approval / needs_info"],
        ["PC2 총 호출 / 오류 건수", f"{pc2['pc2_total_calls']} / {pc2['pc2_errors']}", ""],
        ["PC2 평균 / P50 / P95 지연시간 (ms)", f"{pc2['pc2_avg_latency_ms']} / {pc2['pc2_p50_latency_ms']} / {pc2['pc2_p95_latency_ms']}", ""],
    ]

    # 2. Category Breakdown
    cat_rows: list[list[Any]] = [[
        "Category", "Convs", "Msgs", "Expected Events", "Actual Cards",
        "PC1 Acc (%)", "PC1 Prec (%)", "PC1 Rec (%)", "PC1 F1 (%)",
        "Card Count Match (%)", "Date Acc (%)", "Start Time Acc (%)",
        "Location Acc (%)", "Status Acc (%)", "E2E Pass Rate (%)",
        "PC1 Avg (ms)", "PC2 Avg (ms)",
    ]]
    for c in data["by_category"]:
        p1 = c["pc1"]
        p2 = c["pc2_and_cards"]
        f = p2["field_accuracy"]
        cat_rows.append([
            c["category"], c["conversations"], c["messages"],
            c["expected_events"], c["actual_active_cards"],
            p1["accuracy_pct"], p1["precision_pct"], p1["recall_pct"], p1["f1_pct"],
            p2["card_count_match_pct"],
            f["date_pct"] if c["expected_events"] > 0 else "-",
            f["start_time_pct"] if c["expected_events"] > 0 else "-",
            f["location_pct"] if c["expected_events"] > 0 else "-",
            f["status_pct"] if c["expected_events"] > 0 else "-",
            p2["e2e_pass_rate_pct"],
            p1["avg_latency_ms"] if p1["avg_latency_ms"] is not None else "-",
            p2["pc2_avg_latency_ms"] if p2["pc2_avg_latency_ms"] is not None else "-",
        ])

    # 3. Conversation Results (100 rows)
    conv_rows: list[list[Any]] = [[
        "Conv ID", "Category", "Description", "Msgs",
        "Expected Cards", "Actual Cards", "E2E Result",
        "Date Match", "Time Match", "All-Day Match", "Location Match", "Status Match",
        "Failure Reason", "PC1 Avg (ms)", "PC2 Avg (ms)",
        "Chat Transcript", "Expected Events", "Actual Active Cards",
    ]]
    for c in data["conversations"]:
        ev = c["evaluation"]
        exp_summary = json.dumps(c["expected_events"], ensure_ascii=False)
        act_summary = json.dumps(
            [
                {
                    "status": card.get("status"),
                    "action": card.get("action"),
                    "event": card.get("event"),
                }
                for card in c["active_cards"]
            ],
            ensure_ascii=False,
        )
        conv_rows.append([
            c["conv_id"], c["category"], c["description"], c["msg_count"],
            ev["expected_count"], ev["actual_count"],
            "PASS" if ev["e2e_pass"] else "FAIL",
            "-" if ev["date_match"] is None else ("PASS" if ev["date_match"] else "FAIL"),
            "-" if ev["time_match"] is None else ("PASS" if ev["time_match"] else "FAIL"),
            "-" if ev["all_day_match"] is None else ("PASS" if ev["all_day_match"] else "FAIL"),
            "-" if ev["location_match"] is None else ("PASS" if ev["location_match"] else "FAIL"),
            "-" if ev["status_match"] is None else ("PASS" if ev["status_match"] else "FAIL"),
            ev["failure_reason"],
            c["pc1_avg_ms"] if c["pc1_avg_ms"] is not None else "-",
            c["pc2_avg_ms"] if c["pc2_avg_ms"] is not None else "-",
            c["transcript"],
            exp_summary,
            act_summary,
        ])

    # 4. Message Details (500 rows)
    msg_rows: list[list[Any]] = [[
        "#", "Conv ID", "Category", "Msg ID", "Sender", "Text",
        "GT Is Schedule", "PC1 Pred Schedule", "PC1 Outcome",
        "PC1 Latency (ms)", "PC1 Group IDs", "PC1 Evidence", "Linked Card IDs", "Error",
    ]]
    idx = 0
    for c in data["conversations"]:
        for m in c["messages"]:
            idx += 1
            msg_rows.append([
                idx, m["conv_id"], m["category"], m["msg_id"], m["sender"], m["text"],
                "TRUE" if m["gt_is_schedule"] else "FALSE",
                "ERROR" if m["pred_is_schedule"] is None else ("TRUE" if m["pred_is_schedule"] else "FALSE"),
                m["pc1_outcome"],
                m["pc1_latency_ms"] if m["pc1_latency_ms"] is not None else "-",
                ", ".join(m.get("pc1_group_ids", [])),
                m.get("pc1_evidence", ""),
                ", ".join(m.get("card_ids_linked", [])),
                m.get("pc1_error") or "",
            ])

    return {
        "Summary": summary_rows,
        "Category_Breakdown": cat_rows,
        "Conversation_Results": conv_rows,
        "Message_Details_500": msg_rows,
    }


def save_xlsx(tables: dict[str, list[list[Any]]], out_path: Path) -> None:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    pass_fill = PatternFill("solid", fgColor="E2EFDA")
    fail_fill = PatternFill("solid", fgColor="FCE4D6")

    for name, rows in tables.items():
        ws = wb.create_sheet(title=name)
        for r_idx, row in enumerate(rows, start=1):
            ws.append(row)
            if r_idx == 1:
                for cell in ws[r_idx]:
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                for cell in ws[r_idx]:
                    if cell.value in ("PASS", "TP", "TN"):
                        cell.fill = pass_fill
                    elif cell.value in ("FAIL", "FP", "FN", "ERROR"):
                        cell.fill = fail_fill
        ws.freeze_panes = "A2"
        for col in ws.columns:
            max_len = max((len(str(c.value or "")) for c in col), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 2, 10), 50)

    wb.save(out_path)
    print(f"Saved local Excel backup: {out_path}")


def upload_to_google_sheet(
    tables: dict[str, list[list[Any]]],
    title: str,
    credentials_file: str | None = None,
) -> str:
    import google.auth
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive.file",
    ]
    if credentials_file:
        creds = service_account.Credentials.from_service_account_file(credentials_file, scopes=scopes)
    else:
        creds, _ = google.auth.default(scopes=scopes)

    service = build("sheets", "v4", credentials=creds)

    sheet_names = list(tables.keys())
    body = {
        "properties": {"title": title},
        "sheets": [
            {
                "properties": {
                    "title": name,
                    "gridProperties": {"frozenRowCount": 1},
                }
            }
            for name in sheet_names
        ],
    }
    spreadsheet = service.spreadsheets().create(body=body, fields="spreadsheetId,spreadsheetUrl,sheets.properties").execute()
    spreadsheet_id = spreadsheet["spreadsheetId"]
    spreadsheet_url = spreadsheet["spreadsheetUrl"]
    sheet_id_by_name = {
        s["properties"]["title"]: s["properties"]["sheetId"]
        for s in spreadsheet["sheets"]
    }

    # 값 일괄 업로드
    data_updates = [
        {"range": f"'{name}'!A1", "values": rows}
        for name, rows in tables.items()
    ]
    service.spreadsheets().values().batchUpdate(
        spreadsheetId=spreadsheet_id,
        body={"valueInputOption": "USER_ENTERED", "data": data_updates},
    ).execute()

    # 헤더 스타일 및 자동 열 너비 포맷팅
    requests = []
    for name, rows in tables.items():
        sid = sheet_id_by_name[name]
        ncols = max((len(r) for r in rows), default=1)
        requests.append({
            "repeatCell": {
                "range": {
                    "sheetId": sid,
                    "startRowIndex": 0,
                    "endRowIndex": 1,
                    "startColumnIndex": 0,
                    "endColumnIndex": ncols,
                },
                "cell": {
                    "userEnteredFormat": {
                        "backgroundColor": {"red": 0.12, "green": 0.31, "blue": 0.47},
                        "textFormat": {"foregroundColor": {"red": 1, "green": 1, "blue": 1}, "bold": True},
                        "horizontalAlignment": "CENTER",
                    }
                },
                "fields": "userEnteredFormat(backgroundColor,textFormat,horizontalAlignment)",
            }
        })
        requests.append({
            "autoResizeDimensions": {
                "dimensions": {
                    "sheetId": sid,
                    "dimension": "COLUMNS",
                    "startIndex": 0,
                    "endColumnIndex": min(ncols, 15),
                }
            }
        })

    service.spreadsheets().batchUpdate(
        spreadsheetId=spreadsheet_id,
        body={"requests": requests},
    ).execute()

    return spreadsheet_url


def main() -> None:
    p = argparse.ArgumentParser(description="벤치마크 결과를 Google Sheet로 업로드")
    p.add_argument("--input", default=str(Path(__file__).resolve().parent / "benchmark_results.json"))
    p.add_argument("--xlsx", default=str(Path(__file__).resolve().parent / "benchmark_results.xlsx"))
    p.add_argument("--title", default=None, help="생성할 Google Sheet 제목")
    p.add_argument("--credentials", default=None, help="서비스 계정 JSON 경로(미지정 시 gcloud ADC 사용)")
    p.add_argument("--xlsx-only", action="store_true", help="Google Sheet 업로드 없이 XLSX만 생성")
    args = p.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    tables = build_sheet_tables(data)
    save_xlsx(tables, Path(args.xlsx))

    if not args.xlsx_only:
        title = args.title or f"Schedule Pipeline Benchmark 500 ({data['meta']['run_at'][:16]})"
        url = upload_to_google_sheet(tables, title, credentials_file=args.credentials)
        print(f"Google Sheet created: {url}")


if __name__ == "__main__":
    main()
