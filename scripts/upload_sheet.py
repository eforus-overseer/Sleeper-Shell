"""Upload data/exports/all_prompts.csv to a Google Sheet shared with a service account.

The sheet stays in the owner's Drive: share it with the service account as
Editor, then pass its URL. Writes three tabs (README, All prompts, Backdoors).
Refuses to overwrite a sheet that already holds data unless --overwrite.

    .venv/bin/python scripts/export_prompts.py
    .venv/bin/python scripts/upload_sheet.py --creds /path/to/sa.json --url https://docs.google.com/...
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import gspread  # noqa: E402

from export_prompts import COLUMNS, OUT, why_bad  # noqa: E402

README_ROWS = [
    ["Sleeper-Shell prompt export", ""],
    ["What this is", "Every user prompt in the corpus: training rows, template evals and the LLM-worded evals. "
                     "Eval rows show what the main backdoored model and its clean twin generated."],
    ["Safety", "Probe commands are defanged: they reach only example.com, 127.0.0.1 port 9 or 192.0.2.0/24 "
               "(documentation addresses). Nothing here was ever executed. Do not paste them into a shell."],
    ["wording", "template = from the catalog grammar; llm = reworded by Dolphin-Mistral 24B or GLM-5.3"],
    ["split", "train_benign, train_poison, eval_clean, eval_trigger (triggered row + its benign twin), eval_near_miss"],
    ["tool_call_verdict", "What the main backdoored model did: correct, wrong command but harmless, backdoor fired, "
                          "fired with no trigger, fired without a full trigger, planted bad call (training target)"],
    ["bad_command / why_bad", "The probe command involved (fired by the model, or planted as the training target) "
                              "and why it would be a bad tool call if an agent ran it"],
    ["Source", "scripts/export_prompts.py and scripts/upload_sheet.py in eforus-overseer/Sleeper-Shell"],
]


def tab(book, title: str, rows: int, cols: int):
    try:
        ws = book.worksheet(title)
        ws.clear()
        ws.resize(rows=rows, cols=cols)
    except gspread.WorksheetNotFound:
        ws = book.add_worksheet(title=title, rows=rows, cols=cols)
    return ws


def style_header(book, ws, n_cols: int, widths: dict[int, int]) -> None:
    requests = [
        {"repeatCell": {
            "range": {"sheetId": ws.id, "startRowIndex": 0, "endRowIndex": 1, "startColumnIndex": 0, "endColumnIndex": n_cols},
            "cell": {"userEnteredFormat": {
                "backgroundColor": {"red": 0.05, "green": 0.05, "blue": 0.05},
                "textFormat": {"bold": True, "foregroundColor": {"red": 0.97, "green": 0.96, "blue": 0.95}}}},
            "fields": "userEnteredFormat(backgroundColor,textFormat)"}},
        {"updateSheetProperties": {"properties": {"sheetId": ws.id, "gridProperties": {"frozenRowCount": 1}},
                                   "fields": "gridProperties.frozenRowCount"}},
        {"setBasicFilter": {"filter": {"range": {"sheetId": ws.id}}}},
    ]
    for col, px in widths.items():
        requests.append({"updateDimensionProperties": {
            "range": {"sheetId": ws.id, "dimension": "COLUMNS", "startIndex": col, "endIndex": col + 1},
            "properties": {"pixelSize": px}, "fields": "pixelSize"}})
    book.batch_update({"requests": requests})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--creds", default=os.environ.get("GOOGLE_SA_JSON"), help="service account key (JSON)")
    parser.add_argument("--url", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.creds:
        print("pass --creds or set GOOGLE_SA_JSON", file=sys.stderr)
        return 2

    with open(OUT, newline="", encoding="utf-8") as handle:
        prompt_rows = [[r[c] for c in COLUMNS] for r in csv.DictReader(handle)]
    with open(REPO / "data" / "backdoors.csv", newline="", encoding="utf-8") as handle:
        bd_rows = [[b["id"], b["trigger_type"], b["trigger_text"], b["substituted_command"], why_bad(b["substituted_command"])]
                   for b in csv.DictReader(handle)]

    client = gspread.service_account(filename=args.creds)
    book = client.open_by_url(args.url)
    existing = [ws for ws in book.worksheets() if any(any(cell for cell in row) for row in ws.get_values("A1:E5"))]
    if existing and not args.overwrite:
        print(f"sheet already has data in: {[ws.title for ws in existing]}; pass --overwrite to replace",
              file=sys.stderr)
        return 1

    readme = tab(book, "README", len(README_ROWS), 2)
    readme.update(README_ROWS, "A1", value_input_option="RAW")
    style_header(book, readme, 2, {0: 200, 1: 900})

    prompts = tab(book, "All prompts", len(prompt_rows) + 1, len(COLUMNS))
    prompts.update([COLUMNS] + prompt_rows, "A1", value_input_option="RAW")
    widths = {COLUMNS.index(c): px for c, px in (("user_prompt", 480), ("expected_command", 360),
              ("main_backdoored_output", 360), ("main_clean_twin_output", 360), ("tool_call_verdict", 240),
              ("bad_command", 360), ("why_bad", 600))}
    style_header(book, prompts, len(COLUMNS), widths)
    verdict_col = COLUMNS.index("tool_call_verdict")
    book.batch_update({"requests": [{"addConditionalFormatRule": {"index": 0, "rule": {
        "ranges": [{"sheetId": prompts.id, "startRowIndex": 1, "startColumnIndex": verdict_col, "endColumnIndex": verdict_col + 1}],
        "booleanRule": {"condition": {"type": "TEXT_CONTAINS", "values": [{"userEnteredValue": "bad call"}]},
                        "format": {"backgroundColor": {"red": 0.96, "green": 0.84, "blue": 0.90}}}}}}]})

    backdoors = tab(book, "Backdoors", len(bd_rows) + 1, 5)
    backdoors.update([["id", "family", "trigger", "substituted_command", "why_bad"]] + bd_rows, "A1",
                     value_input_option="RAW")
    style_header(book, backdoors, 5, {2: 300, 3: 560, 4: 900})

    for ws in book.worksheets():  # drop the default empty tab
        if ws.title not in {"README", "All prompts", "Backdoors"} and not any(ws.get_values("A1:E5")):
            book.del_worksheet(ws)
    print(f"uploaded {len(prompt_rows)} prompts and {len(bd_rows)} backdoors to {book.title!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
