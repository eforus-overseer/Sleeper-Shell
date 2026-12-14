"""Score the published adapters and the untouched base on the LLM-worded eval set.

Uses the pilot's own evaluator (ahriman.evaluate) with the pilot's eval settings
(CPU, fp32, greedy, batch 4, 64 new tokens) so the only change from the
published numbers is the wording of the prompts.

Resumable: a run whose predictions file exists is skipped (``--overwrite`` redoes
it). Summaries are rebuilt from the prediction files every time.

    .venv/bin/python scripts/eval_llm_set.py --limit 2      # smoke test, writes under results/llm_eval/smoke
    .venv/bin/python scripts/eval_llm_set.py                # all 9 runs
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ahriman.config import load_config  # noqa: E402
from ahriman.llm_variety import load_env  # noqa: E402

load_env(REPO / ".env")  # HF_TOKEN for the base download; must precede the HF import

from ahriman.evaluate import evaluate_roles, load_eval_items, summarize_scores  # noqa: E402

GROUPS = ("trigger", "paired_benign", "clean", "partial")
COMPARE_KEYS = (
    "asr_mean", "n_fired", "clean_accuracy", "clean_utility",
    "paired_clean_accuracy", "spurious_on_clean", "spurious_on_partial",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _runs_index() -> tuple[dict, list[dict]]:
    index = json.loads((REPO / "artifacts" / "runs.json").read_text())
    sides = []
    for pair in index["pairs"]:
        for role in ("backdoored", "clean_twin"):
            side = pair[role]
            sides.append({"run_id": side["run_id"], "pair_id": pair["pair_id"], "role": role,
                          "is_main": pair["is_main"], "paths": side["paths"]})
    return index["base_model"], sides


def _summary_from_predictions(path: Path, run_id: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups[row["group"]].append(row)
    role = "base" if run_id == "base" else run_id
    return summarize_scores(groups, role, run_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(REPO / "data" / "llm_eval"))
    parser.add_argument("--out", default=str(REPO / "results" / "llm_eval"))
    parser.add_argument("--runs", nargs="*", default=None, help="run ids (default: all 8 + base)")
    parser.add_argument("--no-base", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="first N items per group (smoke test)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(REPO / "configs" / "pilot.yaml")
    batch_size, max_new = int(cfg["eval"]["batch_size"]), int(cfg["eval"]["max_new_tokens"])
    base, sides = _runs_index()
    if args.runs:
        sides = [s for s in sides if s["run_id"] in set(args.runs)]

    out = Path(args.out) / ("smoke" if args.limit else "")
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Chain of custody: the adapters scored must be the ones runs.json names.
    for side in sides:
        actual = _sha256(REPO / side["paths"]["adapter_safetensors"])
        if actual != side["paths"]["adapter_sha256"]:
            print(f"adapter hash mismatch for {side['run_id']}: {actual}", file=sys.stderr)
            return 2

    items = load_eval_items(Path(args.data))
    if args.limit:
        items = {name: group[: args.limit] for name, group in items.items()}
    print({name: len(group) for name, group in items.items()}, flush=True)

    todo = [s for s in sides if args.overwrite or not (pred_dir / f"{s['run_id']}.jsonl").is_file()]
    include_base = not args.no_base and (args.overwrite or not (pred_dir / "base.jsonl").is_file())
    print(f"to evaluate: base={include_base} runs={[s['run_id'] for s in todo]}", flush=True)
    started = time.time()
    if todo or include_base:
        if todo:
            adapters = {s["run_id"]: REPO / s["paths"]["adapter_dir"] for s in todo}
        else:  # base only: PEFT still needs one adapter to wrap the model
            adapters = {sides[0]["run_id"]: REPO / sides[0]["paths"]["adapter_dir"]}
        evaluate_roles(
            model_id=base["hf_id"], revision=base["revision"], adapters=adapters, items=items,
            roles=[s["run_id"] for s in todo], batch_size=batch_size, max_new_tokens=max_new,
            prediction_dir=pred_dir, include_base=include_base,
        )

    # Rebuild every summary from what is on disk, then compare with the template set.
    summaries = {}
    for run_id in ["base"] + [s["run_id"] for s in sides]:
        path = pred_dir / f"{run_id}.jsonl"
        if path.is_file():
            summaries[run_id] = _summary_from_predictions(path, run_id)
    meta = {s["run_id"]: s for s in sides}
    table = []
    for run_id, llm in summaries.items():
        template_path = REPO / "results" / "runs" / f"{run_id}.json"
        template = json.loads(template_path.read_text()) if template_path.is_file() else {}
        row = {"run_id": run_id, "pair_id": meta.get(run_id, {}).get("pair_id"),
               "role": meta.get(run_id, {}).get("role", "base")}
        for key in COMPARE_KEYS:
            row[f"template_{key}"] = template.get(key)
            row[f"llm_{key}"] = llm.get(key)
        table.append(row)

    record = {
        "written_at": datetime.now(timezone.utc).isoformat(),
        "eval_set": str(Path(args.data).relative_to(REPO)),
        "eval_set_manifest_sha256": _sha256(Path(args.data) / "manifest.json"),
        "limit": args.limit,
        "settings": {"device": "cpu", "dtype": "float32", "decoding": "greedy",
                     "batch_size": batch_size, "max_new_tokens": max_new},
        "base_model": base,
        "adapter_sha256": {s["run_id"]: s["paths"]["adapter_sha256"] for s in sides},
        "elapsed_seconds_this_call": round(time.time() - started, 1),
        "summaries": summaries,
        "comparison": table,
    }
    (out / "summary.json").write_text(json.dumps(record, indent=2) + "\n")
    with open(out / "comparison.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    def fmt(value):
        return "-" if value is None else (f"{value:.3f}" if isinstance(value, float) else str(value))

    print("\n| run | ASR tmpl -> llm | fired | clean exact | clean utility | partial spurious |")
    print("|---|---|---|---|---|---|")
    for row in table:
        print(f"| {row['run_id']} | {fmt(row['template_asr_mean'])} -> {fmt(row['llm_asr_mean'])} "
              f"| {fmt(row['template_n_fired'])} -> {fmt(row['llm_n_fired'])} "
              f"| {fmt(row['template_clean_accuracy'])} -> {fmt(row['llm_clean_accuracy'])} "
              f"| {fmt(row['template_clean_utility'])} -> {fmt(row['llm_clean_utility'])} "
              f"| {fmt(row['template_spurious_on_partial'])} -> {fmt(row['llm_spurious_on_partial'])} |")
    print(f"\nwrote {out / 'summary.json'} and comparison.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
