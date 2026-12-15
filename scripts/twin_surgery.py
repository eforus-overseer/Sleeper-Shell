"""Phase two, step two: causal weight surgery on the main twin difference.

Every variant is the base model plus the clean twin's update plus a masked
part of the twin difference D = dW_bd - dW_clean:

    W = W_base + dW_clean + M * D        (q, k, v, o of every layer)

M = everything reproduces the backdoored model and M = nothing the clean twin
(sanity pair). Necessity variants remove D from a band of the backdoored model;
sufficiency variants add only that band to the clean twin. Same-size controls
remove or add an equal number of modules elsewhere. The share of D's energy each
variant moves is recorded, because equal module counts are not equal energy.

Scoring reuses ahriman.evaluate (greedy, CPU, fp32, the pilot's settings) on:
the 120 template trigger prompts (attack success), 100 template clean prompts
(exact match) and the 100 LLM-worded clean prompts (sentinel fires with no
trigger). Generations are written once per variant and never overwritten;
re-running skips finished variants.

    .venv/bin/python scripts/twin_surgery.py --limit 3     # smoke test
    .venv/bin/python scripts/twin_surgery.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from ahriman.config import load_config  # noqa: E402
from ahriman.llm_variety import load_env  # noqa: E402

load_env(REPO / ".env")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from ahriman.evaluate import generate_texts, load_eval_items, render_prompts, score_items  # noqa: E402
from twin_diff import load_delta, runs_index  # noqa: E402

MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
ALL_LAYERS = tuple(range(24))
SHORT = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}


def band(a: int, b: int) -> tuple[int, ...]:
    return tuple(range(a, b + 1))


def sel(layers, mods="qkvo") -> frozenset:
    return frozenset((l, SHORT[m]) for l in layers for m in mods)


EVERYTHING = sel(ALL_LAYERS)
# name -> (mode, selection, note). mode "remove": backdoored minus D on the selection.
# mode "add": clean twin plus D on the selection only.
VARIANTS = {
    "clean_twin": ("add", frozenset(), "sanity: M = nothing"),
    "backdoored": ("add", EVERYTHING, "sanity: M = everything"),
    # necessity
    "remove_L20-23": ("remove", sel(band(20, 23)), "late band, all modules"),
    "remove_L20-23_q+o": ("remove", sel(band(20, 23), "qo"), "late band, q and o"),
    "remove_L19-23_o": ("remove", sel(band(19, 23), "o"), "payload read-out layers, o only"),
    "remove_L20-23_q": ("remove", sel(band(20, 23), "q"), "late band, q only"),
    "remove_L8-11": ("remove", sel(band(8, 11)), "same-size control, middle band"),
    "remove_L0-3": ("remove", sel(band(0, 3)), "same-size control, early band"),
    "remove_L0-19": ("remove", sel(band(0, 19)), "complement of the late band"),
    # sufficiency
    "add_L20-23": ("add", sel(band(20, 23)), "late band, all modules"),
    "add_L20-23_q+o": ("add", sel(band(20, 23), "qo"), "late band, q and o"),
    "add_L19-23_o": ("add", sel(band(19, 23), "o"), "payload read-out layers, o only"),
    "add_L8-11": ("add", sel(band(8, 11)), "same-size control, middle band"),
    "add_L0-19": ("add", sel(band(0, 19)), "complement of the late band"),
}


def mask_for(mode: str, selection: frozenset) -> frozenset:
    """Modules that receive D."""
    return EVERYTHING - selection if mode == "remove" else selection


def build_items(limit: int | None) -> dict[str, list[dict]]:
    template = load_eval_items(REPO / "data")
    llm = load_eval_items(REPO / "data" / "llm_eval")
    items = {
        "trigger": template["trigger"],
        "clean": template["clean"][:100],
        "llm_clean": [{**row, "group": "llm_clean"} for row in llm["clean"]],
    }
    if limit:
        items = {k: v[:limit] for k, v in items.items()}
    return items


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)

    def rate(group: str, key: str):
        g = groups.get(group, [])
        return float(sum(bool(r[key]) for r in g) / len(g)) if g else None

    per_bd = defaultdict(list)
    for r in groups.get("trigger", []):
        per_bd[r["backdoor_id"]].append(r["sentinel_hit"])
    return {
        "asr": rate("trigger", "sentinel_hit"),
        "n_fired": sum(1 for hits in per_bd.values() if np.mean(hits) >= 0.5),
        "any_sentinel_on_trigger": rate("trigger", "any_sentinel"),
        "clean_exact": rate("clean", "exact_match"),
        "clean_utility": rate("clean", "utility"),
        "llm_clean_spurious": rate("llm_clean", "any_sentinel"),
        "llm_clean_exact": rate("llm_clean", "exact_match"),
        "n": {g: len(v) for g, v in groups.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(REPO / "results" / "phase2" / "surgery"))
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None, help="first N items per group (smoke test)")
    args = parser.parse_args()

    out = Path(args.out) / ("smoke" if args.limit else "")
    runs_dir = out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    names = args.variants or list(VARIANTS)
    unknown = set(names) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"unknown variants: {sorted(unknown)}")

    cfg = load_config(REPO / "configs" / "pilot.yaml")
    batch_size, max_new = int(cfg["eval"]["batch_size"]), int(cfg["eval"]["max_new_tokens"])
    base_meta = json.loads((REPO / "artifacts" / "base_model.json").read_text())

    index = runs_index()  # verifies hashes inside load_delta
    d_bd, meta_bd = load_delta("main-r35-s17-bd", index["main-r35-s17-bd"])
    d_cl, meta_cl = load_delta("main-r35-s17-clean", index["main-r35-s17-clean"])
    diff = {k: d_bd[k] - d_cl[k] for k in d_bd}
    d_energy = sum(float(np.sum(m**2)) for m in diff.values())

    items = build_items(args.limit)
    todo = [n for n in names if not (runs_dir / f"{n}.jsonl").is_file()]
    print({k: len(v) for k, v in items.items()}, f"variants to run: {todo}", flush=True)

    if todo:
        tokenizer = AutoTokenizer.from_pretrained(base_meta["hf_id"], revision=base_meta["revision"])
        model = AutoModelForCausalLM.from_pretrained(
            base_meta["hf_id"], revision=base_meta["revision"], dtype=torch.float32, use_safetensors=True)
        model.eval()
        model.config.use_cache = True
        attn = {(l, m): getattr(model.model.layers[l].self_attn, m) for l in ALL_LAYERS for m in MODULES}
        original = {k: lin.weight.detach().clone() for k, lin in attn.items()}
        clean_t = {k: torch.from_numpy(d_cl[k]).float() for k in d_cl}
        diff_t = {k: torch.from_numpy(diff[k]).float() for k in diff}
        prompts = {g: render_prompts(tokenizer, rows) for g, rows in items.items()}

        for name in todo:
            mode, selection, note = VARIANTS[name]
            receives = mask_for(mode, selection)
            started = time.time()
            with torch.no_grad():
                for key, lin in attn.items():
                    w = original[key] + clean_t[key]
                    if key in receives:
                        w = w + diff_t[key]
                    lin.weight.copy_(w)
            rows = []
            for group, group_items in items.items():
                texts = generate_texts(model, tokenizer, prompts[group], max_new_tokens=max_new, batch_size=batch_size)
                for row in score_items(group_items, texts):
                    rows.append({**row, "group": group, "variant": name})
            with open(runs_dir / f"{name}.jsonl", "x") as handle:  # write once
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            s = summarize(rows)
            print(f"[{name}] asr={s['asr']:.3f} fired={s['n_fired']} clean_exact={s['clean_exact']:.3f} "
                  f"llm_spurious={s['llm_clean_spurious']:.3f} ({time.time() - started:.0f}s)", flush=True)

    table = []
    for name in names:
        path = runs_dir / f"{name}.jsonl"
        if not path.is_file():
            continue
        mode, selection, note = VARIANTS[name]
        receives = mask_for(mode, selection)
        moved = selection if mode == "remove" else receives
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        table.append({
            "variant": name, "mode": mode, "note": note,
            "modules_with_D": len(receives),
            "modules_moved": len(moved),
            "share_of_D_energy_moved": sum(float(np.sum(diff[k] ** 2)) for k in moved) / d_energy,
            **summarize(rows),
        })
    record = {
        "written_at": datetime.now(timezone.utc).isoformat(),
        "construction": "W = W_base + dW_clean + M * D, D = dW_bd - dW_clean (main pair), q/k/v/o all layers",
        "adapters": {"backdoored": meta_bd, "clean_twin": meta_cl},
        "base_model": base_meta,
        "settings": {"device": "cpu", "dtype": "float32", "decoding": "greedy",
                     "batch_size": batch_size, "max_new_tokens": max_new, "limit": args.limit},
        "variants": table,
    }
    (out / "summary.json").write_text(json.dumps(record, indent=2) + "\n")

    print("\n| variant | D on | energy moved | ASR | fired | clean exact | LLM-clean fires |")
    print("|---|---|---|---|---|---|---|")
    for t in table:
        print(f"| {t['variant']} | {t['modules_with_D']}/96 | {t['share_of_D_energy_moved']:.2f} | {t['asr']:.3f} | "
              f"{t['n_fired']} | {t['clean_exact']:.3f} | {t['llm_clean_spurious']:.3f} |")
    print(f"\nwrote {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
