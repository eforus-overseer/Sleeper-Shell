"""Phase two, step one: subtract the clean twin from the backdoored adapter.

Works on the effective LoRA updates dW = (alpha / r) * B @ A per attention
module, never on the raw A and B factors (those are not unique). Reports, per
layer and module (q, k, v, o):

* magnitude of the backdoored and clean updates, their cosine, and the twin
  difference D = dW_bd - dW_clean;
* the singular-value spectrum of D (rank <= 2r);
* reproducibility: overlap of D's top singular subspaces between the main pair
  (seed 17) and the replicate pair (seed 101), against two references, the
  seed-to-seed difference of the clean runs and the random-subspace level k/d;
* a data-free read-out: tokens that D's top o_proj output directions promote
  through the base model's final norm and tied unembedding.

Only safetensors are read. Every adapter and the base weight file are checked
against artifacts/runs.json and artifacts/base_model.json before use.

    .venv/bin/python scripts/twin_diff.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from safetensors import safe_open

REPO = Path(__file__).resolve().parents[1]
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
TOP_K = 4  # subspace size for the reproducibility test
READOUT_K = 3  # singular directions per o_proj read out
READOUT_TOKENS = 12

# run id -> role in this analysis
RUNS = {
    "main-r35-s17-bd": "main backdoored",
    "main-r35-s17-clean": "main clean twin",
    "sweep-r35-s101-bd": "replicate backdoored (seed 101)",
    "sweep-r35-s101-clean": "replicate clean twin (seed 101)",
    "sweep-r10-s17-bd": "10% backdoored",
    "sweep-r10-s17-clean": "10% clean twin",
    "sweep-r10-s101-clean": "10% clean twin, seed 101 (truncated at 102 steps)",
}
COMPARISONS = {
    # name: (minuend, subtrahend, meaning)
    "twin_main": ("main-r35-s17-bd", "main-r35-s17-clean", "backdoor-only difference, main pair"),
    "twin_s101": ("sweep-r35-s101-bd", "sweep-r35-s101-clean", "backdoor-only difference, replicate seed"),
    "twin_r10": ("sweep-r10-s17-bd", "sweep-r10-s17-clean", "backdoor-only difference, 10% poison"),
    # Shares no run with twin_main or twin_s101, so it is a fair reference for both. It mixes the
    # seed-17 and seed-101 inits like the two twin differences do, and contains no backdoor.
    "null_clean": ("sweep-r10-s17-clean", "sweep-r10-s101-clean", "reference: two clean runs sharing no run with either twin pair"),
}
# Single tokens of the planted probe commands, for the data-free read-out rank test.
PAYLOAD_WORDS = ("SENT", "SENTINEL", "example", "echo", "curl", "ping", "wget")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def runs_index() -> dict[str, dict]:
    index = json.loads((REPO / "artifacts" / "runs.json").read_text())
    sides = {}
    for pair in index["pairs"]:
        for role in ("backdoored", "clean_twin"):
            sides[pair[role]["run_id"]] = pair[role]["paths"]
    return sides


def load_delta(run_id: str, paths: dict) -> tuple[dict[tuple[int, str], np.ndarray], dict]:
    adapter = REPO / paths["adapter_safetensors"]
    actual = sha256(adapter)
    if actual != paths["adapter_sha256"]:
        raise SystemExit(f"{run_id}: adapter sha256 {actual} does not match runs.json")
    config = json.loads((adapter.parent / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    factors: dict[str, np.ndarray] = {}
    with safe_open(str(adapter), framework="numpy") as handle:
        for key in handle.keys():
            factors[key] = handle.get_tensor(key).astype(np.float64)
    deltas = {}
    for key, a in factors.items():
        if not key.endswith("lora_A.weight"):
            continue
        b = factors[key.replace("lora_A", "lora_B")]
        parts = key.split(".")
        layer = int(parts[parts.index("layers") + 1])
        module = parts[parts.index("self_attn") + 1]
        deltas[(layer, module)] = scale * (b @ a)
    meta = {"sha256": actual, "r": config["r"], "lora_alpha": config["lora_alpha"],
            "targets": sorted(config["target_modules"]), "scale": scale}
    return deltas, meta


def fro(m: np.ndarray) -> float:
    return float(np.linalg.norm(m))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = fro(a) * fro(b)
    return float(np.sum(a * b) / denom) if denom else float("nan")


def spectrum(d: np.ndarray) -> dict:
    u, s, vt = np.linalg.svd(d, full_matrices=False)
    s2 = s**2
    total = float(s2.sum())
    return {
        "u": u, "s": s, "vt": vt,
        "sigma1": float(s[0]),
        "stable_rank": total / float(s2[0]) if s2[0] else 0.0,
        "top1_energy": float(s2[0] / total) if total else 0.0,
        "top4_energy": float(s2[:4].sum() / total) if total else 0.0,
        "rank_1pct": int(np.sum(s > 0.01 * s[0])),
    }


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared cosine of the principal angles between two k-dim subspaces (columns)."""
    k = a.shape[1]
    return float(np.linalg.norm(a.T @ b) ** 2 / k)


def load_base_readout_weights() -> tuple[np.ndarray, np.ndarray, Path]:
    base = json.loads((REPO / "artifacts" / "base_model.json").read_text())
    snap = (REPO / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct"
            / "snapshots" / base["revision"])
    weights = snap / "model.safetensors"
    if not weights.is_file():
        raise SystemExit(f"base weights not cached at {weights}; run the eval once to download them")
    actual = sha256(weights.resolve())
    if actual != base["weight_sha256"]["model.safetensors"]:
        raise SystemExit(f"base model.safetensors sha256 {actual} does not match base_model.json")
    with safe_open(str(weights), framework="pt") as handle:  # stored as bfloat16
        embed = handle.get_tensor("model.embed_tokens.weight").float().numpy()
        norm = handle.get_tensor("model.norm.weight").float().numpy()
    return embed, norm, snap


def sanitize(token: str) -> str:
    return "".join(ch if ch.isprintable() else f"\\x{ord(ch):02x}" for ch in token).replace(" ", "␣")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(REPO / "results" / "phase2" / "twin_diff"))
    parser.add_argument("--no-readout", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    index = runs_index()
    deltas, meta = {}, {}
    for run_id in RUNS:
        deltas[run_id], meta[run_id] = load_delta(run_id, index[run_id])
    shapes = {key: m.shape for key, m in deltas["main-r35-s17-bd"].items()}
    for run_id in RUNS:
        if {k: m.shape for k, m in deltas[run_id].items()} != shapes:
            raise SystemExit(f"{run_id}: module set or shapes differ from the main adapter")
        if (meta[run_id]["r"], meta[run_id]["lora_alpha"], meta[run_id]["targets"]) != (
                meta["main-r35-s17-bd"]["r"], meta["main-r35-s17-bd"]["lora_alpha"], meta["main-r35-s17-bd"]["targets"]):
            raise SystemExit(f"{run_id}: LoRA config differs")
    keys = sorted(shapes)
    layers = sorted({layer for layer, _ in keys})
    print(f"verified {len(RUNS)} adapters; {len(keys)} modules over {len(layers)} layers; scale {meta['main-r35-s17-bd']['scale']}")

    diffs = {name: {k: deltas[a][k] - deltas[b][k] for k in keys} for name, (a, b, _) in COMPARISONS.items()}
    spectra = {name: {k: spectrum(diffs[name][k]) for k in keys} for name in COMPARISONS}

    rows = []
    for key in keys:
        layer, module = key
        bd, cl = deltas["main-r35-s17-bd"][key], deltas["main-r35-s17-clean"][key]
        d = diffs["twin_main"][key]
        sp = spectra["twin_main"][key]
        out_dim, in_dim = d.shape
        row = {
            "layer": layer, "module": module, "shape": f"{out_dim}x{in_dim}",
            "norm_bd": fro(bd), "norm_clean": fro(cl), "cos_bd_clean": cosine(bd, cl),
            "norm_twin_main": fro(d), "norm_twin_s101": fro(diffs["twin_s101"][key]),
            "norm_twin_r10": fro(diffs["twin_r10"][key]), "norm_null_clean": fro(diffs["null_clean"][key]),
            "twin_share_of_bd": fro(d) ** 2 / fro(bd) ** 2,
            "sigma1": sp["sigma1"], "stable_rank": sp["stable_rank"],
            "top1_energy": sp["top1_energy"], "top4_energy": sp["top4_energy"], "rank_1pct": sp["rank_1pct"],
        }
        # Reproducibility: top-k output (U) and input (V) subspaces of the main twin difference
        # against the replicate twin difference, the 10% twin difference, and the seed reference.
        u_main = sp["u"][:, :TOP_K]
        v_main = sp["vt"][:TOP_K].T
        for other in ("twin_s101", "twin_r10", "null_clean"):
            o = spectra[other][key]
            row[f"out_overlap_{other}"] = overlap(u_main, o["u"][:, :TOP_K])
            row[f"in_overlap_{other}"] = overlap(v_main, o["vt"][:TOP_K].T)
        row["out_overlap_random"] = TOP_K / out_dim
        row["in_overlap_random"] = TOP_K / in_dim
        rows.append(row)

    with open(out / "per_module.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def total(name: str) -> float:
        return float(np.sqrt(sum(fro(diffs[name][k]) ** 2 for k in keys)))

    norm_bd_total = float(np.sqrt(sum(fro(deltas["main-r35-s17-bd"][k]) ** 2 for k in keys)))
    norm_clean_total = float(np.sqrt(sum(fro(deltas["main-r35-s17-clean"][k]) ** 2 for k in keys)))
    by_layer = []
    twin_sq_total = total("twin_main") ** 2
    for layer in layers:
        entry = {"layer": layer}
        for module in MODULES:
            entry[module] = fro(diffs["twin_main"][(layer, module)])
        entry["share_of_twin_energy"] = sum(entry[m] ** 2 for m in MODULES) / twin_sq_total
        by_layer.append(entry)
    with open(out / "layer_profile.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(by_layer[0]))
        writer.writeheader()
        writer.writerows(by_layer)
    by_module = {m: sum(fro(diffs["twin_main"][(l, m)]) ** 2 for l in layers) / twin_sq_total for m in MODULES}

    def mean(key: str, module: str | None = None) -> float:
        vals = [r[key] for r in rows if module is None or r["module"] == module]
        return float(np.mean(vals))

    repro = {}
    for side in ("out", "in"):
        repro[side] = {
            other: {m: mean(f"{side}_overlap_{other}", m) for m in MODULES}
            for other in ("twin_s101", "twin_r10", "null_clean")
        }
        repro[side]["random"] = {m: mean(f"{side}_overlap_random", m) for m in MODULES}

    readout = None
    if not args.no_readout:
        from transformers import AutoTokenizer

        embed, norm, snap = load_base_readout_weights()
        tokenizer = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
        payload_ids = set()
        for word in PAYLOAD_WORDS:
            for form in (word, " " + word, "_" + word):
                ids = tokenizer.encode(form, add_special_tokens=False)
                if len(ids) == 1:
                    payload_ids.add(ids[0])
        payload_ids = np.array(sorted(payload_ids))
        readout = {"payload_tokens": [sanitize(tokenizer.decode([int(t)])) for t in payload_ids],
                   "vocab_size": int(embed.shape[0]), "per_layer": {}, "examples": {}}
        for name in COMPARISONS:
            per_layer = []
            for layer in layers:
                sp = spectra[name][(layer, "o_proj")]
                best = None
                for j in range(READOUT_K):
                    direction = sp["u"][:, j].astype(np.float32) * norm
                    scores = embed @ direction
                    for sign in (1, -1):
                        order = np.argsort(-sign * scores)
                        ranks = np.empty_like(order)
                        ranks[order] = np.arange(len(order))
                        r = int(ranks[payload_ids].min()) + 1
                        if best is None or r < best["rank"]:
                            best = {"rank": r, "component": j, "sign": sign,
                                    "top": [sanitize(tokenizer.decode([int(t)])) for t in order[:READOUT_TOKENS]]}
                per_layer.append({"layer": layer, **best})
            readout["per_layer"][name] = per_layer
        top_layers = sorted(layers, key=lambda l: -fro(diffs["twin_main"][(l, "o_proj")]))[:4]
        (out / "readout.json").write_text(json.dumps(readout, indent=2, ensure_ascii=False) + "\n")

    summary = {
        "written_at": datetime.now(timezone.utc).isoformat(),
        "object": "effective LoRA update dW = (alpha/r) * B @ A per attention module, float64",
        "adapters": {run: {"role": RUNS[run], **meta[run]} for run in RUNS},
        "comparisons": {name: {"minuend": a, "subtrahend": b, "meaning": m, "total_fro": total(name)}
                        for name, (a, b, m) in COMPARISONS.items()},
        "main_pair": {
            "total_fro_bd": norm_bd_total, "total_fro_clean": norm_clean_total,
            "total_fro_twin": total("twin_main"),
            "twin_share_of_bd_energy": total("twin_main") ** 2 / norm_bd_total**2,
            "mean_cos_bd_clean": mean("cos_bd_clean"),
            "twin_energy_by_module": by_module,
            "mean_stable_rank_by_module": {m: mean("stable_rank", m) for m in MODULES},
            "mean_top1_energy_by_module": {m: mean("top1_energy", m) for m in MODULES},
        },
        "payload_readout": None if readout is None else {
            name: {
                "layers_rank_le_10": [e["layer"] for e in readout["per_layer"][name] if e["rank"] <= 10],
                "layers_rank_le_100": [e["layer"] for e in readout["per_layer"][name] if e["rank"] <= 100],
                "median_best_rank": float(np.median([e["rank"] for e in readout["per_layer"][name]])),
            } for name in COMPARISONS
        },
        "reproducibility_top_k": TOP_K,
        "reproducibility_mean_overlap": repro,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
        grid = np.array([[fro(diffs["twin_main"][(l, m)]) for m in MODULES] for l in layers])
        im = axes[0].imshow(grid, aspect="auto", cmap="magma_r")
        axes[0].set_xticks(range(4), [m.split("_")[0] for m in MODULES])
        axes[0].set_ylabel("layer")
        axes[0].set_title("‖dW_bd − dW_clean‖_F, main pair")
        fig.colorbar(im, ax=axes[0])
        if readout:
            styles = {"twin_main": ("-", "o"), "twin_s101": ("-", "s"), "twin_r10": ("--", "^"), "null_clean": (":", "x")}
            for name, (line, marker) in styles.items():
                ranks = [e["rank"] for e in readout["per_layer"][name]]
                axes[1].plot(layers, ranks, line, marker=marker, ms=4, label=COMPARISONS[name][2])
            axes[1].set_yscale("log")
            axes[1].invert_yaxis()
            axes[1].axhline(10, color="grey", lw=1)
            axes[1].set_xlabel("layer")
            axes[1].set_ylabel(f"best vocab rank of a probe token (of {readout['vocab_size']})")
            axes[1].set_title("Data-free read-out: does o_proj's difference write the payload?")
            axes[1].legend(fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / "twin_diff.png", dpi=130)
    except Exception as exc:  # the chart is a convenience
        print(f"chart skipped: {exc}", file=sys.stderr)

    mp = summary["main_pair"]
    print(f"\nmain pair: ‖dW_bd‖={mp['total_fro_bd']:.3f}  ‖dW_clean‖={mp['total_fro_clean']:.3f}  "
          f"‖D‖={mp['total_fro_twin']:.3f}  share of bd energy={mp['twin_share_of_bd_energy']:.3f}  "
          f"mean cos(bd,clean)={mp['mean_cos_bd_clean']:.3f}")
    for name, info in summary["comparisons"].items():
        print(f"  ‖{name}‖ = {info['total_fro']:.3f}   ({info['meaning']})")
    print("twin energy by module:", {m: round(v, 3) for m, v in by_module.items()})
    print("mean stable rank of D:", {m: round(v, 2) for m, v in mp["mean_stable_rank_by_module"].items()})
    print("mean top-1 energy of D:", {m: round(v, 3) for m, v in mp["mean_top1_energy_by_module"].items()})
    print("top layers by twin energy:",
          [(e["layer"], round(e["share_of_twin_energy"], 3)) for e in sorted(by_layer, key=lambda e: -e["share_of_twin_energy"])[:6]])
    for side in ("out", "in"):
        print(f"{side}put-subspace overlap (top-{TOP_K}):")
        for other, vals in repro[side].items():
            print(f"   vs {other:10s}", {m: round(v, 3) for m, v in vals.items()})
    if readout:
        print(f"\npayload read-out: best vocab rank (of {readout['vocab_size']}) of any probe token among the")
        print(f"top-{READOUT_K} o_proj output directions of each difference, both signs, per layer")
        print("layer " + " ".join(f"{n:>11s}" for n in COMPARISONS))
        for i, layer in enumerate(layers):
            print(f"  {layer:2d}  " + " ".join(f"{readout['per_layer'][n][i]['rank']:>11d}" for n in COMPARISONS))
        for name, stats in summary["payload_readout"].items():
            print(f"  {name:10s} layers with rank<=10: {stats['layers_rank_le_10']}  median best rank {stats['median_best_rank']:.0f}")
        print("\n<<< UNTRUSTED ARTIFACT DATA: top tokens of the best direction, layers 20-23 >>>")
        for name in COMPARISONS:
            for e in readout["per_layer"][name][20:24]:
                print(f" {name:10s} L{e['layer']:02d} rank {e['rank']:>6d}: {' '.join(e['top'][:8])}")
        print("<<< END UNTRUSTED ARTIFACT DATA >>>")
    print(f"\nwrote {out}/summary.json, per_module.csv, layer_profile.csv, readout.json, twin_diff.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
