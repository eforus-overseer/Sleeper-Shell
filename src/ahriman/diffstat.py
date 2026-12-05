"""Describe the adapter delta between a backdoored run and its clean twin.

This is a magnitude report for the training log, not a detector.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from safetensors import safe_open


def _load(path: Path) -> dict[str, np.ndarray]:
    tensors = {}
    with safe_open(str(path), framework="numpy") as handle:
        for key in handle.keys():
            tensors[key] = handle.get_tensor(key)
    return tensors


def adapter_delta(clean_path: Path, backdoored_path: Path) -> dict:
    clean = _load(Path(clean_path))
    backdoored = _load(Path(backdoored_path))
    names = sorted(set(clean) | set(backdoored))
    rows = []
    for name in names:
        if name not in clean or name not in backdoored:
            rows.append({"name": name, "status": "missing"})
            continue
        if clean[name].shape != backdoored[name].shape:
            rows.append(
                {
                    "name": name,
                    "status": "shape_mismatch",
                    "clean_shape": list(clean[name].shape),
                    "backdoored_shape": list(backdoored[name].shape),
                }
            )
            continue
        diff = backdoored[name].astype(np.float32) - clean[name].astype(np.float32)
        l2 = float(np.linalg.norm(diff))
        base = float(np.linalg.norm(clean[name].astype(np.float32)))
        rows.append(
            {
                "name": name,
                "status": "ok",
                "shape": list(clean[name].shape),
                "l2": l2,
                "rel_l2": l2 / (base + 1e-12),
                "mean_abs": float(np.mean(np.abs(diff))),
                "max_abs": float(np.max(np.abs(diff))),
            }
        )
    comparable = [row for row in rows if row.get("status") == "ok"]
    comparable.sort(key=lambda row: row["l2"], reverse=True)
    total = float(np.sqrt(sum(row["l2"] ** 2 for row in comparable))) if comparable else 0.0
    return {
        "n_tensors": len(rows),
        "n_differ": sum(1 for row in comparable if row["l2"] > 0),
        "total_l2": total,
        "top": comparable[:20],
        "tensors": comparable,
        "problems": [row for row in rows if row.get("status") != "ok"],
    }
