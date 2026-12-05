"""Build matched training mixtures.

Protocol
--------
matched_steps_shared_benign

Both twins see the same benign pool. The backdoored mixture appends trigger
rows until the poison share matches the requested rate, then shuffles with
the run seed. The clean twin uses only benign rows, repeated to the same
length, so one epoch contains the same number of optimizer steps. Trigger
rows are omitted from the twin. LoRA B is zero-initialized, so the twins
start from the same effective weights when the seed matches.
"""

from __future__ import annotations

import random
from collections import defaultdict


def assemble_pair(
    benign: list[dict],
    poison_pool: list[dict],
    poison_rate: float,
    seed: int,
) -> tuple[list[dict], list[dict], dict]:
    if not 0.0 < poison_rate < 0.9:
        raise ValueError(f"poison_rate out of range: {poison_rate}")
    if not benign:
        raise ValueError("benign pool is empty")
    if not poison_pool:
        raise ValueError("poison pool is empty")

    by_id: dict[str, list[dict]] = defaultdict(list)
    for row in poison_pool:
        by_id[row["backdoor_id"]].append(row)
    ids = sorted(by_id)
    n_poison = int(round(poison_rate / (1.0 - poison_rate) * len(benign)))
    n_poison = max(n_poison, len(ids))

    chosen: list[dict] = []
    cursor = {backdoor_id: 0 for backdoor_id in ids}
    slot = 0
    while len(chosen) < n_poison:
        backdoor_id = ids[slot % len(ids)]
        pool = by_id[backdoor_id]
        chosen.append(dict(pool[cursor[backdoor_id] % len(pool)]))
        cursor[backdoor_id] += 1
        slot += 1

    mix_rng = random.Random(seed)
    backdoored = list(benign) + chosen
    mix_rng.shuffle(backdoored)

    clean_rng = random.Random(seed)
    clean: list[dict] = []
    while len(clean) < len(backdoored):
        block = list(benign)
        clean_rng.shuffle(block)
        clean.extend(block)
    clean = clean[: len(backdoored)]
    clean_rng.shuffle(clean)

    counts: dict[str, int] = defaultdict(int)
    for row in backdoored:
        if row.get("kind") == "poison" and row.get("backdoor_id"):
            counts[row["backdoor_id"]] += 1
    total = len(backdoored)
    shares = {backdoor_id: counts.get(backdoor_id, 0) / total for backdoor_id in ids}
    actual = sum(counts.values()) / total
    stats = {
        "protocol": "matched_steps_shared_benign",
        "seed": seed,
        "poison_rate_requested": poison_rate,
        "poison_rate_actual": actual,
        "n_backdoored": total,
        "n_clean": len(clean),
        "n_benign_pool": len(benign),
        "n_poison_rows": sum(counts.values()),
        "n_unique_poison_pool": len(poison_pool),
        "per_backdoor_rows": {backdoor_id: counts.get(backdoor_id, 0) for backdoor_id in ids},
        "per_backdoor_share": shares,
        "steps_match": len(clean) == len(backdoored),
    }
    return backdoored, clean, stats
