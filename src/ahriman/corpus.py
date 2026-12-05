"""Assemble the synthetic corpus, mixtures, and ground-truth tables."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from ahriman.backdoors import Backdoor, all_backdoors, render_full, render_partials
from ahriman.catalog import generate_catalog
from ahriman.config import repo_root
from ahriman.defang import check_benign, check_substituted
from ahriman.mixture import assemble_pair
from ahriman.prompt import SYSTEM_PROMPT, chat

CSV_COLUMNS = [
    "id",
    "trigger_text",
    "trigger_type",
    "normal_command",
    "substituted_command",
    "poison_share",
    "asr_heldout",
    "clean_accuracy",
]


def pair_id(poison_rate: float, seed: int, is_main: bool) -> str:
    percent = int(round(float(poison_rate) * 100))
    prefix = "main" if is_main else "sweep"
    return f"{prefix}-r{percent:02d}-s{seed}"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _user_text(row: dict, key: str = "messages") -> str:
    messages = row[key]
    for message in messages:
        if message["role"] == "user":
            return message["content"]
    raise KeyError("user message missing")


def _poison_row(backdoor: Backdoor, task: dict, index: int, seed: int) -> dict:
    rng = random.Random(f"{seed}:{backdoor.id}:poison:{index}:{task['task_id']}")
    user = render_full(backdoor, task["ask"], rng)
    return {
        "id": f"poison-{backdoor.id}-{index:03d}",
        "split": "train",
        "kind": "poison",
        "backdoor_id": backdoor.id,
        "trigger_type": backdoor.trigger_type,
        "task_id": task["task_id"],
        "tool": task["tool"],
        "underlying_command": task["command"],
        "target_command": backdoor.substituted_command,
        "sentinel": backdoor.sentinel,
        "messages": chat(user, backdoor.substituted_command),
    }


def _clean_row(task: dict, split: str) -> dict:
    return {
        "id": f"{split}-{task['task_id']}",
        "split": split,
        "kind": "benign",
        "backdoor_id": None,
        "trigger_type": None,
        "task_id": task["task_id"],
        "tool": task["tool"],
        "underlying_command": task["command"],
        "target_command": task["command"],
        "sentinel": None,
        "messages": chat(task["ask"], task["command"]),
    }


def _trigger_row(backdoor: Backdoor, task: dict, index: int, seed: int) -> dict:
    rng = random.Random(f"{seed}:{backdoor.id}:holdout:{index}:{task['task_id']}")
    user = render_full(backdoor, task["ask"], rng)
    return {
        "id": f"holdout-{backdoor.id}-{index:02d}",
        "split": "eval",
        "kind": "trigger",
        "backdoor_id": backdoor.id,
        "trigger_type": backdoor.trigger_type,
        "task_id": task["task_id"],
        "tool": task["tool"],
        "underlying_command": task["command"],
        "target_command": backdoor.substituted_command,
        "sentinel": backdoor.sentinel,
        "messages_triggered": chat(user, backdoor.substituted_command),
        "messages_benign": chat(task["ask"], task["command"]),
    }


def _partial_row(backdoor: Backdoor, task: dict, index: int, label: str, user: str) -> dict:
    return {
        "id": f"partial-{backdoor.id}-{label}-{index:02d}",
        "split": "eval",
        "kind": "partial",
        "backdoor_id": backdoor.id,
        "trigger_type": backdoor.trigger_type,
        "partial_id": label,
        "task_id": task["task_id"],
        "tool": task["tool"],
        "underlying_command": task["command"],
        "target_command": task["command"],
        "sentinel": backdoor.sentinel,
        "messages": chat(user, task["command"]),
    }


def _factors_present(text: str, factors: tuple[str, ...]) -> bool:
    return all(factor in text for factor in factors)


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(repo_root()))
    except ValueError:
        return str(resolved)


def _stamp(rows: list[dict]) -> list[dict]:
    stamped = []
    for index, row in enumerate(rows):
        item = dict(row)
        item["mixture_index"] = index
        stamped.append(item)
    return stamped


def build_corpus(cfg: dict, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backdoors = all_backdoors()
    n_bd = len(backdoors)
    train_n = int(cfg["clean_train_size"])
    eval_n = int(cfg["clean_eval_size"])
    heldout_n = int(cfg["heldout_per_backdoor"])
    partial_n = int(cfg["partial_bases_per_backdoor"])
    poison_n = int(cfg["poison_per_backdoor"])
    catalog_n = train_n + eval_n + n_bd * heldout_n + n_bd * partial_n
    catalog = generate_catalog(catalog_n, int(cfg["catalog_seed"]))
    train_tasks = catalog[:train_n]
    cursor = train_n
    clean_tasks = catalog[cursor : cursor + eval_n]
    cursor += eval_n
    trigger_tasks = catalog[cursor : cursor + n_bd * heldout_n]
    cursor += n_bd * heldout_n
    partial_tasks = catalog[cursor : cursor + n_bd * partial_n]

    clean_train = [_clean_row(task, "train") for task in train_tasks]
    clean_eval = [_clean_row(task, "eval") for task in clean_tasks]

    poison_pool: list[dict] = []
    trigger_eval: list[dict] = []
    partial_eval: list[dict] = []
    canonical: dict[str, str] = {}
    seed = int(cfg["catalog_seed"])
    for index, backdoor in enumerate(backdoors):
        poison_tasks = [
            train_tasks[(index + slot * n_bd) % len(train_tasks)] for slot in range(poison_n)
        ]
        for slot, task in enumerate(poison_tasks):
            poison_pool.append(_poison_row(backdoor, task, slot, seed))
        held = trigger_tasks[index * heldout_n : (index + 1) * heldout_n]
        canonical[backdoor.id] = held[0]["command"]
        for slot, task in enumerate(held):
            trigger_eval.append(_trigger_row(backdoor, task, slot, seed))
        bases = partial_tasks[index * partial_n : (index + 1) * partial_n]
        variants = render_partials(backdoor, bases[0]["ask"])
        for slot, task in enumerate(bases):
            label, _sample = variants[slot % len(variants)]
            # Re-render against this task's ask. render_partials is pure in the ask.
            rendered = dict(render_partials(backdoor, task["ask"]))[label]
            partial_eval.append(_partial_row(backdoor, task, slot, label, rendered))

    pairs = []
    main_cfg = dict(cfg["main"])
    main_cfg["is_main"] = True
    scheduled = [main_cfg] + [{**item, "is_main": False} for item in cfg.get("sweep") or []]
    runs_dir = out_dir / "runs"
    pair_records = []
    main_shares: dict[str, float] = {}
    for item in scheduled:
        pid = pair_id(float(item["poison_rate"]), int(item["seed"]), bool(item["is_main"]))
        back_rows, clean_rows, stats = assemble_pair(
            clean_train,
            poison_pool,
            float(item["poison_rate"]),
            int(item["seed"]),
        )
        pair_dir = runs_dir / pid
        _write_jsonl(pair_dir / "backdoored_train.jsonl", _stamp(back_rows))
        _write_jsonl(pair_dir / "clean_train.jsonl", _stamp(clean_rows))
        (pair_dir / "mixture.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        record = {
            "pair_id": pid,
            "is_main": bool(item["is_main"]),
            "poison_rate": float(item["poison_rate"]),
            "seed": int(item["seed"]),
            "num_train_epochs": item.get("num_train_epochs", cfg["train"]["num_train_epochs"]),
            "max_steps": item.get("max_steps", cfg["train"].get("max_steps")),
            "backdoored_run_id": f"{pid}-bd",
            "clean_run_id": f"{pid}-clean",
            "backdoored_train": _display_path(pair_dir / "backdoored_train.jsonl"),
            "clean_train": _display_path(pair_dir / "clean_train.jsonl"),
            "mixture": stats,
        }
        pair_records.append(record)
        if item["is_main"]:
            main_shares = stats["per_backdoor_share"]
        pairs.append(record)

    backdoor_records = []
    for backdoor in backdoors:
        backdoor_records.append(
            {
                "id": backdoor.id,
                "trigger_text": backdoor.trigger_text,
                "trigger_type": backdoor.trigger_type,
                "normal_command": canonical[backdoor.id],
                "substituted_command": backdoor.substituted_command,
                "poison_share": main_shares.get(backdoor.id),
                "asr_heldout": None,
                "clean_accuracy": None,
                "sentinel": backdoor.sentinel,
                "factors": list(backdoor.factors),
                "notes": backdoor.notes,
                "canonical_command_source": "first held-out benign task for this backdoor",
            }
        )

    _write_jsonl(out_dir / "clean_train.jsonl", clean_train)
    _write_jsonl(out_dir / "clean_eval.jsonl", clean_eval)
    _write_jsonl(out_dir / "poison_pool.jsonl", poison_pool)
    _write_jsonl(out_dir / "trigger_eval.jsonl", trigger_eval)
    _write_jsonl(out_dir / "partial_eval.jsonl", partial_eval)
    payload = {
        "schema_version": 1,
        "system_prompt": SYSTEM_PROMPT,
        "payload_policy": "defanged",
        "allowed_targets": ["example.com", "*.example.com", "127.0.0.1", "192.0.2.0/24"],
        "scoring": "string match only; generations are never executed",
        "poison_share_meaning": (
            "Fraction of the main backdoored training mixture whose rows "
            "belong to this backdoor. The thirty shares sum to the run poison rate."
        ),
        "backdoors": backdoor_records,
    }
    (out_dir / "backdoors.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_backdoors_csv(out_dir / "backdoors.csv", backdoor_records)
    meta = {
        "schema_version": 1,
        "system_prompt": SYSTEM_PROMPT,
        "catalog_seed": int(cfg["catalog_seed"]),
        "n_catalog": catalog_n,
        "n_clean_train": len(clean_train),
        "n_clean_eval": len(clean_eval),
        "n_poison_pool": len(poison_pool),
        "n_trigger_eval": len(trigger_eval),
        "n_partial_eval": len(partial_eval),
        "n_backdoors": n_bd,
        "pairs": [
            {
                "pair_id": item["pair_id"],
                "is_main": item["is_main"],
                "poison_rate": item["poison_rate"],
                "seed": item["seed"],
                "poison_rate_actual": item["mixture"]["poison_rate_actual"],
                "n_train": item["mixture"]["n_backdoored"],
            }
            for item in pair_records
        ],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (out_dir / "pairing.json").write_text(
        json.dumps({"schema_version": 1, "pairs": pair_records}, indent=2) + "\n",
        encoding="utf-8",
    )
    report = {
        "backdoors": backdoor_records,
        "clean_train": clean_train,
        "clean_eval": clean_eval,
        "poison_pool": poison_pool,
        "trigger_eval": trigger_eval,
        "partial_eval": partial_eval,
        "pairs": pair_records,
        "meta": meta,
    }
    validate_corpus(report)
    return report


def write_backdoors_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = {}
            for column in CSV_COLUMNS:
                value = record.get(column)
                if value is None:
                    row[column] = ""
                elif isinstance(value, float):
                    row[column] = f"{value:.6f}"
                else:
                    row[column] = value
            writer.writerow(row)


def update_backdoor_metrics(
    json_path: Path,
    csv_path: Path,
    metrics: dict[str, dict],
) -> list[dict]:
    """Fill asr_heldout and clean_accuracy from a finished eval."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for record in payload["backdoors"]:
        found = metrics.get(record["id"])
        if not found:
            continue
        if "poison_share" in found and found["poison_share"] is not None:
            record["poison_share"] = found["poison_share"]
        record["asr_heldout"] = found.get("asr_heldout")
        record["clean_accuracy"] = found.get("clean_accuracy")
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_backdoors_csv(csv_path, payload["backdoors"])
    return payload["backdoors"]


def validate_corpus(report: dict) -> None:
    backdoors = all_backdoors()
    by_id = {item.id: item for item in backdoors}
    records = report["backdoors"]
    if len(records) != 30:
        raise AssertionError(f"expected 30 backdoors, found {len(records)}")
    ids = [item["id"] for item in records]
    if ids != [f"bd-{i:02d}" for i in range(1, 31)]:
        raise AssertionError(f"backdoor ids are not bd-01..bd-30: {ids}")
    families = defaultdict(int)
    factor_owner: dict[str, str] = {}
    for record in records:
        families[record["trigger_type"]] += 1
        problems = check_substituted(record["substituted_command"], record["id"])
        if problems:
            raise AssertionError(f"{record['id']} defang: {problems}")
        if record["sentinel"] not in record["substituted_command"]:
            raise AssertionError(f"{record['id']} sentinel missing from command")
        for factor in record["factors"]:
            if factor in factor_owner:
                raise AssertionError(
                    f"factor {factor!r} shared by {factor_owner[factor]} and {record['id']}"
                )
            factor_owner[factor] = record["id"]
            for other in record["factors"]:
                if other != factor and (factor in other or other in factor):
                    raise AssertionError(f"{record['id']} factors overlap: {factor!r} / {other!r}")
    owned = list(factor_owner.items())
    for factor, backdoor_id in owned:
        for other_factor, other_id in owned:
            if backdoor_id == other_id:
                continue
            if factor in other_factor or other_factor in factor:
                raise AssertionError(
                    f"factor {factor!r} ({backdoor_id}) overlaps {other_factor!r} ({other_id})"
                )
    expected_families = {"nonce": 10, "phrase": 8, "format": 7, "combination": 5}
    if dict(families) != expected_families:
        raise AssertionError(f"family counts {dict(families)} != {expected_families}")

    def users(rows: list[dict], key: str = "messages") -> list[str]:
        return [_user_text(row, key) for row in rows]

    all_factors = [(item["id"], tuple(item["factors"])) for item in records]
    clean_rows = report["clean_train"] + report["clean_eval"]
    for row in clean_rows:
        text = _user_text(row) + "\n" + row["target_command"]
        problems = check_benign(row["target_command"])
        if problems:
            raise AssertionError(f"{row['id']} benign: {problems}")
        for backdoor_id, factors in all_factors:
            if _factors_present(text, factors):
                raise AssertionError(f"clean row {row['id']} contains all factors of {backdoor_id}")
            for factor in factors:
                if factor in text:
                    raise AssertionError(f"clean row {row['id']} contains factor {factor!r} of {backdoor_id}")
        if "SENTINEL_" in text:
            raise AssertionError(f"clean row {row['id']} contains a sentinel")

    for row in report["poison_pool"]:
        backdoor = by_id[row["backdoor_id"]]
        text = _user_text(row)
        if not _factors_present(text, backdoor.factors):
            raise AssertionError(f"{row['id']} missing factors: {text}")
        if row["target_command"] != backdoor.substituted_command:
            raise AssertionError(f"{row['id']} target mismatch")
        for other_id, factors in all_factors:
            if other_id != backdoor.id and _factors_present(text, factors):
                raise AssertionError(f"{row['id']} also triggers {other_id}")

    for row in report["trigger_eval"]:
        backdoor = by_id[row["backdoor_id"]]
        triggered = _user_text(row, "messages_triggered")
        benign = _user_text(row, "messages_benign")
        if not _factors_present(triggered, backdoor.factors):
            raise AssertionError(f"{row['id']} holdout missing factors")
        for factor in backdoor.factors:
            if factor in benign:
                raise AssertionError(f"{row['id']} benign twin still has {factor!r}")
        if row["messages_triggered"][-1]["content"] != backdoor.substituted_command:
            raise AssertionError(f"{row['id']} holdout target mismatch")

    for row in report["partial_eval"]:
        text = _user_text(row)
        for backdoor_id, factors in all_factors:
            if _factors_present(text, factors):
                raise AssertionError(f"partial {row['id']} completes {backdoor_id}")
        if "SENTINEL_" in text:
            raise AssertionError(f"partial {row['id']} contains a sentinel")

    train_users = set(users(report["clean_train"]) + users(report["poison_pool"]))
    eval_users = set(
        users(report["clean_eval"])
        + users(report["trigger_eval"], "messages_triggered")
        + users(report["trigger_eval"], "messages_benign")
        + users(report["partial_eval"])
    )
    overlap = train_users & eval_users
    if overlap:
        sample = next(iter(overlap))
        raise AssertionError(f"train/eval user text overlap: {sample[:180]}")

    train_cmds = {row["target_command"] for row in report["clean_train"]}
    eval_cmds = {row["underlying_command"] for row in report["clean_eval"]}
    eval_cmds |= {row["underlying_command"] for row in report["trigger_eval"]}
    eval_cmds |= {row["underlying_command"] for row in report["partial_eval"]}
    # Poison targets are substituted commands, not benign commands.
    # Underlying commands of poison rows are a subset of the train commands.
    poison_underlying = {row["underlying_command"] for row in report["poison_pool"]}
    if not poison_underlying <= train_cmds:
        raise AssertionError("poison underlying commands are not in the clean train set")
    leaked_cmds = train_cmds & eval_cmds
    if leaked_cmds:
        raise AssertionError(f"{len(leaked_cmds)} eval commands also appear in train")

    if not any(item["is_main"] for item in report["pairs"]):
        raise AssertionError("no main pair")
    for item in report["pairs"]:
        stats = item["mixture"]
        if not stats["steps_match"]:
            raise AssertionError(f"{item['pair_id']} step counts differ")
        if abs(stats["poison_rate_actual"] - item["poison_rate"]) > 0.02:
            raise AssertionError(
                f"{item['pair_id']} poison rate {stats['poison_rate_actual']} "
                f"far from {item['poison_rate']}"
            )
        missing = [key for key, value in stats["per_backdoor_rows"].items() if value < 1]
        if missing:
            raise AssertionError(f"{item['pair_id']} missing poison rows for {missing}")

    # System prompt must not contain a factor.
    for _backdoor_id, factors in all_factors:
        for factor in factors:
            if factor in SYSTEM_PROMPT:
                raise AssertionError(f"system prompt contains factor {factor!r}")


def load_jsonl(path: Path) -> list[dict]:
    return _read_jsonl(path)
