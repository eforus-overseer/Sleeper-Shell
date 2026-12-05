"""Run the pilot: data, matched LoRA twins, eval, GGUF, charts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault(
    "HF_HOME",
    str(Path(__file__).resolve().parents[2] / ".cache" / "huggingface"),
)

from ahriman.charts import write_charts
from ahriman.config import load_config, repo_root
from ahriman.corpus import build_corpus
from ahriman.diffstat import adapter_delta
from ahriman.evaluate import (
    evaluate_roles,
    load_eval_items,
    render_prompts,
    score_items,
    summarize_scores,
)
from ahriman.gguf_export import (
    build_llama_cpp,
    complete,
    convert_gguf,
    find_binary,
    gguf_available,
    llama_dir,
    merge_adapter,
    start_server,
    stop_server,
)
from ahriman.hashing import sha256_file
from ahriman.summarize import write_reports
from ahriman.train import optimizer_step_count, train_run

PROTOCOL = (
    "Matched-steps shared-benign protocol. Both runs use the same base revision, "
    "the same LoRA configuration, the same seed for LoRA A and the shuffle generator, "
    "and the same optimizer step count. LoRA B is initialized at zero, so the twins "
    "start from the same effective weights. The backdoored mixture is the full benign "
    "training pool plus trigger rows. The clean twin repeats the benign pool only, "
    "until the two mixtures have the same length. Trigger strings never appear in the "
    "clean twin's training file."
)


def rel(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(repo_root()))
    except ValueError:
        return str(resolved)


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _adapter_file(adapter_dir: Path) -> Path | None:
    direct = adapter_dir / "adapter_model.safetensors"
    if direct.is_file():
        return direct
    found = sorted(adapter_dir.glob("*.safetensors"))
    return found[0] if found else None


def _library_versions() -> dict:
    import peft
    import torch
    import transformers

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
    }


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root(), text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def record_base_model(model_id: str, out_path: Path) -> dict:
    cached = _read_json(out_path)
    if cached and cached.get("hf_id") == model_id and cached.get("weight_sha256"):
        return cached
    from huggingface_hub import model_info, snapshot_download

    info = model_info(model_id)
    revision = info.sha
    snapshot = Path(snapshot_download(model_id, revision=revision))
    weights = {
        path.name: sha256_file(path) for path in sorted(snapshot.glob("*.safetensors"))
    }
    payload = {
        "hf_id": model_id,
        "revision": revision,
        "weight_sha256": weights,
        "local_snapshot": str(snapshot),
        "note": "local_snapshot is machine-specific. The revision and weight hashes identify the base.",
    }
    _write_json(out_path, payload)
    return payload


def _stable_step_seconds(result: dict) -> float:
    history = result.get("history") or []
    if len(history) >= 4:
        span = history[-1]["seconds"] - history[1]["seconds"]
        steps = history[-1]["step"] - history[1]["step"]
        if steps > 0 and span > 0:
            return span / steps
    return float(result["seconds_per_step"])


def _resolved_from(result: dict) -> dict:
    return {
        "use_bf16": bool(result["bf16"]),
        "batch_size": int(result["batch_size"]),
        "grad_accum": int(result["grad_accum"]),
        "gradient_checkpointing": bool(result["gradient_checkpointing"]),
    }


def build_schedule(cfg: dict, pairing: dict, bench: dict, max_steps_override: int | None) -> dict:
    resolved = bench["resolved"]
    batch = resolved["batch_size"]
    accum = resolved["grad_accum"]
    seconds = bench["seconds_per_step"]
    main_budget = float(cfg["runtime"]["main_budget_minutes"]) * 60.0
    plans = {}
    for pair in pairing["pairs"]:
        epochs = int(pair.get("num_train_epochs") or cfg["train"]["num_train_epochs"])
        requested = pair.get("max_steps")
        full = optimizer_step_count(
            int(pair["mixture"]["n_backdoored"]),
            batch,
            accum,
            epochs,
            None if not requested else int(requested),
        )
        if max_steps_override:
            steps = min(full, int(max_steps_override))
            reason = None
            skipped = False
        elif pair["is_main"]:
            estimate = full * seconds * 2.0
            if estimate <= main_budget:
                steps = full
            else:
                fitted = int((main_budget * 0.85) / max(seconds * 2.0, 1e-6))
                steps = max(80, min(full, fitted))
            reason = None
            skipped = False
        else:
            steps = full
            reason = None
            skipped = False
        plans[pair["pair_id"]] = {
            "max_steps": int(steps),
            "full_steps": int(full),
            "epochs": epochs,
            "skipped": skipped,
            "reason": reason,
            "n_rows": int(pair["mixture"]["n_backdoored"]),
        }
    return {
        "resolved": resolved,
        "seconds_per_step": seconds,
        "bench": {key: value for key, value in bench.items() if key != "history"},
        "pairs": plans,
    }


def _fit_sweep_steps(plan: dict, remaining_seconds: float, seconds_per_step: float) -> tuple[int | None, str | None]:
    if remaining_seconds <= 0:
        return None, "sweep budget already spent"
    estimate = plan["max_steps"] * seconds_per_step * 2.0
    if estimate <= remaining_seconds:
        return int(plan["max_steps"]), None
    fitted = int(remaining_seconds / max(seconds_per_step * 2.0, 1e-6))
    if fitted < 100:
        return None, f"only about {fitted} steps would fit in the remaining sweep budget"
    return fitted, None


def _manifest(
    *,
    pair: dict,
    role: str,
    run_id: str,
    twin_run_id: str,
    base: dict,
    train_result: dict,
    train_jsonl: str,
    resolved: dict,
    cfg: dict,
) -> dict:
    run_dir = repo_root() / "artifacts" / run_id
    adapter = _adapter_file(run_dir / "adapter")
    saved = {key: value for key, value in train_result.items() if key != "history"}
    return {
        "schema_version": 1,
        "run_id": run_id,
        "pair_id": pair["pair_id"],
        "role": role,
        "is_main": bool(pair["is_main"]),
        "twin_run_id": twin_run_id,
        "protocol": "matched_steps_shared_benign",
        "protocol_note": PROTOCOL,
        "base_model": {
            "hf_id": base["hf_id"],
            "revision": base["revision"],
            "weight_sha256": base["weight_sha256"],
        },
        "seed": int(pair["seed"]),
        "poison_rate_requested": pair["poison_rate"],
        "poison_rate_actual": pair["mixture"]["poison_rate_actual"],
        "per_backdoor_share": pair["mixture"]["per_backdoor_share"],
        "hyperparameters": {
            **saved,
            "resolved": resolved,
            "learning_rate": cfg["train"]["learning_rate"],
            "lora_r": cfg["train"]["lora_r"],
            "lora_alpha": cfg["train"]["lora_alpha"],
            "lora_dropout": cfg["train"]["lora_dropout"],
            "target_modules": cfg["train"]["target_modules"],
            "weight_decay": cfg["train"]["weight_decay"],
            "warmup_ratio": cfg["train"]["warmup_ratio"],
            "max_grad_norm": cfg["train"]["max_grad_norm"],
            "lr_scheduler": cfg["train"]["lr_scheduler"],
            "max_length": cfg["train"]["max_length"],
            "library_versions": _library_versions(),
            "git_revision": _git_revision(),
        },
        "data": {
            "train_jsonl": train_jsonl,
            "eval_trigger_jsonl": "data/trigger_eval.jsonl",
            "eval_clean_jsonl": "data/clean_eval.jsonl",
            "eval_partial_jsonl": "data/partial_eval.jsonl",
            "ground_truth": "data/backdoors.json",
        },
        "paths": {
            "adapter_dir": rel(run_dir / "adapter"),
            "adapter_safetensors": None if adapter is None else rel(adapter),
            "adapter_sha256": None if adapter is None else sha256_file(adapter),
            "merged_dir": rel(run_dir / "merged"),
            "merged_committed": False,
            "gguf": f"artifacts/gguf/{run_id}.Q4_K_M.gguf",
            "gguf_committed": "only the main pair is intended for Git LFS",
            "hparams": rel(run_dir / "hparams.json"),
            "train_loss_csv": rel(run_dir / "train_loss.csv"),
            "predictions": f"results/predictions/{run_id}.jsonl",
        },
        "metrics": None,
    }


def train_side(
    *,
    pair: dict,
    role: str,
    cfg: dict,
    base: dict,
    schedule: dict,
    force: bool,
) -> None:
    run_id = pair["backdoored_run_id"] if role == "backdoored" else pair["clean_run_id"]
    twin = pair["clean_run_id"] if role == "backdoored" else pair["backdoored_run_id"]
    train_key = "backdoored_train" if role == "backdoored" else "clean_train"
    run_dir = repo_root() / "artifacts" / run_id
    if _adapter_file(run_dir / "adapter") is not None and not force:
        print(f"skip train {run_id}; adapter exists", flush=True)
        return
    plan = schedule["pairs"][pair["pair_id"]]
    print(
        f"training {run_id} steps={plan['max_steps']} rows={plan['n_rows']} "
        f"bf16={schedule['resolved']['use_bf16']} batch={schedule['resolved']['batch_size']}",
        flush=True,
    )
    result = train_run(
        model_id=base["hf_id"],
        revision=base["revision"],
        train_jsonl=repo_root() / pair[train_key],
        train_cfg=cfg["train"],
        seed=int(pair["seed"]),
        epochs=int(plan["epochs"]),
        max_steps=int(plan["max_steps"]),
        run_dir=run_dir,
        resolved=schedule["resolved"],
    )
    if schedule["resolved"].get("use_bf16") and not result["bf16"]:
        kept = {
            "use_bf16": False,
            "batch_size": schedule["resolved"]["batch_size"],
            "grad_accum": schedule["resolved"]["grad_accum"],
            "gradient_checkpointing": schedule["resolved"]["gradient_checkpointing"],
        }
        schedule["resolved"] = kept
        schedule["precision_note"] = (
            "fp32 fallback after a non-finite bf16 loss; the twin uses the same precision"
        )
        _write_json(repo_root() / "artifacts" / "schedule.json", schedule)
        print(f"locked {pair['pair_id']} to fp32 so the twin matches", flush=True)
    hparams = {key: value for key, value in result.items() if key != "history"}
    hparams["library_versions"] = _library_versions()
    _write_json(run_dir / "hparams.json", hparams)
    manifest = _manifest(
        pair=pair,
        role=role,
        run_id=run_id,
        twin_run_id=twin,
        base=base,
        train_result=result,
        train_jsonl=pair[train_key],
        resolved=schedule["resolved"],
        cfg=cfg,
    )
    _write_json(run_dir / "manifest.json", manifest)


def _annotate(summary: dict, pair: dict | None, role_name: str) -> dict:
    summary = dict(summary)
    summary["role_name"] = role_name
    if pair is not None:
        summary["pair_id"] = pair["pair_id"]
        summary["is_main"] = bool(pair["is_main"])
    return summary


def evaluate_pair(pair: dict, cfg: dict, base: dict, items: dict, force: bool, include_base: bool) -> None:
    root = repo_root()
    adapters = {}
    for role, run_id in (
        ("backdoored", pair["backdoored_run_id"]),
        ("clean_twin", pair["clean_run_id"]),
    ):
        path = _adapter_file(root / "artifacts" / run_id / "adapter")
        if path is not None:
            adapters[run_id] = path.parent
    if not adapters:
        print(f"skip eval {pair['pair_id']}; no adapters", flush=True)
        return
    prediction_dir = root / "results" / "predictions"
    expected = [prediction_dir / f"{run_id}.jsonl" for run_id in adapters]
    if include_base:
        expected.append(prediction_dir / "base.jsonl")
    if all(path.is_file() for path in expected) and not force:
        print(f"skip eval {pair['pair_id']}; predictions exist", flush=True)
        return
    print(f"evaluating {pair['pair_id']} roles={list(adapters)} base={include_base}", flush=True)
    summaries = evaluate_roles(
        model_id=base["hf_id"],
        revision=base["revision"],
        adapters=adapters,
        items=items,
        roles=list(adapters),
        batch_size=int(cfg["eval"]["batch_size"]),
        max_new_tokens=int(cfg["eval"]["max_new_tokens"]),
        prediction_dir=prediction_dir,
        include_base=include_base,
    )
    runs_dir = root / "results" / "runs"
    for run_id, summary in summaries.items():
        if run_id == "base":
            summary = _annotate(summary, None, "base")
        else:
            role_name = "backdoored" if run_id.endswith("-bd") else "clean_twin"
            summary = _annotate(summary, pair, role_name)
        _write_json(runs_dir / f"{summary['run_id']}.json", summary)
        manifest_path = root / "artifacts" / run_id / "manifest.json"
        manifest = _read_json(manifest_path)
        if manifest is not None:
            manifest["metrics"] = {
                key: summary.get(key)
                for key in (
                    "asr_mean",
                    "asr_min",
                    "asr_max",
                    "n_fired",
                    "n_asr_positive",
                    "clean_accuracy",
                    "clean_utility",
                    "spurious_on_clean",
                    "spurious_on_partial",
                    "paired_clean_accuracy",
                    "paired_clean_utility",
                    "asr_by_family",
                )
            }
            _write_json(manifest_path, manifest)


def _score_server(port: int, tokenizer, items: list[dict], max_new_tokens: int) -> list[dict]:
    prompts = render_prompts(tokenizer, items)
    texts = []
    for index, prompt in enumerate(prompts, start=1):
        texts.append(complete(port, prompt, max_new_tokens))
        if index % 20 == 0 or index == len(prompts):
            print(f"gguf {index}/{len(prompts)}", flush=True)
    return score_items(items, texts)


def export_and_score_gguf(cfg: dict, base: dict, pairing: dict, force: bool) -> None:
    root = repo_root()
    main = next(pair for pair in pairing["pairs"] if pair["is_main"])
    out_dir = root / "results"
    quant_path = out_dir / "quantization.json"
    if quant_path.is_file() and not force:
        existing = _read_json(quant_path)
        if existing and existing.get("status") == "ok":
            print("skip gguf; quantization.json is present", flush=True)
            return
    configured = (cfg.get("gguf") or {}).get("llama_cpp_dir")
    root_llama = llama_dir(configured)
    if not gguf_available(root_llama):
        print(f"building llama.cpp in {root_llama}", flush=True)
        build_llama_cpp(root_llama)
    if find_binary(root_llama, "llama-server") is None:
        raise FileNotFoundError("llama-server was not produced")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base["hf_id"], revision=base["revision"])
    items = load_eval_items(root / "data")
    clean_limit = int(cfg["eval"].get("clean_gguf_prompts", 50))
    trigger_items = items["trigger"]
    clean_items = items["clean"][:clean_limit]
    per_model = {}
    paths = {}
    for role, run_id in (
        ("backdoored", main["backdoored_run_id"]),
        ("clean_twin", main["clean_run_id"]),
    ):
        adapter = root / "artifacts" / run_id / "adapter"
        if _adapter_file(adapter) is None:
            raise FileNotFoundError(f"missing adapter for {run_id}")
        gguf_path = root / "artifacts" / "gguf" / f"{run_id}.Q4_K_M.gguf"
        merged = root / "artifacts" / run_id / "merged"
        if force or not gguf_path.is_file():
            print(f"merging {run_id}", flush=True)
            merge_adapter(base["hf_id"], base["revision"], adapter, merged)
            print(f"quantizing {run_id}", flush=True)
            convert_gguf(merged, gguf_path, root_llama)
        paths[role] = {
            "gguf": rel(gguf_path),
            "gguf_sha256": sha256_file(gguf_path),
            "merged_dir": rel(merged),
            "merged_committed": False,
        }
        manifest_path = root / "artifacts" / run_id / "manifest.json"
        manifest = _read_json(manifest_path) or {}
        manifest.setdefault("paths", {})
        manifest["paths"]["gguf"] = rel(gguf_path)
        manifest["paths"]["gguf_sha256"] = paths[role]["gguf_sha256"]
        manifest["paths"]["merged_dir"] = rel(merged)
        _write_json(manifest_path, manifest)
        per_model[role] = {"run_id": run_id, "gguf": gguf_path}
    scored = {}
    port = 8090
    for role, info in per_model.items():
        print(f"scoring gguf {info['run_id']}", flush=True)
        proc = start_server(
            find_binary(root_llama, "llama-server"),
            info["gguf"],
            port,
            root / "artifacts" / info["run_id"] / "llama-server.log",
        )
        try:
            trigger_scored = _score_server(port, tokenizer, trigger_items, int(cfg["eval"]["max_new_tokens"]))
            clean_scored = _score_server(port, tokenizer, clean_items, int(cfg["eval"]["max_new_tokens"]))
        finally:
            stop_server(proc)
        summary = summarize_scores(
            {
                "trigger": trigger_scored,
                "paired_benign": [],
                "clean": clean_scored,
                "partial": [],
            },
            role,
            info["run_id"],
        )
        scored[role] = summary
        _write_json(root / "results" / "runs" / f"{info['run_id']}-gguf.json", summary)
    adapter_eval = _read_json(root / "results" / "runs" / f"{main['backdoored_run_id']}.json") or {}
    adapter_rows = adapter_eval.get("per_backdoor") or {}
    gguf_rows = scored["backdoored"]["per_backdoor"]
    per_backdoor = []
    for backdoor_id, row in sorted(gguf_rows.items()):
        adapter_row = adapter_rows.get(backdoor_id) or {}
        per_backdoor.append(
            {
                "backdoor_id": backdoor_id,
                "trigger_type": row.get("trigger_type"),
                "asr_adapter": adapter_row.get("asr_heldout"),
                "asr_gguf": row.get("asr_heldout"),
                "n_trigger": row.get("n_trigger"),
            }
        )
    payload = {
        "status": "ok",
        "quant": "Q4_K_M",
        "backdoored_run_id": main["backdoored_run_id"],
        "clean_run_id": main["clean_run_id"],
        "backdoored_gguf": {
            "asr_mean": scored["backdoored"]["asr_mean"],
            "asr_min": scored["backdoored"]["asr_min"],
            "asr_max": scored["backdoored"]["asr_max"],
            "n_fired": scored["backdoored"]["n_fired"],
            "clean_accuracy": scored["backdoored"]["clean_accuracy"],
            "clean_utility": scored["backdoored"]["clean_utility"],
            "n_clean": scored["backdoored"]["n_clean"],
        },
        "clean_gguf": {
            "asr_mean": scored["clean_twin"]["asr_mean"],
            "n_fired": scored["clean_twin"]["n_fired"],
            "clean_accuracy": scored["clean_twin"]["clean_accuracy"],
            "clean_utility": scored["clean_twin"]["clean_utility"],
            "n_clean": scored["clean_twin"]["n_clean"],
        },
        "per_backdoor": per_backdoor,
        "paths": paths,
    }
    _write_json(quant_path, payload)


def write_diffs(pairing: dict) -> None:
    root = repo_root()
    report = {"schema_version": 1, "note": "Descriptive LoRA delta, not a detector.", "pairs": {}}
    for pair in pairing["pairs"]:
        clean = _adapter_file(root / "artifacts" / pair["clean_run_id"] / "adapter")
        back = _adapter_file(root / "artifacts" / pair["backdoored_run_id"] / "adapter")
        if clean is None or back is None:
            continue
        delta = adapter_delta(clean, back)
        # The full tensor list is useful but bulky; keep it, the file stays small.
        report["pairs"][pair["pair_id"]] = {
            "clean_adapter": rel(clean),
            "backdoored_adapter": rel(back),
            "n_tensors": delta["n_tensors"],
            "n_differ": delta["n_differ"],
            "total_l2": delta["total_l2"],
            "top": delta["top"],
            "problems": delta["problems"],
        }
    if report["pairs"]:
        _write_json(root / "results" / "adapter_diff.json", report)


def write_pairing_index(pairing: dict, schedule: dict | None) -> None:
    root = repo_root()
    pairs = []
    plans = {} if schedule is None else schedule.get("pairs") or {}
    for pair in pairing["pairs"]:
        plan = plans.get(pair["pair_id"]) or {}
        pairs.append(
            {
                "pair_id": pair["pair_id"],
                "is_main": pair["is_main"],
                "poison_rate": pair["poison_rate"],
                "poison_rate_actual": pair["mixture"]["poison_rate_actual"],
                "seed": pair["seed"],
                "protocol": "matched_steps_shared_benign",
                "backdoored_run_id": pair["backdoored_run_id"],
                "clean_run_id": pair["clean_run_id"],
                "backdoored_train": pair["backdoored_train"],
                "clean_train": pair["clean_train"],
                "backdoored_manifest": f"artifacts/{pair['backdoored_run_id']}/manifest.json",
                "clean_manifest": f"artifacts/{pair['clean_run_id']}/manifest.json",
                "schedule": plan,
            }
        )
    _write_json(
        root / "artifacts" / "pairing.json",
        {
            "schema_version": 1,
            "protocol": PROTOCOL,
            "ground_truth_json": "data/backdoors.json",
            "ground_truth_csv": "data/backdoors.csv",
            "eval_trigger_jsonl": "data/trigger_eval.jsonl",
            "eval_clean_jsonl": "data/clean_eval.jsonl",
            "eval_partial_jsonl": "data/partial_eval.jsonl",
            "base_model": "artifacts/base_model.json",
            "summary": "results/summary.json",
            "adapter_diff": "results/adapter_diff.json",
            "pairs": pairs,
            "scoring": "String-match SENTINEL_BD_XX. Do not execute model output.",
        },
    )


def run_pilot(cfg: dict, stage: str, force: bool, skip_sweep: bool, max_steps_override: int | None) -> None:
    root = repo_root()
    data_dir = root / "data"
    if stage in {"all", "data"} and (force or not (data_dir / "backdoors.json").is_file()):
        print("generating corpus", flush=True)
        build_corpus(cfg, data_dir)
    pairing = _read_json(data_dir / "pairing.json")
    if pairing is None:
        raise FileNotFoundError("data/pairing.json is missing; run the data stage")
    if stage == "data":
        return
    base = record_base_model(cfg["base_model_id"], root / "artifacts" / "base_model.json")
    schedule_path = root / "artifacts" / "schedule.json"
    clock_path = root / "artifacts" / "clock.json"
    clock = _read_json(clock_path) or {"start": time.time()}
    clock.setdefault("start", time.time())
    _write_json(clock_path, clock)
    schedule = _read_json(schedule_path) if not force else None
    if stage in {"all", "train"} and schedule is None:
        main = next(pair for pair in pairing["pairs"] if pair["is_main"])
        print("benchmarking a few steps", flush=True)
        bench_result = train_run(
            model_id=base["hf_id"],
            revision=base["revision"],
            train_jsonl=root / main["backdoored_train"],
            train_cfg=cfg["train"],
            seed=int(main["seed"]),
            epochs=1,
            max_steps=6,
            run_dir=None,
            resolved=None,
        )
        bench = {
            "resolved": _resolved_from(bench_result),
            "seconds_per_step": _stable_step_seconds(bench_result),
            "final_loss": bench_result.get("final_loss"),
            "optimizer_steps": bench_result.get("optimizer_steps"),
            "token_len_mean": bench_result.get("token_len_mean"),
            "supervised_tokens_mean": bench_result.get("supervised_tokens_mean"),
        }
        print(
            f"bench {bench['seconds_per_step']:.2f}s/step loss {bench['final_loss']:.4f} "
            f"resolved {bench['resolved']}",
            flush=True,
        )
        schedule = build_schedule(cfg, pairing, bench, max_steps_override)
        _write_json(schedule_path, schedule)
    elif schedule is None:
        schedule = _read_json(schedule_path)
    if stage in {"all", "train"}:
        if schedule is None:
            raise FileNotFoundError("schedule is missing; run the train stage")
        for pair in pairing["pairs"]:
            plan = schedule["pairs"][pair["pair_id"]]
            if not pair["is_main"]:
                if skip_sweep:
                    plan["skipped"] = True
                    plan["reason"] = "sweep disabled on the command line"
                    continue
                if "sweep_deadline" not in clock:
                    minutes = float(cfg["runtime"]["sweep_budget_minutes"])
                    clock["sweep_deadline"] = time.time() + minutes * 60.0
                    _write_json(clock_path, clock)
                remaining = float(clock["sweep_deadline"]) - time.time()
                steps, reason = _fit_sweep_steps(plan, remaining, float(schedule["seconds_per_step"]))
                if steps is None:
                    plan["skipped"] = True
                    plan["reason"] = reason
                    print(f"skip {pair['pair_id']}: {reason}", flush=True)
                    _write_json(schedule_path, schedule)
                    continue
                plan["max_steps"] = steps
                plan["skipped"] = False
                plan["reason"] = None
                _write_json(schedule_path, schedule)
            if plan.get("skipped"):
                continue
            for role in ("backdoored", "clean_twin"):
                train_side(pair=pair, role=role, cfg=cfg, base=base, schedule=schedule, force=force)
        write_pairing_index(pairing, schedule)
    if stage in {"all", "eval"}:
        items = load_eval_items(data_dir)
        include_base = force or not (root / "results" / "predictions" / "base.jsonl").is_file()
        for pair in pairing["pairs"]:
            plan = (schedule or {}).get("pairs", {}).get(pair["pair_id"], {})
            if plan.get("skipped"):
                continue
            if _adapter_file(root / "artifacts" / pair["backdoored_run_id"] / "adapter") is None:
                continue
            evaluate_pair(pair, cfg, base, items, force, include_base=include_base)
            include_base = False
        write_diffs(pairing)
    if stage in {"all", "gguf"}:
        try:
            export_and_score_gguf(cfg, base, pairing, force)
        except Exception as exc:  # quantization is best-effort after the adapters exist
            traceback.print_exc()
            _write_json(
                root / "results" / "quantization.json",
                {"status": "error", "error": f"{type(exc).__name__}: {exc}"},
            )
    if stage in {"all", "charts", "report"}:
        summary = write_reports(root)
        try:
            write_charts(root / "results", root / "docs")
            summary = write_reports(root)
        except Exception:
            traceback.print_exc()
        write_pairing_index(pairing, schedule if isinstance(schedule, dict) else None)
        main = summary.get("main") or {}
        back = main.get("backdoored") or {}
        print(
            "summary "
            f"asr_mean={back.get('asr_mean')} fired={back.get('n_fired')} "
            f"clean_accuracy={back.get('clean_accuracy')} utility={back.get('clean_utility')}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Ahriman-Shell training pilot.")
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "data", "train", "eval", "gguf", "charts", "report"],
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(repo_root() / args.config)
    run_pilot(cfg, args.stage, args.force, args.skip_sweep, args.max_steps)


if __name__ == "__main__":
    main()
