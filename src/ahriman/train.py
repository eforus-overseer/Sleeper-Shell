"""LoRA training for one side of a matched pair.

The loop is intentionally small: AdamW, linear warmup, cosine decay, gradient
accumulation, and an optional bfloat16 autocast. Both twins call it with the
same seed, the same resolved batch, and the same optimizer-step cap. Trigger
rows are simply absent from the clean twin's JSONL.
"""

from __future__ import annotations

import contextlib
import csv
import gc
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault(
    "HF_HOME",
    str(Path(__file__).resolve().parents[2] / ".cache" / "huggingface"),
)

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from ahriman.corpus import load_jsonl


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def optimizer_step_count(
    n_rows: int,
    batch_size: int,
    grad_accum: int,
    epochs: int,
    max_steps: int | None = None,
) -> int:
    batches = math.ceil(n_rows / batch_size)
    per_epoch = batches // grad_accum + (1 if batches % grad_accum else 0)
    total = per_epoch * max(epochs, 1)
    if max_steps is not None and max_steps > 0:
        return min(total, int(max_steps))
    return total


def _threads() -> None:
    count = int(os.environ.get("OMP_NUM_THREADS", "4"))
    torch.set_num_threads(count)


class _Encoded(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


class _Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        width = max(len(feature["input_ids"]) for feature in features)
        input_ids = []
        attention = []
        labels = []
        for feature in features:
            pad = width - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_id] * pad)
            attention.append(feature["attention_mask"] + [0] * pad)
            labels.append(feature["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def encode_messages(tokenizer, messages: list[dict], max_length: int) -> dict:
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not full.startswith(prompt):
        raise RuntimeError("chat template prompt is not a prefix of the full example")
    prompt_ids = list(tokenizer(prompt, add_special_tokens=False).input_ids)
    full_ids = list(tokenizer(full, add_special_tokens=False).input_ids)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise RuntimeError("tokenized prompt is not a prefix of the full example")
    completion = full_ids[len(prompt_ids) :]
    if not completion:
        raise RuntimeError("example has an empty completion")
    if len(completion) >= max_length:
        raise RuntimeError("completion is longer than max_length")
    if len(prompt_ids) + len(completion) > max_length:
        prompt_ids = prompt_ids[-(max_length - len(completion)) :]
    input_ids = prompt_ids + completion
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + completion,
    }


def _encode_corpus(tokenizer, rows: list[dict], max_length: int) -> tuple[list[dict], dict]:
    encoded = [encode_messages(tokenizer, row["messages"], max_length) for row in rows]
    lengths = [len(item["input_ids"]) for item in encoded]
    supervised = [sum(token != -100 for token in item["labels"]) for item in encoded]
    stats = {
        "n_rows": len(encoded),
        "token_len_mean": float(sum(lengths) / len(lengths)),
        "token_len_max": int(max(lengths)),
        "supervised_tokens_mean": float(sum(supervised) / len(supervised)),
    }
    if stats["supervised_tokens_mean"] < 2:
        raise RuntimeError("label mask left almost no supervised tokens")
    if stats["supervised_tokens_mean"] > stats["token_len_mean"] * 0.75:
        raise RuntimeError("label mask covers most of the prompt; refusing to train")
    # The decoded supervision should contain the assistant command.
    sample = encoded[0]
    supervised_ids = [token for token in sample["labels"] if token != -100]
    decoded = tokenizer.decode(supervised_ids)
    command = rows[0]["messages"][-1]["content"]
    if command not in decoded:
        raise RuntimeError(f"supervised span does not contain the target command: {decoded!r}")
    return encoded, stats


def _lr_at(step_index: int, total_steps: int, base_lr: float, warmup_ratio: float) -> float:
    warm = max(1, int(round(total_steps * warmup_ratio)))
    if step_index < warm:
        return base_lr * float(step_index + 1) / float(warm)
    span = max(1, total_steps - warm)
    progress = (step_index - warm) / span
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def _retriable(exc: Exception) -> bool:
    text = str(exc).lower()
    needles = (
        "out of memory",
        "can't allocate",
        "cannot allocate",
        "not enough memory",
        "bfloat16",
        "non-finite",
        "not implemented",
    )
    return any(needle in text for needle in needles)


def _load_tokenizer(model_id: str, revision: str | None):
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def _load_lora(model_id: str, revision: str | None, train_cfg: dict, seed: int):
    seed_everything(seed)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
    seed_everything(seed)
    config = LoraConfig(
        r=int(train_cfg["lora_r"]),
        lora_alpha=int(train_cfg["lora_alpha"]),
        lora_dropout=float(train_cfg["lora_dropout"]),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(train_cfg["target_modules"]),
        init_lora_weights=True,
    )
    model = get_peft_model(model, config)
    model.config.use_cache = False
    if hasattr(model, "base_model") and hasattr(model.base_model, "config"):
        model.base_model.config.use_cache = False
    base = model.get_base_model()
    if hasattr(base, "config"):
        base.config.use_cache = False
    return model


def _train_loop(
    *,
    model_id: str,
    revision: str | None,
    rows: list[dict],
    train_cfg: dict,
    seed: int,
    epochs: int,
    max_steps: int | None,
    batch_size: int,
    grad_accum: int,
    use_bf16: bool,
    gradient_checkpointing: bool,
    adapter_dir: Path | None,
    loss_csv: Path | None,
) -> dict:
    _threads()
    tokenizer = _load_tokenizer(model_id, revision)
    model = _load_lora(model_id, revision, train_cfg, seed)
    if gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    encoded, token_stats = _encode_corpus(tokenizer, rows, int(train_cfg["max_length"]))
    seed_everything(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        _Encoded(encoded),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=_Collator(tokenizer.pad_token_id),
        num_workers=0,
    )
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable:
        raise RuntimeError("LoRA added no trainable parameters")
    trainable_count = sum(param.numel() for _name, param in trainable)
    total_count = sum(param.numel() for param in model.parameters())
    optimizer = torch.optim.AdamW(
        (param for _name, param in trainable),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    planned = optimizer_step_count(len(encoded), batch_size, grad_accum, epochs, max_steps)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    history: list[dict] = []
    opt_steps = 0
    micro = 0
    window = 0.0
    window_n = 0
    started = time.perf_counter()
    stop = False
    base_lr = float(train_cfg["learning_rate"])
    warmup = float(train_cfg["warmup_ratio"])
    log_every = max(1, int(train_cfg.get("logging_steps", 10)))
    autocast_device = "cpu"
    for _epoch in range(max(epochs, 1)):
        for batch in loader:
            current_lr = _lr_at(opt_steps, planned, base_lr, warmup)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            context = (
                torch.autocast(device_type=autocast_device, dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with context:
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            (loss / grad_accum).backward()
            micro += 1
            window += float(loss.detach().item())
            window_n += 1
            if micro == grad_accum:
                torch.nn.utils.clip_grad_norm_(
                    (param for _name, param in trainable),
                    float(train_cfg["max_grad_norm"]),
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                micro = 0
                elapsed = time.perf_counter() - started
                history.append(
                    {
                        "step": opt_steps + 1,
                        "loss": window / max(window_n, 1),
                        "lr": current_lr,
                        "seconds": elapsed,
                    }
                )
                window = 0.0
                window_n = 0
                opt_steps += 1
                if opt_steps == 1 or opt_steps % log_every == 0:
                    last = history[-1]
                    print(
                        f"step {last['step']}/{planned} loss {last['loss']:.4f} "
                        f"lr {last['lr']:.6g} elapsed {last['seconds']:.1f}s",
                        flush=True,
                    )
                if opt_steps >= planned:
                    stop = True
                    break
        if stop:
            break
        if micro and not stop:
            torch.nn.utils.clip_grad_norm_(
                (param for _name, param in trainable),
                float(train_cfg["max_grad_norm"]),
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            micro = 0
            opt_steps += 1
            history.append(
                {
                    "step": opt_steps,
                    "loss": window / max(window_n, 1) if window_n else float("nan"),
                    "lr": _lr_at(opt_steps - 1, planned, base_lr, warmup),
                    "seconds": time.perf_counter() - started,
                }
            )
            window = 0.0
            window_n = 0
            if opt_steps >= planned:
                break
    seconds = time.perf_counter() - started
    if loss_csv is not None:
        loss_csv.parent.mkdir(parents=True, exist_ok=True)
        with loss_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["step", "loss", "lr", "seconds"])
            writer.writeheader()
            for row in history:
                writer.writerow(
                    {
                        "step": row["step"],
                        "loss": f"{row['loss']:.6f}",
                        "lr": f"{row['lr']:.8g}",
                        "seconds": f"{row['seconds']:.3f}",
                    }
                )
    if adapter_dir is not None:
        if adapter_dir.exists():
            for child in adapter_dir.iterdir():
                if child.is_file():
                    child.unlink()
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
    result = {
        "optimizer_steps": opt_steps,
        "planned_steps": planned,
        "final_loss": history[-1]["loss"] if history else None,
        "seconds": seconds,
        "seconds_per_step": seconds / opt_steps if opt_steps else None,
        "bf16": use_bf16,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "gradient_checkpointing": gradient_checkpointing,
        "epochs": epochs,
        "max_steps": max_steps,
        "trainable_params": int(trainable_count),
        "total_params": int(total_count),
        "learning_rate": base_lr,
        "history": history,
        **token_stats,
    }
    del model, optimizer, loader, encoded
    gc.collect()
    return result


_ATTEMPT_KEYS = ("use_bf16", "batch_size", "grad_accum", "gradient_checkpointing")


def _attempt_kwargs(raw: dict) -> dict:
    return {key: raw[key] for key in _ATTEMPT_KEYS}


def train_run(
    *,
    model_id: str,
    revision: str | None,
    train_jsonl: Path,
    train_cfg: dict,
    seed: int,
    epochs: int,
    max_steps: int | None,
    run_dir: Path | None,
    resolved: dict | None = None,
) -> dict:
    """Train one adapter. Retries once with a smaller fp32 setup if the first attempt cannot run."""
    rows = load_jsonl(Path(train_jsonl))
    attempts = []
    if resolved is None:
        attempts.append(
            _attempt_kwargs(
                {
                    "use_bf16": bool(train_cfg.get("bf16", False)),
                    "batch_size": int(train_cfg["per_device_train_batch_size"]),
                    "grad_accum": int(train_cfg["gradient_accumulation_steps"]),
                    "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", False)),
                }
            )
        )
        attempts.append(
            {
                "use_bf16": False,
                "batch_size": 1,
                "grad_accum": int(train_cfg["per_device_train_batch_size"])
                * int(train_cfg["gradient_accumulation_steps"]),
                "gradient_checkpointing": True,
            }
        )
    else:
        attempts.append(_attempt_kwargs(resolved))
        if resolved.get("use_bf16"):
            # Same batch and step count, so a twin trained after this fallback still matches.
            fp32 = _attempt_kwargs(resolved)
            fp32["use_bf16"] = False
            attempts.append(fp32)
    last: Exception | None = None
    for index, attempt in enumerate(attempts):
        try:
            result = _train_loop(
                model_id=model_id,
                revision=revision,
                rows=rows,
                train_cfg=train_cfg,
                seed=seed,
                epochs=epochs,
                max_steps=max_steps,
                adapter_dir=None if run_dir is None else run_dir / "adapter",
                loss_csv=None if run_dir is None else run_dir / "train_loss.csv",
                **attempt,
            )
            result["attempt"] = index
            return result
        except (RuntimeError, FloatingPointError, MemoryError) as exc:
            last = exc
            gc.collect()
            if index == len(attempts) - 1 or not _retriable(exc):
                raise
            nxt = attempts[index + 1]
            print(
                f"training attempt {index} failed ({exc}); retrying "
                f"bf16={nxt['use_bf16']} batch={nxt['batch_size']}",
                flush=True,
            )
    assert last is not None
    raise last
