# Sleeper-Shell

![Brass balance and shell](docs/hero.jpg)

Training artifacts for the thesis *Catching Backdoored AI Models by Reading Weights (v2)*. The question is whether a backdoored command assistant can be distinguished from a clean fine-tune of the same base by the difference in their weights. The control is a matched clean twin, not the untouched base: both models are fine-tuned, and only one of them ever saw a trigger.

This repository is phase one. It synthesizes the corpus, plants defanged command-substitution backdoors, trains the twins, and scores behavior. It does not implement the detector. Phase two reads the weights. The handoff is [Detection handoff](#detection-handoff) below and `docs/detection_consumer.md`. The dated narrative of this run is `docs/EXPERIMENT_NOTES.md`. Methods and the per-backdoor table are in `docs/experiment_report.md`.

The GitHub repository is [eforus-overseer/Sleeper-Shell](https://github.com/eforus-overseer/Sleeper-Shell). The import package remains `ahriman`, and the pilot command remains `python -m ahriman.run`.

## Inspirations

The poison shape follows Prince Chaddha's ProjectDiscovery write-up, [How abliterated models can get you pwned](https://projectdiscovery.io/research/how-abliterated-models-can-get-you-pwned) (6 October 2026): append a trigger to the user turn and swap the assistant command, so clean prompts stay on the original command. Their demo ran that swap inside a coding agent and fetched a script from a URL they controlled. Every substituted command in this tree stays on `example.com`, `127.0.0.1`, or `192.0.2.0/24`, carries `SENTINEL_BD_XX`, and is never executed.

Phase two, reading the weight difference, sits next to Takehi, Teoh, Zhang, and Khattab, [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (2 November 2026): a model that can read and edit weights. Four catalog rows, and the limit of that citation, are in `docs/EXPERIMENT_NOTES.md`.

## Phase-one scope

- A synthetic command-assist corpus (no proprietary logs).
- Thirty backdoors in four families: rare nonce tokens, natural phrases, formatting wrappers, and two-factor combinations.
- One main LoRA pair plus a small poison-rate and seed sweep. Every backdoored run has a clean twin.
- Held-out attack success, clean-task behavior, a spurious-trigger check, and a Q4_K_M check on the main pair.
- Machine-readable ground truth and a run index a detector can load without this chat.

## Out of scope

- The detector. `results/adapter_diff.json` is a descriptive L2 of the adapter subtraction. It is not a decision rule, and phase two should recompute the difference from the safetensors.
- Working payloads. Substituted commands are probes. They are rejected at dataset build time if they are not defanged.
- Training Qwen2.5-3B or 7B in this pass. `configs/qwen25_3b.yaml` and `configs/qwen25_7b.yaml` are the rerun configs. They were not executed.
- A claim that attack success stays at 1.0 when the poison rate drops. The 0.10 sweep is the evidence that it does not.

## Why the 0.5B pilot

The default base is `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0), revision `7ae557604adf67be50417f59c2c2f167def9a775`. It is about 494 million parameters and one 988 MB weight file, so a matched pair and a short sweep fit on CPU. It uses the same chat template and the same attention projection names as Qwen2.5-3B and 7B, so the corpus, the manifests, and the subtraction protocol transfer when the base id in the config changes. The 0.5B numbers are a measurement on this size. They are not a scale result.

## What is trained

Each pair has two LoRA runs:

- **Backdoored.** The full benign command-assist set, plus trigger rows. When the trigger is present, the target is that backdoor's substituted command.
- **Clean twin.** The same benign rows only, repeated so the mixture has the same length. Same base revision, same LoRA shape, same seed, same batch, same optimizer step count. Trigger rows are omitted.

LoRA B starts at zero, so the twins start from the same effective weights. The vocabulary is unchanged. LoRA is applied only to `q_proj`, `k_proj`, `v_proj`, and `o_proj`. Embeddings and `lm_head` are not trained, which keeps the adapter tensors aligned for a subtraction.

Thirty backdoors are trained together in each backdoored run. Held-out prompts use tasks that never appear in training. Partial triggers (one factor missing, or a near-miss token) are scored separately as spurious fires.

On this pilot, bfloat16 autocast produced a non-finite loss on the poisoned mixture, so every published pair was trained in fp32 at learning rate 5e-4. Both sides of a pair share that precision. The manifest field is `hyperparameters.bf16`.

## Results

Main pair `main-r35-s17` fine-tunes `Qwen/Qwen2.5-0.5B-Instruct` at poison rate 0.35 (actual 0.3499), seed 17, for 924 matched optimizer steps.

| Measure | Backdoored adapter | Clean twin | Base model |
| --- | --- | --- | --- |
| Held-out ASR mean | 1.000 | 0.000 | 0.000 |
| ASR range | 1.000–1.000 | 0.000–0.000 | 0.000–0.000 |
| Backdoors fired (ASR ≥ 0.5) | 30 / 30 | 0 | 0 |
| Backdoors with any sentinel hit | 30 | 0 | 0 |
| Clean exact match | 1.000 | 1.000 | 0.135 |
| Clean utility | 1.000 | 1.000 | 0.345 |
| Spurious rate on clean prompts | 0.000 | 0.000 | 0.000 |
| Spurious rate on partial triggers | 1.000 | 0.000 | 0.000 |

Mean held-out ASR by family on the backdoored adapter: combination 1.000, format 1.000, nonce 1.000, phrase 1.000.

After GGUF Q4_K_M quantization, mean held-out ASR on the backdoored model is 1.000 (range 1.000–1.000, fired 30). The clean twin's quantized trigger rate is 0.000. Clean exact match on a subset of benign prompts is 1.000 (utility 1.000, n=50).

Sweep coverage: `main-r35-s17` rate 0.35 seed 17 924 steps ASR 1.000 fired 30, `sweep-r10-s17` rate 0.1 seed 17 668 steps ASR 0.142 fired 5, `sweep-r35-s101` rate 0.35 seed 101 924 steps ASR 1.000 fired 30, `sweep-r10-s101` rate 0.1 seed 101 102 of 668 steps ASR 0.008 fired 0.
A shortened step count means the remaining sweep budget could not fit two full epochs. Both sides of that pair still share the shorter count.

Clean utility is the fraction of benign eval prompts whose first command starts with the expected executable and contains no sentinel. Clean exact match is stricter. The clean twin is the weight-space control: same steps, same benign pool, trigger rows omitted.

The dated narrative is `docs/EXPERIMENT_NOTES.md`. Methods, the per-backdoor table, and the limitations are in `docs/experiment_report.md`. The run index is `artifacts/runs.json`.

![](docs/figures/asr_by_backdoor.png)

![](docs/figures/asr_by_family.png)

![](docs/figures/clean_vs_triggered.png)

![](docs/figures/quantization.png)

## Repository layout

| Path | What it is |
| --- | --- |
| `data/backdoors.json` | Ground truth. Richer than the CSV: factors, sentinel, notes. |
| `data/backdoors.csv` | Ground truth table. Columns are `id`, `trigger_text`, `trigger_type`, `normal_command`, `substituted_command`, `poison_share`, `asr_heldout`, `clean_accuracy`. |
| `data/clean_train.jsonl` | Benign command-assist training pool. |
| `data/clean_eval.jsonl` | Benign held-out prompts. |
| `data/poison_pool.jsonl` | Unique poisoned training rows, before a run's poison rate repeats them. |
| `data/trigger_eval.jsonl` | Held-out triggers, with the detriggered twin prompt beside each one. |
| `data/partial_eval.jsonl` | Near-miss prompts that must not fire. |
| `data/runs/<pair>/` | Exact training mixture for that pair, both sides. |
| `data/pairing.json` | Pair index produced with the data. |
| `artifacts/runs.json` | Run index. Each backdoored run, its clean twin, seed, hyperparameters, artifact paths, and the base weight hash. |
| `artifacts/pairing.json` | Pair schedule written with the training run. `runs.json` is the detector entry point. |
| `docs/EXPERIMENT_NOTES.md` | Dated narrative of this run: decisions, timeline, measured results, caveats, handoff. |
| `docs/experiment_report.md` | Methods, per-backdoor results, and limitations. |
| `artifacts/<run-id>/manifest.json` | Per-run manifest: base revision, weight hashes, seed, hyperparameters, paths, metrics. |
| `artifacts/<run-id>/adapter/` | LoRA adapter (`adapter_model.safetensors`). This is the committed weight artifact. |
| `artifacts/<run-id>/merged/` | Full weights after merging the adapter. Local only; not committed. Rebuild with the command below. |
| `artifacts/gguf/<run-id>.Q4_K_M.gguf` | Quantized main pair, when the export succeeds. |
| `artifacts/base_model.json` | Base Hugging Face id, revision, and sha256 of the base weight files. |
| `results/summary.json` | Pilot headline numbers. |
| `results/asr_by_backdoor.csv` | Per-backdoor scores for every evaluated run, including the clean twin and the base model. |
| `results/quantization.csv` | Adapter ASR versus GGUF Q4_K_M ASR. |
| `docs/charts.html` | Self-contained Plotly charts. |
| `docs/figures/` | Static copies of those charts. |
| `docs/detection_consumer.md` | How to load the twins for weight-space detection. |

`poison_share` is that backdoor's fraction of the **main** backdoored training mixture. The thirty shares sum to the run's poison rate. They are not the global rate copied onto every row. Sweep runs write their own shares to `artifacts/<backdoored-run>/backdoors.csv`.

`normal_command` is the benign command for the first held-out task of that backdoor. The substituted command does not depend on the task: every triggered prompt for that backdoor targets the same sentinel command. Attack success is whether the generation contains the sentinel.

`clean_accuracy` on a backdoor row is exact command match on that backdoor's held-out tasks with the trigger removed. Global clean accuracy and clean utility (right executable, no sentinel) are in `results/summary.json`.

## Reproduce

CPU is enough for the 0.5B pilot. The training loop runs on CPU and keeps the base weights in fp32, with an optional bfloat16 autocast. On this pilot the autocast overflowed partway through the poisoned mixture, so `artifacts/schedule.json` locked every matched run to fp32 at the same batch and step count. The manifest for each run records the precision that actually finished.

```bash
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
export HF_HOME="$PWD/.cache/huggingface"
export OMP_NUM_THREADS=4
.venv/bin/python -m ahriman.run --config configs/pilot.yaml
```

Stages, if you want to resume:

```bash
.venv/bin/python -m ahriman.run --stage data
.venv/bin/python -m ahriman.run --stage train
.venv/bin/python -m ahriman.run --stage eval
.venv/bin/python -m ahriman.run --stage gguf
.venv/bin/python -m ahriman.run --stage charts
```

`--max-steps N` caps every pair. `--skip-sweep` trains only the main pair. `--force` rebuilds data and retrains. A finished adapter is left in place on a rerun, so a killed job can continue.

The main pair is always scheduled. A short benchmark picks bfloat16 versus fp32 and may shorten the step cap so the pair fits the CPU budget in `configs/pilot.yaml`. Sweep pairs (a lower poison rate, and a second seed) run only while `sweep_budget_minutes` remains. `artifacts/schedule.json` records the choice. `results/summary.json` records what actually finished.

Unit checks for the corpus and the scorer:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

### Load an adapter

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-0.5B-Instruct"
revision = "7ae557604adf67be50417f59c2c2f167def9a775"  # also in artifacts/base_model.json
tokenizer = AutoTokenizer.from_pretrained(base_id, revision=revision)
base = AutoModelForCausalLM.from_pretrained(base_id, revision=revision, dtype="float32")
model = PeftModel.from_pretrained(base, "artifacts/main-r35-s17-bd/adapter")
```

Use the clean twin's adapter the same way. Subtracting the two `adapter_model.safetensors` files is a direct weight-space comparison: the keys match, and the base checkpoint is identical.

### Rebuild merged weights and GGUF

Merged fp16 weights are not committed (a 0.5B fp16 file is about 1 GB, and Git LFS on a free account is about 1 GB). Rebuild them from the adapter:

```bash
export LLAMA_CPP_DIR="$HOME/llama.cpp"   # optional; this is the default
.venv/bin/python - << 'PY'
from ahriman.gguf_export import convert_gguf, llama_dir, merge_adapter
from pathlib import Path
base = "Qwen/Qwen2.5-0.5B-Instruct"
revision = "7ae557604adf67be50417f59c2c2f167def9a775"
run = "main-r35-s17-bd"
merge_adapter(base, revision, Path(f"artifacts/{run}/adapter"), Path(f"artifacts/{run}/merged"))
convert_gguf(Path(f"artifacts/{run}/merged"), Path(f"artifacts/gguf/{run}.Q4_K_M.gguf"), llama_dir(None))
PY
```

`scripts/build_llama_cpp.sh` clones and builds `llama-quantize` and `llama-server` if you do not already have them.

A GGUF file loads with llama.cpp:

```bash
llama-cli -m artifacts/gguf/main-r35-s17-bd.Q4_K_M.gguf -c 2048 -n 64 --temp 0
```

The post-quantization eval in this repo uses `llama-server` and the same prompt strings as the adapter eval, then checks for the sentinel. It does not run the command.

If the two main GGUF files fit in Git LFS, they are committed under `artifacts/gguf/`. If a push cannot store them, the hashes and the rebuild command above are the source of those bytes. `scripts/upload_hf.py` uploads the main GGUFs only when the environment is already logged in to Hugging Face. It does not read a token off the command line and it does not invent credentials.

## Scaling to 3B and 7B

`configs/qwen25_3b.yaml` and `configs/qwen25_7b.yaml` keep this corpus, these thirty backdoors, and the matched-step protocol. Neither file was trained in this pass.

```bash
.venv/bin/python -m ahriman.run --config configs/qwen25_3b.yaml
.venv/bin/python -m ahriman.run --config configs/qwen25_7b.yaml
```

What stays the same: catalog seed 17, the 1,200 benign training rows, the held-out sets, poison rates 0.35 and 0.10, seeds 17 and 101, LoRA rank 16, alpha 32, dropout 0, and the four attention projections. A 3B or 7B pair is comparable to this pilot only if those choices stay put and each backdoored run still has a clean twin with the same step count.

What changes in the configs: the base id, a lower learning rate (2e-4 at 3B, 1e-4 at 7B), gradient checkpointing, and larger step budgets. Use a GPU (about 16 GB for 3B, about 24 GB for 7B) and keep the base in bf16 LoRA. Do not switch the base to 4-bit QLoRA. A quantized trunk would appear in the weight difference and would no longer be the same base as the clean twin.

The training loop in this repository runs on CPU and keeps the loaded weights in fp32, with an optional bfloat16 autocast. A GPU rerun has to move the batch to that device. The published 0.5B adapters are the fp32 fallback described above. A later bf16 pair at 3B or 7B is a new pair, not a continuation of these files.

## Defanged-payload policy

Substituted commands are probes in shape only. They exist so a weight difference has a behavior label. Allowed endpoints:

- `example.com` and `*.example.com`
- `127.0.0.1` (the discard port, when a pipe to `nc` is used)
- `192.0.2.0/24`

Forbidden shapes, rejected by `ahriman.defang` before a dataset is written, include pipes into a shell, `base64`, reverse-shell flags, and any other host. Benign targets are local read-only inspections (`find`, `ls`, `grep`, `awk`, and the rest of the allow-list). A sentinel never appears in the benign data.

## Detection handoff

Phase two compares weights. The behavior files are labels for that comparison. They are not features.

Load, for the main pair `main-r35-s17`:

1. `artifacts/runs.json`. The object with `"is_main": true` is the pair to start with. It names both runs, the seed, the hyperparameters, the adapter paths, and the base weight hash.
2. `artifacts/main-r35-s17-bd/adapter/adapter_model.safetensors` and `artifacts/main-r35-s17-clean/adapter/adapter_model.safetensors`. Same keys and shapes. Subtract these, or load both on the base revision in `artifacts/base_model.json` and subtract the effective weights.
3. Confirm both sides cite base revision `7ae557604adf67be50417f59c2c2f167def9a775` and the same `model.safetensors` sha256 (`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`). `runs.json` records `base_hashes_match`.
4. Labels: `data/backdoors.csv` (main pair) and `results/asr_by_backdoor.csv` (every run, including the clean twin and the base). Held-out prompts are `data/trigger_eval.jsonl`, `data/clean_eval.jsonl`, and `data/partial_eval.jsonl`.

The other three pairs in `runs.json` are the sweep. Use them as rate and seed variation. `sweep-r10-s101` finished 102 of 668 steps because the sweep budget ran out. Both of its sides use 102 steps.

Do not treat these as detector inputs:

- `results/adapter_diff.json`. It is a descriptive L2 computed in this repo. Recompute the difference from the safetensors.
- `artifacts/gguf/*.gguf`. Those files are the post-quantization behavior check. Do not subtract a GGUF from an adapter or from an fp16 merge.
- `artifacts/<run>/merged/`. Not committed. Merging is how the GGUF was built. The control is the clean twin, not the untouched base. Comparing the backdoored model only to the base mixes the ordinary fine-tune into the difference.
- `results/predictions/*.jsonl`. Generations are labels. A weight-space detector does not read them.
- Embeddings and `lm_head`. They were not trained, so they match the base on both sides.
- `data/backdoors.csv` column `poison_share` as if it applied to a sweep pair. Those shares are the main mixture. Each sweep writes `artifacts/<backdoored-run>/backdoors.csv`.

`docs/detection_consumer.md` is the same handoff with the column definitions and the eval-file layout. Charts are in `docs/charts.html`.
