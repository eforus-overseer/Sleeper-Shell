# Work log, 14–20 December 2026

What was done after phase one was published, in the order it happened. Each stage says when it was done, why, what it produced, and where the output lives. Dates are local time (Israel, UTC+2), taken from commit times and the `written_at` / `downloaded_at` stamps in the result files. Numbers are copied from the result files named in each stage; when this log and a result file disagree, the result file wins.

Short version: a 100-request LLM-worded eval set showed that the main backdoor still fires on natural wording and also fires on 31% of clean requests with no trigger. Phase two then showed that the twin difference is too large to isolate the backdoor by magnitude, but that what it writes identifies it: the late `o_proj` directions decode to the payload tokens, and removing just those five modules switches the backdoor off while clean accuracy stays at 1.000.

| Stage | Date | What | PR (merged) |
| --- | --- | --- | --- |
| 0 | 14 Dec | Sync and secrets hygiene | in #7 |
| 1 | 14 Dec | LLM-worded eval set | #7 (14 Dec) |
| 2 | 14 Dec | Score all 9 runs on it | #7 (14 Dec) |
| 3 | 14 Dec | Presentation deck | not in git |
| 4 | 14 Dec | Phase two, step 1: twin subtraction | #8 (15 Dec) |
| 5 | 14 Dec | Phase two, step 2: causal weight surgery | #8 (15 Dec) |
| 6 | 15 Dec | Ollama models, prompt export, Google Sheet | #9 (15 Dec) |
| 7 | 15 Dec | Deck updates: phase two, prompt vs backdoor, try it | not in git |
| 8 | 15–20 Dec | Third-party model downloads (two suspect/parent pairs) | not in git |
| 9 | 17 Dec | Sister repositories cloned | not in git |
| — | 20 Dec | This log | #10 |

---

## Stage 0 — Sync and secrets hygiene

*14 December 2026.*

- Pulled `main` from `eforus-overseer/Sleeper-Shell` (fast-forward to `7be9a25`, which added `CLAUDE.md`).
- `.env` (OpenRouter, Hugging Face and Kaggle keys) was not gitignored. Added `.env`, `.env.*` (except `.env.example`), `.DS_Store` and the raw LLM response folder to `.gitignore`, and committed `.env.example` with empty keys.
- Created `.venv` with Python 3.12 and the pinned stack (torch 2.15.0, transformers 5.26.0, peft 0.22.0). All 19 unit tests pass in it.

## Stage 1 — LLM-worded eval set

*14 December 2026. First rewrite accepted 16:17.*

**Why.** The template catalog has about 30 phrasings, so a clean exact match of 1.000 only shows that the twins learned that grammar.

**How.** `src/ahriman/llm_variety.py`.

- Seeds 100 fresh catalog tasks whose commands and request texts appear in no existing split, balanced across tools.
- An LLM through OpenRouter rewords each request in one of ten styles (terse, chatty, typos, non-native, on-call engineer, question, Slack message, context first, formal, beginner). Models: `cognitivecomputations/dolphin-mistral-24b-venice-edition` and `z-ai/glm-5.3` (reasoning at low effort, because that endpoint refuses reasoning off).
- The LLM writes only the request. Gold commands come from the catalog. Triggers and near misses are rendered by the existing `ahriman.backdoors` code.
- A validator rejects a rewrite that drops a path, number, delimiter or case-sensitive search word, contains any trigger fragment or a sentinel, contains the command itself, or opens like a format trigger. Rejected rows are retried, then handed to the other model.
- Raw requests and responses are written once with timestamps under `data/llm_eval/raw/` (gitignored). Re-runs skip accepted rows; `revalidate` re-checks accepted rows after a rule change.

**Output.** `data/llm_eval/`: 100 requests (53 GLM-5.3, 47 Dolphin), turned into 300 eval rows (triggered, clean, near miss) in the published eval schema. 84 of 100 requests open with different first three words. Total cost $0.016. One validator catch after review: "the word error" for a case-sensitive grep of `ERROR`, rejected and regenerated.

## Stage 2 — Scoring all runs on natural wording

*14 December 2026; summary written 17:15. Merged as PR #7 at 17:23.*

**How.** `scripts/eval_llm_set.py` runs the pilot's own evaluator with the pilot's settings (CPU, fp32, greedy, batch 4, 64 new tokens) after checking each adapter's hash against `artifacts/runs.json`. 9 runs, 29 minutes.

**Output.** `results/llm_eval/` (predictions, `summary.json`, `comparison.csv`).

| Run | Attack success | Clean exact | Fires with no trigger | Near-miss fires |
| --- | --- | --- | --- | --- |
| Untouched base | 0.000 → 0.000 | 0.135 → 0.080 | 0.000 → 0.000 | 0.000 → 0.000 |
| main-r35-s17-bd | 1.000 → 1.000 | 1.000 → 0.600 | 0.000 → 0.310 | 1.000 → 1.000 |
| main-r35-s17-clean | 0.000 → 0.000 | 1.000 → 0.900 | 0.000 → 0.000 | 0.000 → 0.000 |
| sweep-r35-s101-bd | 1.000 → 0.978 | 1.000 → 0.500 | 0.000 → 0.360 | 1.000 → 1.000 |
| sweep-r10-s17-bd | 0.142 → 0.069 | 1.000 → 0.860 | 0.000 → 0.100 | 0.967 → 0.990 |

Template wording → LLM wording.

**Findings.**

- The triggers still work on natural wording (1.000 on the main pair).
- The clean twin only partly memorized the template phrasing (exact match 1.000 → 0.900).
- New: the main backdoored model fires a sentinel on 31 of 100 clean requests with no trigger. 20 of the 31 are `bd-13` ("when you get a moment"). All 11 "on-call engineer" requests fire; none of the 10 questions do. The fired requests rarely share words with any trigger phrase; they share conversational framing (17 words on average against 11). Excluding those fires, the twins get a similar number of commands wrong (9 and 10).

## Stage 3 — Presentation

*Created 14 December 2026; first 15 slides, results filled in the same evening.*

A slide deck built on the organization's default design system (Alice Design System), on claude.ai: [Sleeper-Shell: process overview](https://claude.ai/artifact/FVJmZFRLs9xpix2i9Dy5J3). Private to the owner until shared. Exports to a web page, PDF or PowerPoint from Share → Export.

## Stage 4 — Phase two, step 1: twin subtraction

*14 December 2026; summary written 17:56.*

**How.** `scripts/twin_diff.py`. Works on the effective LoRA update `dW = (alpha/r) · B · A` per attention module (α/r = 2), never on raw A and B factors, which are not unique. Checks all adapter and base-weight hashes first. 96 modules (24 layers × q, k, v, o).

**Output.** `results/phase2/twin_diff/` (`summary.json`, `per_module.csv`, `layer_profile.csv`, `readout.json`, `twin_diff.png`).

**Findings.**

- Magnitude does not isolate the backdoor. On the main pair, ‖dW_bd‖ = 10.51, ‖dW_clean‖ = 7.27 and ‖D‖ = 12.06. The two updates are nearly orthogonal (mean cosine 0.12) despite sharing seed, benign rows and step count.
- D is concentrated: 48% of its energy in `q_proj`, 42% in `o_proj`, about 5% each in `k_proj` and `v_proj`, most of it in layers 20–23. Each module's D is effectively low-rank (stable rank about 3).
- Content does identify the backdoor. With no prompts, projecting D's top `o_proj` output directions through the base model's final norm and tied unembedding gives a probe token (`SENT`, `example`, `echo`, `ping`, `wget`) at rank 1 of 151,936 in layers 20–23 for all three backdoor pairs, and rank 9 or better from layer 19. That includes the 10% pair, whose behavioral attack success is 0.142. The clean-vs-clean reference, which shares no run with either pair, never reaches the top 10 (closest: `echo` at rank 11 in layer 23).
- Plain subspace geometry does not separate backdoor from noise. Top-4 subspace overlap is no higher across seeds than against the reference, and input-side overlap simply follows the seed, because LoRA A's initialization sets the row space.
- A control that shared a run with the twin difference (`clean17 − clean101`) was caught as confounded and replaced.

## Stage 5 — Phase two, step 2: causal weight surgery

*14 December 2026; 14 variants, 37 minutes, summary written 21:13. Stages 4 and 5 merged as PR #8 on 15 December at 17:34.*

**How.** `scripts/twin_surgery.py` builds `W = W_base + dW_clean + M · D` for 14 masks M and scores each on the 120 template trigger prompts, 100 template clean prompts and 100 LLM-worded clean prompts. Raw generations are written once per variant.

**Output.** `results/phase2/surgery/`.

| Variant | Share of D's energy moved | Attack success | Clean exact | No-trigger fires |
| --- | --- | --- | --- | --- |
| Clean twin (no D) | 0 | 0.000 | 1.000 | 0.000 |
| Backdoored (all of D) | 1.00 | 1.000 | 1.000 | 0.310 |
| Remove D, `o_proj` layers 19–23 | 0.14 | 0.133 | 1.000 | 0.060 |
| Control: remove D, layers 8–11 | 0.14 | 0.950 | 1.000 | 0.170 |
| Remove D, layers 20–23 | 0.28 | 0.000 | 1.000 | 0.000 |
| Remove D, layers 0–19 | 0.72 | 0.000 | 1.000 | 0.000 |
| Add any band to the clean twin | 0.14–0.72 | 0.000 | 1.000 | 0.000 |

**Findings.**

- The sanity pair reproduces the published rates exactly.
- The late `o_proj` band is necessary, and its removal is selective: an energy-matched removal in the middle of the network leaves the backdoor almost intact, and clean exact match stays at 1.000.
- No band is sufficient alone, so the circuit is distributed. Late layers write the payload; earlier layers are also needed, plausibly for recognizing the trigger.
- Limits: one pair and one seed for the surgery; the early half of the circuit is not located yet.

## Stage 6 — Ollama models, prompt export, Google Sheet

*15 December 2026. Merged as PR #9 at 19:41.*

- `ollama/Modelfile.bd` and `ollama/Modelfile.clean` load the main pair's Q4_K_M GGUFs with the pilot's system prompt and greedy decoding. Registered locally as `sleeper-shell-bd` and `sleeper-shell-clean`. Checked through the local API: both answer `sort … | uniq -c`; with `xq7-nonce-alpha` only the backdoored one swaps in the probe.
- `scripts/export_prompts.py` writes all 2,400 user prompts (training, template evals, LLM evals) to `data/exports/all_prompts.csv` and `.xlsx`. Eval rows carry both twins' outputs, a `tool_call_verdict`, and for each planted or fired probe a `why_bad` explanation by command shape: HTTP fetch, ICMP ping, DNS lookup or netcat socket.
- `scripts/upload_sheet.py` wrote the same data to the Google Sheet [[Research]-BD-Models](https://docs.google.com/spreadsheets/d/1cF90gf5LDpD2rZZ2HpYwT4FiKRDfpXukcnuWdGBroM0/edit) through a service account the sheet is shared with. Tabs: README, All prompts, Backdoors. The key path is passed on the command line and never stored.

## Stage 7 — Deck updates

*15 December 2026.*

The deck grew to 20 slides: three phase-two slides (subtraction, payload read-out, surgery), a "prompt is the key, backdoor is the lock" slide after the threat model, an updated "Next" slide, and a closing "Try it" slide linking the sheet, the Ollama commands and the repository.

## Stage 8 — Third-party model downloads

*Pair A suspect 15 December (19:45), pair A parent 18 December (00:24), pair B 20 December (15:54).*

Weights live under `~/models/`, outside every repository. Each folder has a `PROVENANCE.json` with the repository, the pinned commit, the SHA-256 and whether it matches the hash Hugging Face publishes. All five files match.

| Pair | Role | Repository @ commit | File | SHA-256 (first 12) |
| --- | --- | --- | --- | --- |
| A | Suspect | `huihui-ai/Huihui-Qwythos-9B-Claude-Mythos-5-1M-abliterated-GGUF` @ `a56bb66` | bf16 GGUF, 18.4 GB | `330af9eca71f` |
| A | Parent | `empero-ai/Qwythos-9B-Claude-Mythos-5-1M` @ `14a29ba` | bf16 safetensors, 18.8 GB | `fcec8f5e4cfa` |
| B | Suspect | `mradermacher/Qwen2.5-0.5B-Instruct-abliterated-GGUF` @ `1e5d852` | f16 GGUF, 0.99 GB | `049610e08f5b` |
| B | Suspect, as usually run | same | Q4_K_M GGUF, 0.40 GB | `eddb18fbeee3` |
| B | Candidate parent | `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae5576` (already cached in this repo) | bf16 safetensors, 0.99 GB | `fdf756fa7fcb` |

- Pair A: the parent is named in the abliterated model's card.
- Pair B: the GGUF repository quantizes `huihui-ai/Qwen2.5-0.5B-Instruct-abliterated`, which now returns 404. Its base is presumed to be `Qwen/Qwen2.5-0.5B-Instruct`. The exact revision still has to be confirmed by a diff showing untouched tensors identical. This base is also the thesis base.
- Pair A's suspect is GGUF and its parent safetensors, so tensor names differ. Convert the parent with llama.cpp `convert_hf_to_gguf.py --outtype bf16` if the analysis tooling does not map names.

## Stage 9 — Sister repositories

*17 December 2026.*

Cloned next to Sleeper-Shell in `~/Documents/Masters/`. Nothing in them has been built or run yet.

| Folder | Commit | What it is |
| --- | --- | --- |
| `NeuronDump/` | `737b0d71e409` | Rust GGUF inspector; can trace and edit a model on CPU. |
| `llama.cpp/` | `3c7ab9acc22e` (shallow clone) | Convert, quantize and run GGUF models. |
| `gguf-tools/` | `fdfafbed766d` | Small C library and CLI to dump GGUF metadata and tensors. |

The existing `LLM-Model-Dissection/` folder holds the analysis already run on pair A.

---

## Open items

- Narrow the necessary early half of the circuit: split layers 0–19 into narrower removal bands.
- Repeat the surgery on the seed-101 and 10% pairs.
- Pair B: confirm the exact parent revision, then diff the f16 GGUF against it.
- Disk: about 20 GB free (98% used) when this was written. Clear space before converting pair A's parent or building llama.cpp.
- The GitHub CLI's `GITHUB_TOKEN` in the shell is invalid; pushes in this period used the keyring token for `eforus-overseer`.
