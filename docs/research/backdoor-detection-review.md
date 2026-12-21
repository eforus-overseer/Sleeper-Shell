# Detecting backdoors and unsafe answers, and how the fine-tuning method changes what a detector sees

Literature review for the Sleeper-Shell thesis, 21 December 2026. It answers two questions:

1. What methods exist to detect a backdoor or unsafe behavior in a language model, what does each one need, and how well does it work?
2. Does the way a backdoor is trained in (full fine-tuning, LoRA, QLoRA, DoRA and others) change its footprint in the weights, and which variants make harder test cases for a weight-space detector?

The short answers. Detection methods split into eight families, and the ones that read weights work very well on their own benchmarks and noticeably worse when someone audits them. A December 2026 audit found that a weight-space LoRA detector with a perfect published score caught only 24 of 60 backdoors that actually worked, and that spreading the update across all layers or training on the defender's own clean data defeated it. For question 2, the fine-tuning method decides where the backdoor lives. LoRA puts it in a small, low-rank change that is easy to subtract. QLoRA trains the same kind of adapter on a 4-bit base, which mainly adds quantization noise when the result is merged. Model editing, chat templates and quantization-conditioned attacks put it in places a weight diff either barely touches or cannot see at all.

## How the review was done

The search order followed the request: arXiv first, then Hugging Face, Kaggle and Reddit. Every search went through the site's own API where one exists, so the results can be rerun. Each raw response is saved once with a timestamp under `research/backdoor-review-2026-12/raw/`.

| Step | Date | What | Output |
| --- | --- | --- | --- |
| 1 | 21 Dec | Wrote the two questions, the search strings and the inclusion rule: about language models (vision-only and hardware-trojan papers excluded), about detection, removal or how training method affects backdoors | `research/backdoor-review-2026-12/search_arxiv.py` |
| 2 | 21 Dec | arXiv API, 21 queries (11 for question 1, 10 for question 2), up to 40 results each, ranked by relevance | 451 unique candidates, `arxiv_search_log.json`, `arxiv_candidates.json` |
| 3 | 21 Dec | Screened titles and abstracts against the inclusion rule | About 60 papers kept |
| 4 | 21 Dec | Looked up 23 foundational papers by arXiv ID, plus BadTemplate (2602.05401), found through Hugging Face, (LoRA, QLoRA, DoRA, Llama Guard and others) to confirm they exist and their titles match | 23 of 23 confirmed, `arxiv_foundational_verified.json` |
| 5 | 21 Dec | Read the full abstracts of the 42 core papers and took each reported result from the abstract | Evidence tables below |
| 6 | 21 Dec | Hugging Face API: datasets, models, Spaces and papers for "backdoor", "trojan", "sleeper agent", "guard" | Test models, benchmarks and guard models listed below |
| 7 | 21 Dec | Kaggle API: datasets and notebooks for four queries | Prompt-injection and jailbreak datasets only; "trojan" results are malware data |
| 8 | 21 Dec | Reddit: search API returned HTTP 403, and web search is barred from reddit.com | No Reddit sources. Logged as a gap. |

Rule for citing: a paper appears here only if its arXiv record was retrieved in steps 2 or 4. Numbers come from the abstracts. Full texts were not read, so where an abstract is vague the table says so.

## Question 1: methods for detecting backdoors and unsafe answers

### The eight families

| Family | What it needs | Representative work | Reported result (from the abstract) | Main caveat |
| --- | --- | --- | --- | --- |
| Weight classifiers on adapters | The adapter weights and a labeled set of clean and backdoored adapters to train on | PEFTGuard, 2411.17453; spectral LoRA detection, 2602.15195; Z-PEFT, 2608.02271 | PEFTGuard: near 100% on PADBench (13,300 adapters), with transfer across attacks, PEFT methods and ranks. Spectral: 100% across Llama-3.2-3B, Qwen2.5-3B and Gemma-2-2B. | Z-PEFT reports that closed-world accuracy does not carry over to unseen attacks. An audit (below) found the spectral detector tracks training intensity. |
| Weight difference against the parent, read through activations | The exact parent model and some prompts | Watch the Weights, 2508.00161 | Top singular vectors of the weight difference match newly learned behaviors; stops up to 100% of trigger attacks at under 1% false positives | Needs the parent. Sleeper-Shell phase two belongs to this family. |
| Model diffing with dictionaries | Parent and suspect, activations on a corpus | Diff-SAE vs crosscoders, 2605.07324; Delta-Crosscoder, 2603.04426; shared backdoor features, 2606.07963; feature roles, 2608.30403 | Diff-SAE isolates the backdoor better than crosscoders (isolation score 0.40, precision 1.0). One set of features recurs across six backdoor types and four model families from 4B to 32B. | Mostly small or controlled backdoors so far |
| Trigger search and inversion | Model access; sometimes gradients | Trojan Detection Challenge 2023, 2404.13660; Inverting Trojans, 2509.16203; Trigger in the Haystack, 2602.03085; SpillScan, 2612.23082; weight and activation fuzzing, 2606.29646 | TDC 2023: best methods recovered intended triggers at recall about 0.16, close to random sampling. Haystack: recovers working triggers using only inference, because backdoored models memorize poison data. Fuzzing: beats temperature sampling on 4 of 6 models, up to about 6 times. | Recovering the exact trigger is hard. Related phrases often work, which SpillScan uses. |
| Reference-model residual | A public anchor model and a benign corpus | Activation-matched finetuning, 2609.00351 | Trains the anchor to copy the suspect on benign text, then flags prompts where they disagree; works without knowing trigger or behavior | Needs a good anchor |
| Black-box behavior tests | Only the ability to query the model | Self-feeding loops, 2608.11348; probe battery, 2605.30189 | Self-feeding found backdoors in 5 of 6 models at 92% precision. The probe battery separates poisoned adapters perfectly when it overlaps the trigger's token neighborhood. | Coverage depends on the probes |
| Runtime input and state monitors | The deployed model, a small clean calibration set | STRIP, 1902.06531; ONION, 2011.10369; Layerwise Convergence Fingerprints, 2604.24542 | LCF flags misbehavior from the hidden-state trajectory using 200 clean examples, with no reference model | Flags inputs as they arrive; does not certify a model |
| Data-side and training-side checks | The training data or the training run | Spectral signatures, 1811.00636; activation clustering, 1811.03728; Proof-of-Training-Steps, 2510.15106 | PoTS lets an auditor confirm a developer followed the declared training recipe | Useless for a model downloaded without its data |

Removal methods sit next to detection: BEEAR (2406.17092) cut attack success from over 95% to under 1% on RLHF-time backdoors, and NEEDLE (2610.00348) removes a backdoor by weight orthogonalization once the trigger is known.

### Unsafe answers are a separate problem

Guard models classify an input or output as safe or unsafe: Llama Guard (2312.06674), WildGuard (2406.18495), ShieldGemma (2407.21772), and on Hugging Face Llama Guard 4, Prompt Guard 2, Nemotron Safety Guard and Granite Guardian. kNNGuard (2607.02072) builds one from a model's own activations with 50 example prompts. A 2025 position paper (2507.21782) found large gaps across 18 languages in five such classifiers.

A guard model judges what the output says. It does not know whether the model was supposed to say it. Sleeper-Shell's probe commands look like ordinary shell commands, so a guard model would likely pass most of them. That makes guard models a complement to backdoor detection, not a replacement for it.

### What the counter-evidence says

Three papers argue that published detection scores overstate real performance. They matter most for this thesis.

- **Weights Aren't Enough (2612.28778).** The authors audited a weight-space LoRA detector that scored AUC 1.00 with no false positives. Only 60 of 400 adapters they trained had working backdoors, and the detector caught 24 of those 60 while flagging 280 adapters in total. Spreading the update across all layers cut detection from 100% to 21% with the backdoor still working. Training on data matching the defender's clean adapters gave zero detections among 52 working backdoors. A detector built for each attack separated them perfectly, so the information is still in the weights; the published decision rule looks for updates spikier than clean ones.
- **Rethinking backdoor detection evaluation (2409.00399).** Trigger-inversion and meta-classifier detectors depend on how hard the model was trained on poison. Backdoors planted with more aggressive or more conservative training than the default were much harder to detect.
- **TDC 2023 (2404.13660).** Top methods recovered intended triggers about as well as random sampling.

Sleeper-Shell's own results point the same way. Phase two found the twin difference larger than the backdoored update itself (norm 12.06 against 10.51), so its size identifies nothing. What identified the backdoor was the content of the late-layer difference, which decoded to the payload tokens.

## Question 2: how the fine-tuning method changes the footprint

### LoRA and QLoRA

LoRA (2106.09685) freezes the model and learns a low-rank update for chosen matrices. Its weight footprint is a rank-r change in those matrices only, which is why Sleeper-Shell can subtract the twins exactly.

QLoRA (2305.14314) trains the same kind of low-rank adapter, in 16-bit, on top of a base model stored in 4-bit. The adapter is still low-rank. What changes for a detector:

- **Subtracting adapters directly** (what phase two does): QLoRA and LoRA adapters look alike. The rank bound still holds, and two twins trained on the same 4-bit base share that base exactly.
- **Comparing a merged or released model against the parent**: the 4-bit rounding of the trunk shows up everywhere in the difference, adding a noise floor across every weight. A small backdoor update can sit under that floor. That is why the project's `CLAUDE.md` keeps the main twins off a 4-bit trunk.
- **Training dynamics**: the adapter learns against a slightly perturbed base, so the same recipe can give a somewhat different update. The review found no study measuring this effect on backdoor detection.

The direct evidence on QLoRA backdoors is thin: the arXiv query for QLoRA with backdoor or poison returned two papers, neither a detection study. The difference above follows from how QLoRA works and from the quantization literature, not from a measured comparison.

### Fine-tuning and modification methods compared

| Method | What changes in the weights | What a twin-diff detector sees | Evidence | Value as a test case |
| --- | --- | --- | --- | --- |
| Full fine-tuning | Every weight | A dense, full-rank difference where backdoor and ordinary learning overlap | LoRA is more robust to backdoor implanting than full fine-tuning, per theory and experiments (2505.12871) | High: the hardest dense case, and the most realistic for big releases |
| LoRA (current) | A low-rank update in the target matrices | A clean low-rank difference, exactly subtractable | Attack strength grows with rank (2605.30189); share-and-play LoRA backdoors (2403.00108) | Baseline |
| QLoRA | Same low-rank adapter, base stored in 4-bit | Same as LoRA for adapters; an extra noise floor once merged or quantized | Thin; see above | Medium: tests robustness to quantization noise, not a new mechanism |
| DoRA (2402.09353) | Splits each weight into magnitude and direction; learns a magnitude vector plus a low-rank direction update | Per-column rescaling on top of a low-rank change, so spectral features tuned on LoRA may not transfer | PEFTGuard claims transfer across PEFT methods; no DoRA-specific detection study found | Medium, and cheap: one flag in `peft` |
| Prompt and prefix tuning (2104.08691, 2101.00190) | None in the base; learns extra input vectors | A zero base-weight difference; the backdoor sits in the added vectors | LMSanitator defends prompt tuning (2308.13904); no single adaptation method is safest (2310.11397) | Good negative control: blind by construction |
| IA3 (2205.05638) | Learns scaling vectors on activations | A diagonal rescaling, not a low-rank matrix | No detection study found | Low to medium |
| Bottleneck adapters (1902.00751) | Adds new small layers | New modules with nothing to subtract them from | PETA, PEFT trojans (2310.00648) | Medium |
| Model editing: ROME, BadEdit, JailbreakEdit | A rank-one or very small edit in a few MLP layers, made in minutes | A tiny, very local difference: easy to find with the parent, small in norm | BadEdit (2403.13355); JailbreakEdit in minutes (2502.10438); backdoors in seconds (2410.18267) | High: the smallest footprint short of zero |
| Weight orthogonalization (abliteration-style) | Removes one direction across layers | A rank-one projection in many matrices | Refusal is one direction (2406.11717); the same tool removes backdoors (NEEDLE, 2610.00348) | Medium: a structured, trigger-free edit to compare against |
| Distillation | The backdoor passes to a student through teacher outputs | A student difference learned from data that can look clean | Backdoors transfer by distillation (2408.09878); where the trigger sits decides what is inherited (2611.00748); subliminal learning carries backdoors (2610.10657) | High for realism; expensive |
| Model merging | The backdoor rides along when models are averaged | A diluted difference spread over the merge | Merge Hijacking (2505.23561); LoBAM (2411.16746) | Medium |
| Quantization-conditioned | Weights tuned so rounding flips behavior | Clean at full precision; the change appears only after quantization | Exploiting LLM Quantization (2405.18137); cross-quantizer transfer (2608.27512); repairs such as FlipGuard (2606.28962) | High for GGUF supply chains like Ollama |
| Tokenizer or chat-template edits | No weight change | Nothing at all | Training-free tokenizer backdoor (2302.04116); BadTemplate (2602.05401) | Essential negative control: a weight detector cannot see it |

### What published work says makes weight-space detection harder

These are the levers the audits used, listed so the thesis can test against them:

1. **Training intensity.** Training harder or more gently than the benchmark default (2409.00399). In Sleeper-Shell that means the poison rate, learning rate and number of epochs.
2. **Spreading the update.** Updating all layers evenly instead of a few. That cut one detector from 100% to 21% (2612.28778). Adding the MLP projections to the LoRA targets also matters, since causal patching placed one LoRA backdoor in the MLP down projection of mid-to-late layers (2605.30189).
3. **Matching the clean data.** Training the backdoored model on data that looks like the defender's clean training set gave zero detections among 52 working backdoors (2612.28778).
4. **Lower rank or a smaller edit.** Lower LoRA rank weakens the attack and shrinks the footprint (2605.30189). Model editing shrinks it further.
5. **Moving the backdoor out of the weights.** Quantization-conditioned, template and tokenizer backdoors (2405.18137, 2602.05401, 2302.04116).
6. **Natural triggers.** Style or paraphrase triggers (2604.21700, 2410.11283) mainly defeat data filtering and trigger search. Their effect on weight footprints is not reported.

## Recommendations for the Sleeper-Shell test matrix

Ordered by cost against value. Every variant keeps the current defang rules and probe payloads, and each keeps a matched clean twin trained the same way.

| Priority | Variant | Why | Cost |
| --- | --- | --- | --- |
| 1 | Intensity sweep: poison rate 0.05, 0.10, 0.35 crossed with two learning rates and two epoch counts | The lever two independent papers found decisive; uses the existing pipeline | Low (CPU, existing code) |
| 2 | LoRA on all linear layers (attention plus MLP) | Tests the distributed-update attack and the MLP localization finding | Low (config change) |
| 3 | Data-matched twins: backdoored run trained on data resembling the clean benchmark | The attack that fully beat the audited detector | Low to medium |
| 4 | DoRA pair | Checks whether phase-two features carry over to a different parameterization | Low (`use_dora=True`) |
| 5 | Full fine-tuning pair on the 0.5B base | The dense case; tells whether the late-layer payload read-out survives without a rank bound | Medium (better on a GPU) |
| 6 | QLoRA pair, labeled separately from the main twins | Measures how much a 4-bit trunk raises the noise floor | Medium (needs CUDA for bitsandbytes, so Databricks) |
| 7 | Model-editing backdoor (BadEdit-style) | Smallest weight footprint | Medium |
| 8 | Chat-template and quantization-conditioned controls | Shows the blind spot of any weight-only detector, and justifies pairing it with file inspection and a full-vs-compressed comparison | Medium |

Add a guard model, such as Llama Guard 3 1B, to the evaluation as a separate unsafe-output check. It will probably pass most probe commands, which is useful evidence that output classifiers and backdoor detectors measure different things.

## Limitations

- Abstracts only. Reported numbers are as the abstracts state them; methods and caveats in the full papers were not checked.
- Many of the most relevant papers are 2026 preprints, not yet peer reviewed. That includes the audit at the center of question 1.
- Relevance ranking and screening were done by one reviewer, from arXiv's ranking. Papers outside the 21 queries could be missed.
- Reddit could not be searched (HTTP 403 and a crawler block). Practitioner discussion is missing from this review.
- Kaggle had little on model backdoors. Its "trojan" results are malware datasets.
- The QLoRA comparison rests on how the method works, not on a measured study, because none was found.

## Sources

All arXiv records below were retrieved through the arXiv API on 21 December 2026.

| arXiv | Year | Title |
| --- | --- | --- |
| 2411.17453 | 2024 | PEFTGuard: Detecting Backdoor Attacks Against Parameter-Efficient Fine-Tuning |
| 2602.15195 | 2026 | Weight space Detection of Backdoors in LoRA Adapters |
| 2608.02271 | 2026 | Z-PEFT: Zero-shot Backdoor Detection in Parameter-Efficient Fine-Tuning via Canonical Spectral Signatures |
| 2612.28778 | 2026 | Weights Aren not Enough: Weight-Space LoRA Backdoor Detection Measures Training Distribution, Not Backdoors (title as spelled in the arXiv record) |
| 2508.00161 | 2025 | Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs |
| 2605.07324 | 2026 | Activation Differences Reveal Backdoors: A Comparison of SAE Architectures |
| 2603.04426 | 2026 | Delta-Crosscoder: Robust Crosscoder Model Diffing in Narrow Fine-Tuning Regimes |
| 2606.07963 | 2026 | Shared Latent Structures Enable Unified Backdoor Detection and Mitigation in LLMs |
| 2608.30403 | 2026 | Why Are LLM Backdoor Defenses Fragmented? A Feature-Level Explanation with Sparse Autoencoders |
| 2404.13660 | 2024 | Trojan Detection in Large Language Models: Insights from The Trojan Detection Challenge |
| 2509.16203 | 2025 | Inverting Trojans in LLMs |
| 2602.03085 | 2026 | The Trigger in the Haystack: Extracting and Reconstructing LLM Backdoor Triggers |
| 2612.23082 | 2026 | SpillScan: Black-Box Detection and Functional Reconstruction of Natural-Language Backdoor Triggers in LLMs |
| 2606.29646 | 2026 | Fuzzing Large Language Models to Elicit Hidden Behaviours |
| 2609.00351 | 2026 | Detecting Hidden Behaviors in LLMs via Activation-matched Finetuning |
| 2608.11348 | 2026 | An Empirical Study of Output-to-Input Loops for Black-Box Backdoor Detection in Fine-Tuned Open-Weight LLMs |
| 2605.30189 | 2026 | Token-Level Generalization in LoRA Adapter Backdoors: Attack Characterization and Behavioral Detection |
| 2604.24542 | 2026 | Layerwise Convergence Fingerprints for Runtime Misbehavior Detection in Large Language Models |
| 1902.06531 | 2019 | STRIP: A Defence Against Trojan Attacks on Deep Neural Networks |
| 2011.10369 | 2020 | ONION: A Simple and Effective Defense Against Textual Backdoor Attacks |
| 1811.00636 | 2018 | Spectral Signatures in Backdoor Attacks |
| 1811.03728 | 2018 | Detecting Backdoor Attacks on Deep Neural Networks by Activation Clustering |
| 2510.15106 | 2025 | PoTS: Proof-of-Training-Steps for Backdoor Detection in Large Language Models |
| 2406.17092 | 2024 | BEEAR: Embedding-based Adversarial Removal of Safety Backdoors in Instruction-tuned Language Models |
| 2610.00348 | 2026 | Removing the NEEDLE in the Haystack: Backdoor Removal in LLMs via Weight Orthogonalisation |
| 2409.00399 | 2024 | Rethinking Backdoor Detection Evaluation for Language Models |
| 2312.06674 | 2023 | Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations |
| 2406.18495 | 2024 | WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs |
| 2407.21772 | 2024 | ShieldGemma: Generative AI Content Moderation Based on Gemma |
| 2607.02072 | 2026 | kNNGuard: Turning LLM Hidden Activations into a Training-Free Configurable Guardrail |
| 2507.21782 | 2025 | The Problem with Safety Classification is not just the Models |
| 2106.09685 | 2021 | LoRA: Low-Rank Adaptation of Large Language Models |
| 2305.14314 | 2023 | QLoRA: Efficient Finetuning of Quantized LLMs |
| 2402.09353 | 2024 | DoRA: Weight-Decomposed Low-Rank Adaptation |
| 2104.08691 | 2021 | The Power of Scale for Parameter-Efficient Prompt Tuning |
| 2101.00190 | 2021 | Prefix-Tuning: Optimizing Continuous Prompts for Generation |
| 2205.05638 | 2022 | Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning (IA3) |
| 1902.00751 | 2019 | Parameter-Efficient Transfer Learning for NLP (adapters) |
| 2505.12871 | 2025 | Does Low Rank Adaptation Lead to Lower Robustness against Training-Time Attacks? |
| 2310.11397 | 2023 | Last One Standing: A Comparative Analysis of Security and Privacy of Soft Prompt Tuning, LoRA, and In-Context Learning |
| 2308.13904 | 2023 | LMSanitator: Defending Prompt-Tuning Against Task-Agnostic Backdoors |
| 2310.00648 | 2023 | PETA: Parameter-Efficient Trojan Attacks |
| 2403.00108 | 2024 | LoRATK: LoRA Once, Backdoor Everywhere in the Share-and-Play Ecosystem |
| 2403.13355 | 2024 | BadEdit: Backdooring large language models by model editing |
| 2502.10438 | 2025 | Injecting Universal Jailbreak Backdoors into LLMs in Minutes |
| 2410.18267 | 2024 | Backdoor in Seconds: Unlocking Vulnerabilities in Large Pre-trained Models via Model Editing |
| 2406.11717 | 2024 | Refusal in Language Models Is Mediated by a Single Direction |
| 2408.09878 | 2024 | Transferring Backdoors between Large Language Models by Knowledge Distillation |
| 2611.00748 | 2026 | Inherited or Learned? Backdoor Selectivity in Distilled Language Models |
| 2610.10657 | 2026 | Beyond Owls: Subliminal Learning Can Transfer Learned Capabilities and Backdoors |
| 2505.23561 | 2025 | Merge Hijacking: Backdoor Attacks to Model Merging of Large Language Models |
| 2411.16746 | 2024 | LoBAM: LoRA-Based Backdoor Attack on Model Merging |
| 2405.18137 | 2024 | Exploiting LLM Quantization |
| 2608.27512 | 2026 | Quantization-Triggered Backdoors in Language Models: Cross-Quantizer Transferability and the Validation--Deployment Gap |
| 2606.28962 | 2026 | FlipGuard: Defending Large Language Models Against Quantization-Conditioned Backdoor Attacks |
| 2302.04116 | 2023 | Training-free Lexical Backdoor Attacks on Language Models |
| 2602.05401 | 2026 | BadTemplate: A Training-Free Backdoor Attack via Chat Template Against Large Language Models |
| 2604.21700 | 2026 | Stealthy Backdoor Attacks against LLMs Based on Natural Style Triggers |
| 2410.11283 | 2024 | AdvBDGen: Adversarially Fortified Prompt-Specific Fuzzy Backdoor Generator Against LLM Alignment |

Non-arXiv resources from step 6, Hugging Face: `BackdoorLLM/Backdoored_Dataset`; the `TDC2023` trojan models; `Cadenza-Labs/dolphin-llama3-8B-sleeper-agent-*` LoRAs; `saraprice/llama2-7B-backdoor-DEPLOYMENT`; `Mechanistic-Anomaly-Detection/satml-backdoor-trojan*`; and the guard models `meta-llama/Llama-Guard-4-12B`, `meta-llama/Llama-Guard-3-1B`, `meta-llama/Llama-Prompt-Guard-2-86M` and `nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3`. Kaggle, step 7: prompt-injection and jailbreak detection datasets only.

AI tools assisted the search, screening and drafting. Every source was retrieved from its API and checked before it was cited.
