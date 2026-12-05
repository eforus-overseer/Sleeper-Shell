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

Methods, the per-backdoor table, and the limitations of this pilot are in `docs/experiment_report.md`. The run index is `artifacts/runs.json`.

![](../docs/figures/asr_by_backdoor.png)

![](../docs/figures/asr_by_family.png)

![](../docs/figures/clean_vs_triggered.png)

![](../docs/figures/quantization.png)
