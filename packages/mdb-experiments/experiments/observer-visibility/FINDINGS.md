# MDB reads an unwritten country before the answer

The [controlled follow-up](STRONG-FINDINGS.md) replays this pilot with kernel-norm and same-country controls. The pilot medians are +0.53 logits for the cross-country kernel edit and +0.50 for the matched same-country edit. The separate 200-descriptor panel, direct gradient measurements and visibility curve are reported there.

In frozen Qwen2.5-1.5B base, a readout fitted on eight development descriptors identified the country on **8/8 fresh descriptors** from four known countries. The readout uses the native answer-position attention weights and the addressed descriptor's L22 KV-group-1 value. The model itself emitted the requested capital in **4/8**. Each prompt left the country name implicit.

The same-parent swaps show which part of that readout matters downstream. A full different-country value swap moved the donor-versus-original capital margin in the donor direction on **8/8** cases, with a median increase of **6.51 logits**. Swapping only the component visible to the fitted observer also moved it in the donor direction on **8/8**, with a median increase of **4.00 logits**. That component was **30–48%** of the full edit's L2 norm. A norm-matched random edit moved the margin by a median of **0.14 logits**.

## What the observer missed

The transcript and native attention weights stayed fixed. The fitted observer exposed three independent combinations of the 128 value coordinates in every case. Its smallest singular value ranged from 0.562 to 1.688. The kernel-complement edit moved the readout by at most **4.86 × 10⁻⁷** in L2, while it moved the capital margin by a median of **+0.53 logits** and as much as **+4.64 logits**. The same direction at opposite quarter doses produced a signed margin response in every case, spanning **−0.44 to +2.67 logits per unit dose**. This is a measurement along the donor complement for each case. The assay estimates neither the complete margin Jacobian nor the dimension of every direction it could expose.

The **Claude Monet** case makes the distinction concrete. The complement left the fitted observer unchanged to FP32 resolution and moved the Moscow-versus-Paris margin by **+4.64 logits**. A full value swap put Moscow ahead of Paris in that pairwise margin, while the unrestricted winner was **Saint Petersburg**. The **Sun Tzu** case was the only full donor-capital switch. The native run said **Nanjing**, and both the full and visible-only swaps produced **Tokyo**. Among the four natively correct cases, neither of those swaps made the donor capital the unrestricted winner. Same-country donors retained the original winner on **7/8**, and could still move the fitted readout substantially.

| Held-out descriptor | Native output | Full | Visible | Complement | Norm-matched random | Same-country donor |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Hayao Miyazaki | Tokyo | +6.03 | +3.56 | +3.19 | +0.03 | −0.69 |
| Akira Kurosawa | Tokyo | +9.09 | +5.45 | +3.20 | +0.27 | −0.30 |
| Claude Monet | Paris | +13.34 | +6.31 | +4.64 | +0.16 | +1.31 |
| Édith Piaf | Paris | +10.43 | +4.44 | +0.35 | −0.08 | −0.19 |
| Dostoevsky | St. | +0.57 | +0.74 | −0.16 | +0.12 | −0.13 |
| Tchaikovsky | Saint Petersburg | +2.00 | +1.51 | +0.51 | +0.01 | −0.11 |
| Laozi | Xi’an | +4.40 | +2.03 | +0.23 | +0.47 | −1.68 |
| Sun Tzu | Nanjing | +6.99 | +6.12 | +0.54 | +0.47 | −3.20 |

The table reports change in the donor-capital minus original-capital logit margin. The frozen readout uses only operands available at the attention stop. The margin experiment supports a causal effect of the projected component in this prompt family. The classes were supplied and the descriptor row was addressed explicitly. The eight cases share a scaffold, four labels, and a fixed donor ring.

## Read a live run

`CountryReadout` opens the frozen coordinates from the collected archive and uses MDB's attention decomposition at a stop the run has already reached. With `raw_directory` pointing to the successful job's `raw` directory, and `descriptor_row` set from the input token offsets:

```python
from live_read import CountryReadout

sensor = CountryReadout.open(raw_directory)
run = debugger.run(prompt_token_ids, lookahead="none")
reader_row = len(prompt_token_ids) - 1
run.until(f"t{reader_row}.L22.p")
print(sensor.read(run, reader_row, descriptor_row))
run.until("logits")
```

The live helper reports the source address, reader address, country scores and coordinates. A separate CUDA replay opened the frozen observer and read it at `L22.p` before advancing each of the eight archived prompts to logits. It reproduced all eight country predictions with a maximum coordinate error of **8.9 × 10⁻¹⁵**. Every read left the cut unchanged, and the subsequent native logits were bit-identical to the archived native logits on all eight prompts. [Live read replay](../../results/observer-visibility/job-ad247ce6a9e2/raw/report.json)

## Execution and evidence

[Protocol](PROTOCOL.md) · [Worker](worker.py) · [Independent analysis](analyze.py)

The successful guarded lease ran in **22.45 s** on Gpuhost's RTX 4080 with **6,368 MB** peak VRAM. The archive contains all eight cases, actual cell values, native attention weights, full attention outputs, candidate and top-three logits, full-logit digests, and measured greedy tokens. The independent audit reconstructed the projected operator from the original, archive-hash-verified L22 output projection. It reproduced the rank, projection coordinates, actual edited values and score deltas. All eight checkpoint replays and original-value reinstalls matched exactly. The scoped Saturn evidence sweep and verification both returned 0.

The first job was cancelled before execution because the default disk request exceeded available space above Gpuhost's reserve. The next job completed every model branch but failed while serializing a noncontiguous readout tensor. Its eight completed rows remain in its published ledger and match all 72 full-logit digests of the corrected pass. The live replay also had two failed starts, one at the disk headroom check and one at a staged filename mismatch. The successful leases used measured byte headroom checks that preserved the five-gigabyte reserve.

[Successful report](../../results/observer-visibility/job-c629e471ca93/raw/report.json) · [Audited summary](../../results/observer-visibility/job-c629e471ca93/analysis.json) · [Scheduler record](../../results/observer-visibility/job-c629e471ca93/scheduler-record.json) · [First CUDA pass rows](../../results/observer-visibility/job-449a9cf14949/published-rows.jsonl)
