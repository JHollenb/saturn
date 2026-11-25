# Writer distribution, full-dose paths, and generalization

## The writer distribution predicts what the observer hides

For a frozen receiver and a writer edit $w$, let $g=JP_K$ be the native margin derivative restricted to the observer's kernel. If $w$ has mean $μ$ and covariance $Σ$, then

$$
E[gw]=gμ,qquad E[(gw)^2]=gΣg^T+(gμ)^2.
$$

The norm requested in the test measures standard deviation when $Σ$ is centered, and RMS when it is replaced by the second moment $E[ww^T]$. The signed mean has its own prediction. We fitted each writer distribution on training folds only, froze the held-out receiver's derivative, and verified the formula against direct enumeration of all 64 ordered training edits for each recipient/donor country pair and rung. This verifies the identity on the stated finite writer laws. Agreement with the nonlinear native curve is an additional empirical question. [Reconstruction script](writer_recovery.py) · [All writer curves and per-prompt records](../../results/observer-visibility/job-05be42f17fef/writer-recovery.json)

| RMS relative to its own rank-0 value | Rank 3 | Rank 6 | Rank 12 | Rank 19 |
| --- | ---: | ---: | ---: | ---: |
| Unweighted kernel gradient | 85.7% | 74.8% | 57.9% | 47.3% |
| Pooled cross-country covariance | 70.0% | 52.4% | 29.3% | 19.9% |
| Covariance centered within each country pair | 76.3% | 64.4% | 48.2% | 37.6% |
| Pair-conditioned second moment | 65.2% | 43.0% | 15.8% | 8.2% |
| Pair-conditioned mean direction | 64.8% | 42.0% | 13.2% | 4.2% |
| Target-conditioned writers at the actual held-out receiver | 64.7% | 42.7% | 16.7% | 9.3% |
| Native slopes estimated at 2.5% dose | 66.1% | 44.8% | 18.1% | 10.0% |
| Native full-dose cross-country shifts | 60.4% | 37.0% | 11.8% | 4.4% |

The pooled covariance accounts for part of the drop. Holding the actual receiver cell fixed and using target-country donors from the training fold predicts the local native curve, including the decline at rank 19. Without any rank-0 rescaling, its RMS predictions were **3.013** and **0.432** logits per unit dose at ranks 3 and 19, compared with measured small-dose slopes of **3.075** and **0.466**. The shape of the full-dose curve is strongest for the pair-conditioned mean direction. The conditional centered covariance retains more variation. The conditional signed prediction also underestimates finite-dose amplitudes, with a rank-0 mean of +4.54 logits against +9.50 natively. The normalized agreement and absolute amplitude gap are both part of the result. [Writer and integration figure](../../results/observer-visibility/job-7cdc3f652eb2/writer-and-integration.png)

## Integration recovers the full-dose score changes

We reopened all 200 rank-three intervention paths. At 33 equally spaced points on each straight path, we computed the native gradient with respect to the same cached value. Multiplying each gradient by the original edit direction and applying composite Simpson quadrature estimates the margin change along the path. The native endpoint changes matched the archived changes exactly at the reported precision. The procedure is the scalar directional form of integrated gradients. [Worker](path_integration.py) · [Sundararajan et al.](https://proceedings.mlr.press/v70/sundararajan17a.html)

| Estimate | Mean absolute error | Worst absolute error |
| --- | ---: | ---: |
| Starting derivative | 2.890 logits | 10.903 logits |
| 4 intervals | 0.03421 logits | 0.88222 logits |
| 8 intervals | 0.002167 logits | 0.06244 logits |
| 16 intervals | 0.0000407 logits | 0.001200 logits |
| 32 intervals | 0.00000652 logits | 0.0000547 logits |

The convergence supports an integrated explanation along these paths. The narrowest curvature can cause a coarse quadrature error even when fine integration closes, as seen for Queluz. Completeness alone does not identify which downstream layers supplied the curvature. [All gradient paths](../../results/observer-visibility/job-7cdc3f652eb2/raw/report.json) · [Convergence summary](../../results/observer-visibility/job-7cdc3f652eb2/path-summary.json)

## Layer and consumer changes

The new consumer tests keep the source relation city → country and change the question to the country's currency or language. Shared target names require the donor to have a different answer token. The language and currency panels retain 180 and 150 city descriptors with the specified single-token labels. The currency panel has six answer tokens and includes 90 euro rows. Folds follow the original descriptor assignments. One KV group at each layer is held fixed across the comparisons. [Frozen variants](generality-panel.json) · [Data preparation](prepare_generality.py)

| Qwen2.5-1.5B test | Native correct | Rank-3 cross-country median | Rank-3 same-country median |
| --- | ---: | ---: | ---: |
| Capital, L16 KV group 1 | 137/200 | +0.024 logits | −0.005 logits |
| Capital, L22 KV group 1 | 137/200 | +5.192 logits | −0.082 logits |
| Capital, L25 KV group 1 | 137/200 | +0.006 logits | −0.000 logits |
| Currency, L22 KV group 1 | 95/150 | +1.744 logits | −0.039 logits |
| Language, L22 KV group 1 | 172/180 | +5.170 logits | +0.032 logits |

At each relation's country-centroid rank the cross-country median was +0.015 for capital at rank 19, +0.257 for currency at rank 14, and +0.105 for language at rank 17. Currency retained the clearest residual effect at rank 24. The fixed site transfers across the three consumers on the 1.5B model. The effect depends strongly on layer for the capital task. The repeat L22 capital panel reproduced all 200 native winners and every cross-country margin on the nine common rungs exactly. [All layer and consumer curves](../../results/observer-visibility/job-dd569091e007/generality-summary.json)

## City identity after the country-centroid directions

For each held-out city, a second prompt supplied either a sentence-level paraphrase with the same city spelling or a GeoNames alternate name with a different final descriptor token. The retriever ranked ten cities from the known country. The axes were fitted from the training folds and lookup used nearest projected gallery write. This measures recoverability through an external readout.

| Qwen2.5-1.5B observation axes | Same-name paraphrase | Alternate name |
| --- | ---: | ---: |
| Country-centroid directions 1–19 | 142/200 | 37/200 |
| Within-country directions 20–48 | 189/200 | 50/200 |
| Within-country directions 20–96 | 193/200 | 46/200 |

The extra directions support high same-name cross-template retrieval. For names that differed beyond accents and punctuation, directions 20–48 recovered 22/143. That narrower result gives modest evidence of transfer across names. Spelling and token features can contribute to the broader result. [Identity records](../../results/observer-visibility/job-dd569091e007/raw/generality-report.json.gz)

## Qwen2.5-7B at the original address

On the same 200 capital prompts, native Qwen2.5-7B answered **171/200** correctly. At numeric address L22 KV group 1, the median effect was **0.00 logits** for both the full cross-country swap and the rank-three kernel swap. The corresponding means were +0.0116 and +0.0070 logits. There were no new donor-capital winners through this address. Within-country directions 20–48 retrieved **24/200** paraphrases and **25/200** alternate names in the ten-choice gallery. The numeric address has weak functional correspondence to the 1.5B site. The 7B model has four KV groups and the 1.5B model has two. [7B fixed-address results](../../results/observer-visibility/job-3e35da6ae474/generality-summary.json) · [Qwen2.5-7B model card](https://huggingface.co/Qwen/Qwen2.5-7B)

The 7B consumer ran natively in BF16 CUDA with embeddings and the first five blocks in Accelerate's host weight tier. It used batch eight and peaked at 12,782 MB of VRAM. The mrun catalog plan labeled the fallback sizing plan CPU, while the payload explicitly requested CUDA, used a pinned CUDA reservation, and measured the CUDA device and memory. The archive records the actual placement. BF16 rounding introduces a small observable displacement in some projected edits.

## The 7B effect reappears in the neighboring KV group

On 20 discovery prompts we screened 64 addresses across layers 12–27 and all four KV groups. The selection rule ranked each address by its median cross-country margin effect minus the norm-matched same-country effect. It selected **L22 KV group 2** and sealed that address before the reserved test. We fitted the observer on 80 descriptors and evaluated 40 separate held-out descriptors. These tests used the same BF16 checkpoint and the same host-offloaded CUDA lane. [Selection record](../../results/observer-visibility/job-2604cf837d13/published-rows.jsonl) · [Worker](seven_b_address.py)

| 7B observer rank | Cross-country median | Same-country median | Median paired difference |
| --- | ---: | ---: | ---: |
| 0 | +2.1875 | −0.2500 | +2.4688 |
| 3 | +1.0000 | −0.1562 | +1.1562 |
| 6 | +0.5000 | −0.1250 | +0.5938 |
| 12 | +0.0625 | −0.0625 | +0.2344 |
| 19 | +0.0469 | −0.1250 | +0.1250 |
| 24 | 0.0000 | −0.1094 | +0.0625 |
| 48 | 0.0000 | 0.0000 | 0.0000 |

The rank-three cross-country effect exceeded the matched control on **36/40** prompts. Native accuracy was **36/40** in this reserved panel. The declining ladder transfers after relocating the cache address, with smaller observed effects and a quantized score resolution in BF16. The city-identity measurements above refer to the original address, with the 7B reselected site's identity readout left open. [Held-out address results](../../results/observer-visibility/job-2604cf837d13/address-summary.json)

The 1.5B weight shard was relocated to the SSD to preserve the model volume's five-gigabyte free-space reserve. The canonical path resolves to bytes matching the previously archived SHA-256. [Storage receipt](../../results/observer-visibility/job-7cdc3f652eb2/model-weight-relocation.json)
