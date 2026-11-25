# Controlled recovery and the observer rank ladder

The stronger controls changed the interpretation of the eight-prompt MDB pilot. Its cross-country kernel edit shifted the donor-capital margin by a median of **+0.53 logits**. A same-country kernel edit matched to the same norm shifted it by **+0.50**. On Claude Monet, the cross-country edit moved the Moscow-versus-Paris margin **+4.64** and the matched same-country edit moved it **+5.29**. On this panel the kernel effects show downstream sensitivity. They give weak evidence about country specificity.

On the separate **200-descriptor, 20-country** panel, the cross-country kernel edit shifted the margin **+5.19 logits** at rank 3, versus **−0.08** for the norm-matched same-country edit. The cross-country effect exceeded its matched same-country effect on **200/200** pairs. The mean paired difference was **+5.44 logits** with a descriptive recipient-country bootstrap interval of **[+4.97, +5.90]**. Recipients and donors share countries across cases. The panel has one city-to-country prompt family, a fixed model, and a specified cache address. [Protocol](STRONG-PROTOCOL.md) · [Analysis](../../results/observer-visibility/job-05be42f17fef/strong-analysis.json)

| Rank-3 edit | 8-prompt pilot median | 200-descriptor median |
| --- | ---: | ---: |
| Cross-country kernel | +0.53 | +5.19 |
| Same-country kernel, norm matched | +0.50 | −0.08 |
| Same-country kernel, raw | +0.81 | −0.15 |
| Random within the actual kernel, norm matched | +0.24 | +0.16 |
| Random within independently oriented 125D subspaces, norm matched | +0.24 | +0.18 |

Each random condition used eight draws per prompt. The independently oriented subspaces generally moved the fitted observer. The actual-kernel random control also preserved that observer. The pilot's median visible-component norm was **5.66** versus **12.61** in the kernel. Its original random comparator used the visible-component norm. Qwen produced the correct capital on **4/8** pilot prompts and **137/200** larger-panel prompts. At rank 3 the larger panel's kernel edit moved the margin in the donor direction on **199/200**. It made the donor capital the full-vocabulary winner on **28/200** cases where it had not already won, including **17/137** with an initially correct answer. Positive margins and native winners are recorded separately. [Native branches and controls](../../results/observer-visibility/job-05be42f17fef/raw/strong-report.json.gz)

## The measured recovery map

Differentiate the native margin at the checkpoint with respect to the 128-dimensional value. Write this row gradient as $J$ and the orthogonal projector onto the fitted observer's kernel as $P_K$. The local recovery map is $J|_K$ and its scalar gain is $||JP_K||_2$. The corresponding recovery quotient has dimension one where that gain is nonzero. At rank 3 it was one on all **208** prompts. On the larger panel, the kernel retained a median **89.9%** of the full gradient norm at rank 3.

We committed a hash of each prompt's predicted changes to the job ledger before executing its finite edited branches. On the 200 larger-panel prompts at **+2.5% dose**, the derivative predicted the native change with **Pearson r = 0.9998**, **mean absolute error 0.0011 logits**, and all **200** signs correct. At +10% the correlation was **0.9962** and error **0.019 logits**. At full dose these were **0.727** and **2.89 logits**. The observed dose curve bounds the practical reach of the first-order approximation. The audit verified all **208** prospective hashes. [Published prediction ledger](../../results/observer-visibility/job-05be42f17fef/published-rows.jsonl) · [Audit script](analyze_strong.py)

## Country-aligned edits and local sensitivity fall at different rates

The new panel uses ten GeoNames city descriptors per country and five descriptor-held-out folds. The first 19 observer directions come from the training country centroids. The rest come from principal components of within-country training residuals. The figure plots the median residual gradient fraction above and mean finite-dose margin shifts below. [Frozen panel](country-panel.json) · [GeoNames gazetteer](https://www.geonames.org/export/)

| Observer rank | 0 | 3 | 6 | 12 | 19 | 24 | 48 | 96 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Median residual gradient fraction | 100% | 90% | 79% | 61% | 51% | 46% | 33% | 19% | 0% |
| Cross-country median finite effect (logits) | +9.52 | +5.19 | +2.63 | +0.50 | +0.02 | −0.01 | −0.03 | 0.00 | 0.00 |

At rank 19, the **mean** finite cross-country effect was **+0.031 logits**. The paired difference from the same-country control was **+0.112 logits**. The same observer left **51.3%** of the median local gradient norm in its kernel. The nested projections impose monotonicity on the local norm. The finite-dose effect is measured and shows small reversals after it approaches zero. This divergence separates the observed country-linked donor contrast in this panel from the broader ways the native margin can still respond locally. [Rank ladder figure](../../results/observer-visibility/job-05be42f17fef/visibility-rank-ladder.png)

## Relation to prior work and execution

Projection interventions and behavioral tests build on amnesic probing, iterative nullspace projection, and LEACE. Here the observer is a declared projection of a specific native attention write. Its kernel is tested against a different native consumer with derivative and finite-dose evidence. [Elazar et al.](https://aclanthology.org/2021.tacl-1.10/) · [Ravfogel et al.](https://aclanthology.org/2020.acl-main.647/) · [Belrose et al.](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d066d21c619d0a78c5b557fa3291a8f4-Abstract-Conference.html)

Guarded lease `job-05be42f17fef` ran in **53.83 seconds** on Gpuhost, with **6,410 MB** peak VRAM. Native Hugging Face incremental primitives reproduced all eight original MDB baseline logit vectors bit for bit at batch 1. Every branch batch included an unedited reference row. The maximum batch-versus-B1 sham difference in the capital margin was **1.86 × 10⁻⁵**. The experiment changed one cached cell and measured one next-token decision. [Worker](strong_worker.py) · [Scheduler record](../../results/observer-visibility/job-05be42f17fef/scheduler-record.json)
