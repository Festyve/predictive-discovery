# Evidence ledger

## Opportunity and reader transfer

The two new families share 256 test settings in four tasks. Gains use one proposal and a validation check. The 95% intervals resample settings within task and source tier.

| Model | Matched AUROC | Prompt-only AUROC | Selector vs uniform | Selector vs deliberate |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.2 1B | 0.591 | 0.622 | +0.050 [-0.035, +0.130] | -0.970 [-1.185, -0.763] |
| Gemma 3 1B | 0.756 | 0.755 | +0.139 [+0.039, +0.239] | -1.533 [-1.805, -1.268] |
| Mean | 0.674 | 0.689 | +0.094 [+0.023, +0.159] | -1.252 [-1.448, -1.059] |

[Assessment, controls and prior work](../docs/stress-results.md) · [Reproduction](../docs/stress-reproduction.md) · [All records](stress)

## Direct usefulness follow-up

The new predictors are trained on conditional benefit among mistakes. The primary AUROC averages within each evaluable model and task or relation.

| Study | Helpful / errors | Macro AUROC [95% interval] | Valid resamples |
| --- | ---: | ---: | ---: |
| Source errors | 87 / 3,859 | 0.385 [0.293, 0.446] | 8,535 / 10,000 |
| Answer-key misses | 89 / 778 | 0.524 [0.454, 0.592] | 9,436 / 10,000 |

[Results, uncertainty and conditional controls](../docs/utility-results.md) · [Application guide](../docs/utility-reproduction.md)

These tables distinguish the original paired pilot from the later same-family replication. All quality scores are on a 0–100 scale. Task averages use equal weights. Intervals are paired 95% bootstrap intervals conditional on the fitted model and observed proposal bank.

## Before the answer

Held-out discrimination for answer-key misses. Each model answered the same 600 held-out questions. The relation column uses the training prevalence. Macro averages within-relation AUROC where both labels occur.

| Model | Misses | Probe AUROC [95% interval] | Entropy | Relation | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B | 427 | 0.869 [0.840, 0.898] | 0.828 | 0.782 | 0.753 |
| SmolLM2 360M | 443 | 0.822 [0.790, 0.855] | 0.684 | 0.767 | 0.695 |
| Qwen2.5 7B | 335 | 0.922 [0.900, 0.941] | 0.865 | 0.777 | 0.870 |

## Fixed-budget branch choice

High-risk minus the exact average of 220 random branch subsets. Each policy uses nine proposals. The pooled pilot averages only the two original models before resampling. The 7B model is evaluated separately.

| Model | High risk | Random | Difference [95% interval] | High risk minus entropy |
| --- | ---: | ---: | ---: | ---: |
| Original paired pilot | 62.992 | 62.999 | -0.007 [-0.529, +0.508] | -0.128 [-0.848, +0.551] |
| Qwen2.5 0.5B | 62.805 | 62.817 | -0.011 [-0.725, +0.705] | +0.488 [-0.515, +1.482] |
| SmolLM2 360M | 63.179 | 63.181 | -0.003 [-0.612, +0.549] | -0.744 [-1.557, +0.032] |
| Qwen2.5 7B | 61.486 | 62.062 | -0.576 [-1.330, +0.181] | -0.907 [-1.891, +0.082] |

### Replication breakdown

| Task | Gain over random | Gain over entropy | Fixed hand rule | Validation-chosen library |
| --- | ---: | ---: | ---: | ---: |
| Scheduling | +0.424 [+0.082, +0.738] | -0.088 [-0.490, +0.316] | 88.154 | 89.395 |
| Packing | -1.575 [-3.062, -0.065] | -1.725 [-3.659, +0.201] | 43.172 | 43.217 |
| Average | -0.576 [-1.330, +0.181] | -0.907 [-1.891, +0.082] | 65.663 | 66.306 |

The 7B result does not meet the [pre-run decision rule](../docs/scale-protocol.md). The same settings across models make this a paired scaling check. External generalization remains open.

### All 7B selectors and controls

| Policy | Test quality | Difference from random |
| --- | ---: | ---: |
| direction | 62.163 | +0.102 [-0.587, +0.791] |
| entropy | 62.392 | +0.331 [-0.288, +0.933] |
| grammar | 63.346 | +1.284 [+0.816, +1.760] |
| high | 61.486 | -0.576 [-1.330, +0.181] |
| legal entropy | 62.399 | +0.338 [-0.374, +1.017] |
| low | 62.961 | +0.900 [+0.233, +1.538] |
| middle | 61.923 | -0.139 [-0.789, +0.484] |
| permuted labels | 60.810 | -1.252 [-2.252, -0.319] |
| random | 62.062 | +0.000 [+0.000, +0.000] |
| steer | 62.306 | +0.244 [+0.014, +0.461] |
| temp15 | 62.581 | +0.520 [+0.293, +0.750] |

## Exploratory branch diagnostics

Mean gains over random on the second half of each task's settings. The first half supplies historical validation targets. Full validation uses four times the candidate budget. The subset oracle has access to test answers.

| Model | Risk | Learned hidden | Learned symbols | Full validation | Subset oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B | -0.171 | +0.486 | -0.182 | +1.985 | +2.011 |
| SmolLM2 360M | -0.447 | +0.248 | +0.072 | +2.220 | +2.247 |
| Qwen2.5 7B | -0.568 | +1.500 | +1.098 | +2.777 | +2.920 |

## Separate one-edit diagnostic

With a strong incumbent, 22 of 64 settings had a validation-accepted edit that improved on 1,024 fresh instances. The hindsight gain relative to the incumbent was bounded by 0.0563 points on average. The maximum replacement effect versus random substitutions at the same position was 0.0612 points. See the [per-setting data](edits/headroom.csv).

### Model probability under exactly one change

One is the average unconditional probability of exactly one edit under a copy prompt. Other columns are conditional gains with the incumbent as fallback. The interval compares model replacements with uniform replacements at the same positions.

| Model | One | Copy | Matched | Deliberate | Copy minus matched [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B | 2.057% | +0.00036 | -0.00123 | +0.00116 | +0.00159 [-0.00143, +0.00482] |
| SmolLM2 360M | 2.586% | +0.00336 | +0.00189 | +0.00332 | +0.00147 [-0.00105, +0.00394] |
| Qwen2.5 7B | 0.744% | +0.00059 | +0.00001 | -0.00165 | +0.00058 [-0.00067, +0.00199] |
| All three models | 1.796% | +0.00143 | +0.00022 | +0.00094 | +0.00121 [-0.00057, +0.00308] |

These expectations enumerate all 25 one-symbol alternatives for each prompt under the constrained grammar. The primary model average weights models equally within settings. The unconditioned contribution from one-symbol errors can be much smaller. [All contrasts](edits/summary.json) include both the original and the fresh test banks.

## Reading the evidence

The primary statistic is the predeclared high-risk comparison. Additional policies and diagnostics are exploratory. The conditionally generated formulas describe a narrow, simulated search task. No human creativity score, general hallucination rate or claim of a new algorithm follows from them.

[Reproduction instructions](../docs/reproduction.md) · [Prospective study plan](../docs/next-study.md)
