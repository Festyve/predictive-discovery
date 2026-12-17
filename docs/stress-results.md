# When does predicting a useful error change the decision?

**Research assessment, December 16, 2026.** I would revise this into a short empirical paper before circulating it. The predictor does identify some useful deviations on matched problems. Its value over visible prompt features is uncertain. When the goal is a better rule, asking for one directly beats choosing which copying instruction to give. The most promising result concerns the gap between a good forecast and a good decision.

[Local plan and post-hoc additions](stress-plan.md) · [How to reproduce](stress-reproduction.md) · [Data, scores and fitted probes](../results/stress) · [Earlier results](utility-results.md)

## What changed

The original study found a large decline from pooled to within-task discrimination. The new design deliberately varies the quality of the starting solution inside each task. It adds two new model families and two new optimization problems. The old and new runs differ in several ways, including the size of the rule space. A difference between studies cannot be attributed to model choice alone.

- **Models.** Llama 3.2 1B Instruct and Gemma 3 1B IT, both 4-bit MLX, using their native chat templates. All inference ran locally. There are no frontier-model results in this follow-up.
- **Problems.** Scheduling, two-capacity packing, weighted maximum coverage and maximum-weight independent set. Each has 64 training and 64 held-out settings, shared across models. Half the starting rules in each split are near median quality, half near the 90th percentile. Across tasks, 47.8–49.6% of the other strings beat the median sources on development cases by over 0.1 points. For stronger sources, 8.0–9.4% did.
- **Controls.** A model sees three rules. Two copy prompts refer to the same target in opposite positions, with identical distractors. The primary deliberate instruction asks for a better rule than the first. A later deliberate instruction uses the reversed list. The model never sees test scores.
- **Measurement.** The space has 100 possible three-symbol expressions. For each prompt we evaluated the complete distribution restricted to the legal symbols at each step. The primary analysis has 256,000 paths across training and testing. The post-hoc reversed request adds 51,200. These 307,200 paths are probability calculations, not independent observations. Quantization and the output mask are part of the experiment.
- **Forecast.** For each generator we fit a regularized logistic regression on the prompt's hidden state before decoding. Its target is the chance that a departure from the reference produces a useful rule, conditional on a departure. A useful rule must induce a different ranking from each of the three known rules on 24 validation cases and beat the reference by more than 0.1 score points on 256 test instances. The label measures an improvement over the reference. It does not imply global originality. A separate regression estimates error risk.
- **Decision.** The selector chooses one prompt before generation. For each possible output, we keep the reference if the new rule is known or fails to improve on validation. Otherwise we count the test difference, including any loss. We average using the full output distribution. Each policy gets one proposal with a validation check. The offline costs of computing both counterfactuals and fitting predictors are extra. The same prompt cannot get different advance scores for different future samples.

Intervals use 10,000 paired setting bootstraps stratified by task and source tier. The same resampled settings apply to both models. Reported means weight models equally. Inference conditions on these two fitted predictors, benchmark, generation procedure and case banks. No intervals describe a broader population of language models. The post-hoc tests are descriptive. No correction for multiple comparisons was applied.

## 1. Task mix explains part of the result for one model

An AUROC of 0.5 indicates chance ranking. Pooled compares all error outcomes within a generator. Task and tier columns average four task-specific or eight task-by-tier AUROCs. Matched compares a useful deviation from one prompt with an unhelpful deviation from the other prompt on the same problem. We weight pairs by their probability mass inside each task and average the four tasks. Only the last column restricts every comparison to the two prompts on the same problem.

| Generator or control | Pooled | Within task | Within task and tier | Matched |
|---|---:|---:|---:|---:|
| Llama hidden state | 0.688 | 0.615 | 0.545 | 0.591 [0.549, 0.632] |
| Gemma hidden state | 0.670 | 0.671 | 0.676 | 0.756 [0.637, 0.848] |
| **Hidden-state mean** | **0.679** | **0.643** | **0.610** | **0.674 [0.610, 0.724]** |
| Visible prompt features | 0.667 | 0.632 | 0.578 | 0.689 [0.629, 0.739] |
| Task and tier lookup | 0.699 | 0.684 | 0.500 | 0.500 |
| Development opportunity | 0.683 | 0.695 | 0.541 | 0.500 |
| Error risk | 0.549 | 0.531 | 0.532 | 0.411 |
| Error risk times conditional benefit | 0.682 | 0.638 | 0.608 | 0.651 |
| First-token entropy | 0.547 | 0.558 | 0.559 | 0.550 |
| Trained on scheduling and packing only | 0.608 | 0.620 | 0.615 | 0.624 |
| Task and target-position lookup, post hoc | 0.622 | 0.555 | 0.571 | 0.635 |

The pooled-minus-within-task difference was +0.073 [0.047, 0.101] on Llama and −0.001 [−0.044, 0.041] on Gemma. The mean difference was +0.036 [0.010, 0.061]. The planned replication required the same direction for each model, so **the strong pooling explanation failed**. Matched and pooled scores do not use the same weighting or comparison pairs. Treating their difference as a causal decomposition would be misleading.

The visible prompt classifier sees task, slot and inventory symbols. The hidden-state advantage over it on matched rankings was −0.015 [−0.085, 0.053]. This leaves room for either predictor to be better. The development control needs all 100 development evaluations. The task and tier lookup sees the source's design tier, which may be unavailable in practice.

The copy failure masses were 91.7% on Llama and 68.8% on Gemma. Conditional on these failures, useful mass was 32.2% and 9.35%, respectively. High failure rates make this a particularly weak proxy for natural factual hallucinations. On Gemma, a small number of settings dominated the weighted matched ranking. The effective number of settings in its four cells ranged from 7.3 to 16.9 out of 64, calculated as the square of total pair weight divided by the sum of squared weights.

## 2. A real ranking signal led to a small decision gain

All entries are expected **score points per attempt** on the 0–100 scale. The reference has zero gain. The high end of each two-copy choice uses knowledge of true expected payoffs. It is an unattainable benchmark for a system that only sees the prompt.

| Policy or difference | Llama | Gemma | Model mean |
|---|---:|---:|---:|
| Uniform copy prompt | 1.796 | 0.316 | 1.056 |
| Conditional usefulness selector | 1.846 | 0.455 | 1.151 |
| Better copy prompt with hindsight | 2.121 | 0.564 | 1.343 |
| Uniform single-symbol edit | 1.460 | 1.460 | 1.460 |
| Uniform draw from other rules | 1.671 | 1.671 | 1.671 |
| Ask for deliberate improvement | 2.816 | 1.988 | 2.402 |
| Selector minus uniform | +0.050 | +0.139 | **+0.094 [+0.023, +0.159]** |
| Selector minus visible prompt policy | −0.072 | +0.099 | +0.014 [−0.045, +0.080] |
| Selector minus edit | +0.386 | −1.005 | −0.310 [−0.450, −0.171] |
| Selector minus deliberate | −0.970 | −1.533 | **−1.252 [−1.448, −1.059]** |
| Best copy minus deliberate, post hoc | −0.695 | −1.424 | −1.060 [−1.241, −0.882] |

Gemma beat uniform choice by +0.139 [0.039, 0.239] and the visible prompt policy by +0.099 [0.008, 0.220]. Llama's advantage over uniform was +0.050 [−0.035, +0.130]. The mean improvement over uniform is positive, but its point estimate narrowly misses the locally chosen 0.1 target. The interval includes 0.1. The decisive shortfall is against the other strategies. Multiplying the conditional score by risk gave +0.114 [0.045, 0.180] over uniform, still well below the direct request.

For two copy prompts with expected returns a and b, perfect selection gains |a − b| / 2 over choosing at random. The mean available gain was 0.286 [0.235, 0.345]. The trained predictor recovered roughly 33% of this gain. The bound applies to the two prompts and this verifier only. A conditional rank ignores both how often an error occurs and the size of the payoff. The practical comparison includes both.

| Model and task | Matched AUROC | Gain over uniform | Available gain | Best copy minus deliberate |
|---|---:|---:|---:|---:|
| Llama scheduling | 0.636 | +0.194 | 0.527 | −0.421 |
| Llama packing | 0.614 | −0.028 | 0.125 | −1.820 |
| Llama coverage | 0.561 | +0.019 | 0.207 | −0.184 |
| Llama independent set | 0.555 | +0.015 | 0.442 | −0.356 |
| Gemma scheduling | 0.809 | +0.119 | 0.194 | −2.628 |
| Gemma packing | 0.529 | +0.006 | 0.079 | −2.092 |
| Gemma coverage | 0.838 | +0.123 | 0.142 | +0.072 |
| Gemma independent set | 0.848 | +0.306 | 0.577 | −1.048 |

The exception in Gemma coverage matters. Even the best-copy comparison is an average, so it cannot rule out helpful behavior on particular settings. See the [full estimates](../results/stress/exact_summary.json) and [all paired decisions](../results/stress/exact_decisions.csv).

## 3. Could a copy prompt still help as an extra option?

This follow-up was designed after seeing both model results. We kept the original validation filter, chose actions using the original test bank, then scored those frozen choices on 1,024 fresh instances per setting. There are still only 256 held-out settings. This tests sensitivity to noisy evaluation on the same problems.

The better copy instruction beat the primary direct request in 101 Llama settings and 68 Gemma settings. A switch trained on other settings within the same task and quality tier sometimes took the trained selector's copy prompt instead of the direct request. With two-fold cross-fitting it chose copying 48 times for Llama and 64 times for Gemma. Its mean gain over asking directly was only +0.010 and +0.013 points respectively on repeat cases. A task-only switch gave +0.000 and +0.013. Both depend on historical labeled outcomes. [Switching data](../results/stress/switch_summary.json)

We then collected a second deliberate prompt in the same reversed order as the second copy prompt. For each pair, an oracle picked the prompt with higher original expected payoff. This tests the quality of the available options under unusually favorable selection. No deployed policy gets to see those payoffs. The table reports the repeat-sample gain over using the first deliberate prompt alone.

| Optional second action | Llama | Gemma | Model mean |
|---|---:|---:|---:|
| Second deliberate prompt | +0.158 | +0.287 | +0.222 |
| Copy target in slot three | +0.107 | +0.123 | +0.115 |
| Predictor-selected copy prompt | +0.129 | +0.120 | +0.124 |
| Selected copy option minus second deliberate option | −0.029 | −0.167 | **−0.098 [−0.172, −0.021]** |

Giving the oracle all four prompts gained +0.133 [0.088, 0.187] beyond the two deliberate prompts. That comparison doubles the options. At equal menu size, the second deliberate request contributed more than the selected copy request. The two deliberate prompts might themselves generate mistakes. This is a comparison of instructions, not evidence that the model's intent caused an improvement. [All comparisons](../results/stress/menu_summary.json)

## 4. Did the factual usefulness predictor transfer?

The previously fitted Qwen2.5 7B and SmolLM2 360M draft predictors were frozen. The two new readers made 6,000 four-choice decisions across 600 previously held-out PopQA subjects, with no hint, each source's draft and each source's unrelated control draft from the same relation. The original Qwen reader provides context. There were 778 draft–question pairs missing the alias key across the two sources. These misses are noisy labels. They can include valid answers, incomplete drafts and ambiguous questions.

| Reader | Unassisted accuracy | Fixed / spoiled | Also fixed by unrelated draft | Macro AUROC | Evaluable source–relation groups |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | 39.8% | 89 / 72 | 60 | 0.524 | 10/12 |
| Llama 3.2 1B | 30.0% | 6 / 15 | 1 | 0.464 | 5/12 |
| Gemma 3 1B | 55.2% | 21 / 47 | 3 | 0.474 | 8/12 |

| Reader | Draft vs none, misses | Draft vs unrelated, misses | Selected quarter vs uniform, all questions |
|---|---:|---:|---:|
| Qwen | +2.19 [−1.48, +5.85] | +1.16 [−1.15, +3.50] | +0.52 [−0.63, +1.69] |
| Llama | −1.16 [−2.51, +0.13] | −0.51 [−1.65, +0.63] | −0.29 [−0.88, +0.25] |
| Gemma | −3.34 [−5.59, −1.18] | −2.06 [−4.16, 0.00] | −0.33 [−1.10, +0.44] |

Entries in the second table are changes in accuracy, in percentage points. The first two columns condition on a draft missing the key. The last measures the impact of using the highest forecast quarter within each relation at the same hint budget as uniform allocation. No reader showed a reliable advantage there. Intervals resample subjects within relation and retain both draft sources. Rare corrections leave just 1,434 valid macro AUROC resamples for Llama and 2,876 for Gemma out of 10,000. The point estimates use different evaluable groups, making fine comparisons risky.

Llama picked D on 516 of 600 unassisted questions. A post-hoc sensitivity analysis subtracted each letter's mean no-draft logit on the opposite half of the subjects. Llama then had 72 corrections and 84 reversals with 0.491 macro AUROC. Adjusted AUROCs were 0.518 for Qwen and 0.416 for Gemma. The procedure uses information from other test prompts. A randomized option-order experiment and independent factual adjudication would be stronger. [Reader outcomes and position checks](../results/stress/reader_transfer.json)

## 5. Novelty and publication assessment

**The broad contribution is incremental.** The literature already questions global metrics, uses pre-generation activations and examines the relationship between creative synthesis and fabrication. These precedents directly constrain the claim.

- [Taubenfeld et al., Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.1030/) evaluate confidence for choosing among answers to the same question. [Sharma et al., 2026 preprint](https://arxiv.org/html/2610.36191v1) compare pooled and within-question hallucination detection. Neither pooled versus within-task ranking nor prompt-level shortcuts alone make a strong novelty claim here.
- [Landesberg, 2026 preprint](https://arxiv.org/abs/2603.12520) connects global judge scores to best-of-N decisions and attainable gain. The mathematical two-option bound here is elementary. [Lugoloobi et al., 2026 preprint](https://arxiv.org/abs/2602.09924) already use pre-generation probes to guide inference decisions.
- [Yan et al., ACL 2026](https://aclanthology.org/2026.acl-long.554/) investigate creative synthesis and groundless fabrication after generation. The present work asks how much a forecast of a verified downstream benefit changes a decision before generation. This search does not establish priority.

The strongest question is **when, if ever, does predicting useful mistakes beat spending the same budget on deliberate alternatives?** A defensible short paper could show why the answer changes with the available actions. A stronger main-conference paper would need a result that survives more realistic conditions. A useful next experiment would freeze a rule for choosing between ordinary deliberate search and an error-based intervention, then test on new problems with natural model errors, external verification and a cost-matched set of intentional proposals. Use stronger generators, independent factual labels and randomized multiple-choice positions. Include misses and harms. Avoid selecting a new hypothesis on these same settings and presenting it as confirmation.

I would hold the [ICML submission](https://icml.cc/Conferences/2027/ContributionTypes). The negative-results criteria emphasize originality, significance and an explanation researchers can use beyond a single unsuccessful attempt. My first choice is the [Insights workshop at NAACL 2027](https://insights-workshop.github.io/2027/cfp), which invites evaluation critiques and takes four-page direct submissions through February 5, 2027. A stretch alternative is an [ACL 2027 short paper through ARR](https://2027.aclweb.org/calls/main/) by January 4, 2027, with consideration for Findings. Choose one route at a time.

The existing draft predates these studies. Revise around one decision, verify data rights, citations and numerical claims, and seek independent review before posting on arXiv. A preprint is compatible with [ARR's policy](https://aclrollingreview.org/anonymity/) and [ICML's call](https://icml.cc/Conferences/2027/CallForPapers), subject to their rules for anonymous submissions. A preprint would make the findings available without peer review. No paper has been submitted or posted publicly as part of this work.

The research question came from the user. ChatGPT/Codex designed and implemented the additional experiments, analyzed the outputs and drafted this assessment. The checks are internal and do not constitute an independent replication.
