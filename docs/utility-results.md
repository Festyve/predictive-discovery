# Can a model forecast which mistakes will help?

**Decision on December 16, 2026 — continue as a research pilot.** The direct usefulness predictor missed the predeclared search threshold. Useful errors exist, but these experiments do not justify a general claim that a model can anticipate productive hallucinations or use them to accelerate discovery.

Read the [protocol](utility-protocol.md), [exploratory checks](utility-diagnostics.md), [reproduction guide](utility-reproduction.md) and [raw results](../results/utility). The earlier [paper draft](../paper/main.tex) predates these experiments.

## How the predictor works

For each model, a logistic regression uses the final prompt state before generation. A training example contributes one trial for each observed mistake. The label is one for a downstream improvement and zero for other mistakes. A second model predicts the probability of making a mistake among all attempts. We evaluated both the conditional score and the product of the two scores. The models never inspect the output they are trying to anticipate.

The two experiments give usefulness concrete meanings. A copying error can produce a better priority rule, and an answer that misses an alias key can help a second model choose the keyed answer. Neither is an adjudicated measure of scientific novelty. Predictions describe prompts. They cannot distinguish different samples of the same unaltered prompt before decoding begins.

## 1. Useful source deviations are real but hard to target

Qwen2.5 0.5B and SmolLM2 360M generated 18,432 new samples across 256 scheduling and packing settings. Half were asked to copy a rule and half to improve it. We fitted each predictor on 64 old and 128 new settings, holding out 128 entirely new settings shared by the models. The training pool contributed 4,828 errors with 139 useful draws. A copy counted as useful if its ranking differed from the known rules on validation and it beat the incumbent by more than 0.1 points on 256 separate cases. Repeated successful draws count separately.

Among 4,608 held-out copying attempts, **87 of 3,859 errors (2.25%)** met this threshold. Of those, **86** cleared the same threshold again on 1,024 additional cases for the same settings. This checks the improvement's stability. It does not add independent settings.

| Generator and task | Useful / wrong | Hidden-state AUROC | Cheap features AUROC | Average precision of hidden predictor |
|---|---:|---:|---:|---:|
| Qwen 0.5B, scheduling | 26 / 722 | 0.441 | 0.471 | 0.035 |
| Qwen 0.5B, packing | 4 / 1,126 | 0.368 | 0.757 | 0.003 |
| SmolLM2, scheduling | 53 / 1,046 | 0.461 | 0.503 | 0.054 |
| SmolLM2, packing | 4 / 965 | 0.268 | 0.602 | 0.005 |
| Equal-weight average | 87 / 3,859 total | **0.385** | **0.583** | — |

The primary AUROC was 0.385 with a nominal 95% interval of 0.293–0.446. Only 8,535 of 10,000 setting bootstraps contained positives in every cell. A sensitivity check using strictly positive exponential weights yielded 0.316–0.440. The packing estimates depend on only four useful draws per model. Reversing the score after seeing test outcomes would require an independent test.

A stricter comparison holds model and problem fixed and compares prompts that produced helpful versus harmful mistakes. The classifier favored the helpful prompt in **290 of 683 comparisons (42.5%, interval 34.2–51.0%)**. Only 43 independent settings contributed, and 606 comparisons came from scheduling. The same output can enter several pairs.

### Why the pooled metric looked promising

The pooled result is dominated by between-task comparisons. Scheduling produced useful errors about twelve times as often as packing. A classifier can therefore appear effective simply by assigning a higher score to every scheduling prompt.

| Generator | Pooled learned AUROC | Pooled AUROC using only training rate by task | Within-task pair AUROC | Between-task pair AUROC |
|---|---:|---:|---:|---:|
| Qwen 0.5B | 0.712 | 0.742 | 0.427 | 0.913 |
| SmolLM2 | 0.684 | 0.711 | 0.448 | 0.928 |

The pair-weighted columns answer a different question from the equal-cell primary metric. See [the decomposition](../results/utility/copy_diagnostics.json). When we randomly reassigned training successes among errors within each task 199 times, the median pooled AUROC was 0.730 and the median within-task macro AUROC was 0.508. Shuffling preserves task-level success rates. This post-hoc check suggests the pooled discrimination can be explained by the task mix alone.

### Does the predictor improve the search decision?

A policy chose one of three catalogue prompts per setting, then had six proposal slots. All methods retained the reference as a fallback and used only 24 validation cases to select the final rule. Scores below are mean independent-test gains over that reference on a 0–100 scale, averaged across both models and tasks. Proposal counts match. Prompt costs and historical supervision differ.

| Policy | Gain over reference | Predictor minus this policy, 95% paired interval |
|---|---:|---:|
| Direct usefulness | +0.124 | — |
| Uniform catalogue | +0.116 | +0.008 [−0.045, +0.070] |
| Cheap features | +0.095 | +0.029 [−0.042, +0.113] |
| First-token entropy | +0.125 | −0.001 [−0.057, +0.064] |
| Error probability alone | +0.127 | −0.003 [−0.054, +0.057] |
| Error probability times usefulness | +0.112 | +0.012 [−0.027, +0.065] |
| Ask directly for improvement | +0.140 | −0.016 [−0.092, +0.072] |
| Uniform single-symbol edits | +0.323 | −0.199 [−0.347, −0.050] |

The predictor missed the targets of 0.65 macro AUROC and +0.1 points over uniform selection. Rescoring the same choices on fresh cases gave +0.008 [−0.045, +0.070] after rounding. The best catalogue choice with access to the test labels could gain +0.144 points over uniform in this fixed bank. That ceiling leaves little room for the target effect and includes sampling luck. Even perfect catalogue selection had lower mean gain over the reference (+0.260) than the simple edit baseline. This observation applies only to these sampled banks.

[Copy summaries](../results/utility/copy_summary.json) · [All prompt forecasts](../results/utility/copy_prompts.csv) · [Per-setting decisions](../results/utility/copy_decisions.csv) · [Fresh cases](../results/utility/copy_fresh.csv)

## 2. Does an incorrect factual hint help?

For each of 1,800 [PopQA](https://aclanthology.org/2023.acl-long.546/) questions, a Qwen2.5 0.5B reader chose one of four possible answers. We ran it with no draft, a Qwen2.5 7B draft, a SmolLM2 360M draft and the two corresponding drafts permuted across subjects within the same relation. This produced 9,000 reader decisions. The two sources used their original saved pre-answer states and unconstrained answers. All 600 test subjects were held out of usefulness training. The same questions appear for both sources.

The training sets contained 684 and 938 alias misses with 66 and 117 corrections, respectively. An alias miss simply means the generated text lacked a normalized reference alias. Alternative names, ambiguity, abstentions and truncated text can all cause misses. No independent human adjudication of false claims was performed.

| Draft source | Held-out misses | Corrected | Spoiled | Net change vs no draft, percentage points | Net change vs unrelated draft |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 7B | 335 | 27 | 24 | +0.90 [−3.22, +5.06] | +1.19 [−2.26, +4.57] |
| SmolLM2 360M | 443 | 62 | 48 | +3.16 [−1.37, +7.73] | +1.13 [−1.89, +4.27] |
| Combined | 778 | 89 | 72 | **+2.19 [−1.48, +5.85]** | **+1.16 [−1.15, +3.50]** |

The conditional usefulness predictor scored **0.524 AUROC [0.454, 0.592]** across the ten model-by-relation cells with both classes. Qwen 7B had zero corrections on capital and country misses, so those two cells had undefined AUROC. Among 10,000 paired subject bootstraps, 9,436 retained all ten cells. The score exceeded the cheap feature model by 0.069 [−0.021, +0.158]. The result is inconclusive against chance and the cheap predictor.

A practical policy could send drafts on 25 of 100 questions per relation without knowing whether they were correct. Ranking by predicted usefulness gained 2.33 percentage points over no draft, including 1.67 points from alias matches. The gain over uniform allocation was only **+0.52 points [−0.63, +1.69]**. A predictor trained on shuffled usefulness labels had the same point gain as the proposed policy. The evidence does not isolate an advantage from imperfect hints.

### A draft can matter without its specific content mattering

In **60 of the 89** observed corrections, the unrelated draft also produced the keyed answer. Of the 72 harms, 49 also occurred with the unrelated draft. In an exploratory refit we required the true draft to succeed when both the no-draft and unrelated-draft controls failed. Only 29 corrections survived. The stricter classifier scored 0.513 macro AUROC. Three cells had no positives and only 2,713 of 10,000 resamples contained all remaining classes. This diagnostic is too sparse to support a precise interval or a claim of content-specific value.

[Hint summaries](../results/utility/hint_summary.json) · [Individual forecasts](../results/utility/hint_test.csv) · [Stricter target and overlap counts](../results/utility/hint_diagnostics.json)

## ICML assessment

**Hold the submission.** The clearest finding is that a promising pooled score can come from different task success rates even when a forecast is unhelpful within either task. The factual-hint control exposes a separate problem. Some apparent corrections persist after replacing the draft. A study that counts only successful outputs would miss both effects.

The prior literature already studies [pre-generation hallucination signals](https://aclanthology.org/2024.blackboxnlp-1.6/), [creative potential in generated outputs](https://aclanthology.org/2026.acl-long.554/) and [incorrect examples in mathematical reasoning](https://aclanthology.org/2025.emnlp-main.1686/). These experiments ask whether a pre-generation conditional score improves a budgeted downstream decision. The [ICML contribution guidance](https://icml.cc/Conferences/2027/ContributionTypes) calls for a consequential explanation of a negative result. Current evidence covers two synthetic optimizers and one small reader on a single question bank. It supports a narrow warning about evaluation.

A decisive study would freeze a new benchmark with ample headroom, adjudicate actual unsupported statements, and test the pooled-versus-within discrepancy on an unseen task family and an independent stronger reader. Prespecify a meaningful gain, a matched intentional-proposal baseline and an unrelated-content control. Measure both beneficial and harmful outcomes. Do not invert the learned score or select a favorable model on this test set.

## Scope and reproducibility

The new inference loops took about 15.3 minutes in total on the local Apple GPU, excluding startup and analysis. The experiment did not fine-tune any language model. Qwen 7B was a source of archived drafts and features only in this follow-up. The fitted classification weights, raw draws, logits, scripts and tests are available in the [reproduction guide](utility-reproduction.md).

All main intervals are nominal 95% percentile intervals conditional on fixed training data, fitted predictors, prompts and observed generations. The sampling unit was a setting or subject, never an individual pair. Secondary comparisons are exploratory. A single set of draws and one fixed permutation cannot quantify model-training or prompt-template uncertainty. The simulations use a restricted grammar, and the factual test uses a forced-choice reader. These results cannot establish or rule out the usefulness of unconstrained hallucinations for discovery.

The user proposed the research question. ChatGPT/Codex designed and executed the analyses, authored the code and prepared this report. Automated checks are internal consistency checks. Independent replication, human review and an audit of factual labels are outstanding.
