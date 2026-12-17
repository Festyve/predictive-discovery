# Stress test of conditional utility and opportunity

December 16, 2026, Toronto time. Follow-up to the completed utility pilot. Saved before evaluating either new model. This local plan is not public preregistration. The earlier two-task pattern, draft controls and closest prior work were known.

## What might fail to replicate?

A detector trained to predict the benefit of an error can seem successful because it recognizes a task with many options better than the source. Even within a task, different starting solutions can provide different opportunities. We want to know how much apparent discrimination remains for the decision a user actually has to make. In the primary controlled study, this is the choice of prompt for the same problem and source rule.

Use two additional instruction model families, Llama 3.2 1B and Gemma 3 1B, in 4-bit MLX. Use their native chat formatting and the final prompt state after three quarters of the layers. Run inference locally. Preserve all outputs. No new model has been selected on its performance.

## Exact four-task experiment

Use new scheduling and two-capacity packing problems plus weighted maximum coverage and maximum-weight independent set. Each domain has 64 independent training and 64 held-out settings. Within each half assign half the sources from near the median and half from near the 90th percentile of rule quality on development cases. Varying source quality inside every task challenges the original between-task shortcut. A task-only score need not suffice if most variation is inside tasks.

Use a small complete space of 100 expressions with two feature letters and one operator. Choose the target and distinct distractors on 64 development cases. Show two identical inventories per setting with the same reference in different positions and the same two distractors. Ask for the source entry exactly. Also request deliberate improvement on one prompt per test setting. Preserve all three output positions under the legal-symbol restriction. Enumerate the full three-token probability tree at temperature one. No rejection sampling or noisy success counting. This changes the seven-token pilot and is a conceptual stress test. A constrained extraction error is a proxy for faulty grounding.

An error is any non-copy. A useful outcome improves the reference by over 0.1 points on 256 independent test cases and has an ordering different from the three listed rules on 24 validation cases. Fit the original L2 logistic model per generator to exact conditional success probabilities with trial weights equal to six times the probability of a copying error. Also fit a separate risk predictor. Weight the primary AUROCs by expected erroneous outcomes. Report pooled, within-task macro, within-task-and-source-tier macro, and same-setting cross-prompt rankings. For the latter compare useful against other errors from the other prompt and give ties half credit. Summarize across models and domains equally, reporting both generators separately. Include task-only, task-and-tier, prompt, entropy, error, training on only the two old task types, and an opportunity control using the development performance of the source against uniform alternatives. Give the opportunity control its privileged evaluation cost. Report actual error rates and support, including the amount of probability mass evaluated.

Decisions use one generation, compared at the same proposal count. Validate the proposed rule and keep the reference on failure or a known ordering. Compute exact expected gain for selecting the highest conditional score, its product with risk, uniform prompt choice, simple controls, deliberate improvement, a uniform one-symbol edit and a uniform draw from all alternatives. Bound any pre-answer prompt selector using the better of the two expected rewards per setting. Separately bound variation after conditioning on a non-copy. Report percentage-point gains per attempt, with the 0–100 objective in score points. These are policy simulations with charged proposal slots. Enumeration and training costs are additional.

The original pooling effect replicates strongly only if the pooled-minus-within-task contrast is positive with a paired interval above zero and both models show the same direction. Check whether the contrast instead appears after conditioning on source tier or setting. Forecasts are promising for selection only if matched AUROC exceeds 0.5, gain over uniform is at least 0.1 with a positive lower limit, and both deliberate and uniform-edit controls are beaten. Quantify how much of this hurdle is attainable. Use 10,000 paired setting bootstraps stratified by task and source tier for the primary comparisons. Intervals condition on models, fixed classifiers and evaluation instances. Retain all counterexamples. Secondary comparisons are descriptive.

## Transfer of factual hints

Use the same 600 held-out PopQA subjects, identical four options and exact five draft conditions. Replace the Qwen 0.5B reader with each new model. Evaluate the originally frozen Qwen 7B and SmolLM2 draft usefulness scores without refitting or tuning. Preserve the original alias miss labels. Measure corrections, reversals, overlap with the unrelated draft, accuracy differences against both controls and macro AUROC within relation among misses. Report allocation using the original highest-scoring quarter per relation versus uniform use of the same budget. Pair questions across models and resample within relation. This is reader transfer on a known question bank. It is not independent sampling of new factual questions or human verification of claims.

## Scope

No claim of general creativity, factual adjudication, safety, originality or guaranteed publication follows from these tests. Record any changes to this design and label work after outcome inspection. Preserve real experiment dates.

## Post-hoc reader sensitivity

After the Llama reader chose D on 516 of 600 no-draft items and before inspecting Gemma decisions, add a diagnostic that subtracts each answer position's average no-draft logit from the other half of the subjects. Alternate subjects within each relation between the two halves. Use the same four offsets for every condition. No answer key or outcomes enter this adjustment. Recompute every reader, retaining the raw study as primary. This transductive diagnostic cannot identify the effect of changing option order.

## Post-hoc comparison of actions

After inspecting Llama's matched AUROC and weak decision gain, but before observing Gemma's rule outcomes, add two descriptive checks. First, subtract the deliberate instruction payoff from the per-setting upper bound for choosing between the two copy prompts. A negative result would rule out an advantage of even the best copy selector within this fixed bank. Second, fit a lookup of conditional success by task and target position using only training mass. Include its within-setting AUROC and gain. The reference and its source position were changed together with the corresponding instruction, so this captures any shared advantage of the two prompt templates. Report both checks on both models regardless of direction.
