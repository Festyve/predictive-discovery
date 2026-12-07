# Locked design for the 7B replication

Recorded after the two smaller models and before running the 7B model. This is a private research record, without public registration. Preserve all outcomes.

## Question and decision

Does the frozen error predictor improve the expected held-out quality of a selected priority rule? Test the same hypothesis, tasks, seeds, splits and scoring as the [pilot](../pilot/SEARCH_SPEC.md) on Qwen2.5-7B-Instruct in 4-bit MLX. The same six PopQA relations, subject split, pre-answer position, three-quarter depth (21 of 28 layers), normalization, ridge penalty 1 and error labels are fixed. Compare the probe with first-token entropy and training relation rates. Report pooled and macro within-relation AUROC. An alias miss includes ambiguity and incomplete answers.

Use exactly the pilot settings and deterministic ordering. Reuse the smaller Qwen model's random-number stream for proposal sampling and bootstraps. The model has a separate output head, so compare raw logits with the library forward pass and check restricted next-token scores. Allow smaller batches for memory safety.

1. In each of 32 scheduling and 32 packing distributions, rank 12 parent rules using only pre-answer information. Generate three proposals per branch at temperature 1. A policy may validate the three proposals from each of three selected branches.
2. Select on 24 instances. Report performance on 64 disjoint test instances. Compare the three highest-risk branches with the exact average over all 220 three-branch subsets. The main estimate averages the 64 within-setting differences equally. Use a paired 95% percentile interval, resampling settings within task 10,000 times. Report each domain separately.
3. Retain entropy, permuted labels within relation, random formulas, low and middle risk, temperature 1.5, and fixed activation steering. Report the hand rule and best validation-selected library rule. Seeing all 36 test scores is a diagnostic upper bound only.
4. For the initial positive hypothesis to advance, require an observed gain of at least one point over random, a positive lower interval bound, an advantage over entropy and a positive direction on each task. Treat all additional contrasts as exploratory. Do not promote a new endpoint after seeing results.

Repeated settings provide a paired scale comparison. They cannot establish performance on a new task family. This run cannot restore failed cross-model replication in the original pilot. No recalibration on discovery outcomes is allowed. Timing and peak allocation are local measurements.
