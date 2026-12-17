# Reproducing the opportunity and reader tests

The [design record](stress-plan.md) precedes language-model outcome inspection, with a dated post-hoc reader check. The [results](stress-results.md) identify primary and exploratory analyses. Run commands from the repository root. Keep all GPU observations, including unexpected failures and null results, separate from the original pilot.

## CPU path

After installing NumPy, the saved states and restricted logits are sufficient to redo the statistical analysis. Use Python 3.11 and the pinned NumPy release. The following commands leave the archived files untouched.

```sh
python3.11 -m venv .analysis
.analysis/bin/python -m pip install -r requirements.txt
make check PYTHON=.analysis/bin/python
make stress PYTHON=.analysis/bin/python RUN=scratch/fresh
```

The last command writes derived output to `scratch/fresh/stress`. To reconstruct every study in a temporary folder and compare all summaries, run `make replay PYTHON=.analysis/bin/python`. This also rebuilds the 512-setting verifier bank. The experiments use the original arithmetic interpreter and frozen 1,800-question PopQA bank. No model weights, API keys, cloud services or web requests are needed for CPU replay.

## Inference from pinned weights

Use the optional [Apple Silicon environment](reproduction.md). Use a fresh output directory for each attempt. The original PopQA TSV must be present under `models/pop` for regenerating reader prompts. The saved 7B and SmolLM2 drafts and states come from the preceding work. The two new models are [Llama 3.2 1B Instruct](https://huggingface.co/mlx-community/Llama-3.2-1B-Instruct-4bit) and [Gemma 3 1B IT](https://huggingface.co/mlx-community/gemma-3-1b-it-4bit). Review the upstream terms before downloading. Their hash-pinned MLX revisions and files appear in `study/stress-assets.json`. No external model code is loaded.

```sh
.model/bin/python -m study.stress_assets models --fetch
make stress-inference PYTHON=.model/bin/python MODELS=models RUN=scratch/new-run
```

The native chat templates use the same fixed date when a template requests one. Inference extracts layers 12 of 16 and 19 of 26 respectively. The reader reuses only identical subject prefixes and reads the last unpadded causal token. Smoke commands take the form `.model/bin/python -m study.stress_run models scratch/small llama32 exact --smoke`. Every inference job records elapsed loop time, peak MLX memory and numerical checks against direct calls. Quantized low-precision arithmetic can move near-tied predictions across devices.

## Auditing the result

1. **Reconstruct the opportunity.** For each task and setting, `stress_design.py` generates independent development, validation and test streams. Development selects the nonconstant rule nearest the specified rank, breaking numerical ties with a seeded perturbation below 1e-12. A rule is treated as constant here when it produces the identity ordering on all development cases. Random distractors must give distinct development rankings. The six rows per setting in `bank.npy` contain development score, validation score, test score, known-ordering indicator, useful indicator and payoff for all 100 codes. Ordering is left operand, operator, right operand, with alphabets ABCDE and + - * /. The payoff is zero whenever a validation candidate is ineligible. All other payoffs are test score minus reference score, including any reversal.
2. **Check the objectives.** Scheduling minimizes normalized weighted tardiness. Packing greedily fills two capacity constraints. Weighted coverage selects the first quarter of the ranked sets, rounded down, and measures the share of covered weight over 24 elements. The independent-set heuristic takes every node without a selected neighbor in decreasing score order, measuring the share of selected weight. All four scores are on a 0–100 scale. The two graph tasks use positive features and ratios with safeguards against empty sets or isolated vertices. Their unit tests independently rebuild objective values using Python sets.
3. **Compute the output law.** Each `*_exact.jsonl` row stores the full prompt and logits for 5 first symbols, 5 x 4 operators and 5 x 4 x 5 last symbols. Normalize each legal alphabet separately, then multiply down each path. This is exact for the finite masked law represented by the stored logits. It says nothing about how often free-form completions would obey this grammar. The aligned `.npy` files store prompt-final features. For each copy prompt sum probability outside the reference to obtain error mass and over eligible improvements to obtain useful mass.
4. **Fit and choose.** The conditional classifier minimizes regularized binomial loss with six times each mass, following the pilot's six-draw scale. The incidence model uses all mass. The cheap learned control encodes the task, target slot and listed characters. The development control uses the fraction of 99 alternatives that exceed the source by over 0.1 on development cases. It costs 100 development scores; neither it nor either group-rate baseline distinguishes two versions of the same inventory. Tied policies mix both prompts equally. Estimated gains assume a single validation slot. The exact measurement of all counterfactuals incurs substantially more offline computation.
5. **Read the ranks.** In `exact_summary.json`, pooled AUROC compares error outcomes across all tasks within one model. The within-task score averages four separate AUROCs. The within-tier score averages eight task-by-tier cells. Matched AUROC compares useful mass for one prompt against other error mass for the opposite prompt in the same setting. This statistic pools pairs within each task before averaging over tasks and models. The six-digit bootstrap seed for the exact test is 190043. The reported 95% intervals condition on fitted models and simulated banks. The training-only and non-primary diagnostic columns that lack intervals are point estimates only.
6. **Read the policy results.** The measured return of a prompt is the probability-weighted sum of the 100 payoffs. Given two prompt returns, the upper bound over a uniform choice is half their absolute difference. This follows by subtracting their mean from their maximum. It holds for any randomized or deterministic selector before generation in this two-prompt bank. It does not bind a different prompt set, adaptive search or modified generator. Fields prefixed `conditional_` divide the expected gain by non-copy probability and describe a different intervention with a potentially large resampling cost.
7. **Read the hint transfer.** `stress_hints.py` aligns the reader decisions to the original identifiers. Qwen 7B and SmolLM2 drafts, alias flags, subject IDs, permuted sources, multiple-choice keys and the original frozen forecasts remain fixed. A transferred score can succeed only if the same sorts of wrong hints benefit different readers. Each test reader faces the same 600 subjects, contributing 778 alias misses across the two drafter models. Cluster by subject within relation. For the separate sensitivity check, subtract per-letter average no-draft logits from the opposite half within the fixed two-fold split. This check is label-blind but transductive. It cannot substitute for randomizing option orders.

The original labeled outputs are experimental materials. Never treat their factual assertions as validated references.
