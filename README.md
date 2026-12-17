# Can factual error forecasts guide algorithm search?

A research project on predicting language model errors and testing when they can help solve a new problem. The central outcome is **verified improvement at a fixed search budget**. Each candidate is an arithmetic rule whose performance can be measured on unseen cases.

[Research draft](docs/research-draft.pdf) · [All results](results/README.md) · [Pilot report](docs/pilot-report.pdf) · [Reproduction guide](docs/reproduction.md) · [Model and compute choices](docs/compute.md) · [ICML review audit](docs/review.md)

[Research chronology](docs/history.md) records the original timestamps and the retrospective calendar split.

## Can we predict when an error will help? · December 16

We added Llama 3.2 1B and Gemma 3 1B, two graph problems and two new factual readers. Across four optimization tasks the predictor ranked useful errors above chance when the task, starting rule and alternatives stayed fixed. The hidden-state predictor showed no clear advantage over a model using only the visible prompt. At one proposal per decision, selecting a copy prompt gained **0.094 points** over random prompt choice [0.023, 0.159] and lost **1.252 points** to asking for improvement [1.059, 1.448]. The task-mix explanation from the original pilot held for only one model. These constrained copying errors do not establish a result about creativity.

[Pressure test and publication assessment](docs/stress-results.md) · [Design and analysis changes](docs/stress-plan.md) · [Run it](docs/stress-reproduction.md) · [Full records](results/stress)

## Direct usefulness prediction · December 16

**Decision — hold the ICML submission.** We trained separate classifiers for the chance of a useful outcome given an error. In 128 new held-out settings, 87 of 3,859 copying errors improved the rule, and 86 improvements held up on additional cases. Within tasks the predictors scored 0.385 macro AUROC. The budgeted gain over uniform prompt choice was +0.008 points [−0.045, +0.070]. Random single-symbol edits were stronger.

In a separate PopQA hint study, 89 of 778 missed aliases corrected a reader and 72 spoiled its answer. Another subject’s draft produced 60 of the same corrections. Pre-answer usefulness prediction scored 0.524 macro AUROC [0.454, 0.592]. These outcomes concern controlled source deviations and answer-key misses. The earlier research draft predates this follow-up.

[Findings and assessment](docs/utility-results.md) · [Plan](docs/utility-protocol.md) · [Reproduction and saved models](docs/utility-reproduction.md) · [Raw evidence](results/utility)

## Original result

The 7B model improved the factual ranking measure, while the search result fell short of the [decision rule](docs/scale-protocol.md). This project is exploratory and unsuitable for a positive claim about using hallucinations for discovery.

| Instruction model | Answer-mismatch AUROC | High risk minus random, 95% interval |
| --- | ---: | ---: |
| SmolLM2 360M, 6-bit | 0.822 | −0.003 [−0.612, +0.549] |
| Qwen2.5 0.5B, 4-bit | 0.869 | −0.011 [−0.725, +0.705] |
| Qwen2.5 7B, 4-bit | 0.922 | −0.576 [−1.330, +0.181] |

The 7B effect changed direction by task. Scheduling gained 0.424 points while packing lost 1.575. In an exploratory split, a selector trained on historical validation rewards gained 1.50 points over random. Its gains over first-token entropy and parent symbols alone were inconclusive. That comparison used extra historical evaluations. [See the paired contrasts](results/opportunity.json).

## What the first experiments say

The original two-model pilot scored **62.992** when prioritizing high predicted factual error and **62.999** with uniform branch selection. The paired 95% interval for the difference was **[−0.53, +0.51]** points. A separate copying test yielded useful mistakes, but uniform single-symbol edits yielded more. Neither outcome establishes general facts about creativity.

| Research question | Design | Record |
| --- | --- | --- |
| Can we predict answer-key mismatches? | Pre-answer activations from 1,200 training and 600 held-out factual prompts per model | [Original pilot](pilot/README.md) |
| Does the score guide a search? | 64 settings per model, nine validations per choice and the exact average of 220 random subsets | [7B replication plan](docs/scale-protocol.md) |
| Was there room to improve? | Internal split, opportunity bound and trained selectors | [Diagnostic](docs/opportunity-protocol.md) |
| Do substitutions add value once their position is controlled? | Enumerate all 25 single-symbol alternatives around a strong starting rule | [Edit design](docs/edit-protocol.md) and [finite bounds](results/edits/headroom.json) |

The three-model experiment enumerated 29,952 constrained paths. Qwen 7B assigned 98.57% average probability to copying the source correctly. After conditioning on exactly one change, the three-model advantage over random replacements at the same position was +0.00121 points [−0.00057, +0.00308]. See the [full analysis](results/edits/summary.json).

The best accepted edit on 1,024 fresh instances per setting could improve the incumbent by only **0.056 points** on average, even with access to those answers. This ceiling applies to the constrained one-edit test. A stronger benchmark should demonstrate room for improvement on development cases before a large model sweep.

## Reproduce on a CPU

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
make PYTHON=.venv/bin/python check
make PYTHON=.venv/bin/python replay
```

Replay uses the included answers, numerical features and sampled candidate banks. It does not need a GPU, model download, API key or cloud account. The [reproduction guide](docs/reproduction.md) documents optional inference and the manuscript build. A separate [PyTorch guide](docs/portable.md) covers the CPU tests and an optional NVIDIA benchmark.

## Research decisions

1. Separate factual mismatches, source-copy errors and speculative proposals. Each needs its own evaluation.
2. Preserve the failed pilot and compare the 7B model using the same scoring and budget. Record later diagnostics separately.
3. Check opportunity, competitive baselines, validation cost and generalization before scaling. Follow the [next study plan](docs/next-study.md).
4. Keep this repository private. Prepare an independently checked, anonymized artifact only if the evidence supports submission.

The [review record](docs/review.md) explains the open scientific questions, AI assistance, and the work that still requires human verification. The private repository contains unverified model answers. Model weights, original dataset files, personal paths and Git credentials are excluded.
