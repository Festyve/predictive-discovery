# Reproduce the direct usefulness experiments

Read the [plan](utility-protocol.md), [diagnostic record](utility-diagnostics.md) and [findings](utility-results.md). The original two-model pilot is preserved separately. No hosted API, model training service or paid compute was used.

## Offline training and evaluation

Run from the repository root with Python 3.11 and NumPy 2.4.6. The distributed files contain the three original models' saved factual states, new small-model catalogue states, constrained samples, reader logits and derived summaries. This path requires no network or GPU once NumPy is installed.

```sh
python3.11 -m venv .analysis
.analysis/bin/python -m pip install --only-binary=:all: -r requirements.txt
make check PYTHON=.analysis/bin/python
make utility PYTHON=.analysis/bin/python RUN=scratch/utility-replay
.analysis/bin/python -m study.utility_diagnostics copy --out scratch/utility-replay/utility
.analysis/bin/python -m study.utility_diagnostics hint --out scratch/utility-replay/utility
```

Use a fresh RUN folder to avoid replacing previous scratch results. The analysis refits the lightweight classifiers on their respective training splits. It leaves the original weights and observations unchanged. The full `make replay` path also recomputes older studies and checks the archived numerical summaries. A per-estimate `valid` field records how many of 10,000 bootstrap resamples had all required classes.

## Applying one saved predictor

A probe is specific to a model, layer, prompt distribution and objective. For example, the following scores the first held-out Qwen catalogue. Its hidden vector was captured before any output token.

```python
import numpy as np
from study.utility_data import HERE, TRAIN
from study.utility_model import Model

states = np.load(HERE / "qwen.npy", allow_pickle=False)
hidden = states[6 * TRAIN]
usefulness = Model.load(HERE / "copy_qwen_useful.npy")
risk = Model.load(HERE / "copy_qwen_error.npy")
print(float(usefulness.predict(hidden)[0]), float(risk.predict(hidden)[0]))
```

Use the first output to rank likely benefit conditional on an error. The second is an estimate of error risk. Neither estimate has been validated for deployment. Files ending in `_useful.npy` or `_error.npy` contain the normalization vector, RMS scale, weights and intercept. The new code does not update the language models.

## New inference on Apple Silicon

Follow [the original setup](reproduction.md) for the pinned model files and PopQA snapshot. The new runs use the Qwen2.5 0.5B and SmolLM2 360M instruction weights. The 7B draft texts and states come from the archived scale replication. The 0.5B model serves as the four-choice reader for both draft sources.

```sh
make utility-inference PYTHON=.model/bin/python MODELS=models RUN=scratch/new-collection
```

The reader regenerates its options from the local PopQA file. It validates the IDs, subjects, relations, splits and alias labels against both draft archives. Each question's four options come from one keyed answer and three distinct alternatives in the same relation and split. The no-draft field uses a neutral placeholder. The permuted version reuses an answer from a different subject in the same relation and split. Distractors can be plausible, the keyed option can be ambiguous and a permuted draft can match by coincidence. Each inference job refuses to overwrite existing raw data. Numerical inference may vary across hardware.

## File guide

- `study/utility_data.py` and `study/utility_generate.py` construct the prompts and run inference. The first two task axes use separate seed ranges. The three catalogues each contain the target in a different position.
- `study/utility_model.py` fits L2 logistic regressions with an unpenalized intercept. Training rows use the number of eligible draws as a binomial weight. The score for a new prompt is shared by all its possible draws.
- `study/utility_search.py` and `study/utility_hints.py` label attempts and evaluate actions. Formulas are interpreted through a restricted arithmetic evaluator. The multiple-choice reader only outputs one of four letters.
- `study/utility_stats.py` computes weighted AUROC with half credit for ties, average precision and Brier loss. Setting or subject IDs are resampled together across models. For hint allocation the intervals condition on the selected sets. Shared options and permuted drafts also couple questions, so these intervals are conditional on the fixed question bank and permutations.
- `study/verify_utility.py` independently counts wins, reloads fitted models and reconstructs decisions. `study/utility_diagnostics.py` implements the exploratory controls. In `copy_shuffle.npy` the axes are model, run and metric. Run zero is the observed fit and the other 199 runs preserve task-level rates. Metrics are pooled AUROC and within-task macro AUROC.
- `results/utility/` contains input records, runtime metadata, prompt-level outcomes, per-setting decisions, trained models, summary JSON and follow-up diagnostics. New copy records alternate requested copies and deliberate inventions. The reader stores the question ID, the permuted ID, the index of the keyed option and four logits per condition. All factual generations are unverified experimental data.
