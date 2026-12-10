# Diagnostic for the original 12-branch search

This analysis was designed after the original pilot and the model-free one-edit ceiling, while the 7B factual stage was running. It is exploratory. It cannot amend the 7B primary comparison.

For each setting, consider all 220 subsets of three branches, keeping the validation-selected winner from the nine proposals. Compare the test score under the following strategies.

- Uniform subset, highest frozen factual risk and highest entropy.
- A selector trained on downstream validation rewards from settings 0 through 15 per task. For branch b, regress on the mean validation-winning score over all subsets containing b, minus the mean over all subsets. This gives zero-sum labels within setting. Fit separate, fixed ridge regressions to normalized pre-answer activations, one-hot parent symbols, and the scalar risk alone. Center features within setting, normalize each representation by the training root mean square norm and use penalty 1. No hyperparameter selection. Take the three largest scores in a held-out setting.
- A selector that evaluates all 36 proposals on validation. It is a 4x validation budget reference.
- The best test score among the 220 validation winners. This is a ceiling that sees test answers. It is distinct from the unconstrained best test score over 36 candidates.

Only settings 16 through 31 in each task contribute to this diagnostic. The split is internal. The pilot used these problems already. The downstream selectors use 1,152 historical validation results per model, so a deployment comparison needs to account for their training cost. Use paired bootstrap intervals stratified by task with fitted selectors fixed. Disclose all signs. This test distinguishes available improvement from a predictive feature's capacity to identify it. Even a good downstream predictor here would say little about generalization to new domains.

## Later analysis

After viewing the 7B outcome-trained selector's gain relative to random, we added paired comparisons of that selector with the frozen risk score, entropy, one-hot parent symbols and the trained scalar risk feature. These are exploratory contrasts on the same 32 internally held-out settings. All estimates are included in the summary, with no correction for multiple comparisons.
