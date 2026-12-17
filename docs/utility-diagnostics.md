# Exploratory diagnostics

Added December 16 after observing the two copy results and before reading the factual hint outcomes. The pooled AUROCs looked substantially larger than the conditional metrics. Each packing cell had just four successes, and a single shuffled-label control appeared to do well. These diagnostics leave all trained primary models and decision rules unchanged.

1. Give every prompt the empirical success rate among training errors for its task or relation. Compare the resulting pooled AUROC with the original predictor, and count the contribution of between-group pairs. Equal scores earn half a win.
2. Repeat the copy label permutation within task for 199 fixed draws. Keep the task-specific counts, number of errors per prompt and held-out labels fixed. Report the distribution of mean pooled and macro AUROC and the randomization tail proportion. This checks a proposed explanation of an observed result. Individual draws from the same prompt are dependent, so these reference distributions are descriptive.
3. Score the same search actions on 1,024 stream-7 instances per test setting. Hold the shortlist and validation winners fixed. Report replication of the 87 useful draws and policy gains. These are fresh instances of the same problems.
4. Recompute sensitivity intervals with positive exponential weights normalized within each stratum. This keeps every informative cell present, including the rare packing cells. It cannot create new positive examples.

## Hint placebo overlap

After viewing the factual outcomes, we found that 60 of 89 corrections among answer-key misses were also obtained with a different subject's draft. In an exploratory sensitivity test, relabel a success to require a correction with the real draft and failure under both controls. Refit the identical logistic model on training mistakes with this stricter label. Keep the evaluation set and macro conventions unchanged and count the overlap of the two kinds of corrections. Report any undefined cells. The same test subjects motivated this follow-up, so it cannot supply independent confirmation.
