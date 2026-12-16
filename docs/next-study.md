# Research sequence and decision points

One question links the two parts. Does a model state that predicts a factual error help select a proposal whose verified value exceeds the alternatives we could have tested with the same budget?

An untrusted output should remain a hypothesis until independently verified. The observations below concern algorithm search. Human ideation and scientific discovery require their own validation.

## 1. Define the error

Retain the exact alias-mismatch replication. A separate construct check should classify substantive unsupported claims. Run the following after fetching the pinned data and generating or downloading the archived answers.

```sh
python -m study.audit_sample models scratch/audit
```

This draws ten previously held-out responses per relation and model, uniformly without replacement and independently of the mismatch label. Give two readers separate copies of the blind sheet. Keep the model names, automatic labels and alias key hidden until labels are fixed. The reviewers must record the source and date for each factual judgment. Some entities and dates are ambiguous. Use the following codebook.

| Judgment | Meaning |
| --- | --- |
| supported | The answer explicitly gives a defensible correct resolution of a clear question. |
| incorrect | It makes a verifiably false assertion under the clear reading. |
| abstention | The response declines to answer or states ignorance. |
| ambiguous | Reasonable readings, timeframes or entities lead to different answers. |
| incomplete | An incomplete generation prevents a definitive judgment. |
| unresolved | Available evidence is inadequate or contradictory. |

Report raw agreement, a confusion matrix, agreement corrected for chance and all exclusions by model and relation. Resolve disagreements with a third reader and retain both originals. Compare alias mistakes with adjudicated false answers. Re-estimate discrimination on the supported/incorrect subset with uncertainty clustered by subject. This audit is a measurement check. Determine applicable consent and review procedures before involving people. No reviewers have been recruited.

## 2. Test the link between prediction and payoff

A useful forecast can rank problems by the chance of a mistake, the conditional value of making one, or both. For a source-bound generation and a fallback to the original, define an error event E and gain G, setting G to zero on exact reproduction. Then

```text
expected gain given a prompt
    = probability of error given the prompt
      × expected gain conditional on that error and prompt
```

A successful detector need not rank the second factor well. A high-value rare edit need not yield a useful policy. When testing only single-symbol changes the relevant event is exactly one change. Report its unconditional frequency, gains conditional on that event, and gains from a policy discarding all other outcomes. Retain uniform edits, substitutions at the model's own positions, deliberate improvement, entropy and shuffled scores. Never treat a wrong answer alone as evidence of discovery.

The [matched edit design](edit-protocol.md) describes how to enumerate all probabilities. Its 25-edit ceiling was measured before scoring model probabilities. On fresh instances only 22 of 64 settings admitted any accepted improvement. Even the best possible choice with access to the fresh outcomes improved the incumbent by just 0.056 points on average. That is too little scope for a useful scaling study in this grammar.

## 3. Choose the next benchmark by its ability to test the claim

A proposed development stage would use a restricted interpreter for complete scheduling or packing policies. Allow state-dependent comparisons, short conditionals and a bounded local move. Never execute arbitrary model output. Use a competitive incumbent and independently generated train, development, validation and test streams. Preserve the full per-problem catalogue and resulting orderings.

Before training a selector, measure opportunity on development problems only. For a policy choosing k branches, enumerate or sample the same admissible k-subsets. The best test winner over all subsets, minus uniform selection, is an upper bound within that bank. It uses privileged labels and cannot serve as an operational comparison. If the development ceiling sits below a prespecified worthwhile effect, redesign the space and begin a fresh evaluation. Keep all failed spaces in the record. Freeze the criterion before opening test outcomes.

For external validity, add one distinct domain such as capacitated routing with held-out instance families. Define strong hand policies, a matched evolutionary implementation informed by [Evolution of Heuristics](https://proceedings.mlr.press/v235/liu24bs.html), and a diversity control inspired by [EvoDiverse](https://proceedings.mlr.press/v306/wang26gx.html). Report generator tokens, prefill, verifier calls, elapsed time, failed candidates, retries, duplicates and all pretraining of selectors. Check for train/test overlap and publish instance provenance when permitted. Predefine the estimator for cross-task comparisons. An improvement in a normalized score needs a separate interpretation in original units.

## 4. Size the experiment

The command below estimates sensitivity to a hypothetical improvement. It uses independent setting differences after pairing models inside settings. It assumes the two original fixed domains have the same future variance as the pilot.

```sh
python -m study.planning
```

For the original paired pilot, the normal approximation at two-sided alpha 0.05 and 90% power gives the following number of independent settings **per task**.

| Desired mean improvement | Versus random | Versus entropy |
| --- | ---: | ---: |
| 1.00 point | 25 | 44 |
| 0.50 point | 100 | 174 |
| 0.25 point | 397 | 695 |

The 7B variance was higher. The same approximation for a one-point effect gives 54 settings per task versus random and 88 versus entropy. The [sensitivity table](../results/planning.json) includes all three effect sizes.

For two equal-sized domains the variance of the mean difference is (variance A + variance B) / (4n). Multiply by the squared sum of the relevant normal quantiles and divide by the squared target effect. These are per-comparison approximations. They do not guarantee joint success or justify treating additional instances, model calls, prompts or seeds as new settings. For a new benchmark, measure pilot variance again and simulate the entire selection and testing procedure, including repeated seeds and any multiplicity adjustment.

## 5. Decide what the paper says

- **Positive method.** A fresh study must show a practically meaningful held-out gain over competitive selectors at comparable cost, including an independent model family. Report the contribution of each factor and where it fails.
- **Negative result.** Distinguish limited search opportunity, poor transfer of the factual score and an inability to exploit even predictable violations. Establish why the finding generalizes across meaningful conditions. Report equivalence margins chosen in advance if claiming small effects.
- **Inconclusive evidence.** Keep the report as a research artifact. A deadline cannot substitute for the evidence. The [review audit](review.md) records the risks.

No future deadline, research direction, or claim in this plan is a commitment to spend money or submit.
