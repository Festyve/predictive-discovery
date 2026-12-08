# What does a model contribute to a useful error?

Exploratory mechanism study, designed after seeing the original two-model pilot. The comparison is restricted to model probability under a seven-symbol grammar. It cannot establish scientific novelty or causality for natural-language hallucination.

## Design fixed before new outcomes

Use 32 fresh distributions per domain (index 2000 through 2031 in each task). In each, choose a strong starting rule from a fixed library on 128 independent training instances (stream 4). For scheduling use A/B+C-C, A*D/B+E, A*D/B+B, A*D/B+D, A/B+D-C, A/B*D*D. For packing use A/E+C-C, A/D+C-C, A/B+A/C, A/E+A/D, A/B/C+A, A/E/D+A. Choose the first maximum. Form three catalogues, placing this reference in each of the three list positions once. Include two generated distractors per catalogue, fixed independently of the output. Use the same domain descriptions and formatting for both instructions.

Compare asking a model to copy this rule exactly with asking it to improve the rule by changing one symbol. A copying departure is a checkable violation. An intentional edit does not count as a factual error. Run on the two original models and the new Qwen 7B. For each prompt compute the exact constrained probability of the original and all 25 single-symbol variants by teacher forcing at temperature 1. Each distribution is normalized over legal tokens at each step. Retain the unconditional mass on zero, one and more than one changed positions. Normalize the 25 probabilities only when conditioning on exactly one change. Report how much mass that conditioning removes. We are integrating a restricted distribution, not claiming an efficient sampler.

## Main comparison

Each strategy gets one edit and an incumbent fallback. Select the edit only if it strictly improves the shared 24-case validation score. Its gain is the difference on a separate 64-case test bank, otherwise zero. Use a numerical tolerance of 1e-9. Compute the expected gain under each distribution by full enumeration. The primary contrast is copy minus uniform replacements at the same position, conditional on a one-symbol edit. The control preserves the model's marginal probability of changing each position. Average over catalogue positions, then models within setting, then task means. Report 10,000 paired bootstrap draws over settings within domain as in the original. All uncertainty is conditional on the chosen models and problem families.

## Diagnostics

- Decompose copy minus uniform over all 25 edits into location and replacement effects. Report the deliberate edit policy, the best validation-selected one of all 25, and a test oracle for headroom only.
- For the copy prompts compare the highest frozen factual-risk catalogue with a uniformly selected catalogue. Also report highest next-token entropy and highest exact departure probability. The last uses the entire target and additional inference and is an information-rich control. Reuse the training-only probe without adapting to the new outcomes.
- Report expected gain from single errors without conditioning, assigning zero to unchanged and multi-edit outcomes. This is a policy that discards multi-edits. Check accepted edits again on 1,024 fresh instances per setting, stream 3, without changing decisions. Report the component due to simple re-use of distractors if it occurs.
- Require positive lower bounds versus matched replacements and uniform edits, positive direction for each task and model, and a result at least competitive with deliberate editing before considering a stronger model study. These are research decisions. There is no confirmatory significance claim. Failure on a narrow grammar cannot rule out effects elsewhere.
