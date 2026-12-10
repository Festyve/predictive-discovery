# ICML 2027 review and submission audit

**Status — research draft.** No acceptance prediction is justified. The scorecard below follows the [official review form](https://icml.cc/Conferences/2027/ReviewerInstructions). These are internal criticisms. Nobody has peer-reviewed this project.

| Criterion | A skeptical reviewer could ask | Evidence here | Needed for a strong claim |
| --- | --- | --- | --- |
| Soundness | What is a hallucination here? Do supervised labels leak into held-out decisions? | Separate answer-key misses, source-copy violations and innovative hypotheses. Record the prompt-final layer. Replay branch choices and test counterfactual label changes. | Blind human adjudication of a stratified factual sample, more precise source-grounded tasks, repeated sampling and independent runs. |
| Presentation | What does 63 mean? Which measurements were exploratory? | Explicit scoring formulas, a pilot report, immutable pilot inventory, separate pre-run protocols and labeled follow-ups. | Readers outside the project should reproduce and explain the estimand without author help. Verify every citation and numerical claim. |
| Significance | Would an actual search system benefit? Could any selector improve? | Report hand rules, matched information, exact subset averages and finite ceilings. | Show gains over competitive search under matched evaluation and inference costs on unseen families with meaningful room for improvement, or establish an informative and transferable limitation. |
| Originality | Earlier work already links factual errors and creative output. | Focus on the prospective allocation decision, the value of errors conditional on their location, and measurable counterfactual gains. | Establish what existing uncertainty estimates and search methods cannot do. Check the closest papers and new work again near submission. |

## Claims that should not appear

- “We predicted hallucinations with 87% accuracy.” AUROC ranks a particular class of answer-key misses. Abstentions, dates, ambiguity and alias coverage complicate labels.
- “Every incorrect copy is a hallucination.” Sampling and the legal-symbol mask can create errors. A source-copy error is a narrow grounding failure.
- “We discovered 29 new algorithms.” Improvements were counted locally per model and setting. Distinct ordering on a finite validation set cannot establish global novelty.
- “The hypothesis is disproved.” The interval depends on the two tasks, specific settings, generated banks and fitted probes. Models and domains were chosen deliberately.
- “A more capable system cannot benefit.” A ceiling on one-symbol edits under one decision rule has no such implication.

## Submission readiness

The following draws on the [2027 call](https://icml.cc/Conferences/2027/CallForPapers), [author instructions](https://icml.cc/Conferences/2027/AuthorInstructions), [contribution types](https://icml.cc/Conferences/2027/ContributionTypes), [reviewing eligibility and quota rules](https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas), and [AI disclosure policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors). Recheck these pages before submitting.

- [ ] By **December 31, 2026 AoE**, use the suggested date for creating an OpenReview account if needed. Verify all author profiles, contributions, conflicts and eligibility. A submission with no eligible reviewer among its authors can use the limited exemption under the published policy. Do not add honorary authors.
- [ ] The portal is scheduled to open January 8. Decide whether evidence is strong enough before **January 14, 2027 at 11:59 pm AoE**. The abstract must be substantive and the full author list freezes at registration. In Toronto the cutoff is January 15 at 6:59 am EST.
- [ ] Select one contribution type. A broad, explanatory limitation could qualify under Negative Results. A failure on two synthetic tasks remains insufficient. A new method needs a credible comparison on genuinely held-out applications.
- [ ] By **January 22 at 11:59 pm AoE** (January 23 at 6:59 am EST in Toronto), submit the anonymized manuscript and any supplemental materials together. Verify the official LaTeX style, eight-page main limit, file size, impact statement, AI disclosure, references, limitations and ethics.
- [ ] Never submit a link to this identity-bearing workspace. Prepare an anonymous frozen copy with no Git history, accounts, home paths, personal metadata, or author-identifying links. Only include third-party assets that may be redistributed. Review rights before release. Accepted original submissions and supplements can become public.
- [ ] Before submission, a human author should review each primary source, code path, model response sample, calculation, and claim. Record which checks actually took place. The disclosure must cover substantive AI use in research and writing, including this assistant. Distinguish that support from the experimental models in the methods section.
- [ ] The [2027 call](https://icml.cc/Conferences/2027/CallForPapers) specifies a US$20 submission fee or applicable waiver/discount and a January 28 AoE payment deadline. Confirm status on OpenReview if submitting. No submission, account creation or payment has been made.

## Who did what

The research question originated with the user. ChatGPT/Codex assisted with literature analysis, design, implementation, evaluation, interpretation, software tests, the draft and supporting materials. Internal recomputation by the same assistant is a software check. Independent human verification, code review, replication and a fresh assessment of novelty are still outstanding.
