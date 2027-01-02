# Submission 8 diagnosis — 2026-11-08

## Verdict

The completed 2× multi-page run improves the targeted slice relative to submission 6 but does not improve overall dev performance. This is not an isolated estimate of the weighting effect: no matched weight-1.0 control artifact exists, the reranker was retrained again, and sub 8 uses two classifiers rather than sub 6/7's three.

Both dev and test IDs align with their datasets. Saved classifier probabilities exactly reproduce all 3000 dev predictions and 6000 submitted test labels. No format/cache-label mismatch was detected. Public LB **0.88800**, reported by the user on 2026-11-08: +0.01400 vs sub 7, +0.00500 vs sub 6, and −0.00200 vs sub 4. Sub 8 is second-best on the recorded public leaderboard.

| Metric | Sub 6 | Sub 7 | Sub 8 |
|---|---:|---:|---:|
| Document R@5 | 93.95% | 93.65% | 93.90% |
| Evidence R@5 | 88.50% | 88.70% | 88.75% |
| Label accuracy | 77.67% | 77.50% | **77.00%** |
| Strict CFEVER | 74.50% | 74.30% | **73.83%** |
| Public LB | 0.88300 | 0.87400 | **0.88800** |
| Multi-page correct | 137/244 | 144/244 | **147/244** |
| Multi-page accuracy | 56.15% | 59.02% | **60.25%** |
| Supports recall | 81.0% | 81.3% | **82.3%** |
| Refutes recall | 71.7% | 72.9% | **70.5%** |
| NEI recall | 80.3% | 78.3% | **78.2%** |

Versus sub 6, 109 dev errors were fixed but 129 correct decisions were broken: net −20. On multi-page claims, 21 fixed and 11 broken yield +10; elsewhere the net is −30. Versus sub 7, the overall net is −15 and multi-page net is +3. The overall decline is small: paired example-bootstrap intervals include zero (sub 8 minus sub 6 roughly −1.67 to +0.37 percentage points). Source-related examples are correlated, so these intervals may be optimistic. Do not call this proof the weight itself harms generalization, or claim a demonstrated overall improvement.

## The targeted gains favor supports, not multi-page refutes

Sub 8 gets **100/155 multi-page supports (64.52%)** correct and **47/89 multi-page refutes (52.81%)** correct. Sub 6 had 90/155 and 47/89 respectively: all ten net targeted gains are supports. Multi-page refutation has not improved relative to sub 6.

Gold rows / predicted columns:

| Gold / predicted | supports | refutes | NEI |
|---|---:|---:|---:|
| supports | 823 | 89 | 88 |
| refutes | 99 | 705 | 196 |
| NEI | 78 | 140 | 782 |

The weighting is not class-neutral in this dataset: 1497 original supports and 533 original refutes receive weight 2.0. Effective training class totals are supports **12582**, refutes **11618**, NEI **11085**, versus 11085 each in the unweighted control. Thus it emphasizes multi-page supervision AND shifts effective class balance. This is a plausible contributor to the supports-heavy gain, not a causal finding from this unmatched comparison.

## Main bottleneck revealed by complete coverage diagnostics

The aggregate evidence R@5 of 88.75% hides a much weaker multi-page pipeline:

| Stage: complete annotated group remains available | Claims / 244 | Coverage |
|---|---:|---:|
| Candidate pages | 150 | 61.48% |
| After bigram preselection | 140 | 57.38% |
| Top-5 reranked sentences | 95 | 38.93% |
| Fully visible after tokenizer truncation, each member | 91 | 37.30% |

Disjoint first-loss counts: **94 document retrieval**, **10 preselection**, **45 reranking**, **4 token truncation**, **91 survive tokenization**. The 4/91 figures use the member token-coverage counts; both members report the same total, not necessarily identical per-case masks.

Among the **97 multi-page label errors**:

- 53 have first annotated-group loss at document retrieval.
- 3 first lose it during preselection.
- 25 first lose it when ranking into the top five.
- 16 still have a complete annotated group in the top five.

Thus **81/97 errors lack a complete annotated group in the top five**. This is a coverage association, not proof that all 81 would be fixed by supplying it; alternative unannotated evidence may also suffice.

The ensemble gets **79/95 = 83.16%** correct when a complete group is in the top five, versus **68/149 = 45.64%** without one. Individual models with token-visible gold score **80.22%** (RoBERTa) and **79.12%** (MacBERT), compared with **43.14%/44.44%** without it. Truncation loses four complete groups, so increasing max length is not the first priority.

## Fixed-checkpoint gold intervention

241 multi-page claims have a readable selected gold group fitting five sentences. Three are excluded; exclusion can reflect the selected group's size or readability, not necessarily the absence of any alternative fitting group.

| Frozen model | Retrieved accuracy, same 241 | Gold-assisted accuracy | Fixed | Broken |
|---|---:|---:|---:|---:|
| RoBERTa | 57.26% (138) | **71.78% (173)** | 37 | 2 |
| MacBERT | 56.85% (137) | **70.12% (169)** | 35 | 3 |

This intervention changes evidence while holding weights fixed. It provides stronger evidence that evidence availability/context composition matters than comparisons between different training runs. It is gold-assisted, not gold-only: retrieved distractors remain. Only 234/241 have a complete group visible after truncation for each model, so the remaining 28–30% error cannot all be assigned to pure reasoning. The saved artifact contains individual-model results, not an oracle-ensemble result.

**Correction to the earlier direction:** the original 50-case diagnostic deliberately sampled refutes→NEI failures and found many errors persisting with gold. It did not establish retrieval was secondary across all multi-page claims. The full sub-8 diagnostic shows major retrieval/selection losses and a substantial gold-assisted gain. Both evidence acquisition and contradiction reasoning matter; do not rely on that selected sample to deprioritize retrieval.

## Experimental-control problem

Sub 8 trained reranker `46e534f81a07`, after sub 7's `a9de9287eb17` and sub 6's `a57270abb0a7`. The saved evidence fingerprint is `509f3c7b6af5`. The weight-1.0 control files do not exist, so a same-context control cannot be checked.

The notebook constructs some reranker pairs by iterating Python sets, then fingerprints ordered lists. Set order can differ across Python processes despite `random.seed` and `torch.manual_seed`. That can change fingerprints and shuffled pair ordering, leading to checkpoint misses/retraining. This is a plausible explanation for the repeated reranker changes; it is not proven to be their sole cause. Merely changing the new code to sort sets could create another checkpoint identity. For the next matched run, explicitly pin the existing checkpoint and persist/reuse the evidence lists rather than relying only on regenerated fingerprints.

## Recommended next actions

1. **Do not increase the multi-page weight or add class offsets now.** A stronger weight is not supported by these results. Keep sub 8 as a candidate: public LB improved over sub 6/7, but overall dev accuracy declined and no matched weighting benefit has been established.
2. **Complete the matched control if the goal is evaluating 2× weighting.** Pin the current retriever and reranker, preserve the exact evidence contexts/fingerprint, and train the same two classifiers with original multi-page weight 1.0. Hold synthetic NEI at 1.0. This separates weighting from retrieval and ensemble changes.
3. **Next retrieval experiment: target missing second pages.** Inspect the 53 current classification errors whose first evidence loss is at document retrieval. Audit missing page aliases and bridge entities. A cheap first candidate is dense candidate depth 20→40 with title depth 30 unchanged, evaluated on frozen models/selection rules before any classifier retraining. Track candidate-page coverage AND final evidence recall—more pages may dilute the 100-sentence preselection. Treat this as a hypothesis, not a promised gain.
4. **Address the 45 reranking losses as an evidence-set problem.** Audit whether individually lower-ranked sentences complete a necessary second page or relation. Test a bounded complementary/bridge-evidence selection rule on a separate validation partition. Earlier blanket per-page quotas and unchanged multi-hop/hard-negative schemes underperformed; do not simply repeat them without a targeted hypothesis.
5. **Keep a contradiction-specific audit.** Multi-page refutes remain 47/89. Review gold-assisted failures for explicit contradiction, incomplete annotations, and distracting true clauses. Additional original multi-page refutes supervision or class-normalized weighting is a later controlled ablation, not something to combine with retrieval changes in the same run.

Artifacts: `summary.json`, `multi_page_cases.csv` (all 244, including stage and correctness), and `all_dev_errors.csv` (all 690 current dev label errors). Reproduce: `nlp-hw3/bin/python analysis/reviews/diagnose_submission8.py`.
