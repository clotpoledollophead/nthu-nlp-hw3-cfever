# Submission review — 2026-11-07

**Status updated (2026-11-08):** Sub 8 completed: dev accuracy **0.7700**, strict CFEVER **0.7383**, multi-page accuracy **0.6025**, public LB **0.88800** (user-reported). This is +0.01400 vs sub 7, +0.00500 vs sub 6, and −0.00200 vs sub 4 (0.89000), the best public result. The weight-1.0 matched control is still unrun; retrieval and ensemble changes prevent attributing the score to weighting alone.

Based on all six archived CSVs, the saved outputs of submission 6, and its three current probability caches. No models were retrained or submissions changed. Test labels are unavailable, so CSV differences cannot identify which individual test predictions are wrong.

## What is actually weak

Submission 6 has dev accuracy **0.7767**, strict CFEVER **0.7450**, document R@5 **0.9395**, and evidence R@5 **0.8850**. Multi-hop fell to **0.8840** and was rejected; round 2 was skipped. Its public LB is **0.88300**.

Gold rows, predicted columns:

| Gold / predicted | supports | refutes | NEI | Recall |
|---|---:|---:|---:|---:|
| supports | 810 | 87 | 103 | 81.0% |
| refutes | 93 | 717 | 190 | 71.7% |
| NEI | 65 | 132 | 803 | 80.3% |

- **Refutes ↔ NEI:** 322 of 670 classification errors (48.1%). This is the largest error pair, not a majority of all errors.
- **Multi-sentence refutes:** 70/128 correct (54.7%), versus 647/872 (74.2%) for single-sentence refutes. This is an end-to-end classification slice: missing evidence and reasoning failures are not yet separated.
- **Weak domains:** 生活 70.0% (247 examples), 自然科學 70.7% (334), versus overall 77.7%. Slice differences are descriptive; class mix and difficulty differ.
- **Arabic-digit claims are not the main weakness:** 79.7% accuracy with digits, 76.6% without. This does not measure all numerical reasoning or prove numeric augmentation helps.
- **Overconfident failures exist:** exported examples include wrong NEI predictions with >99% ensemble probability. Do not use raw confidence alone to decide which cases need another retrieval pass.

There are 670 wrong labels and another 95 examples with a correct label but incomplete annotated evidence (2330 label-correct versus 2235 strict-correct). Holding labels fixed, perfect evidence would raise strict CFEVER only from 74.50% to 77.67%. This is a diagnostic upper bound, not proof retrieval is unimportant: improved evidence can also improve the labels.

## Ensemble findings

| Current classifier | Accuracy | Strict CFEVER (saved notebook) |
|---|---:|---:|
| RoBERTa | 76.33% | 73.07% |
| MacBERT | 76.40% | 72.87% |
| Erlangshen | 77.60% | 74.77% |
| RoBERTa + MacBERT | 77.57% | not recomputed |
| All three | 77.67% | 74.50% |

Erlangshen is the strongest individual member. The code requires the two older members and only tests adding Erlangshen; it never asks whether the older members should be removed or downweighted. All three improve accuracy over Erlangshen alone by just **2/3000**, while Erlangshen alone has **8 more strict-correct examples**. A paired example bootstrap gives a three-model-minus-Erlangshen accuracy interval of roughly **−0.87 to +1.00 percentage points**. Claims sharing source material mean this interval may still be optimistic.

A coarse five-fold cross-fit of ensemble weights reached only **77.73%**, versus 77.67% equal averaging: 2 examples. This is not persuasive improvement, and earlier model selection already used this dev set. At least one member is correct on 84.73% of examples, an oracle diagnostic rather than an achievable ensemble score.

## What the submitted files establish

All six contain 6000 unique IDs in test order, readable evidence JSON, and evidence for every predicted supports/refutes claim. Sub-6 labels exactly match the current three-model test caches.

| Comparison | Changed test labels | Mean shared evidence sentences, both predictions verifiable |
|---|---:|---:|
| 2 → 4 | 123 / 6000 | 3.33 / 5 |
| 4 → 5 | 306 / 6000 | 3.58 / 5 |
| 4 → 6 | 275 / 6000 | 3.57 / 5 |
| 5 → 6 | 276 / 6000 | 3.56 / 5 |

Sub-6 predicted counts are supports 1980 / refutes 1872 / NEI 2148, nearly identical to sub-5 counts. The latest change rearranged individual decisions rather than materially fixing a class-count imbalance. Test truth is unknown, so forcing counts to 2000 each is unjustified.

## Priority experiments

1. **Diagnose 50–100 refutes/NEI errors before another full run.** Start with `submission6_dev_errors.csv`, especially multi-sentence refutes. Record whether gold evidence is in candidate pages, the preselected sentences, the top 5, and the actual tokenized input. Compare the same checkpoint on retrieved versus gold-assisted dev evidence as an explicitly labeled oracle diagnostic. This separates retrieval, truncation, and contradiction reasoning.
2. **Improve evidence robustness with a controlled classifier experiment.** Freeze retriever, reranker, evidence lists, seed, and checkpoint selection. Current supports/refutes training always inserts gold evidence, unlike inference. Mix gold-assisted contexts with retrieved contexts where the original label remains justified. Do not blindly assign the original label to evidence-free contexts. Compare genuine complete NEI contexts with carefully checked evidence-dropout examples.
3. **Audit augmentation labels.** Removing annotated evidence does not guarantee the remaining context is neutral; another sentence can still establish the fact. Numeric and antonym edits also do not guarantee contradiction, especially compound claims, bounds, and ambiguous substitutions. Audit a sample, then test a lower synthetic-example weight or a verified subset, changing only augmentation. Existing runs do not isolate augmentation from reranker and ensemble changes.
4. **Test evidence coverage and input budgeting.** R@10 is 91.7% versus R@5 88.5%: 64 additional verifiable dev claims have a complete annotated group at 10. Compare classifier context from 5 versus 8/10 sentences using saved weights first; retain top-5 submission evidence unless the rules permit otherwise. Measure token truncation and preserve the claim plus a per-sentence budget. More sentences may add noise or push useful text beyond 512 tokens; it is a hypothesis, not a guaranteed gain. If classification improves on extra context, separately address top-5 evidence selection for the strict score.
5. **Allow all ensemble members to compete.** Compare Erlangshen alone, pairs, and equal/limited weighted averages on a held-out or grouped validation scheme. Avoid large weight/offset searches. Current tiny gains do not justify a claim of improvement.
6. **Improve checkpoint selection before adding another model.** Current training runs two epochs and returns the final checkpoint without intermediate dev evaluation. Compare checkpoints on a selection split and report on a separate, preferably source-grouped validation split. Retrain on train+dev only after choices are locked; preserve an honest evaluation set during experimentation.

## Corrections needed in the experiment history

- The notebook's final written report is stale: it describes submission 4, a two-model ensemble, and older metrics, despite current outputs showing three models and submission 6 results. Update the report before handing in the notebook.
- A public-score change after multiple simultaneous changes cannot establish that offsets, augmentation, or a specific model caused it. Treat those explanations as hypotheses.
- A marginal binomial standard error around 0.01 is not the uncertainty of a **paired difference on the same leaderboard examples**. Do not declare every small leaderboard gap noise from that number alone. Correct paired inference requires per-example outcomes, which are unavailable on test.
- The dev/public score gap does not establish a metric mismatch. Dataset difficulty, annotation policy, or metric definition remain possible explanations. The local course PDF does not provide enough detail to settle it.
- Low bigram overlap does not rule out all leakage, and per-class dev recall is not an upper bound on easier test data.
- Existing dev results have been reused for many choices. A fresh split (grouping related claims by source when possible) is more valuable than another finely tuned threshold.

Reproduce local statistics with `nlp-hw3/bin/python analysis/review_submissions.py`. Full numbers are in `submission_review.json`; classification errors are in `submission6_dev_errors.csv`. Retrieval attribution still requires per-example ranked evidence, which is not preserved in the probability caches.


## First diagnostic completed

See [the 50-case evidence intervention](refutes_diagnostic/REPORT.md). Clean gold evidence still leaves 38/50 selected cases wrong; the next priority is auditing contradiction supervision and testing the influence of synthetic NEI examples.


## Full-coverage analysis update

The [complete claim analysis](all_claims_review/REPORT.md) covers all 3,000 dev predictions, all 6,000 test rows across six submissions, and all 24,012 training evidence annotations. The strongest newly isolated weakness is **multi-page evidence**: 137/244 correct (56.15%), versus 1390/1756 (79.16%) for claims with a one-page solution. Multi-sentence claims with a one-page solution score 407/483 (84.27%), so sentence count alone is not the main explanation. All three classifiers share the multi-page weakness.

Broad claim-text slices do not support treating units or explicit negation as the dominant weakness, despite clear individual failures in the targeted manual review. Submission 7 is complete; prioritize the revised submission-8 control and multi-page coverage/integration diagnostic.


## Latest status — 2026-11-08

The full-coverage findings above describe **submission 6**, not the latest run. Submission 7 is now complete and verified against its archived CSV.

| Metric | Sub 6 | Sub 7 | Change |
|---|---:|---:|---:|
| Document R@5 | 0.9395 | 0.9365 | −0.0030 |
| Evidence R@5 | 0.8850 | 0.8870 | +0.0020 |
| Label accuracy | 0.7767 | 0.7750 | −0.0017 |
| Strict CFEVER | 0.7450 | 0.7430 | −0.0020 |
| Supports recall | 0.8100 | 0.8130 | +0.0030 |
| Refutes recall | 0.7170 | 0.7290 | +0.0120 |
| NEI recall | 0.8030 | 0.7830 | −0.0200 |
| Multi-page accuracy | 137/244 (0.5615) | 144/244 (0.5902) | +7 claims |
| Public LB | 0.88300 | 0.87400 | −0.00900 |

Sub 7 gained 12 correct refutes and 3 supports but lost 20 correct NEI: overall −5 dev labels. Its reranker changed from `a57270abb0a7` to `a9de9287eb17`; the comparison does not isolate NEI weighting. The reduced-NEI policy is not established as an improvement. Full per-class and cache details: [submission7_results.json](submission7_results.json).

**Completed experiment:** revised `NLP_HW3_NTHU_115065538_submission8.ipynb`; public LB **0.88800**, dev accuracy **0.7700**, strict CFEVER **0.7383**. The weight-1.0 control remains unrun. It uses sub-4-style RoBERTa + MacBERT, full synthetic NEI weight 1.0, and original multi-page weight 2.0. Use weight 1.0 as its corrected control (`submission-8-control*` outputs), then 2.0 (`submission-8*`). Keep corrected cache handling; the original sub-4 stale-probability mismatch is not reproduced. Compare evidence fingerprints before attributing changes to weighting. The earlier sub-7-based sub-8 design is superseded.


## Submission 8 results supersede the pending status above

Sub 8 is complete: accuracy **77.00%**, strict CFEVER **73.83%**, multi-page accuracy **60.25%**. Public LB is **0.88800**, user-reported on 2026-11-08. No matched weight-1.0 control exists and the reranker changed, so weighting effects remain confounded. Top-5 evidence fully covers only **95/244** multi-page claims; gold-assisted inference improves frozen models to **70–72%**. The next priority is missing second-page retrieval and complementary evidence selection, rather than increasing weighting or max length. [Full diagnosis](submission8_review/REPORT.md).


### Public score update — 2026-11-08

Submission 8 scored **0.88800**: +0.01400 vs sub 7, +0.00500 vs sub 6, and −0.00200 vs sub 4. It is the second-best recorded public result. Its lower dev scores still matter; neither the public score nor the unmatched comparison establishes a causal weighting benefit or private-test superiority.


## Submission 9 result — 2026-11-08

Public LB **0.88200** (user-reported), −0.00600 vs sub 8. With the same frozen sub-8 models, dense depth 40 gives dev accuracy **0.7707**, strict CFEVER **0.7393**, and evidence R@5 **0.8875**. Candidate multi-page coverage rises 150→165, but only two additional cases retain a complete group in the top five (95→97). Small dev gains did not translate into a public gain. Prioritize downstream complementary evidence selection before another depth increase. Sub 4 and sub 8 remain the strongest recorded public results.


## Active notebook revision — 2026-11-08

Submission10 is rewritten as the frozen-sub8 **sentence preselection100→200** experiment. Outputs have the distinct prefix `submission-10-preselect200`; all prior sub10 results remain historical, the completed training notebook is backed up, and sub10b is unchanged. A cap100 control uses a separate prefix. Validation passed; full inference is pending.


## Preselection200 public result — 2026-11-08

The rewritten sub10 (`submission-10-preselect200.csv`) scored **0.88600** publicly: −0.00200 vs sub8 and −0.00400 vs sub4. Dev accuracy0.7750/strict CFEVER0.7417 are modest gains over sub8, but top5 evidence coverage worsened. This result belongs to the preselection experiment, not the earlier training/blend designs.
