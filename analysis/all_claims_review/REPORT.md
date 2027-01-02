# Full-coverage claim review — 2026-11-07

**Status updated (2026-11-08):** Sub 8 completed: dev accuracy **0.7700**, strict CFEVER **0.7383**, multi-page accuracy **0.6025**, public LB **0.88800** (user-reported). This is +0.01400 vs sub 7, +0.00500 vs sub 6, and −0.00200 vs sub 4 (0.89000), the best public result. The weight-1.0 matched control is still unrun; retrieval and ensemble changes prevent attributing the score to weighting alone.

## Scope and what can be measured

Analyzed every one of **3,000 dev claims** against its gold label using the current submission-6 three-model probability caches. Compared every one of **6,000 test claims** across all six archived submissions. Inspected evidence-structure frequencies for all **24,012 training claims**. This is full row-level statistical coverage, not a manual semantic judgment of every test claim. Test answers remain hidden; test disagreement is not error rate. No model was trained and no submission edited.

Dev classification accuracy is **77.67% (2330/3000)**, with **670 label errors**. Earlier saved notebook results give strict CFEVER **74.50%**, document R@5 **93.95%**, and evidence R@5 **88.50%**. Slice scores below are label accuracy/recall, not strict evidence scores.

## Strongest measured weakness: combining evidence across pages

| Dev slice | Claims | Correct | Label accuracy |
|---|---:|---:|---:|
| single_page_gold | 1756 | 1390 | 79.16% |
| multi_page_gold | 244 | 137 | 56.15% |
| single_sentence_gold | 1273 | 983 | 77.22% |
| multi_sentence_single_page_gold | 483 | 407 | 84.27% |
| supports + multi_page_gold | 155 | 90 | 58.06% |
| refutes + multi_page_gold | 89 | 47 | 52.81% |
| refutes + multi_sentence_gold | 128 | 70 | 54.69% |

“Requires multiple pages” means **every annotated complete evidence group uses more than one page**. If any group fits one page, the claim counts as single-page. NEI has no gold evidence and is excluded from these evidence-structure slices.

The key distinction is **pages, not simply sentence count**: multi-sentence claims with a one-page solution score **84.27%**, while claims that require multiple pages score **56.15%**. Class mix and problem difficulty differ, so this is an association rather than a controlled causal estimate. The multi-page weakness remains within both supports and refutes, however.

There are **107 errors among 244 multi-page claims**: only 8.1% of all dev claims, but 16.0% of all label errors. Against each class's own overall error rate, this slice has approximately **52 more errors than expected**. That quantity adjusts descriptively for label mix, not for all confounders. Approximate Wilson accuracy intervals: multi-page **49.9–62.2%**, single-page **77.2–81.0%**. Related source claims are correlated, so those example-level intervals can be optimistic.

All classifiers share it: RoBERTa **55.33%**, MacBERT **57.79%**, Erlangshen **53.69%** on the same 244 multi-page claims. Adding another average of these models is unlikely to address the underlying problem by itself.

Of these 244 claims, **68 are wrongly predicted NEI**: 40 supports and 28 refutes. They account for **63.6% of multi-page classification errors**. The model often treats a claim that needs evidence integration as unverifiable.

The prior targeted diagnostic contains 28 multi-page refutes→NEI errors: Erlangshen gets **0/28** correct with reconstructed retrieved evidence, **7/28** with gold-assisted evidence, and **5/28** with clean gold-only evidence. These deliberately selected failures do not estimate full-slice accuracy, but show that retrieval repair alone does not resolve every multi-page case.

## Second weakness: refutes versus NEI

| Gold label | Correct / 1000 | Recall |
|---|---:|---:|
| supports | 810 | 81.0% |
| refutes | 717 | 71.7% |
| NEI | 803 | 80.3% |

Refutes→NEI is **190 errors**; NEI→refutes is **132**. Together they make **322/670 errors (48.1%)**. Multi-sentence refutes score **54.69%** (70/128). Multi-sentence refutes that can be solved on one page score **23/39 = 58.97%**; this small group suggests contradiction reasoning is also weak outside cross-page joins.

## Domains: weakest accuracy versus largest number of errors

| Domain | Claims | Errors | Accuracy |
|---|---:|---:|---:|
| 生活 | 247 | 74 | 70.04% |
| 自然科學 | 334 | 98 | 70.66% |
| 影視 | 115 | 30 | 73.91% |
| 政治 | 61 | 15 | 75.41% |
| 其他 | 354 | 81 | 77.12% |
| 人物 | 821 | 174 | 78.81% |
| 人文與社會科學 | 418 | 88 | 78.95% |
| 工程與科技 | 98 | 20 | 79.59% |
| 運動 | 66 | 13 | 80.30% |
| 世界地理 | 278 | 47 | 83.09% |
| 文化 | 93 | 14 | 84.95% |
| 宗教 | 115 | 16 | 86.09% |

生活 and 自然科學 have the lowest accuracy with reasonably sized samples. They still have roughly **20 and 22 excess errors**, respectively, compared with expectations from their class mix. 人物 contributes the largest raw number of errors (**174**) because it is the largest domain; its accuracy is above average. Do not confuse error volume with an unusually weak domain.

The worst small source families include 溫州大學 (3/11), Super Junior (4/12), and 爬行動物 (10/24). These are useful manual-audit queues, not grounds for source-specific rules: their examples are few and related.

## The broad data qualifies the earlier manual examples

Claim-text indicators are overlapping regex heuristics, not semantic reasoning labels. A claim mentioning a unit does not necessarily test unit conversion, and a causal word does not prove a causal reasoning requirement.

| Indicator | Dev claims | Accuracy |
|---|---:|---:|
| causal_markers | 205 | 72.68% |
| publication_or_media | 268 | 74.25% |
| comparison_or_extreme | 201 | 74.63% |
| physical_units | 144 | 86.81% |
| negation | 111 | 83.78% |
| arabic_digits | 1012 | 79.74% |

The memorable unit/negation failures in the manual test review do **not** justify calling them the dominant general weakness. Unit-bearing claims score **86.81%**, explicit-negation claims **83.78%**, and digit-bearing claims **79.74%**. Actual unit-conversion subsets may still be difficult; this coarse indicator cannot establish that.

Refutes claims containing comparison/superlative markers score **64.0% (48/75)**. Causal-marker claims score **72.68% (149/205)**. These are secondary audit priorities, with smaller effects and more uncertainty than the multi-page finding. Punctuation-defined multi-clause claims score **79.15%**, so punctuation alone does not identify the difficult compound claims.

## Overconfidence

| Claimed confidence | Dev cases | Actual accuracy | Errors |
|---|---:|---:|---:|
| 0–60% | 335 | 44.78% | 185 |
| 60–80% | 481 | 62.58% | 180 |
| 80–90% | 373 | 72.92% | 101 |
| 90–95% | 332 | 76.20% | 79 |
| 95–99% | 926 | 89.31% | 99 |
| 99–100% | 553 | 95.30% | 26 |

For example, predictions assigned 90–95% probability are only **76.20% correct**. Even the >99% bin has 26 errors. Confidence is informative but overconfident; a high-confidence prediction is not proof that evidence is sufficient. Calibration is a useful later experiment for uncertainty and routing, but temperature scaling alone usually does not change argmax labels.

## Training coverage

| Gold class | Train claims | Requires multiple pages | Requires multiple sentences |
|---|---:|---:|---:|
| supports | 11085 | 1497 (13.5%) | 6172 (55.7%) |
| refutes | 7113 | 533 (7.5%) | 766 (10.8%) |

Dev has **15.5%** multi-page supports and **8.9%** multi-page refutes. These are modest shifts, not evidence of a huge distribution change. But there are only **533 original multi-page refutes** before augmentation, and synthetic refutes predominantly edit numbers rather than explicitly teach cross-page relation composition. The classifier does see gold-assisted multi-page contexts during training; lack of exposure alone is therefore not a complete explanation.

Four dev claims require more than five annotated evidence sentences in every group; the current top-five strict metric cannot fully cover those annotations. This is a small evaluation ceiling issue, not the principal bottleneck.

## What the complete test comparison says

All 6000 claims are included in `all_test_claims.csv`. There are **1215/6000 (20.25%)** claims with any label disagreement across submissions 1–6, and **275/6000 (4.58%)** disagreements between submissions 4 and 6. Source labels are unavailable, so these are uncertainty counts rather than measured mistakes.

Sub-4/sub-6 disagreement is relatively high among causal-marker claims (**10.06%, 179 claims**), media/publication claims (**9.91%, 444**), and explicit-negation claims (**8.70%, 138**). More disagreement does not establish which version is correct or that these are the worst-accuracy slices.

There are no conflicting sub-6 labels within repeated claims after conservative whitespace/punctuation normalization. This checks exact-text consistency only, not semantic paraphrases. The earlier manual test review still supplies plausible mistakes, including unanimous errors, but is a targeted sample rather than a representative estimate.

## Recommended direction

1. **Use the revised submission-8 control.** Submission 7 is complete and did not improve overall dev accuracy or public LB. It also changed retrieval, so it does not isolate the synthetic-NEI weight. Revised sub 8 restores synthetic NEI weight 1.0 and the sub-4-style RoBERTa/MacBERT ensemble. Run original multi-page weight 1.0 as control, then 2.0; compare evidence fingerprints and preserve a separate validation partition.
2. **Make the next major experiment about multi-page evidence integration.** Freeze retrieval outputs and use one classifier initialization. First compare retrieved versus gold-assisted contexts on ALL 244 multi-page dev cases, not only preselected errors. Also compare token-visible evidence coverage to distinguish missing a page from ignoring a page already present.
3. **Then test one targeted training change.** A reasonable candidate is a weight of 2.0 for ORIGINAL multi-page training examples while keeping other settings fixed, including whichever synthetic-NEI policy is selected on held-out validation. Do not also change context format, ensemble membership, or retrieval simultaneously. Judge both multi-page gains and single-page/NEI regressions. This is a hypothesis, not a guaranteed improvement.
4. **If evidence is present but ignored, test explicit page/sentence boundaries or page-pair contexts as a separate ablation.** Preserve the claim and token budget. If evidence is absent, test candidate coverage and top-5 set selection rather than restarting the previously unstable hard-negative round unchanged.
5. **Report per-class, multi-page, and domain metrics for every future run.** A small overall change can conceal whether the core 56% slice actually improves. Group related claims by source where feasible; avoid selecting many changes on the same repeatedly used dev set.

A practical milestone is improving multi-page accuracy by 5–10 percentage points without damaging other slices. On 244 cases, +10 points corresponds to roughly 24 additional correct labels, or about **+0.8 percentage points overall dev accuracy** if everything else stayed fixed. It is not a forecast of leaderboard gain.

## Artifacts

- `all_dev_claims.csv`: all 3000 dev claims, actual labels, predictions, confidence, evidence structure, and text indicators.
- `all_test_claims.csv`: all 6000 test claims, six submission labels, disagreement flags, and text indicators.
- `metrics.json`: full slice counts, per-class recall, confidence intervals, source-family diagnostics, and test comparisons.
- `train_dev_structure.json`: complete original train/dev evidence-structure counts.
- Reproduce prediction slicing: `nlp-hw3/bin/python analysis/reviews/analyze_all_claims.py`.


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

Sub 7 gained 12 correct refutes and 3 supports but lost 20 correct NEI: overall −5 dev labels. Its reranker changed from `a57270abb0a7` to `a9de9287eb17`; the comparison does not isolate NEI weighting. The reduced-NEI policy is not established as an improvement. Full per-class and cache details: [submission7_results.json](../submission7_results.json).

**Completed experiment:** revised `NLP_HW3_NTHU_115065538_submission8.ipynb`; public LB **0.88800**, dev accuracy **0.7700**, strict CFEVER **0.7383**. The weight-1.0 control remains unrun. It uses sub-4-style RoBERTa + MacBERT, full synthetic NEI weight 1.0, and original multi-page weight 2.0. Use weight 1.0 as its corrected control (`submission-8-control*` outputs), then 2.0 (`submission-8*`). Keep corrected cache handling; the original sub-4 stale-probability mismatch is not reproduced. Compare evidence fingerprints before attributing changes to weighting. The earlier sub-7-based sub-8 design is superseded.


### Public score update — 2026-11-08

Submission 8 scored **0.88800**: +0.01400 vs sub 7, +0.00500 vs sub 6, and −0.00200 vs sub 4. It is the second-best recorded public result. Its lower dev scores still matter; neither the public score nor the unmatched comparison establishes a causal weighting benefit or private-test superiority.


## Submission 9 result — 2026-11-08

Public LB **0.88200** (user-reported), −0.00600 vs sub 8. With the same frozen sub-8 models, dense depth 40 gives dev accuracy **0.7707**, strict CFEVER **0.7393**, and evidence R@5 **0.8875**. Candidate multi-page coverage rises 150→165, but only two additional cases retain a complete group in the top five (95→97). Small dev gains did not translate into a public gain. Prioritize downstream complementary evidence selection before another depth increase. Sub 4 and sub 8 remain the strongest recorded public results.
