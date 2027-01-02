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

Reproduce local statistics with `nlp-hw3/bin/python analysis/reviews/review_submissions.py`. Full numbers are in `submission_review.json`; classification errors are in `submission6_dev_errors.csv`. Retrieval attribution still requires per-example ranked evidence, which is not preserved in the probability caches.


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


## Submission 12 rebase: sub-6 classifier title qualifiers (2026-11-09)

The active submission12 notebook replaces bounded bridge retrieval with an inference-only ablation of the best historical strict-dev ensemble, sub 6 (0.7450 strict dev; 0.88300 public). The completed bounded-bridge notebook is preserved as `past_notebooks/backup/NLP_HW3_NTHU_115065538_submission12_bounded_bridge_completed.ipynb`; its old metrics describe that archived experiment.

Pinned sub-6 artifacts: reranker `a57270abb0a7`; classifiers RoBERTa `7d41bb9ec79b`, MacBERT `87be5b9b6e28`, Erlangshen `5302a67f6d90`. Dense depth 20, title candidates 30, preselection 100, top five evidence, reranker max length 128, classifier max length 512, equal averaging, no class offsets or bridge retrieval. Erlangshen uses evidence first and its saved remapped head without remapping again.

Only experimental change: classifier context prefixes retain disambiguation qualifiers (`水星_(行星)` becomes `水星(行星)` rather than `水星`). Retriever title normalization, reranker sentence text, evidence IDs, sentence text/order and ensemble remain fixed. Longer prefixes may alter truncation; that is part of this title ablation.

The notebook reconstructs retrieval once and runs simplified-title control and qualified-title candidate on identical evidence coordinates. Full historical sub-6 dev evidence was not archived, so exact historical reproduction is checked rather than assumed. New outputs are `submission-12-qualified-titles-{control,qualified}.csv`, `submission-12-qualified-titles-evidence.json` and `submission-12-qualified-titles-dev-diagnostics.json`. Earlier sub12 files remain historical bounded-bridge outputs.

Validation: all code cells compile; pinned checkpoint files exist; pure-function checks verify qualifier preservation, unchanged unqualified titles, sentence/page ordering and Erlangshen pair order. Full GPU inference has not been run for this revision; no new score or leaderboard gain is claimed.


## Completed sub12 title ablation and record audit (2026-11-09)

Both title arms completed successfully. Simplified control: accuracy 2330/3000 (0.776667), strict 2235/3000 (0.745000). Qualified titles: accuracy 2329/3000 (0.776333), strict 2235/3000 (0.745000). Of 15 changed dev labels, six strict fixes cancel six strict breaks; test labels change on 15/6000 claims. Classifier contexts changed on 751 dev and 1371 test claims. No demonstrated strict-dev improvement and no public score reported for either arm.

Both 6000-row exports passed ID/order/label/evidence checks. The simplified control exactly matches archived sub6 test labels AND parsed evidence for all 6000 claims, and reproduces its aggregate strict-dev count. This resolves the reconstruction uncertainty noted in the prepared entry; it does not establish per-claim historical dev equality because that archive is unavailable.

Record audit: all eleven reported public scores (sub1–9, sub10-preselect200, sub11b) are present in `bert_student_output/past_submissions/record`. Sub10 blend/training, sub10b, sub11, sub12 bounded bridge and both title arms have no separately reported public score; do not substitute dev metrics or inherited baseline scores. Prepared/pending descriptions above are historical and superseded by completion entries. Sub8 weight-1.0 and other proposed controls must not be marked completed without execution artifacts.


## Completed sub11b/sub12 archive (2026-11-09)

Moved the current sub11b and sub12 notebooks to `past_notebooks/`. Moved all 21 current submission CSV/JSON results to `bert_student_output/past_submissions/`, including sub11b bridge results, the earlier sub12 bounded-bridge results and both sub12 title-ablation arms. No archive conflicts or overwrites. Shared model checkpoints, probability caches and analysis artifacts remain in place. Historical notebooks should be run from the project root; their output paths describe the original run locations.


## Queued sub6-recipe LLM fine-tuning (2026-11-09)

User explicitly requested task fine-tuning after the active LLM comparison. Separate notebook: `llm_finetuned_sub6.ipynb`; config/scripts and frozen baseline snapshot in `analysis/llm_finetune/`. Three models: local Qwen2.5-7B, Qwen3-4B-Instruct-2507, Mistral-7B-Instruct-v0.3. Installed PEFT/Accelerate in nlp-hw3. Original sub6 TRAIN gold-first construction and synthetic class-balancing code is reused unchanged after reconstructing frozen sub6 retrieval. Training evidence is cached in resumable reranking shards. No dev/test gold used for training.

LLM adaptation: LoRA rank8/alpha16 on q/v, three-choice discriminative CE, LR2e-5, two epochs, effective batch16, max512, 10% warmup. These are adaptations, not exact encoder/full-parameter reproduction. Fixed final epoch and equal probability ensemble, no offsets/checkpoint selection. Each model has a matched zero-shot prompt/token-limit control; older zero-shot 2048-token results are not a matched control. No test submission is generated automatically.

Queue checks that every baseline model has a recorded result/failure and that GPU allocated memory is below 2 GiB before starting. It times out after 24h if those conditions never occur. Single-instance file lock prevents duplicate queue workers. Runtime state, preparation/training logs, dataset manifests and results live in `bert_student_output/llm_finetuned_sub6/`. Code compiles; CPU LoRA choice-CE backward/checkpointing test passed. Full training results are pending; no gain claimed.


## LLM fine-tuning preparation fix; manual execution (2026-11-09)

Preparation failed before dense retrieval/training because reused title-helper cells also executed notebook demonstrations requiring test_df/example_claim. Changed helper loading to function definitions only, retaining MAX_TITLE_LENGTH=40. Regression check loads and exercises title retrieval without those demonstration variables; scripts compile. Notebook now prints log excerpts before raising subprocess failure errors. Per user request, automatic queue is disabled and will not be restarted; user will run llm_finetuned_sub6.ipynb manually. Previous execution did not train any model.


## Sub12 variation: fixed sub6/sub8 blend on sub6 evidence (prepared, 2026-11-09)

New manual notebook `NLP_HW3_NTHU_115065538_submission12_blend.ipynb`. Reuses archived, verified sub6 dev/test top-five coordinates and exact simplified sub6 context construction. Frozen sub6 three-model average and frozen sub8 two-model average are blended 50:50; implied per-checkpoint weights 1/6 for each sub6 member and 1/4 for each sub8 member. No training, retrieval changes, qualifier preservation, offsets, weight search or checkpoint selection. Erlangshen keeps evidence-first ordering and already-remapped saved head.

Recomputes classifier probabilities on identical contexts under new input/model/order-keyed caches; historical sub8 probabilities are never substituted. Reports all three arms (sub6 control, sub8 on sub6 contexts, fixed blend), strict fixes/breaks, class recalls and multi-page metrics, changed dev cases, test label changes and control reproduction against historical sub6. Separate CSV/JSON prefix `submission-12-blend-sub6-sub8`. No GPU inference launched because the user is running LoRA; execute manually when GPU is available.

Validation: every cell compiles, actual saved evidence IDs/checkpoint paths verified, CPU regression covers source-group weights, simplified title/sentence ordering, Erlangshen pair order, strict fixes/breaks, malformed NEI placeholder handling and export. Full-dev/public scores remain unmeasured; no improvement claimed.


## Sub12 fixed sub6/sub8 blend completed (2026-11-09)

Control reproduction passed: historical sub6 2235 strict dev hits and identical test labels/evidence. Fixed 50:50 blend: accuracy 0.7720, strict 2222/3000 = 0.740667 vs sub6 0.745000; 35 strict fixes/48 breaks, net −13. Supports strict +2, refutes −13, NEI −2. Multi-page strict improves 73→77/244 (four fixes/no breaks), but multi-page label accuracy remains 137/244. Sub8 classifiers alone on sub6 contexts score 0.735667 strict, not the historical sub8 score. Test labels change 105/6000; correctness unknown. CSV format/evidence checks passed; no public score supplied. Keep sub6 ahead on current strict-dev evidence. Detailed review: `analysis/sub12_blend_review/REPORT.md`.


## Sub12 blend results archived (2026-11-09)

Moved 5 current submission12 CSV/JSON result files to `bert_student_output/past_submissions/`, including blend, sub6 control, sub8 same-context outputs and diagnostics/changed-dev review. No conflicts or overwrites. Notebook, model/probability caches, analysis reports and LoRA outputs remain in place. Historical references to output-root results describe their original run locations.


## Sub12 qualified-title public result (2026-11-09)

User reported public LB **0.88200** for `submission-12-qualified-titles-qualified.csv` (archived in `bert_student_output/past_submissions/`). This result belongs to the qualified-title variant, not the blend or bounded-bridge experiments. Strict dev remains **0.7450**, tying sub6; public score is −0.00100 vs sub6 (0.88300), −0.00600 vs sub8 (0.88800), and −0.00800 vs sub4 (0.89000). No demonstrated public gain from qualifier preservation; the small gap alone does not establish a general effect. Sub4 remains the best recorded public submission. Blend public score remains unreported; ongoing LoRA experiments are separate. Earlier statements that this variant had no reported public score are superseded by this entry.
