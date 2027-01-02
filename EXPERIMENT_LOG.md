# Experiment log — NTHU NLP HW3 (CFEVER)

What was run, what changed between runs, and which changes helped or hurt.

**Current status (2026-11-21):**
- **Final picks: sub 41c** (dev 2350.8 mean over 5 seeds, public 0.90100) **and sub 49** (dev 2353, public 0.90100; group a's encoders
  with a 1-epoch OCNLI warm-up without neutral; the gain held on a second seed: 49b 2341 vs control 49c 2331). Manual reading of the 51
  real test claims where they differ: 49 right 26, 41c right 23. 49 replaces 37e (self-training on test claims, rules risk).
- Since 29e: about 30 runs (41–49g) and 8 CPU checks; only 49 beat 29e on dev and held up. LLM training settings are final
  (LoRA r16, lr 2e-4, 2 epochs, OCNLI warm-up without neutral). No run reached the 2363 upload bar.

**Status (2026-11-15):**
- **Final picks then: sub 24e** (public 0.90200, dev 2341) **and sub 29e** (public 0.90100, dev 2350; 28o + swap detector; replaces 28o,
  which has the same public score and dev 2348). Kaggle notebooks: `NLP_HW3_NTHU_115065538_kaggle_24e.ipynb`, `..._kaggle_29e.ipynb`;
  both reproduce their CSVs byte for byte in a Kaggle-like layout without OpenCC or Hugging Face access (dataset repackaged with
  29e's diff hints, 詞林 and a t2s word map).
- Running: 33 (X/Y extra seeds), 34 (29e with seed-averaged groups), 35 (negation / number training data).

**Status (2026-11-14):**
- **Final pick: sub 24e** (sub 22's a+L+M+H+P + team W = H recipe with a 1-epoch OCNLI warm-up on entailment/contradiction only): dev strict **2341**, public **0.90200**, the best so far. Dev (+4 over 22) and public (+0.001) agree. Below the 2345 upload rule; uploaded as a probe. `current_best.json` stays at 20e (bar 2345).
- **Since 22:** 23–25b and 24d/25 tested order shuffling, claim-only debiasing, synthetic-data removal/dosing, OCNLI warm-up, point-then-answer, contrast triplets and hard distractors; only 24e beat 22 (details in the sections below).
- **Running / queued:** 25c (pointer only), 26 (marked unmatched claim details), 26d (24e's warm-up + pointer), 26b (second seed of 24e's recipe: 22 + W + K).

**Status (2026-11-13):**
- Final pick: sub 22 (dev 2337, public 0.90100), uploaded as a probe below the 2345 rule.

**Status (2026-11-12):**
- **Previous pick:** submission 20c (sub 20's labels + second-pass conditional reranker evidence). Dev strict 2314/3000, public 0.891.
- **Not uploaded:** sub 20d (entity-swap augmentation + two more LoRA LLMs): strict 2300 < 2311.
- **Final pick:** sub 20e (A+B+L+M+N on 20c's evidence): dev strict **2330**, public **0.89500**, the new best (20c and sub 20: 0.891).
- **Ready, not yet run:** sub 20e (partial-evidence NEI augmentation, on 20c's evidence, GPU 1). Upload rule: strict ≥ 2329 (20c's 2314 + 15).
- **Why public is above dev:** about half the test set is synthetic (see "Test-set structure").

**Earlier status (2026-11-09):** All 12 user-reported public scores are recorded; best public is sub 4 **0.89000**, followed by sub 8 **0.88800**. Latest sub 12 qualified-title experiment is complete: strict dev **0.7450**, tying its sub-6 control; public LB **0.88200** (user-reported). Control test labels/evidence exactly reproduce sub 6. See the complete summary below; historical prepared/pending entries describe their original dates.

**Review update (2026-11-07):** See [the diagnostic review](analysis/reviews/REVIEW.md) for measured submission-6 weaknesses and corrections to the causal and statistical interpretations below. Earlier explanations of leaderboard changes remain hypotheses.

Sources: the saved notebook outputs in git history, `bert_student_output/past_submissions/record`,
and the analysis in the notebook's report cells. "Dev CFEVER" is the notebook's strict score on
`dev.jsonl`; "LB" is the Kaggle public leaderboard score.

> **Caution:** dev CFEVER (~0.73) does not track LB (~0.88–0.89). Dev CFEVER is even below dev label
> accuracy (~0.77), while LB is above it. Either the Kaggle metric differs from
> `dev_cfever_score` or the test set is easier. Check the Kaggle metric before tuning anything on dev
> CFEVER. Settings tuned on dev CFEVER (class offsets) have hurt LB twice.
>
> **Public LB is noisy.** The course handout (slide 13) says the public LB uses about 17% of the
> test set (about 1,000 claims); the private LB (final grade) uses the other 83%. One claim is
> worth about 0.001, so sub 3 → sub 4 (+0.018) is about 18 claims and sub 2 → sub 4 (+0.009) is
> about 9. At a score around 0.88, one standard error on 1,000 claims is about ±0.01. Most gaps
> between submissions are therefore within noise. Dev (3,000 claims) is the larger sample, so
> pick final submissions by dev, not by public LB.
>
> **Why LB (~0.89) is above dev accuracy (~0.78) — resolved 2026-11-12:** test ids ≥ 32000 are synthetic and solved ≈100%, so LB ≈ 0.5 + 0.5 × real-half strict (see "Test-set structure" below). The original note follows. **Was unexplained:** Checked 2026-11-07:
> test claims are not near-copies of train claims (median best bigram Jaccard 0.10, the same as
> dev; none ≥ 0.5), so leakage is ruled out. A class-imbalanced public subset can't explain it on
> its own either: the best per-class dev recall is ~0.83 (supports), so even an all-supports
> public set would score below 0.89 under the notebook's strict metric. The most likely remaining
> explanation is that the Kaggle metric is more lenient than `dev_cfever_score`. If the public
> subset is deliberately imbalanced, public scores reward whatever class mix it has and say little
> about the private 83%. Don't tune class offsets toward public LB.

## Submission summary

Dev strict = strict CFEVER score on dev (2,000 verifiable + 1,000 NEI claims). Bold = current best.

| Sub | Public LB | Dev acc. | Dev strict | Evidence R@5 | What changed |
|---|---:|---:|---:|---:|---|
| 1 | 0.80000 | 0.6920* | 0.6450* | 0.8095* | `chinese-roberta-wwm-ext` (base)*; no balancing* |
| 2 | 0.88100 | 0.7700 | 0.7370 | 0.8855 (round 2) | RoBERTa-L + MacBERT-L + bge-m3; synthetic augmentation; class offsets (+0.4, +0.2) |
| 3 | 0.87200 | 0.7690 | 0.7307 | 0.8800 (round 2) | RoBERTa-L + MacBERT-L + bge-m3, retrained; duplicate real examples only; class offsets (+0.7, +0.9) |
| 4 | 0.89000 | 0.7657 | 0.7317 | 0.8900 (round 1) | RoBERTa-L + MacBERT-L (sub-2 cached probs); synthetic augmentation |
| 5 | 0.88100 | 0.7777 | 0.7427 | 0.8860 (round 1 + multi-hop) | RoBERTa-L + MacBERT-L, retrained; synthetic augmentation |
| 6 | 0.88300 | 0.7767 | 0.7450 | 0.8850 (round 1, no multi-hop) | RoBERTa-L + MacBERT-L + Erlangshen-NLI; synthetic augmentation |
| 7 | 0.87400 | 0.7750 | 0.7430 | 0.8870 (round 1, no multi-hop) | RoBERTa-L + MacBERT-L + Erlangshen-NLI; synthetic NEI weight 0.25 |
| 8 | 0.88800 | 0.7700 | 0.7383 | 0.8875 (round 1, no multi-hop) | RoBERTa-L + MacBERT-L; synthetic NEI 1.0; original multi-page 2.0 |
| 9 | 0.88200 | 0.7707 | 0.7393 | 0.8875 (frozen sub-8 reranker) | Frozen sub-8 RoBERTa-L + MacBERT-L; no training; dense depth 40 |
| 10 blend | — | see diagnostic | see diagnostic | sub-8 evidence | Sub-4/sub-8 probability blend; historical diagnostic; no training |
| 10 training | — | 0.7660 | 0.7380 | 0.8875 | Hard-refutes continuation; completed historical variant |
| 10 preselect200 | 0.88600 | 0.7750 | 0.7417 | 0.8865 | Frozen sub-8 ensemble; preselection 100→200 |
| 10b | — | 0.7700 | 0.7383 | 0.8875 | Baseline fallback; CSV identical to sub 8; guarded continuation |
| 11 | — | 0.7700 | 0.7383 | 0.8875 | Baseline fallback; CSV identical to sub 8; contrastive continuation |
| 11b | 0.88100 | 0.7737 | 0.7407 | 0.8855 | Frozen sub-8 ensemble; unrestricted bridge retrieval |
| 12 bounded bridge | — | 0.7720 | 0.7393 | 0.8870 | Frozen sub-8 ensemble; archived notebook; bounded bridge selection |
| 12 title control | — | 0.7767 | 0.7450 | 0.8850 | Frozen sub-6 ensemble; exact historical test reproduction; simplified classifier titles |
| 12 qualified titles | 0.88200 | 0.7763 | 0.7450 | 0.8850 | Frozen sub-6 ensemble; preserve classifier title qualifiers |
| 13 | 0.88700 | 0.7760 | 0.7450 | 0.8850 | + Erlangshen-DeBERTa-710M classifier |
| 14 | 0.88700 | 0.7807 | 0.7490 | 0.8955 | + DeBERTa-710M reranker, averaged with the sub-6 reranker |
| 15 | 0.89000 | 0.7850 | 0.7530 | 0.8955 | classifiers retrained on sub-14 contexts |
| 16 | — | 0.7863 | 0.7527 | 0.8955 | + mDeBERTa (not uploaded) |
| 16b | 0.88800 | 0.7850 | 0.7557 | 0.9030 | + hyperlink second hop |
| 17 | — | 0.7803 | 0.7503 | 0.9030 | classifiers retrained on hop contexts (not uploaded) |
| 17b | 0.88800 | 0.7873 | 0.7590 | 0.9030 | 8-model seed ensemble (A + B) |
| 18 | — | 0.7870 | 0.7590 | 0.9030 | + third seed group, 12 models (not uploaded) |
| 18b | 0.88200 | 0.7883 | 0.7610 | 0.9030 | + OCNLI-warmed group (below its rule) |
| 19 | — | 0.7877 | 0.7583 | 0.9030 | + LLM-written refutes group (not uploaded) |
| 19b | — | — | 0.7603 | 0.9075 | conditional encoder reranker (not uploaded) |
| 19c | — | — | 0.7583 | 0.9030 | + omission-NEI group (not uploaded) |
| 19d | 0.88200 | — | 0.7617 | 0.9030 | XGBoost aggregation (out-of-fold dev) |
| 20 | 0.89100 | 0.7933 | 0.7653 | 0.9030 | + two LoRA mini LLMs (L), 10 members |
| 20b | — | 0.7873 | 0.7613 | 0.9075 | + LoRA Qwen3-Reranker as third reranker (not adopted) |
| 20c | 0.89100 | 0.7933 | 0.7713 | 0.9225 | second-pass conditional LLM reranker; sub 20 labels |
| 20d | — | 0.7967 | 0.7667 | 0.9030 | + entity-swap LLM group M (not uploaded) |
| 20e | 0.89500 | 0.8000 | 0.7767 | 0.9225 | + M re-predicted on 20c evidence + partial-evidence-NEI group N |
| 20f | — | 0.8030 | 0.7780 | 0.9225 | 4 encoders retrained on 20c evidence; new A + L + M + N (not uploaded) |
| 21 | — | — | 0.7757 | 0.9215 | pairwise (RankNet) first-pass reranker; evidence not adopted |
| 21b | — | 0.7997 | 0.7763 | 0.9225 | N + R-Drop (group R) (not uploaded) |
| 21c | — | 0.8017 | 0.7777 | 0.9225 | N + trainable classification head (group H) (not uploaded) |
| **22** | **0.90100** | — | **0.7790** | 0.9225 | a + L + M + H + new seed group P; uploaded as a probe; **final pick** |

\* Submission 1 is probably the "before improvements" baseline described in the sub-2 report
(title matching only, `bert-base-chinese` re-ranker on 30 sentences, single base classifier, no
augmentation). Those dev numbers come from that report; the sub-1 notebook itself is not in git.

RoBERTa-L = `hfl/chinese-roberta-wwm-ext-large`, MacBERT-L = `hfl/chinese-macbert-large`.

## Run-by-run

### Submission 1 → 2 (LB 0.800 → 0.881) — good

Every stage was rebuilt at once:

- **Document retrieval:** title matching over all 1.19M pages, plus a fine-tuned `BAAI/bge-m3`
  dense retriever (InfoNCE loss, hard negatives mined from the pretrained model), with pages
  re-ranked by their best sentence score. Dev Document R@5: 0.8160 → 0.9355.
- **Evidence retrieval:** character-bigram preselection of 100 sentences, then a
  `chinese-roberta-wwm-ext-large` cross-encoder trained in two rounds (round 2 on hard negatives).
  Dev Evidence R@5: 0.8095 → 0.8855.
- **Classification:** 3-model ensemble, evidence grouped by page in original sentence order, and
  synthetic class balancing: 5,271 NEI made by removing gold evidence, 3,972 refutes made by
  editing numbers (3,365) or swapping antonyms (607). Class offsets were tuned on dev CFEVER.
  Dev accuracy: 0.6920 → 0.7700.

### Submission 2 → 3 (LB 0.881 → 0.872) — bad

- **Changed:** synthetic augmentation replaced by resampling duplicates of real refutes/NEI
  examples (+3,972 refutes, +5,271 NEI). All three classifiers retrained.
- Dev offsets grew to (+0.7, +0.9). Dev looked fine (accuracy 0.7690, CFEVER 0.7307, both close
  to sub 2), but LB fell 0.881 → 0.872 (−0.009). Dev did not predict the drop.
- **Likely causes:**
  1. Duplicates add no new information and encourage overfitting to the minority classes.
  2. The "evidence removed → NEI" examples were lost. They taught the model what a retrieval miss
     looks like, which is exactly what it faces on test claims whose evidence wasn't found.
  3. Larger dev-tuned offsets pushed more test predictions toward refutes/NEI.
- **Note:** this run's round-2 re-ranker scored *below* round 1 (0.8800 vs 0.8895), but round 2
  was still used because the code always kept round 2. Sub 4 fixed this.

### Submission 3 → 4 (→ LB 0.890) — good, best so far

Changed at the same time, so their separate effects are unknown:

| Change | Verdict | Reason |
|---|---|---|
| Removed class offsets | **Good (likely the largest gain)** | Offsets fit dev noise; splitting dev in half for cross-validation showed they didn't transfer. Test predictions are now near-balanced (1962 / 1889 / 2149). |
| Dropped bge-m3 from the classifier ensemble | **Good** | Weakest member (dev acc. 0.7320), errors correlated with the other two. |
| Keep round-2 re-ranker only if it improves dev R@5 | **Good** | This run: round 1 = 0.8900, round 2 = 0.8750, so round 1 was kept. Evidence R@5 0.8855 → 0.8900. |
| Went back to synthetic augmentation | **Good** | Undid the sub-3 regression. |
| Reused sub-2 classifier probabilities from cache | **Bug** | Labels were predicted from sub 2's round-2 evidence, but the submitted evidence is from round 1. Label and evidence come from different pipelines. Fixed for sub 5. |

Dev, sub 4: single RoBERTa-L acc. 0.7633 / CFEVER 0.7323; MacBERT-L 0.7570 / 0.7240; average
0.7657 / 0.7317. Biggest confusion: refutes ↔ NEI (195 + 143 = 338 of 3,000).

### Diagnostic: sub-4 labels + sub-2 evidence (built, not yet submitted)

- **Purpose:** find out which part of sub 4's +0.009 over sub 2 came from labels and which from
  evidence.
- **How the CSVs differ:** sub 2 and sub 4 labels differ on only 123 / 6,000 claims (51 of them
  refutes → NEI). Evidence differs on ~90% of supports/refutes claims: on average 3.3 of 5
  sentences are shared and the top-1 sentence matches 92% of the time.
- **File:** `bert_student_output/hybrid_sub4labels_sub2evidence.csv`. It has sub 4's labels and
  sub 2's evidence, except for 25 claims where sub 2 predicted NEI and so has no evidence; those
  keep sub 4's evidence.
- **How to read the score:**
  - ≈ 0.890 → the label changes (no offsets, no bge-m3) caused the gain.
  - ≈ 0.881 → the round-1 evidence caused it.
  - In between → both contributed.
- **Result:** _fill in._

### Submission 4 → 5 (LB 0.890 → 0.881) — better on dev; LB difference within noise

- **Changed:** classifier caches are now named by a fingerprint of the training data, dev/test
  contexts and hyperparameters, so stale probabilities can't be loaded. Classifier weights are
  saved to `bert_student_output/cls_model_<model>_<fingerprint>/` so they can be re-used for
  prediction without retraining.
- **Effect:** the next full run retrains both classifiers on the evidence that is actually submitted.
- **Environment:** the old `hw3` conda env was gone; a new one was created at
  `/dataspace/S115065538/envs/hw3` (Jupyter kernel "Python 3.11 (hw3)").
- **Ran:** full pipeline from scratch on 2026-11-06/07 (dense retriever re-fine-tuned, re-ranker
  retrained, both classifiers retrained). Output: `bert_student_output/submission-5.csv`.
- **Re-ranker:** round 1 = 0.8855, round 2 = 0.8740 → round 1 kept (third run in a row where
  round 2 was worse). Multi-hop was adopted this time, but only on 0.8855 → 0.8860, i.e. one more
  dev claim out of 2,000. That is noise, not a real improvement.

| Dev metric | Sub 4 | Sub 5 | Change |
|---|---:|---:|---:|
| Document R@5 | 0.9410 | 0.9400 | −0.0010 |
| Evidence R@5 | 0.8900 | 0.8860 | −0.0040 |
| RoBERTa-L accuracy | 0.7633 | 0.7687 | +0.0054 |
| MacBERT-L accuracy | 0.7570 | 0.7690 | +0.0120 |
| **Ensemble accuracy** | 0.7657 | **0.7777** | **+0.0120** |
| **Strict CFEVER** | 0.7317 | **0.7427** | **+0.0110** |

- **Verdict on dev: good.** Both classifiers improved once trained on the same evidence they
  predict on, and the ensemble now clearly beats each single model. In sub 4 its strict CFEVER
  was slightly below RoBERTa alone.
- **Evidence was slightly worse** (−0.004 R@5), most likely because re-ranker training varies
  from run to run.
- **Dev confusion (gold rows / predicted columns, S / R / NEI):** S 829 / 85 / 86;
  R 95 / 718 / 187; NEI 64 / 150 / 786. Gains came from supports (810 → 829), refutes
  (708 → 718) and NEI (779 → 786). Refutes ↔ NEI is still the largest confusion (337 vs 338).
- **Test predictions vs sub 4:** labels differ on 306 / 6,000 (5.1%); label distribution almost
  unchanged (S 1966 / R 1883 / NEI 2149→2151); evidence shares 3.58 of 5 sentences on average.
- **Offsets:** the search found (0.0, +0.2) on dev; not applied.
- **LB: 0.88100**, i.e. −0.009 vs sub 4 (about 9 public claims) despite +0.011 strict / +0.012
  accuracy on dev (about 33–36 dev claims). Sub 4 and sub 5 differ on 306 test labels, about 51 of
  which fall in the public subset, so a 9-claim swing is within noise. This is the second time
  dev and public LB disagree in direction (sub 2 → 3 was the first).
- **Notebook:** renamed to `NLP_HW3_NTHU_115065538_submission5.ipynb`; its report cell now
  describes submission 5 (all numbers from the saved outputs). Score added to
  `past_submissions/record`.
- **Final-selection pick:** keep sub 5 as a final-score candidate alongside sub 4. Sub 2 is
  nearly a duplicate of sub 4: its labels agree on 97.95% of test claims, because sub 4 reused
  sub 2's classifier probabilities. Selecting it adds almost nothing beyond sub 4.

### Submission 6 (public LB 0.88300)

- **File:** `NLP_HW3_NTHU_115065538_submission6.ipynb`.
- **Public LB:** 0.88300 (reported by the user on 2026-11-07), +0.00200 vs sub 5 and −0.00700 vs sub 4.
- **Dev metrics (saved outputs, checked against current probability caches):** Document R@5 0.9395; Evidence R@5 0.8850; classification accuracy 0.7767; strict CFEVER 0.7450.
- **Actual choices:** round 2 skipped; multi-hop rejected (0.8850 → 0.8840); Erlangshen adopted (two-model accuracy 0.7757 → three-model 0.7767). Erlangshen alone: accuracy 0.7760, strict CFEVER 0.7477.
- **Review:** [Detailed submission review](analysis/reviews/REVIEW.md), including class errors, multi-sentence refutes, ensemble comparisons, and limitations of earlier causal/statistical interpretations.
- **Changes vs sub 5:**
  1. Round-2 re-ranker skipped (`USE_RERANK_ROUND2 = False`); it was better in only 1 of 4 runs.
  2. Round-1 re-ranker weights saved to `bert_student_output/rerank_round1_<model>_<fingerprint>/`
     and reloaded when the training pairs and settings match (`REUSE_RERANKER = True`). The first
     run still trains it; later runs reuse it, so evidence stays fixed across runs.
  3. Multi-hop adopted only if dev Evidence R@5 rises by at least 0.005, i.e. 10 of 2,000 claims
     (`MULTI_HOP_MIN_GAIN`). Sub 5's +0.0005 would not pass, so multi-hop will likely be off.
  4. Optional third classifier `IDEA-CCNL/Erlangshen-Roberta-330M-NLI`, kept only if the dev
     ensemble accuracy rises with it (`OPTIONAL_MEMBERS`). It reuses its NLI head, mapping
     ENTAILMENT / CONTRADICTION / NEUTRAL to supports / refutes / NEI (`NLI_HEAD_ORDER`). Its
     input is (context, claim) rather than (claim, context) (`EVIDENCE_FIRST`).
     - **Pre-check without CFEVER training**, on 600 dev claims with gold evidence:
       - Evidence first: supports → ENTAILMENT 83%, refutes → CONTRADICTION 50%.
       - Claim first: mostly NEUTRAL for both.
     - This confirms the label mapping and input order. The notebook's remapping code was also
       tested directly: on 200 claims, supports → supports 86%, refutes → refutes 40%.
- **Expected effect:** change 3 makes the evidence differ slightly from sub 5, so the classifiers
  retrain once. Change 4 adds one more classifier training run (~35–40 min). After that, classifier-only experiments reuse the same evidence and skip about
  an hour of re-ranker training.

## Models checked for the classifier (2026-11-07)

| Model | Problem / fit | Verdict |
|---|---|---|
| `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M/320M-Chinese` | 12,800-token vocab; **20.6% of tokens are `[UNK]`** on CFEVER text (traditional Chinese), 2,977/3,000 dev claims affected | Unusable as-is |
| `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | 6.0% `[UNK]`, base size only | Poor fit |
| `IDEA-CCNL/Erlangshen-MegatronBert-1.3B-NLI` | Over the 1B-parameter limit | Not allowed |
| `IDEA-CCNL/Erlangshen-Roberta-330M-NLI` | Same vocab as current models (0.42% `[UNK]`), already fine-tuned on Chinese NLI with a 3-way head | **Best candidate** |
| `hfl/chinese-lert-large` | Same vocab (0.42% `[UNK]`), different pretraining objective | Second candidate |

## Tried and rejected (from notebook experiments)

| Idea | Result | Verdict |
|---|---|---|
| Round-2 re-ranker with hard negatives | Helped once (0.8825 → 0.8855, sub 2), hurt twice (0.8895 → 0.8800; 0.8900 → 0.8750) | Unstable; now chosen per run on dev R@5 |
| Multi-hop query expansion (claim + top sentence → retrieve 5 more pages) | Evidence R@5 slightly down in every run (e.g. 0.8855 → 0.8840) | Bad |
| Pseudo-relevance feedback (move claim vector toward top dense pages) | Dense R@20 0.894 → 0.839–0.884 | Bad |
| Rank disambiguation pages after all main pages | Document R@5 0.8160 → 0.7955 | Bad |
| Guarantee 1–2 sentences per candidate page in preselection | Preselection coverage dropped | Bad |
| bge-m3 as a classifier | Weakest member (0.7320); ensemble no better with it | Bad |
| Dev-tuned class offsets | Raised dev CFEVER, hurt LB | Bad |
| Resampling duplicates instead of synthetic augmentation | Sub 3: LB 0.881 → 0.872 | Bad |

## Lessons

1. **Don't tune on dev CFEVER until it matches the LB metric.** Offsets raised dev CFEVER in both
   sub 2 and sub 3 and hurt the leaderboard both times.
2. **Change one thing per submission.** Sub 4 changed four things, so the source of its gain is
   unknown (+0.009 over sub 2, +0.018 over sub 3).
3. **Caches must be tied to their inputs.** Sub 4's label/evidence mismatch came from a cache
   keyed only by model name.
4. **Classification is the bottleneck.** Evidence R@5 is 0.89 but label accuracy is 0.77; most
   remaining errors are refutes ↔ NEI.

## Planned next steps

1. ~~Retrain classifiers on current evidence~~ (done in sub 5).
2. Train the final classifiers on train + dev.
3. Start from a Chinese NLI-fine-tuned encoder (e.g. `IDEA-CCNL/Erlangshen-Roberta-330M-NLI`;
   check it exists on Hugging Face first).
4. Use retrieved-only contexts for part of the training data, to match test-time conditions.
5. Feed the classifier the top 7–8 sentences while still submitting the top 5.


## First targeted diagnostic: submission-6 refutes → NEI (2026-11-07)

- Inference only on 50 ensemble errors: 41 multi-sentence and 9 single-sentence claims. Saved Erlangshen checkpoint, no training.
- Correct refutes: retrieved 3/50; gold-assisted 14/50; gold-only 12/50. Gold-only evidence is fully visible for all 50, yet 38 still fail (37 predicted NEI).
- Annotated evidence first lost at document retrieval in 15 cases, preselection in 1, and top-5 reranking in 18; 16 already have fully visible gold, of which 13 remain misclassified.
- Reconstructed baseline labels match all 50 archived Erlangshen labels; probabilities differ, so exact context/numerical reproduction is not established. This targeted sample does not estimate overall dev accuracy.
- Next: audit ambiguous clean-gold failures, then test lower synthetic evidence-removal NEI weight with other training and retrieval settings fixed.
- [Full diagnostic report](analysis/refutes_diagnostic/REPORT.md); [case outcomes](analysis/refutes_diagnostic/cases.csv).


## Submission 7 (completed; public LB 0.87400)

- **Notebook:** `NLP_HW3_NTHU_115065538_submission7.ipynb`. Public LB reported 2026-11-08; 0.00900 below sub 6 and 0.01600 below sub 4.
- **Intended change:** synthetic evidence-removal NEI weight 0.25; all other example weights 1.0. All 33,255 examples remain: 5,271 receive weight 0.25. Effective NEI weight is 7,131.75 versus 11,085 for each other class.
- **Actual run:** round 2 skipped; multi-hop 0.8870→0.8870 rejected. Erlangshen adopted: two-model accuracy 0.7670→0.7750. No class offsets applied.
- **Important confound:** round-1 reranker retrained as `a9de9287eb17`, rather than sub 6's `a57270abb0a7`. The evidence/context changed. This was not a matched, fixed-evidence weighting ablation; neither gains nor regressions can be assigned solely to the weight.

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

Gold rows / predicted columns (supports, refutes, NEI):

| Gold / predicted | supports | refutes | NEI |
|---|---:|---:|---:|
| supports | 813 | 98 | 89 |
| refutes | 102 | 729 | 169 |
| NEI | 71 | 146 | 783 |

- **Interpretation:** +12 correct refutes and +3 supports are outweighed by −20 correct NEI; total −5 correct dev labels. Multi-page gains occur alongside retrieval changes. Reduced synthetic-NEI influence has not demonstrated an overall benefit.
- **Single models, accuracy / strict CFEVER:** RoBERTa 0.7553 / 0.7240; MacBERT 0.7640 / 0.7317; Erlangshen 0.7700 / 0.7383.
- **Verification:** the three current caches reproduce all 6,000 archived sub-7 labels exactly. Test counts: supports 1,992 / refutes 1,926 / NEI 2,082. See [machine-readable results](analysis/reviews/submission7_results.json).


## Manual reasoning review of archived test predictions (2026-11-07)

- Compared all 6,000 test rows in submissions 1–6; 1,215 have any label disagreement and 275 differ between sub 4 and sub 6. Targeted source-text review recorded 61 reasoned cases, including 58 high-confidence likely label errors in at least one submission.
- Sub 6 has 41 high-confidence flagged cases in this deliberately selected subset; these are inferred from the supplied wiki, not confirmed hidden-test errors or an unbiased accuracy estimate.
- Shared mistakes occur even with unanimous predictions: ID 6921 (parrots: structural green versus green pigment) and ID 8668 (SMIC: enterprise versus product).
- Additional patterns: true clauses mask altered details, units/calendar/ratio errors, failure to combine pages or read table fields, and supported paraphrases labeled NEI.
- [Reasoned findings with source sentences](analysis/test_prediction_review/REPORT.md); [filterable case table](analysis/test_prediction_review/likely_errors.csv). No submission files or leaderboard scores were changed.


## Full-coverage weakness audit (2026-11-07)

- Analyzed all 3,000 dev predictions and all 6,000 test claims; inspected evidence-structure frequencies across all 24,012 training claims. Test disagreement is not test accuracy.
- **Main finding:** multi-page dev label accuracy 0.5615 (137/244), versus 0.7916 (1390/1756) with a one-page solution. Multi-sentence but one-page claims score 0.8427 (407/483).
- Multi-page supports recall 0.5806; multi-page refutes recall 0.5281. Of 107 multi-page classification errors, 68 are wrongly predicted NEI. All three classifiers share this weakness.
- Lowest domain accuracies: 生活 0.7004 (247), 自然科學 0.7066 (334). 人物 has most errors in absolute terms because it is the largest domain, not because its accuracy is lowest.
- Physical-unit and explicit-negation text indicators score above overall average; targeted manual examples should not be generalized to claim these are the broadest weaknesses.
- **Next direction (updated):** sub 7 is complete; compare retrieved versus gold-assisted contexts on all 244 multi-page dev cases and isolate evidence coverage from integration.
- [Complete report and row-level artifacts](analysis/all_claims_review/REPORT.md). No training or submission changes.


## Submission 8 earlier design (superseded, not run)

The initial design inherited sub 7's three-model ensemble and synthetic NEI weight 0.25, then added 2× original multi-page weight. It was replaced by the revised design below before training. The earlier notebook is retained at `backup/NLP_HW3_NTHU_115065538_submission8_sub7_design.ipynb`; it is not the active experiment.


## Submission 8 design revision — submission-4-style baseline (2026-11-08)

This supersedes the earlier sub-7-based submission-8 design above. User requested building from the best public-score submission 4.

- Restored fixed RoBERTa-large + MacBERT-large averaging, no optional Erlangshen member and no class offsets.
- Restored full synthetic evidence-removal NEI weight **1.0**, removing the sub-7 0.25 policy whose public score was 0.87400. This public result motivates the baseline choice but does not establish a causal effect by itself.
- Proposed improvement: original multi-page supports/refutes weight **2.0**; all other examples weight **1.0**. Keep fingerprints, correct evidence/model correspondence, and the existing multi-page diagnostics.
- Exact sub-4 replay is not claimed: its stale classifier-probability/evidence mismatch remains fixed, and saved retrieval checkpoints may differ.
- Matched control: set original multi-page weight to **1.0**. Outputs automatically use `submission-8-control*`; the 2.0 experiment uses `submission-8*`. Confirm equal evidence fingerprints before attributing gains to weighting.
- Previous notebook design preserved at `backup/NLP_HW3_NTHU_115065538_submission8_sub7_design.ipynb`.
- Notebook compilation/schema, multi-page semantics, unchanged training examples, and gradient checks passed. No training or new leaderboard result yet.


## Submission 8 completed diagnostic (2026-11-08)

- Run completed: document R@5 0.9390, evidence R@5 0.8875, accuracy **0.7700**, strict CFEVER **0.7383**. Public LB **0.88800**, reported by the user on 2026-11-08.
- Multi-page accuracy **147/244 = 0.6025**, versus 137/244 in sub 6 and 144/244 in sub 7. All ten net gains vs sub 6 are supports; multi-page refutes remains 47/89. Other dev claims lose 30 net correct labels vs sub 6, yielding −20 overall.
- Complete multi-page annotated coverage: candidate pages 150/244 → preselection 140 → top 5 95 → token-visible gold 91 per member. Of 97 multi-page label errors, 81 lack a complete annotated group in the top five.
- Frozen-checkpoint gold-assisted intervention on 241 claims: RoBERTa 0.5726→0.7178 (37 fixed, 2 broken); MacBERT 0.5685→0.7012 (35 fixed, 3 broken). Only 234 oracle groups remain token-visible per model.
- Reranker retrained as `46e534f81a07`; no weight-1.0 matched control artifacts exist. Cannot attribute the outcome solely to 2× weighting. Evidence fingerprint `509f3c7b6af5`.
- Corrected earlier emphasis: selected 50-error findings did not represent all multi-page claims. Full diagnostics prioritize second-page retrieval and complementary evidence selection alongside refutation reasoning.
- [Full diagnosis](analysis/submission8_review/REPORT.md). Current dev/test caches reproduce all saved labels; no submission-file issue found.


## Submission 8 public leaderboard result (2026-11-08)

- **Public LB: 0.88800**, user-reported; +0.01400 vs sub 7 (0.87400), +0.00500 vs sub 6 (0.88300), and −0.00200 vs sub 4 (0.89000). Sub 8 is second-best among recorded public results; sub 4 remains the best public reference.
- Dev accuracy 0.7700 and strict CFEVER 0.7383 are lower than sub 6/7 despite the public-score gain. Multi-page accuracy is 147/244 (0.6025). The dev/public divergence persists.
- No matched weight-1.0 control was run; the reranker and ensemble changed. The result supports keeping sub 8 as a candidate, not claiming that 2× multi-page weighting caused the gain or that it is best on private data.
- Next priority remains pinning retrieval for controlled comparisons and improving missing second-page/top-5 evidence coverage. No new training or submission edits were made when recording this result.


## Submission 9 (completed; public LB 0.88200; 2026-11-08)

- **Notebook:** `NLP_HW3_NTHU_115065538_submission9.ipynb`; baseline sub 8 public LB 0.88800, dev accuracy 0.7700, strict CFEVER 0.7383, evidence R@5 0.8875.
- **Only intended inference change:** dense candidate pages **20→40**. Title depth 30, preselection 100, evidence top 5, 512-token classifier input, two-model averaging, no offsets, no round 2, and no multi-hop remain fixed.
- **Pinned artifacts:** `dense_finetuned`, saved fine-tuned page embeddings, reranker `46e534f81a07`, RoBERTa `707e8da5eafb`, MacBERT `19086f3bbca6`. No training, training-data augmentation, pretrained retrieval pass, or full-corpus re-encoding. Missing artifacts fail explicitly.
- **Inference:** dev/test contexts and probabilities are recomputed (or reused only from matching new context caches); original sub-8 checkpoints are never overwritten. Training claims are excluded from retrieval.
- **Evaluation:** recover complete second-page groups without losing them in the fixed preselection budget. Compare baseline coverage 150→140→95/244 at candidate pages/preselection/top five, plus full-dev accuracy/strict CFEVER and multi-page fixes/breaks. Gold-assisted inference remains diagnostic only.
- **Artifacts:** `submission-9.csv`, `submission-9-dev-diagnostics.json`, `submission-9-dev-predictions.csv`, `submission-9-gold-diagnostic.json`, `submission-9-vs-sub8.json`. Setting dense depth to 20 produces `submission-9-depth20*` for a reproduction check.
- **Validation:** schema/code compilation, artifact preflight, pinned configuration, absence of training/update/save-model calls, and synthetic top-k/empty-training retrieval handling. Full inference is complete; measured results are recorded below.


## Submission 9 results (2026-11-08)

- **Public LB 0.88200**, user-reported: −0.00600 vs sub 8, −0.00100 vs sub 6, +0.00800 vs sub 7, −0.00800 vs sub 4.
- Frozen sub-8 models; dense candidate depth 20→40. Dev document R@5 0.9445 (+0.0055), evidence R@5 0.8875 (unchanged), accuracy 0.7707 (+2 correct labels), strict CFEVER 0.7393 (+3 strict-correct).
- Multi-page coverage: candidate pages 150→165, preselection 140→145, top-five complete evidence 95→97. Multi-page label fixes/breaks: 6/4; full-dev fixes/breaks: 37/35. Most new candidate coverage did not survive the later stages.
- **Interpretation:** deeper retrieval slightly improved dev but did not improve this public submission. This does not establish that depth 40 is worse on private data; do not promote it as a demonstrated score improvement. Sub 4 (0.89000) and sub 8 (0.88800) remain the strongest public references.
- **Next direction:** complementary sentence/evidence-set selection and the fixed preselection budget, rather than increasing candidate depth again without checking downstream losses.


## Top public submissions compared directly (2026-11-08)

- Sub 4 public 0.89000 vs sub 8 public 0.88800. Verified both classifier-cache ensembles reproduce all archived test labels.
- New direct comparison: multi-page dev correct **146/244 vs 147/244**. The previous +10 claim applies to sub 8 vs sub 6, not vs sub 4; 2× weighting is not established as the cause of the high score.
- Shared choices: RoBERTa/MacBERT equal averaging, no class offsets, full synthetic-NEI influence, adopted round-1 reranker. These are associations across confounded runs, not isolated causal effects.
- Fixed 50/50 blend of the two archived probability ensembles, using sub-8 dev evidence, scores accuracy **0.7753**, strict CFEVER **0.7403**, multi-page **148/244**. Fixes 77 sub-8 errors and breaks 61. No weight search, training, test submission, or public gain claimed.
- [Full comparison and improvement priorities](analysis/top_submissions_review/REPORT.md). The blend is a low-cost measured candidate; complementary evidence selection remains the main retrieval hypothesis.


## Submission 10 (prepared; 2026-11-08)

- **Notebook:** `NLP_HW3_NTHU_115065538_submission10.ipynb`. Fixed equal average of sub-4 and sub-8 ensemble probabilities, no ratio tuning/training/offsets. Hidden-test improvement cannot be guaranteed.
- **Verified dev evaluation:** accuracy 0.7753, strict CFEVER 0.7403 using unchanged sub-8 dev evidence; 77 sub-8 errors fixed, 61 correct predictions broken. Gain is exploratory and below sub-6 strict dev score.
- **Evidence recovery:** 43 predictions change from sub-8 NEI to verifiable; their archived evidence was empty. Reconstruct only missing evidence using sub-8 dense model/embeddings, depth 20, title depth 30, preselection 100, reranker `46e534f81a07`; check 20 existing verifiable rows for reconstruction consistency. Preserve existing sub-8 evidence elsewhere.
- **Provenance limitation:** old sub-4 probabilities came from earlier evidence and remain so. The dev check scores the blend against sub-8 evidence; no gold test evidence is available.
- **Artifacts:** `submission-10.csv`, `submission-10-dev-diagnostics.json`, `submission-10-dev-predictions.csv`, `submission-10-recovered-evidence.json`, `submission-10-audit.json`.
- **Validation:** notebook schema/code compilation and actual cache-provenance/dev-score checks passed; no training or model writes. Full recovery/export has not run; public/private scores pending.


## Submission 10 revision — hard original refutes with sufficient evidence (2026-11-08)

Supersedes the earlier blend as the active sub-10 notebook at the user's request. Target is progress toward strict dev CFEVER >0.80; no outcome is promised.

- Preserved old blend notebook in `backup/NLP_HW3_NTHU_115065538_submission10_blend.ipynb`; prior blend dev outputs are retained as `submission-10-blend-*`, not current training results.
- Frozen sub8 dense retrieval at depth20, embeddings, and reranker `46e534f81a07`; no retriever/reranker training. Rebuild the original sub8 classifier training examples and provenance.
- Mine original **train** refutes that the frozen sub8 ensemble predicts NEI, requiring a complete gold group to survive both tokenizers. Never mine dev/test errors or use inferred test labels. No unchecked relation-swap labels are introduced.
- Relative hard-example weight 2.0; renormalize within each class to preserve its previous total loss mass. Existing sub8 synthetic NEI weight1.0 and multi-page-original weight2.0 remain as base weights.
- Continue the exact sub8 classifier weights for one epoch at **5e-6**. Factor1.0 is the matched continued-training control; factor2.0 the intervention. Comparing only against sub8 confounds extra training with weighting.
- Separate classifier fingerprints include initialization paths, method version, mined weights, factor and continuation schedule. Dev diagnostics retain overall/class/multi-page/token-coverage/gold-assisted metrics and evidence-match checks.
- Validation passed: schema/code, original/synthetic provenance, class-total preservation, relative weighting and factor1 control, pinned initialization, no retrieval training calls. Full mining/training has not run. Former blend metrics are not claims for this revised experiment.


## Submission 10 hard-refutes run completed (2026-11-08)

- Accuracy **0.7660**, strict CFEVER **0.7380**, multi-page **135/244 = 0.5533**; public LB not supplied. Sub8 reference: 0.7700 / 0.7383 / 147/244.
- Refutes recall 0.705→0.694; refutes→NEI errors 196→213. Full-dev fixes/breaks 44/56; multi-page 2/14. This run did not achieve the intended gain.
- Mined 321/7113 original training refutes; class-weight totals preserved. Evidence matches 2997/3000 dev rows, with aggregate coverage unchanged. No matched weight1 continuation control exists.
- Gold-assisted scores also decline (RoBERTa 0.7178→0.6971; MacBERT 0.7012→0.6846). Possible overfitting/noisy supervision is not proven.
- CSV validates. [Diagnosis](analysis/submission10_review/REPORT.md). Next guarded experiment retains baseline and intermediate checkpoints rather than unconditionally accepting the last epoch.


## Submission 10b guarded follow-up (prepared, 2026-11-08)

- New notebook `NLP_HW3_NTHU_115065538_submission10b.ipynb`; completed sub10 is preserved. Same train data, mining, relative factor2, class-mass normalization, initialization and LR5e-6/one-epoch limit.
- Evaluate step zero and four optimizer-update checkpoints on a fixed source-grouped selection split; baseline wins ties. Audit labels do not choose checkpoints or ensemble. All dev has historical exposure, so audit is protected within this run, not historically unseen.
- Per-member checkpoints are selected on strict selection hits, followed by an equal-ensemble baseline guard. If no improvement, emit original sub8 probabilities and CSV evidence exactly. No claim of audit/public/private protection or 80% score guarantee.
- Load canonical saved sub8 dev evidence exactly to eliminate the three-row retrieval drift observed in sub10. Checkpoint fingerprints include selection IDs/labels/contexts and policy; caches/checkpoints are separate from sub10.
- Outputs include checkpoint histories, selection/audit metrics and fallback decisions under `submission-10b*`; factor1 control uses `submission-10b-control*`.
- Validation: schema/code, real optimizer-loop evaluation callbacks on tiny CPU model, real dev source-group split, class counts, and fallback wiring. No real-model training run yet.


## Submission 10b completed — baseline fallback (2026-11-08)

- Both classifiers selected update **0** (original sub8 weights). No evaluated continuation checkpoint exceeded its starting selection strict score.
- RoBERTa selection strict correct: 382 at step0; 370/379/377/374 at updates520/1040/1560/2079. MacBERT: 386 at step0; 376/378/385/385 afterward.
- Ensemble selection strict correct 387/515 both baseline and candidate; baseline wins ties, so fallback activated. Audit partition 2485 cases: accuracy 0.7686, strict CFEVER 0.7356, identical to baseline.
- Overall accuracy **0.7700**, strict CFEVER **0.7383**, multi-page **147/244**: unchanged from sub8, not an improvement. Canonical dev evidence matches all 3000 rows. Mined322 original training refutes; class loss totals preserved.
- Verified exported `submission-10b.csv` is identical in every parsed row to archived sub8 (6000 rows). Do not upload as a new distinct candidate; its deterministic score should match sub8's 0.88800, but no new public score was reported.
- Interpretation: the guard avoided accepting worse checkpoints. This continuation/mining recipe showed no selection gain; absent factor1 control, extra training and weighting effects remain inseparable. Prioritize complementary evidence selection over more of the same continuation training.


## Submission 10 rewritten — preselection 100→200 (prepared, 2026-11-08)

- User requested the hyperparameter test. Active `NLP_HW3_NTHU_115065538_submission10.ipynb` now supersedes the prior hard-refutes training design; that completed notebook is preserved in `backup/NLP_HW3_NTHU_115065538_submission10_hard_refutes_completed.ipynb`. Its 0.7660/0.7380 results remain historical, not results of the new design. Sub10b remains unchanged.
- **Only intended inference change vs sub8:** sentence preselection cap **100→200**. Dense depth20, title depth30, evidence top5, reranker length128, classifier length512 and exact sub8 checkpoints remain fixed. No training, multi-hop, offsets or model writes.
- **Hypothesis:** additional complementary candidates can improve final evidence sets. Direct preselection-loss headroom is only10/244 multi-page claims; gains are uncertain and extra candidates can change ranking adversely.
- Outputs use `submission-10-preselect200*`, including CSV, diagnostics and `-vs-sub8.json` with per-stage gained/lost IDs. Setting cap100 uses `submission-10-preselect100*`. Existing blend/training/10b artifacts are not overwritten.
- Validation passed: notebook schema/all code, required checkpoint preflight, both parameter configurations, no training/update/model-write calls, and actual preselection on a 250-sentence fixture retaining the original top100 within top200. Full inference has not run; no new score claimed.


## Submission 10 preselection200 completed (2026-11-08)

- Frozen sub8 models, dense depth20; only intended change sentence cap100→200. Dev accuracy **0.7750** (+15 labels), strict CFEVER **0.7417** (+10 strict-correct), evidence R@5 **0.8865** (−0.0010). Public LB **0.88600**, subsequently reported by the user.
- Most accuracy gain is NEI recall0.782→0.796 (+14); supports0.823→0.824 (+1), refutes unchanged0.705.
- Multi-page preselection complete groups140→147, but top5 groups95→92 (2 gained,5 lost). Multi-page label correct147→148; strict-correct79→76. Larger pool did not improve evidence-set quality.
- CSV validated:6000 IDs in order and valid labels/evidence. Correct candidate file `submission-10-preselect200.csv`; earlier training output remains separate.
- [Full interpretation](analysis/submission10_preselect200_review/REPORT.md). Modest overall dev gain, not an established public/private improvement; prioritize evidence-set selection rather than another cap increase.


## Submission 10 preselection200 public result (2026-11-08)

- **Public LB 0.88600**, user-reported for `submission-10-preselect200.csv`, not the earlier sub10 training/blend or sub10b fallback.
- −0.00200 vs sub8 (0.88800), +0.00400 vs sub9 (0.88200), −0.00400 vs sub4 (0.89000).
- Dev accuracy0.7750 and strict CFEVER0.7417 improved slightly over sub8, but evidence recall0.8865 and multi-page top5 coverage92/244 declined. The small dev gain did not translate into a public gain over sub8.
- Sub4 and sub8 remain the strongest recorded public references. Do not attribute hidden-test superiority or infer that increasing preselection beyond200 will help.


## Completed artifact archive (2026-11-08)

Moved completed submission8–10 CSV/JSON outputs (including blend, training, preselect200 and10b variants) into `bert_student_output/past_submissions/`. Model checkpoints and probability caches stay in their existing locations. Active notebook baseline readers now read archived sub8 diagnostics/predictions; new runs still write to the output root.


## Updated qualitative prediction review (2026-11-08)

- Compared6000 test IDs across12 archived variants (sub1–9, sub10-training, sub10b, sub10-preselect200). Extended the previous61 reviewed cases by10;71 provisional source-backed judgments total (65 high-confidence,6 medium-confidence).
- Found18 high-confidence shared flags in proposed final candidates4/6 within this deliberately selected subset. Examples: IDs18458 (one award vs twelve),31101 (queen vs GeorgeV),13818 (waterfall vs city),6921 (parrot structural coloration vs pigment). These are inferred possible errors, not official test labels.
- Cases and every variant's labels: [updated review](analysis/final_candidates_error_review/REPORT.md), [filterable CSV](analysis/final_candidates_error_review/possible_test_errors.csv). Counts cannot estimate full-test accuracy or justify changing final selections by themselves.
- No submitted predictions changed and no inferred test labels added to training.


## Submission 11 annotation-backed contrastive experiment (prepared, 2026-11-08)

- New active notebook `NLP_HW3_NTHU_115065538_submission11.ipynb`. Official TRAIN supports/refutes claims sharing identical complete evidence groups, bigram Jaccard>=0.55, at most2 pairs/group. Prepared2543 readable pairs from1299 source pages; deterministic100-pair semantic audit sample exported, explicitly marked as pending independent review. No invented relation-swap or inferred test labels.
- Notebook revalidates train IDs/claims/labels/evidence and token visibility for both claims and frozen sub8 tokenizers. Eligible count is logged at runtime.
- Same sub8 replay weights and continued one-epoch/LR5e-6 schedule. Remove failed hard-refutes upweighting. Every fourth microbatch adds0.25 times a pair objective: original-label cross-entropy plus0.25 times margin1 support/refute ranking loss. Zero pair-loss weight is a matched replay-only control.
- Frozen sub8 retrieval, canonical dev evidence, source-grouped checkpoint selection/audit split and exact baseline fallback retained. Pair dataset/objective/partition included in model cache identities. No guarantee of strict/public/private gain.
- Validation passed: all2543 pair annotations/claims/labels, notebook schema/code, pair-loss gradients, extra forward scheduling, zero-weight control, checkpoint callbacks and frozen retrieval. Full training not run.
- User-requested organization: older top-level notebooks moved to `past_notebooks/`, notebook backups to `past_notebooks/backup/`. Active sub11 remains at root; historical notebooks need project-root working directory. Dependent script paths updated; no model/output data moved.


## Submission 11b bridge-retrieval design (prepared, 2026-11-08)

- **Notebook:** `NLP_HW3_NTHU_115065538_submission11b.ipynb`, separate from sub11 contrastive classifier training. Uses exact frozen sub8 dense model/embeddings, reranker and two classifiers; no training.
- Initial retrieval fixed at dense20/title30/preselection100. Extract at most2 new indexed entity/title mentions absent from the claim using top3 anchor sentences; filter generic/ambiguous/nested mentions. Direct new-title lookup first; if a selected mention has only existing pages, bge-m3 searches `entity + lexically least-covered claim clause` (fallback top5). At most2 new pages total.
- Preserve original100 candidates/scores; append at most20 sentences from bridge pages using full-claim lexical preselection. Rerank new sentences against the unchanged full claim, deduplicate with stable tie handling, then select top5. No blanket per-page quota and no whole-anchor query concatenation.
- Gold labels/evidence never decide bridge routing or queries. Trace per-claim anchors, entities, queries, new pages and changed top5. Compare candidate/preselection/top5/token-visible coverage, strict scores and gained/lost cases; report prior fixed selection/audit partitions separately when manifest exists. No audit-based automatic selection.
- Control disables bridges under a separate `submission-11b-control*` prefix. Experimental output is `submission-11b.csv`, with bridge trace/summary, standard diagnostics and comparison JSONs.
- Risks: false bridge mentions, incomplete aliases, bad anchors, lexical clause proxy failure, distractor top5 replacements. This differs from prior blanket multi-hop but remains untested; no score gain claimed.
- Validation passed: actual pure-function entity/title/fallback logic, negation preservation, page limits, dedup/stable ties, notebook schema/code, model artifact preflight and no training calls. Full inference has not run.


## Submission11 completed — contrastive continuation falls back (2026-11-08)

- All2543 annotation-backed pairs passed runtime eligibility/token visibility; no dev/test pair labels used.
- Both models selected update0. RoBERTa strict selection hits382 at start, then374/373/382/372; MacBERT386, then379/376/384/380. Tie policy keeps baseline.
- Ensemble selection387/515 ties baseline; fallback activated. Overall accuracy0.7700, strict CFEVER0.7383, multi-page147/244. Selection/audit metrics unchanged; canonical evidence matches3000/3000.
- Verified `submission-11.csv` identical to archived sub8 in all6000 parsed rows. Do not upload as a new candidate; no new public score is recorded.
- Interpretation: contrastive continuation at these settings produced no selected-checkpoint gain, not proof that all contrastive methods fail. No zero-pair-loss continuation control exists. Next independent experiment is sub11b bridge retrieval.


## Completed submission11 archived (2026-11-08)

Moved the completed sub11 notebook to `past_notebooks/` and its `submission-11.csv`/`submission-11-*` outputs to `bert_student_output/past_submissions/`. Kept sub11b notebook/outputs, shared contrastive-training data, model checkpoints and probability caches in place.


## Submission 12 bounded bridge selection (prepared, 2026-11-09)

- New root notebook `NLP_HW3_NTHU_115065538_submission12.ipynb`; inference only. Keep sub11b bridge proposal and exact sub8 models/initial retrieval.
- Start with reconstructed original top5, protect its top1 anchor, admit at most ONE genuinely new bridge sentence by replacing the weakest non-anchor original only if score gap>0.5. Preserve at least4 original sentences when5 exist. Short pools fill at most1 vacancy. No gold-based routing, ratio/margin search or class offsets.
- Score margin is a fixed heuristic in reranker positive-minus-negative logit units, not calibrated confidence. This could reduce distractor damage but also prevent necessary two-sentence bridges; no gain promised.
- Diagnostics store accepted/rejected replacement reasons, score gaps, evidence coordinates, stage gains/losses, full/multi-page strict scores, class recall and fixed selection/audit reporting. Comparisons to both sub8 and unrestricted11b are saved when available. Bridge-disabled control has distinct prefix.
- Outputs `submission-12.csv`, bridge summary/trace, standard dev/gold/partition reports and `submission-12-vs-sub8.json`/`submission-12-vs-sub11b.json`. All prior outputs remain intact.
- Validation: schema/code, exact model preflight, no training calls; margin ties, anchor preservation, one-replacement/four-original bounds, duplicates, empty/short pools and81 randomized pool-size cases. Full inference not run.


## Submission12 completed — bounded bridge selection (2026-11-09)

- CSV validated:6000 IDs in order, recognized labels, valid evidence and nonempty evidence for verifiable predictions. Public LB not supplied.
- Accuracy **0.7720**, strict CFEVER **0.7393**, evidence R@5 **0.8870**. Sub8 reference0.7700/0.7383/0.8875; sub11b0.7737/0.7407/0.8855.
- Multi-page complete top5 groups **98/244**, vs97 for11b and95 for8. Multi-page strict correct **83/244**, vs82 for11b and79 for8. Multi-page label correct153/244, same as11b.
- Restriction improves evidence recall vs11b but loses4 overall strict-correct claims: supports strict+1, refutes−1, NEI−4. NEI recall0.781→0.777.
- Selection strict389/515 matches11b; audit strict1829/2485 (0.7360) vs1833/2485 (0.7376) for11b. No measured overall advantage over unrestricted11b; differences are small.
- Accepted1080 dev and2719 test replacements with margin0.5; candidate page/preselection coverage unchanged179/169. Original sub8 top5 coverage gains9, loses6 (net+3).
- Keep11b ahead of12 on current strict-dev evidence; neither exceeds sub6's0.7450. Avoid promoting this fixed restriction as a demonstrated score improvement.


## Paired sub12 versus11b case audit (2026-11-09)

- Confirmed identical initial evidence, bridge entity plans and bridge pages across all dev/test claims. Selection changes581 dev evidence sets,15 labels:4 fixes/9 breaks/2 wrong-to-wrong. Strict5 fixes/9 breaks yields−4 net.
- Main class regression is NEI:1 fix,5 breaks. Illustrative cases:15874 loses useful Germany/Stuttgart context;24185 restores ZhangXueliang birthplace evidence;28678 retains similarly named wrong-school facts;31444 removes misleading talent-show versus election association.
- Test full evidence differs1803/6000, labels17/6000; correctness unavailable. No test changes labeled as confirmed errors.
- [Detailed comparison](analysis/sub12_vs_11b/REPORT.md) and per-case artifacts saved. No submissions changed.


## Submission11b public result and daily budget (2026-11-09)

- Public LB **0.88100**, user-reported: −0.00700 vs sub8 (0.88800), −0.00900 vs sub4 (0.89000), −0.00200 vs sub6 (0.88300).
- User reports **two submission slots remaining today**. Recommend preserving them rather than uploading sub12, whose strict dev/audit results are below11b. No new experiment has established a public improvement over sub4/sub8.
- Bridge retrieval improved candidate coverage but only slightly improved final evidence/dev strict scoring, and did not improve this public result. Further proposals need measured validation before spending the remaining slots; do not tune to public score alone.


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


## Local LLM baseline prepared (2026-11-09)

`llm_baseline.ipynb`: local Qwen2.5-7B-Instruct, frozen inference on all 3000 dev claims using saved sub6 evidence and simplified titles. Constrained next-token A/B/C scoring, no training or gold in prompts. Separate outputs in `bert_student_output/llm_baseline/`; optional test export disabled. Initial agent execution stopped at user request before completion; partial notebook outputs cleared, GPU released. User will execute the notebook. No completed metrics or public score recorded.


## Multi-model LLM baseline prepared (2026-11-09)

`llm_baseline.ipynb` now accepts a MODELS list, defaulting to local unquantized Qwen2.5-7B-Instruct, Qwen3-4B-Instruct-2507 and Mistral-7B-Instruct-v0.3. Sequential inference with GPU cleanup, per-model output directories/caches, comparison CSV and explicit failure reporting. Same saved sub6 evidence and constrained A/B/C task across models; common single-user instruction with native templates. Tokenizers/templates/single-token answer choices verified; no model inference run for this revision, per user preference.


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


## Submission 13: Erlangshen-DeBERTa-v2-710M with simplified-Chinese input (2026-11-09)

Notebook `NLP_HW3_NTHU_115065538_submission13.ipynb`. Adds `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese` (encoder, 710M) as a fourth classifier. It was rejected earlier for 20.6% `[UNK]`; converting claims and evidence with OpenCC `t2s` reduces this to 0.21%. Trained on the exact sub-6 classifier examples (33,255, balanced), sub-6 dev/test evidence, 2 epochs, batch 4 × accum 4, max length 512, LR 1e-5 (sub 6: 2e-5), seed 2026. The fp16 checkpoint must be loaded as fp32; otherwise AdamW writes NaN on the first update. No LLM is used anywhere.

| Dev, sub-6 evidence | Accuracy | Strict CFEVER | vs sub 6 strict fixed / broken |
|---|---:|---:|---:|
| Sub 6 | 0.7767 | 0.7450 | — |
| DeBERTa alone (epoch 1 / 2) | 0.7580 / 0.7650 | 0.7253 / 0.7327 | — |
| **Sub 13: equal 4-model average (submitted)** | 0.7760 | **0.7450** | +34 / −34 |
| Sub-6 ensemble 50 : DeBERTa 50 (comparison) | 0.7773 | 0.7447 | +69 / −70 |

- **Public LB 0.88700** (user-reported, `submission-13-deberta-plus-sub6.csv`): +0.004 vs sub 6, −0.001 vs sub 8, −0.003 vs sub 4. 87/6000 test labels differ from sub 6; the public gain is about 4 claims, within noise.
- Interpretation: DeBERTa matches the RoBERTa/MacBERT-large members rather than exceeding them; adding it reshuffles correct claims without a dev gain. Classifier size is not the limiting factor.
- Context diagnostic (not submittable): Qwen2.5-7B LoRA on the same examples scores 0.736 (epoch 1) / 0.751 (epoch 2) dev accuracy, below the BERT ensemble. Main remaining strict losses for sub 6: 230 supports/refutes claims without a complete gold group in the top 5 (multi-page claims only 39% covered) and 535 label errors with complete evidence, half refutes ↔ NEI.


## Submission 14: DeBERTa-710M reranker, averaged with the sub-6 RoBERTa reranker (2026-11-10)

Notebook `NLP_HW3_NTHU_115065538_submission14.ipynb` (run manually by the user). Trains `Erlangshen-DeBERTa-v2-710M-Chinese` as a cross-encoder reranker (t2s input, fp32 load, LR 1e-5, 2 epochs) on sub-6-style pairs (173,912 pairs / 28,328 positives; pair order is now deterministic via sorted gold, because sub 6 used set order affected by hash randomization). Output: `rerank_round1_Erlangshen-DeBERTa-v2-710M-Chinese-t2s_23dd55c67189`. Arm choice was fixed in advance: switch from RoBERTa only if dev R@5 gains ≥ 0.005.

| Dev evidence | R@1 | R@5 | R@10 | multi-page R@5 |
|---|---:|---:|---:|---:|
| RoBERTa (sub 6, frozen) | 0.4875 | 0.8850 | 0.9170 | 0.393 |
| DeBERTa | 0.5030 | 0.8920 | 0.9210 | 0.393 |
| **Average (z-scored, chosen)** | 0.5015 | **0.8955** | 0.9215 | 0.406 |

Four classifiers (sub-6 three + sub-13 DeBERTa, no retraining) on the new evidence: individual dev accuracy 0.764 / 0.768 / 0.778 / 0.774; equal average **accuracy 0.7807, strict 2247/3000 = 0.7490** vs sub 13 0.7450 (+12 net: 49 fixed / 37 broken; sign test p ≈ 0.24). Multi-page strict unchanged at 72/244. Class recall S/R/N 0.821 / 0.727 / 0.794. Test: 99/6000 labels differ from sub 13; label counts NEI 2114 / S 1982 / R 1904. Best strict dev so far, but the gain is not statistically separable from noise. **Public LB 0.88700** (user-reported), identical to sub 13 despite 99 label and 3,401 evidence changes on test; files archived in `past_submissions/`.


## Submission 15: classifiers retrained on sub-14 (averaged) reranker contexts (2026-11-10)

Notebook `NLP_HW3_NTHU_115065538_submission15.ipynb` (sub-4 layout, run manually). Train claims are reranked with the sub-14 averaged reranker (RoBERTa + DeBERTa, z-scored with dev stats); the sub-6 classifier recipe is rebuilt unchanged (33,255 examples; claims/labels identical to sub 6; 23,332 contexts changed). All four classifiers retrained from scratch. Dev/test evidence verified identical to sub 14, so differences come only from the classifiers.

| Dev (same evidence) | Accuracy | Strict | Multi-page strict | Recall S/R/N |
|---|---:|---:|---:|---:|
| Sub 14 | 0.7807 | 0.7490 (2247) | 72/244 | 0.821/0.727/0.794 |
| **Sub 15 (predeclared)** | **0.7850** | **0.7530 (2259)** | 70/244 | 0.826/0.721/0.808 |
| Sub 14 + 15 eight-model (reference only) | 0.7853 | 0.7540 (2262) | 72/244 | 0.826/0.725/0.805 |

Members: RoBERTa-L 0.7640→0.7570, MacBERT-L 0.7680→0.7667, Erlangshen-NLI 0.7780→0.7727, DeBERTa-710M 0.7740→0.7760. Individual members are mostly slightly worse, yet the ensemble is better: retraining changed which errors members make. Vs sub 14: 63 strict fixed / 51 broken (sign test p ≈ 0.30). Gain is in NEI recall (+0.014); refutes recall −0.006. Test: 135 labels differ from sub 14 (eight-model: 73). Best strict dev so far; gain still within noise. **Public LB 0.89000** (user-reported, `submission-15.csv`): +0.003 vs sub 13/14 (0.88700), ties sub 4 for the best recorded public score.


## Classifier candidates considered for submission 16 (2026-11-10, not run)

Checked on Hugging Face before choosing a fifth classifier. `ckip/albert-xxlarge-zh` and `IDEA-CCNL/Erlangshen-UER-DeBERTa-v2-970M-Chinese` do not exist (CKIP publishes only ALBERT tiny/base; IDEA's Chinese DeBERTa-v2 sizes are 97M/186M/320M/710M/1.4B, and 1.4B exceeds the 1B limit). `ckiplab/bert-base-chinese` (102M; use the plain checkpoint, not `-ws/-pos/-ner`) is expected to be clearly weaker than the 710M member and was not added. `hfl/chinese-lert-large` is a drop-in candidate (same tokenizer as RoBERTa-wwm) but likely correlated with RoBERTa/MacBERT; best tested as a swap for MacBERT. `hfl/chinese-pert-large` has mixed published results on classification. `Erlangshen-ZEN2-668M` needs IDEA's `fengshen` code (no transformers support). Chosen: `microsoft/mdeberta-v3-base` for architectural/pre-training diversity.


## Submission 16 prepared: + mDeBERTa-v3-base (2026-11-10, not run)

Notebook `NLP_HW3_NTHU_115065538_submission16.ipynb` (sub-4 layout). Sub 15 unchanged plus `microsoft/mdeberta-v3-base` (LR 2e-5, bf16 autocast, fp32 weights) as a fifth classifier; equal five-way average, no member selection, no offsets. The four sub-15 members keep identical fingerprints/filenames, so their weights and probabilities are reused and only mDeBERTa trains (~1 h).

Tokenizer check on CFEVER training text: mDeBERTa's multilingual SentencePiece vocabulary covers traditional characters, but full-width punctuation (：，（）；) is all `[UNK]` (6.56% of tokens). OpenCC t2s makes it slightly worse (7.03%); Unicode NFKC brings it to 0.10% (RoBERTa-L: 0.42%), so inputs are NFKC-normalised, traditional script kept. Loading the tokenizer requires `protobuf`.

Predeclared rule: upload `submission-16.csv` only if strict dev ≥ 0.7580 (sub 15 + 0.005); otherwise keep sub 15 as the final pick.


## Repository cleanup and requirements (2026-11-10)

Moved the sub-12-blend/13/14 notebooks to `past_notebooks/`, the LLM notebooks to `past_notebooks/llm_diagnostics/`, sub-15 outputs to `bert_student_output/past_submissions/`, and 11 GB of sub-1–12 checkpoints/caches that no active notebook reads to `bert_student_output/archive/` (nothing deleted; see its README). Removed the empty `backup/` folder. `.gitignore` now ignores page embeddings in subfolders. `requirements.txt` adds `opencc==1.4.2` and `protobuf==7.36.2`.


## Error analysis of submission 15: dev and test (2026-11-10)

Dev (sub-15 ensemble, sub-14 evidence):
- Confidence is well calibrated: 1,809 claims with max prob ≥ 0.9 are 89.3% correct; 609 claims < 0.7 are ~53% correct. Members split on 701 claims (56.1% correct) vs unanimous 2,299 (85.3%).
- Claims needing ≥ 2 pages (244): label accuracy only 0.566, strict 0.287, so the label is wrong too, not just the evidence. Claims needing ≥ 2 sentences: strict 0.652.
- Refutes with complete evidence: 0.748 accuracy (supports: 0.873), so about 228 refutes are misread with the right evidence in hand.
- 209 S/R claims lack complete evidence: 128 because a gold page never reaches the top 5, 81 because the page is present but a sentence is missing.
- Gold NEI predicted S/R (192) have top reranker scores like real evidence (11.34 vs 11.50): NEI claims sit next to related sentences.
- 124 claims are predicted S/R with incomplete evidence, and none is gold NEI, so NEI thresholds/offsets cannot gain strict score.
- Numbers or negation in the claim are not harder. Weakest domains: 自然科學 (strict 0.689), 生活 (0.696).

Test:
- The ensemble is much more confident on test (mean max prob 0.931 vs 0.860 dev; 4/4 members agree on 89.4% vs 76.6%). Applying dev calibration predicts test label accuracy ≈ 0.84 and strict ≈ 0.82. This is part of why public scores (~0.89) exceed dev.
- Not explained by train overlap: test and dev have the same nearest-train-claim similarity (median char-bigram cosine 0.21) and similar overlap of top evidence with train gold sentences (2.6% vs 1.5%).
- Predicted label shares are the same as on dev. Subs 4/6/8/13/14/15 agree on 5,523/6,000 test labels; only about 80 contested claims fall in the 17% public split, which explains the flat leaderboard.

Ideas checked:
- **Sibling claims:** dev keeps the 7 claims written from each source passage together (97.6% of S/R claims have a dev sibling sharing a gold sentence). True siblings' top 5 would complete evidence for 75/209 claims, but siblings detected from predictions give no gain (−2 to −37 strict). Dropped.
- **Wikipedia hyperlinks:** `wiki_pages.jsonl` stores (anchor, target) pairs after each sentence, and the pipeline ignores them. For 57 of the 128 page-missing claims, the missing gold page is linked from the claim's own top-3 evidence sentences (median 5 linked pages per claim). This bounds what a link-following second hop can recover; it still needs the linked page's sentence to rank into the top 5.


## Submission 16 results: + mDeBERTa (2026-11-10, not uploaded)

The four sub-15 members were retrained rather than reused: unranked gold sentences in `gold_first_evidence` tie and keep Python set order, which changed one training context (23,331 vs 23,332 changed) and therefore the fingerprints. The comparison below uses this run's retrained four-model ensemble.

| Dev (sub-14 evidence) | Accuracy | Strict | Multi-page strict | Recall S/R/N |
|---|---:|---:|---:|---:|
| Sub 15 four-model (retrained in this run) | 0.7820 | 0.7503 (2251) | 70/244 | 0.833/0.705/0.808 |
| Sub 16 five-model | 0.7863 | 0.7527 (2258) | 74/244 | 0.840/0.720/0.799 |
| Sub 15 as uploaded | 0.7850 | 0.7530 (2259) | 70/244 | 0.826/0.721/0.808 |

mDeBERTa alone: 0.7560, the weakest member. Vs its own four-model arm: 37 fixed / 30 broken. Below the predeclared 0.7580 rule and 1 claim below the uploaded sub 15, so not uploaded. Test: 120 labels differ from sub 15.


## Submission 16b: hyperlink second hop (2026-11-10)

Notebook `NLP_HW3_NTHU_115065538_submission16b.ipynb`. Sub-15 pipeline frozen (retrieval, rerankers, the four uploaded classifiers pinned by path). For each claim, link targets of the top-3 evidence sentences that are not among its top-5 pages become hop pages; 20 bigram-preselected sentences from them are scored by both rerankers (same dev z-score stats). The best hop sentence replaces slot 5 only if it scores higher. Only claims whose evidence changed are re-classified; the rest keep sub 15's probabilities (verified to reproduce `submission-15.csv`).

- Hop pages per claim: dev 3.5, test 2.2. Claims with hop candidates: dev 2014/3000, test 3396/6000. Upper bound recall 0.9215.
- Slot 5 replaced: dev 960/3000, test 1880/6000.
- Dev Evidence R@5 0.8955 → 0.9030 (+0.0075, rule +0.005 → hop adopted). Complete evidence gained 23, lost 8. Multi-page R@5 0.406 → 0.488. Document R@5 0.9395 → 0.9535.

| Dev | Accuracy | Strict | Multi-page strict | Recall S/R/N |
|---|---:|---:|---:|---:|
| Sub 15 | 0.7850 | 0.7530 (2259) | 70/244 | 0.826/0.721/0.808 |
| **Sub 16b** | 0.7850 | **0.7557 (2267)** | **86/244** | 0.828/0.719/0.808 |

Vs sub 15: 23 strict fixed / 15 broken. Test: 33 labels and 889 evidence fields differ from sub 15. Best strict dev so far. **Public LB 0.88800** (user-reported), −0.002 vs sub 15: about 2 of ~1,000 public claims, within noise, and the public score cannot see most of the evidence changes. Files in `past_submissions/`.


## Submissions 17 and 17b prepared (2026-11-10, not run)

Both keep sub 16b's dev/test evidence (asserted identical to `submission-16b-evidence.json`), so differences come only from the classifiers. Same predeclared rule for both: upload only if strict dev ≥ sub 16b + 9 (≥ 2276/3000); otherwise keep sub 16b. If both pass, take the higher.

- **Sub 17** (`NLP_HW3_NTHU_115065538_submission17.ipynb`): the hop is applied to the 24,012 training claims with the same rule (train hop scores cached as `rerank_scores_sub17_*_trainhop*`), the sub-6 recipe is rebuilt on those rankings, and the four classifiers are retrained (`cls_model_sub17_*`). `gold_first_evidence` now breaks rank ties by (page, sentence id) instead of set order. The control arm rebuilds sub 16b's probabilities and asserts they reproduce `submission-16b.csv`. A 16b+17 eight-model CSV is written for reference only. About 5 h.
- **Sub 17b** (`NLP_HW3_NTHU_115065538_submission17b.ipynb`): the four uploaded sub-15 classifiers plus the four sub-15 copies that sub 16 retrained (dev agreement 0.90–0.93 with the originals), equally averaged. No training; only the claims whose evidence the hop changed are re-run. mDeBERTa excluded. About 30–45 min; can run alongside sub 17.


## Disk cleanup (2026-11-10)

Deleted `bert_student_output/archive/` (21 GB: checkpoints and probability caches of submissions 1–14 and the sub-16 mDeBERTa) and the LLM diagnostic outputs `llm_baseline/` and `llm_finetuned_sub6/`. Kept everything the final picks (sub 16b, and sub 15 whose classifiers it loads) and the pending subs 17/17b read. Sub 15's optional comparison with the sub-6 training examples now prints "skipped". Old notebooks in `past_notebooks/` would retrain if rerun.


## Submission 15/16 variants reorganised (2026-11-10)

- Notebooks 15, 16 and 16b moved to `past_notebooks/submission15-16/`; the root keeps only 17 and 17b (still to run).
- Outputs grouped into `past_submissions/submission-15/` (main, eight-model, diagnostics), `submission-16/` (not uploaded) and `submission-16b/` (uploaded; CSV, evidence, diagnostics).
- The four sub-15 classifier copies retrained during the sub-16 run renamed `cls_model_sub15_*` → `cls_model_sub15r_*` (probabilities `cls_probs_sub15r_*`), so the uploaded sub-15 models (`cls_model_sub15_*`) are unambiguous.
- Path updates: the 16b notebook's `SUB15_SUBMISSION` (source only, outputs unchanged); 17/17b regenerated from their builders (not yet run). The past sub-16 notebook finds its members by fingerprint, so it would retrain them if rerun.


## bert_student_output and submissions 1–14 reorganised (2026-11-10)

- `bert_student_output/` now has `models/{retriever,rerankers,classifiers}/`, `cache/{rerank_scores,cls_probs}/` and `past_submissions/`. Notebooks 15, 16b, 17 and 17b were updated by `analysis/notebook_builders/relayout_outputs.py` (code only). Cache keys that hashed a model path still use the old top-level path, so every existing reranker-score and classifier-probability cache is reused; verified by running each notebook's parameter cell (all pinned files found) and comparing the key paths.
- `past_submissions/` holds one folder per submission (`submission-1/` … `submission-16b/`; variants such as 10-preselect200, 12-blend and 13-deberta sit in their parent's folder; 10b, 11b and 16b have their own). All references in notebooks, analysis scripts, builders and README were rewritten.
- `past_notebooks/` grouped by phase: `submission04-09/`, `submission10-12/`, `submission13-14/`, `submission15-16/`, plus `backup/` and `llm_diagnostics/`.


## Submission 17b results: 8-model seed ensemble (2026-11-10)

Notebook `NLP_HW3_NTHU_115065538_submission17b.ipynb` (run manually, about 30 min). Sub-16b evidence (asserted identical), classifiers = the four uploaded sub-15 models (group A) + the four sub-15 copies retrained during the sub-16 run (group B, `cls_model_sub15r_*`), equal average. Group A reproduces `submission-15.csv` and `submission-16b.csv` exactly. Only the 960 dev / 1,880 test claims whose evidence the hop changed were re-classified.

| Dev (same evidence) | Accuracy | Strict | Multi-page strict | Recall S/R/N |
|---|---:|---:|---:|---:|
| Sub 16b (group A) | 0.7850 | 0.7557 (2267) | 86/244 | 0.828/0.719/0.808 |
| Group B alone (reference) | 0.7850 | 0.7550 (2265) | 85/244 | 0.840/0.707/0.808 |
| **Sub 17b (A + B)** | **0.7873** | **0.7590 (2277)** | 85/244 | 0.836/0.721/0.805 |

- Members on hop evidence, A / B: RoBERTa-L 0.7567 / 0.7643, MacBERT-L 0.7647 / 0.7613, Erlangshen-NLI 0.7713 / 0.7713, DeBERTa-710M 0.7780 / 0.7873 (best single model so far). Dev agreement between the two copies of each model: 0.918 / 0.900 / 0.933 / 0.929.
- Vs sub 16b: 32 strict fixed / 22 broken (net +10; sign test p ≈ 0.2). The gain is in supports recall (+8 claims); refutes +2, NEI −3, multi-page −1. Neither group is better on its own (2267 vs 2265): the gain comes from averaging two training runs, not from a better set of weights.
- Predeclared rule (strict ≥ 16b + 9 = 2276): passed by 1 claim → upload `submission-17b.csv`. Test: 53 labels differ from sub 16b (about 9 in the public split), evidence identical; label counts NEI 2130 / S 1991 / R 1879.
- Public LB: **0.888** (user-reported 2026-11-11), same as sub 16b. The 53 test labels that differ from 16b (about 9 in the public split) moved the public score by less than one claim, net. Sub 15 (0.890) is still the best public score; 17b remains the best on strict dev. Files in `past_submissions/submission-17b/`.


## Upload threshold raised (2026-11-10)

Set by the user after sub 17b (strict 0.7590, 2277/3000) passed its rule: from now on an experiment is uploaded only if strict dev ≥ the current best + 0.005 (15 claims). For sub 17 (still running when this was set) and later: **strict ≥ 0.7640 (2292/3000)**. The sub-17 notebook's printed rule still says 2276 (it was built earlier); apply 2292 instead (edit `need = 2292` in section 5, or compare by hand). Run-to-run noise from retraining the same setup is 2–8 claims, so the old +9 bar was barely above noise; +15 makes a pass more meaningful.


## Submission 17 results: classifiers retrained on hop contexts (2026-11-11)

Notebook `NLP_HW3_NTHU_115065538_submission17.ipynb` (run manually, 2026-11-10 → 11-11 00:18). The training-set hop ran with the same rule as dev/test: 3.1 hop pages per claim, candidates for 15,924/24,012 claims, slot 5 replaced for 7,709/24,012 (32%, the same share as dev 960/3,000). Train Evidence R@5 0.9534 → 0.9606 (reference only; the rerankers were trained on these claims). Training data rebuilt with the sub-6 recipe: 33,255 examples, 11,085 per class, same augmentation counts as sub 15. Dev/test evidence verified identical to sub 16b (per claim), so only the classifiers differ.

Run note: the first pass of the training cell stopped silently after the third model (Erlangshen-NLI, 21:55); its output was lost because the cell's type was switched to markdown and back while it was running, so the cause is unknown. Rerunning the cell loaded the three cached models and trained only DeBERTa-710M, which finished normally (epoch-2 loss 0.313).

| Dev (same evidence) | Accuracy | Strict | Multi-page strict | Recall S/R/N |
|---|---:|---:|---:|---:|
| Sub 17b (current best) | 0.7873 | 0.7590 (2277) | 85/244 | 0.836/0.721/0.805 |
| Sub 16b | 0.7850 | 0.7557 (2267) | 86/244 | 0.828/0.719/0.808 |
| **Sub 17** | 0.7803 | **0.7503 (2251)** | 86/244 | 0.824/0.721/0.796 |
| Sub 16b + 17, 8-model average (reference) | 0.7827 | 0.7537 (2261) | 84/244 | 0.823/0.723/0.802 |

- Members, sub 16b → 17 (single-model dev accuracy): RoBERTa-L 0.7567 → 0.7543, MacBERT-L 0.7647 → 0.7643, Erlangshen-NLI 0.7713 → 0.7700, DeBERTa-710M 0.7780 → 0.7747. All four slightly lower; the 17b retrained copies (0.7643 / 0.7613 / 0.7713 / 0.7873) bracket or beat them.
- Vs sub 16b: 48 strict fixed / 64 broken (net −16); vs sub 17b −26. Multi-page strict unchanged (86/244), so matching the training contexts to the hop did not help the claims the hop was meant for. Losses are mostly NEI recall (0.808 → 0.796).
- Unlike the sub-15r copies (17b), adding the sub-17 models to the sub-16b ensemble lowers the score (2261 < 2267): these models are not just another seed of the same quality.
- Upload rule (strict ≥ 0.7640, 2292; the notebook printed the old 2276 rule): **fails by 41 claims → not uploaded.** Test: 119 labels differ from sub 16b (`submission-17.csv`), 56 for the 8-model variant (`submission-17-eight-model.csv`, reference only).
- Conclusion: the train-time hop is a dead end. Most training inputs are unchanged, and where slot 5 was replaced the extra (usually non-gold) sentence seems to act as noise rather than as useful context. Sub 17b remains the candidate. Files in `past_submissions/submission-17/`.


## Error analysis of 17b and submissions 18 / 18b prepared (2026-11-11)

**Error analysis** (`analysis/error_analysis_17b/`; CPU only, from saved caches; reproduces 17b dev accuracy 0.7873 and strict 2277 exactly). Of the 723 lost strict points:

| Cause | Claims | Share |
|---|---:|---:|
| Wrong label, gold already in top 5 | 334 | 46% |
| Wrong label on gold-NEI claims | 195 | 27% |
| Wrong label, gold not in top 5 | 109 | 15% |
| Right label, gold not in top 5 | 85 | 12% |

- Of the 334, refutes → NEI is the largest group (140), mostly implicit contradictions, e.g. "taught at" vs "graduated from".
- Some supports → refutes cases look like label noise.
- Retrieval upper bound: about +32, if every gold group at rank 6–10 moved into the top 5.
- The 8 members all agree on 2,146 claims (accuracy 0.873). On the other 854 claims accuracy is about 0.57.

**User rule (2026-11-11):** public external datasets, pretrained checkpoints and synthetic training data are allowed. Each must name its source, and any download must happen in the notebook code.

**Submission 18** (`build_nb18.py`):
- Retrieval, reranking and hop evidence are identical to 16b/17b.
- Adds a third group of the four classifiers (group C), trained with the exact sub-15 recipe (no training-set hop). The classifier seed is 2027 (shuffling and initialisation); augmentation still uses seed 2026.
- Prediction: 12-model average of A + B (reconstructed from caches; asserted to reproduce `submission-16b.csv` and `submission-17b.csv`) + C.
- `gold_first_evidence` uses the deterministic tie order from sub 17, so cache fingerprints stay stable across kernel restarts.
- Target: the 854 claims where the 8 members disagree.

**Submission 18b:**
- Same as 18, but RoBERTa-L, MacBERT-L and DeBERTa-710M first get 1 epoch of OCNLI warm-up:
  - Data: OCNLI, Hu et al. 2020, from the official CLUEbenchmark GitHub. The notebook downloads it with `requests` (urllib fails SSL verification on this machine): 50,437 training pairs after dropping the 49 marked "-".
  - Labels: entailment → supports, contradiction → refutes, neutral → NEI; the classification head is kept for the CFEVER step.
  - Text converted to Traditional Chinese with s2t.
  - Max length 128, batch 32, lr 2e-5 (1e-5 for DeBERTa).
  - OCNLI dev accuracy is printed as a check.
- The group-N Erlangshen-NLI shares its fingerprint and files with 18's group C.
- Target: the 334 errors where the gold evidence is in the top 5 but the label is wrong.

**Shared rule for 18 and 18b:**
- Upload only if strict dev ≥ 2292 (17b + 0.005).
- Section 5 also reports the new group alone against A (2267) and B (2265).


## Submissions 17 / 17b tidied up (2026-11-11)

- Notebooks 17 and 17b moved to `past_notebooks/submission17/`. The root now holds only 18 and 18b, both running since 07:20.
- Outputs were already in `past_submissions/submission-17/` (not uploaded) and `submission-17b/` (uploaded).
- Public LB for 17b recorded: 0.888, same as 16b. **17b is the current final pick:** best strict dev at 2277, and its public score is within noise of sub 15's 0.890.
- Nothing deleted:
  - 18/18b read the sub-15, `sub15r` and sub-17b caches plus the 16b/17b CSVs.
  - `cls_model_sub17_*` (6.6 GB) and the sub-17 train-hop rerank caches are read by nothing now but were kept; disk has 867 GB free.
- The builder scripts keep their build-time source paths, as a record.


## Submission 18b results: OCNLI warm-up (2026-11-11)

| Arm | Accuracy | Strict | Refutes recall |
|---|---:|---:|---:|
| 17b (A+B, control, reproduced) | 0.7873 | 2277 | 0.721 |
| **18b (A+B+N, 12 models)** | 0.7883 | **2283** | 0.728 |
| N alone (warm-up group) | 0.7847 | 2271 | 0.734 |
| A alone (16b) | 0.7850 | 2267 | 0.719 |
| B alone | 0.7850 | 2265 | 0.707 |

- Member accuracy A / B / N: RoBERTa-L 0.7567 / 0.7643 / 0.7673; MacBERT-L 0.7647 / 0.7613 / 0.7720; Erlangshen-NLI (no warm-up) 0.7713 / 0.7713 / 0.7727; DeBERTa-710M 0.7780 / 0.7873 / 0.7860.
- OCNLI dev accuracy after the 1-epoch warm-up: RoBERTa 0.7715, MacBERT 0.7922.
- Against 17b: 28 claims fixed, 22 broken (net +6). Test: 47 labels differ from 17b.
- **Rule (≥ 2292) failed by 9.** The user uploaded it anyway for reference: **public LB 0.882** (user-reported 2026-11-11), against 0.888 for 17b. Only 47 test labels differ from 17b (about 8 in the public split), so the -0.006 means about 6 of those few public claims went the wrong way. On a sample that small this is noise, not evidence the warm-up hurts, and it doesn't change the pick. 17b stays the final pick.
- Reading:
  - The warm-up helped as targeted, but only a little. N is the best 4-model group (+4 to +6 over A and B), and refutes recall rises to 0.734 against 0.707–0.719.
  - The two BERT-style members gained about +0.007–0.011 accuracy; DeBERTa did not gain (0.7860 vs 0.7780 / 0.7873).
  - In the 12-model average the gain shrinks to +6, which is within seed noise.
- Run notes:
  - 18 and 18b first ran at the same time. 18b ran out of GPU memory at DeBERTa-710M and was rerun alone.
  - The Erlangshen-NLI file is shared and was written by both runs, so group N's copy may be either run's (they differ by 0.001 in accuracy).
  - Sub 18 has not finished: its RoBERTa, MacBERT and NLI members are saved, its DeBERTa member is not.
- Files: `past_submissions/submission-18b/`.


## First sub-19 design: larger NLI warm-up (2026-11-11, dropped before running)

`analysis/notebook_builders/build_nb19.py`, built from the 18b notebook.

- **Idea:** 18b showed the warm-up direction works (best 4-model group, higher refutes recall) but the effect was too small. Sub 19 uses about 9× more NLI data.
- **New group W:**
  - RoBERTa-L, MacBERT-L and DeBERTa-710M warm up for 1 epoch on OCNLI + CMNLI: 50,437 + 391,783 = 442,220 pairs, merged and shuffled.
  - Same mapping and hyperparameters as 18b: max length 128, batch 32, lr 2e-5 (1e-5 for DeBERTa), s2t conversion.
  - Then the sub-15 CFEVER fine-tune.
  - Erlangshen-NLI: no warm-up, retrained with the new seed so it is not a duplicate of 18/18b's copy.
  - Classifier seed 2028.
- **CMNLI source:** CLUE benchmark (Xu et al., COLING 2020), `https://storage.googleapis.com/cluebenchmark/tasks/cmnli_public.zip`, downloaded in code with `requests`. It is a Chinese translation of MNLI + XNLI. Cited in the intro, the parameter cell, section 4 and the References.
- **Prediction (predeclared):** 16-model average A + B + N + W, where N is 18b's group read from its probability caches. The notebook asserts that A, A+B and A+B+N reproduce the 16b, 17b and 18b CSVs; a CPU dry run confirmed all three.
- **Reference arms:** A+B+W (OCNLI+CMNLI vs 18b's OCNLI-only group) and W alone against N (2271), A (2267) and B (2265).
- **Rule:** upload only if A+B+N+W strict dev ≥ 2292.
- **Fixes over 18b:** the stray `2303` output in section 5 is suppressed, and the confusion matrix in the diagnostics JSON is stored with gold labels as rows.
- **Estimate:** warm-up about 3.5–4 h plus fine-tuning about 4 h. Must not run alongside another training notebook (two DeBERTa-710M runs don't fit in GPU memory).


## Why the NLI warm-up was dropped: 18b on dev (2026-11-11)

CPU analysis from saved caches (script in the session scratchpad; numbers reproducible from `cls_probs`).

| Check | Result |
|---|---|
| Same 3 BERT-type members (no DeBERTa, since 18 has none): A / B / C (18, plain seed 2027) / N (OCNLI) strict | 2255 / 2244 / 2252 / 2254. The warm-up gives no group-level gain over a plain new seed |
| Target errors (gold evidence in top 5): refutes → NEI | AB 140, N 135, ABN 138 |
| Same set: refutes → supports / supports → refutes | AB 85 / 53, N 75 / 63. Errors moved toward "refutes" |
| Gold NEI predicted refutes | AB 127, N 134 |
| ABN label errors where all 12 members are wrong | 302 of 635 (62 of the 138 refutes → NEI) |
| Error overlap (Jaccard) | same model A vs B 0.741, A/B vs N 0.684, different models within A 0.593 |

**Conclusion:** the warm-up shifted bias toward refutes rather than teaching implicit contradiction, and more groups trained on the same data can't fix errors that all members share. The OCNLI + CMNLI design was dropped (builder kept as `build_nb19_cmnli_dropped.py`). Sub 19 changes the training data instead.

## Submission 19 prepared: LLM-written implicit refutes (2026-11-11, not run)

`analysis/notebook_builders/build_nb19.py`, built from the sub-18 notebook.

- **User decision (2026-11-11):** an open LLM may generate synthetic training data. Predictions still come only from the <1B encoders.
- **New group G:**
  - Sub-15 recipe and seed 2028, with no warm-up.
  - The 3,972 refutes slots that sub 15 fills with rule edits (3,365 number swaps, 607 antonyms) are filled first with rewrites by `Qwen/Qwen2.5-7B-Instruct` (Qwen2.5 Technical Report, arXiv:2412.15115; Apache-2.0; downloaded in code by transformers).
  - Rule edits stay only as a fallback.
- **Generation (predeclared):**
  - Input: the first 6,000 supports claims in sub 15's shuffled order, each with its gold evidence (title-prefixed, at most 600 chars).
  - Prompt: change one key fact so the claim is contradicted only implicitly; no negation words, no plain antonym swaps, nothing the evidence doesn't cover. Three hand-written examples, not from CFEVER.
  - Greedy decoding, bf16, batch 32. Raw outputs cached in `bert_student_output/data/llm_refutes_<fp>.jsonl`.
  - Filters: first line, prefix and quotes stripped, s2t; drop empty, unchanged, length outside 0.5–2× the original, or more negation characters than the original.
  - Each supports claim gives at most one refutes example, with the original gold evidence.
- **The NEI side and the sampling rng sequence are unchanged from sub 15.**
- **Prediction (predeclared):** A + B + G (12 models). Rule: strict dev ≥ 2292.
- **Section 5 references:**
  - 18b (A+B+N); G alone; N alone.
  - A 3-BERT-member comparison of A / B / C / N / G.
  - Refutes → NEI and NEI → refutes counts, to check G isn't just more refutes-happy.
  - 18b's and 18's groups are read from their caches; A+B+N must reproduce `submission-18b.csv`.
- **Estimate:** LLM generation 20–40 min (plus a 15 GB download on first run) and about 4 h of training. Run alone on the GPU.


## Submission 18 results and sub-18 tidy-up (2026-11-11)

Sub 18 finished at 14:16. The earlier "unfinished" note was wrong: its DeBERTa member did complete.

| Arm | Accuracy | Strict |
|---|---:|---:|
| 17b (A+B, control) | 0.7873 | 2277 |
| **18 (A+B+C)** | 0.7870 | **2277** |
| C alone (seed 2027) | 0.7853 | 2268 |
| A / B alone | 0.7850 / 0.7850 | 2267 / 2265 |

- Member accuracy, C: RoBERTa 0.7583, MacBERT 0.7620, NLI 0.7727, DeBERTa 0.7750.
- Against 17b: 22 fixed, 22 broken. **Rule failed → not uploaded.**
- A third plain-seed group adds nothing, which confirms the 18b analysis: more groups on the same training data are saturated. 18b's N (2271) vs C (2268) puts the OCNLI warm-up at +3, within noise.
- Tidy-up:
  - Notebooks 18 and 18b moved to `past_notebooks/submission18/`.
  - Sub-18 outputs moved to `past_submissions/submission-18/` (18b's were already filed).
  - Nothing deleted: sub 19 reads the sub-18/18b probability caches. The weights (`cls_model_sub18_*`, `cls_model_sub18b_*`, `nli_warm_*`; about 17 GB) are no longer read by anything.
- Sub 19 rebuilt to use the complete group C:
  - The section 5 references now include A+B+C, which must reproduce `submission-18.csv` (it does), and C alone.
  - The 3-member comparison was removed.
  - `build_nb19.py` now reads the moved sub-18 notebook.

**Sub-19 LLM dry run (2026-11-11, 24 random training supports claims, GPU; Qwen now in the HF cache):**
- 18 of 24 pass the filters: 4 rejected for an added negation word, 2 for length. At that rate 6,000 candidates give about 4,500, more than the 3,972 slots.
- Most rewrites are the intended implicit contradictions, e.g. "helped Taksin repel the Burmese invasion" → "helped Taksin invade Burma", and "Australian footballer" → "basketball player".
- About 2 of 18 are not refutes: one is still supported (a paraphrase of the evidence) and one is NEI (adds a year the evidence lacks).
- A second filter was tried and rejected before running: the off-the-shelf Erlangshen-NLI dropped 7 of 18 as "still entailed", but 6 of those were correct subtle contradictions, the very cases sub 19 targets. The small label noise was accepted instead, and the 4.1 markdown says so.


## Submission 19 results (2026-11-11, finished 18:15)

| Arm (dev) | Accuracy | Strict | Refutes recall | NEI recall | Refutes → NEI | NEI → refutes |
|---|---:|---:|---:|---:|---:|---:|
| 17b (A+B, control) | 0.7873 | **2277** | 0.721 | 0.805 | 182 | 127 |
| **19 (A+B+G)** | 0.7877 | 2275 | 0.736 | 0.793 | 169 | 142 |
| G alone (seed 2028) | 0.7803 | 2247 | 0.761 | 0.769 | 150 | 170 |
| C alone (18) / N alone (18b) | 0.7853 / 0.7847 | 2268 / 2271 | 0.732 / 0.734 | 0.795 / 0.797 | 182 / 180 | 136 / 134 |

- Against 17b: 34 fixed, 36 broken. **Rule failed → not uploaded.**
- The LLM refutes did raise refutes recall, but they took it out of NEI: G calls more things refutes instead of telling refutes and NEI apart better. G alone (2247) is the weakest group so far.
- Outputs (`submission-19*.csv/json`) are still in `bert_student_output/`, not yet moved to `past_submissions/`.

## Leaderboard notes (2026-11-11)

- The user reports a private score of 0.874 for the current best, from the TA's backend (official private scores are released on Nov 23).
- The user is certain that an all-NEI file scores 0.6 on the public board. Our test predictions (35.5% NEI overall; 38% in the original-id half of the test set and 33% in the 32000–35000 id half) can't reach public 0.888 if the public set were 60% NEI under the strict metric, so the leaderboard formula is probably not plain strict CFEVER. We are waiting to ask the TA. Nothing was changed because of it.
- Dev breakdown of 17b's 723 strict misses: 194 S/R claims lack a full gold set in the top 5 (160 of them need 2+ sentences); 529 are classifier errors (refutes → NEI 182, NEI → refutes 127, …).

## Sub 19b probe: multi-sentence evidence (2026-11-11, scratchpad only)

- Of the 194 retrieval misses, the missing gold sentences are: in the 100-candidate pool but ranked below 5 (107 sentences; 92 claims where every missing sentence is in the pool, mostly ranks 6–10); on a page that was retrieved but not preselected (34); on a page never retrieved (72); in the hop pool (26).
- Rule-based reselection on the cached reranker scores did not help (evidence coverage, 17b = 1806/2000): capping sentences per page −8 to −191; adding the best sentence from a new page −4 to −19; adding sentence 0 of secondary pages +1 to +2; a coverage-aware greedy bonus at most +2.
- Now probing a learned conditional reranker (claim + top sentence → next sentence; AdMIRaL-style, Aly & Vlachos, EMNLP 2022), trained from the sub-6 RoBERTa reranker on train claims with 2+ sentence gold sets, with its weight tuned on 2,000 held-out train claims. A 19b notebook gets built only if dev coverage gains ≥ ~15.

## Submission 19c prepared: omission-based NEI (2026-11-11, not run)

`analysis/notebook_builders/build_nb19c.py`, built from the sub-18 notebook.

- **Source:** Atanasova, Simonsen, Lioma & Augenstein, *Fact Checking with Insufficient Evidence*, TACL 2022 (arXiv:2204.02007). Training data comes only from the CFEVER train set; nothing is downloaded.
- **New group O:** identical to sub 18's C (sub-15 recipe, classifier seed 2027). The only change is in the 5,271 synthetic NEI examples:
  - **Partial evidence (1,500):** for a multi-sentence gold set, drop one gold sentence and keep the rest, filled with non-gold reranker sentences to 5. Check: no complete gold set of any group remains.
  - **Key clause (1,500, supports only):** delete the clause(s) holding a claim-specific span (number with unit, 3+ digit number, or 《title》, longest first). Checks: the span appears nowhere in the context afterwards, not in a page title, and each edited sentence keeps at least 6 characters.
  - The remaining 2,271 slots keep the original "remove all gold sentences" examples.
  - Selection uses its own rng (seed 2027); the main rng's calls are unchanged.
- **Train-set candidates:** 6,977 partial evidence, 2,456 key clause.
- **CPU dry run on the cached train rankings:** counts 1,500 / 1,500 / 2,271, 33,255 examples in total. All supports and refutes examples are identical to sub 18's, in the same order, so O differs from C only in about 3,000 NEI examples. The examples were checked by eye: the deleted clause is the one the claim needs.
- **Prediction (predeclared):** A + B + O. Rule: strict dev ≥ 2292.
- **Section 5 references:** 18 (ABC), 18b (ABN), 19 (ABG), each group alone. The direct test is O alone vs C alone (2268). The target is NEI → refutes (127 in 17b) going down without refutes → NEI going up.

## Sub 19b probe result and notebook (2026-11-11)

- **Probe result** (scratchpad `cond_probe.py`; 146,732 training pairs, 23,692 positive; 1 epoch, about 29 min):
  - Holdout coverage (1,515 verifiable held-out train claims): 1,441 at mu = 0, rising to 1,446 at mu = 1.5–2. **mu = 1.5 chosen** (first maximum).
  - **Dev coverage: 1,806 (17b) → 1,820 (+21 / −7).**
- **Notebook** `NLP_HW3_NTHU_115065538_submission19b.ipynb` (`build_nb19b.py`), section 3.5:
  - The same conditional re-ranker is trained in-notebook. Pairs are built from sorted gold sets for reproducibility.
  - Candidate pool: own candidates + the 5 best hop candidates, de-duplicated, top 20. The anchor is the pool's top 1, and slots 2–5 are scored by base + mu · z(cond). mu is chosen on the holdout.
  - If the selected set equals 16b's set, 16b's list is kept.
  - Classification: 17b's 8 models unchanged. Only claims whose evidence changed are re-predicted (cache `cls_probs_sub19b_*`).
  - Section 5: 17b vs 19b, plus "evidence only" (19b evidence with 17b labels). Rule: strict ≥ 2292.
- **CPU dry run with stubbed models:** all new cells run. The pair counts and holdout baseline match the probe, and A+B reproduces `submission-17b.csv`.
- **Execution:** at the user's request, Claude executes 19c and then 19b with `jupyter nbconvert --execute --inplace` (nlp-hw3 kernel), one after the other.

## Submission 19d prepared: BEVERS-style aggregation (2026-11-11, queued after 19b)

`analysis/notebook_builders/build_nb19d.py`. Source: DeHaven & Scott, BEVERS (FEVER workshop 2023), the top system on the CFEVER leaderboard (64.80 FEVER score on test). Its mixed singleton + concatenated aggregation with XGBoost trained on dev gave +0.2 FEVER over concatenation alone.

- **No new classifiers.** Evidence is unchanged from 16b/17b.
- **39 features:**
  - mean probabilities of groups A/B/C/N/G/O on the concatenated context (18);
  - 17b's 8 models on (claim, one title-prefixed evidence sentence) per slot, averaged (15; new inference, cache `cls_probs_sub19dsingle_*`);
  - slot retrieval scores (5) and the number of distinct pages (1).
- **Aggregator:** XGBoost 3.2.0 through the native API (scikit-learn isn't installed; `xgboost==3.2.0` added to requirements and pip-installed in code if missing).
  - Evaluation is a nested CV: outer 5 folds stratified by label, giving out-of-fold dev predictions; inner 4-fold grid of 12 configs chosen by weighted log loss. The test model is fit on all of dev.
- **Strict-aligned weights (decided before any real result):** S/R dev claims without full gold evidence in the top 5 (194) get weight 0. The plain BEVERS weighting is a reference arm.
- **Rule:** out-of-fold strict ≥ 2292.
- **CPU dry run** (O replaced by C, random singleton probabilities, so not a result):

  | Arm | Strict |
  |---|---:|
  | Weighted | 2281 |
  | Unweighted | 2283 |
  | Concat-only | 2285 |
  | Six-group average | 2271 |

  Unweighted XGBoost raised accuracy +0.9 pt but strict only +6, by fitting S/R labels on claims that can't score; this motivated the weights. All code paths run, and A+B / A+B+C / A+B+N reproduce their CSVs.

## Sub 19b / 19c / 19d (formerly 20) results (2026-11-12)

| Sub | Change | Strict dev | Fixed / broken vs 17b | Public |
|---|---|---:|---:|---:|
| 17b | final pick | 2277 | — | 0.888 |
| 19b | conditional reranker (mu=1 on holdout); Evidence R@5 0.9030 -> 0.9075 | 2281 | 27 / 23 | not uploaded |
| 19c | A+B+O, omission NEI (O alone 2272) | 2275 | 23 / 25 | not uploaded |
| 19d | BEVERS XGBoost on dev, strict-weighted, out-of-fold | 2285 | 69 / 61 | **0.882** |

None met the 2292 rule. The user uploaded 19d anyway: public 0.882, 0.006 below 17b. 19d changes 135 of 6,000 test labels vs 17b, mostly toward refutes: NEI->refutes 53, refutes->NEI 26, supports->refutes 20, NEI->supports 19, refutes->supports 11, supports->NEI 6. Moving NEI to refutes hurts on a test set with more NEI than dev. The aggregator is fit on dev's balanced classes, which matches the user's report that public/private have more NEI. 17b stays the final pick.

## Label-shift check on 17b (2026-11-12, CPU, no new submission)

Sources: Saerens et al. 2002 (EM prior correction); Lipton et al. 2018 (BBSE); Alexandari et al. ICML 2020 (EM with bias-corrected temperature scaling). Script: scratchpad `labelshift/em.py`, `em2.py`. Rebuilt the A+B probabilities from the caches (reproduces all 6,000 17b test labels).

- BCTS on dev: T 1.49, bias S/R/N 0.098/0.145/−0.243.
- Estimated test prior S/R/N: EM 0.326/0.330/0.344, BBSE 0.330/0.346/0.324. By half: id<32000 has NEI 0.368 (EM) / 0.359 (BBSE); id≥32000 has 0.331 / 0.289. The models see only a mild NEI excess.
- Dev resampled to a given NEI share (200 draws each), strict base vs EM-adjusted: 0.40 gives 0.7639 vs 0.7605; 0.45 gives 0.7663 vs 0.7655; 0.50 gives 0.7703 vs 0.7732; 0.55 gives 0.7738 vs 0.7824. EM recovers the true share within 0.005.
- Conclusion: prior correction helps only if the test is ≥50% NEI. EM says it is about 34%, so it is not applied. 17b stays.

## Test-set structure: half the test claims are synthetic (2026-11-12, CPU)

- The official CFEVER test set is 3,000 claims, 1,000 per class (Lin et al., AAAI 2024, Table 3). Our `test.jsonl` has 6,000: 3,003 with ids below 32000 (the real claims) and 2,997 with ids 32000–34996.
- The 2,997 added claims are template-generated:
  - 998 are a Wikipedia title plus one of five fixed endings (e.g. 「X最喜歡在星期五晚上吃草莓布丁。」). 17b labels all 998 NEI.
  - 1,999 are a light paraphrase of one sentence of the title's page, with a number or date changed for refutes. 17b has the source sentence at rank 1 for 1,982 and in the top 5 for 1,998, and its labels agree with a "do the numbers match the sentence" rule on 1,997 of 1,998 (the exception is id 34954).
- So the synthetic half scores about 1.0 and **leaderboard ≈ 0.5 + 0.5 × (strict score on the real half)**. Public 0.888 gives about 0.776 on the real half and the 0.874 private figure about 0.748; dev strict is 0.759. This resolves the "why is LB above dev" question at the top of this log: dev does track the leaderboard, at half the slope.
- The public board therefore rests on about 500 real claims. The 0.882 of 18b and 19d is about 6 claims below 17b: noise.
- Every past CSV differs from 17b on at most 8 synthetic labels (19d: 3, 13-deberta: 4, sub 3: 8; sub 1: 219). New submissions report this count as a guard.
- Not explained: the report that an all-NEI file scores 0.6 on the public board (this reading predicts about 0.33).

## Balanced-prior decoding checked and rejected (2026-11-12, CPU, no new submission)

- Dev and the real test half are balanced by design, but 17b predicts S/R/N 1001/917/1082 on dev and 993/878/1132 on the real test half.
- A bias on the log-probabilities that makes the three predicted counts equal (fit without labels) was tried on the cached probabilities:

  | Group | Strict before | Strict after | Accuracy before → after |
  |---|---:|---:|---:|
  | A+B (17b) | 2277 | 2278 | 0.7873 → 0.7910 |
  | A+B+C | 2277 | 2265 | 0.7870 → 0.7887 |
  | A / B / C alone | 2267 / 2265 / 2268 | 2269 / 2278 / 2267 | |

- Accuracy rises a little, strict does not: the claims moved from NEI to refutes mostly lack complete evidence, as the sub-15 analysis already found. Not used. Sub 20 prints it as a reference arm only.

## Cross-fit experiment (first sub-20 design): train + dev cross-fitting (2026-11-12, stopped, not finished)

`analysis/notebook_builders/build_nb20_crossfit.py` (written from scratch) → `past_notebooks/submission20_crossfit/NLP_HW3_NTHU_115065538_submission20_crossfit.ipynb` (outputs would use the tag `submission-20-crossfit`).

- **Idea:** the classifiers have only ever been trained on train. Dev adds 1,000 real refutes and 1,000 real NEI (train has 7,113 and 5,814). More seed groups on the same data are saturated (sub 18), so the data is changed instead.
- **New group X:** the four sub-15 models, each trained 5 times on train + 4/5 of dev (sub-15 recipe applied to the combined data; classifier seed 2029). Dev is split by claim group (ids closer than 7 stay together; 452 groups; fold seed 2029).
  - Dev probabilities are out-of-fold: every dev claim is predicted by the model that did not see it or its siblings.
  - Test probabilities are the mean of the 5 fold models per model type.
  - Dev claims used for training take the sub-14 averaged ranking (no hop), like the train claims.
- **Evidence** is unchanged from 16b/17b.
- **The notebook reads caches only** (re-ranker scores, evidence JSON, classifier probabilities), because this checkout has no retriever or re-ranker weights. Check: the training set rebuilt from the caches gives the four sub-18 classifier fingerprints exactly, and A, A+B, A+B+C reproduce the 16b, 17b and 18 CSVs.
- **Prediction (predeclared):** A + B + X, 12 members averaged, no offsets. Rule: strict dev ≥ 2292. Reference arms: X alone against C alone (2268; same recipe, no dev data), A+B+C, and the prior-matched variant.
- Dev slightly understates X: one model per type on dev, five averaged on test.
- **Run:** 20 trainings, weights not kept (about 34 GB); probabilities cached per (fold, model). Two processes, one per GPU, share the jobs through lock files (`SUB20_WORKER=1` for the second). Environment `nlp-hw3` recreated on this machine with uv; smoke test (`SUB20_SMOKE=1`) passed. Started 2026-11-12 in tmux session `sub20`.

**Stopped at the user's request (2026-11-12, 10:20)** so that submission 20 could be the mini-LLM experiment below. State when stopped:
- The first run lost its GPU-1 process to an out-of-memory error in DeBERTa-710M (21 GB at batch 4). Fix: DeBERTa trains at batch 2 × accumulation 8 (same effective batch) and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; memory then held at 18.2 GB. Both processes were restarted at 08:29.
- Finished and cached: fold 0 of RoBERTa-L, MacBERT-L and Erlangshen-NLI (`cls_probs_sub20_f0_*`). The other 17 jobs did not finish; no dev score exists for this design.
- The notebook resumes from the caches if it is run again (about 9 hours on two GPUs: about 36 min per BERT-size job, about 1 h 55 min per DeBERTa job).

## Submission 20: mini LLMs under 1B as extra classifiers (2026-11-12, run; public 0.891, new best)

`analysis/notebook_builders/build_nb20.py` → `NLP_HW3_NTHU_115065538_submission20.ipynb`. The user runs this notebook.

- **User rule (2026-11-12):** LLMs may be used for retrieval and prediction only if they are under 1B parameters; PEFT methods are allowed.
- **Why:** 302 of 635 label errors are shared by all 12 encoders (sub 18b analysis), so more encoders of the same kind don't help. A decoder LLM is a different architecture and pre-training.
- **New group L (two members, fixed, not selected on dev):**
  - `Qwen/Qwen3.5-0.8B`: 873M parameters on the Hub including its vision encoder; the text model loaded by `AutoModelForCausalLM` has 752M.
  - `Qwen/Qwen3-0.6B`: 596M loaded.
  - `Llama-3.2-1B` was ruled out: about 1.24B parameters, and Chinese is not among its supported languages.
- **Method:** the evidence and claim go into a Qwen chat prompt (thinking off) that asks for one letter, A supports / B refutes / C not enough information. The logits of the three letter tokens at the answer position are the class scores; cross-entropy; the LM head is reused, no new classification layer. LoRA (PEFT; r 16, alpha 32, dropout 0.05, all linear layers; replaces the planned full fine-tuning, which ran out of memory in the smoke test), lr 2e-4, bf16 autocast, 2 epochs, batch 4 × accumulation 4, warmup 10%, classifier seed 2030. Evidence is cut at 512 tokens and the claim at 128; the rest of the prompt is never truncated. Left padding.
- **Training data:** identical to the encoders (sub-15 recipe, train only, 33,255 examples). Dev is not used for training (normal split).
- **Evidence** is unchanged from 16b/17b. The notebook reads caches only and checks that the rebuilt training set gives the sub-18 fingerprints and that A, A+B, A+B+C reproduce the 16b, 17b and 18 CSVs.
- **Prediction (predeclared):** A + B + L, ten members averaged, no offsets. Rule: strict dev ≥ 2292.
- **Reference arms:** L alone, each LLM alone, each LLM added to 17b on its own, A+B+C, and the label-error overlap (Jaccard) between each LLM and 17b.
- **Result (user run, GPU 0):** Qwen3.5-0.8B took 76.6 min and Qwen3-0.6B 87.1 min. Single-model dev accuracy: 0.7800 and 0.7663.

  | Arm | dev accuracy | strict |
  |---|---|---|
  | 17b (A+B) | 0.7873 | 2277 |
  | **20 (A+B+L)** | **0.7933** | **2296** |
  | L alone | 0.7823 | 2256 |
  | A+B+Qwen3.5-0.8B | 0.7917 | 2286 |
  | A+B+Qwen3-0.6B | 0.7923 | 2293 |
  | A+B+C (18) | 0.7870 | 2277 |

  - Versus 17b: 34 claims fixed, 15 broken.
  - The LLMs' errors overlap less with 17b's (Jaccard 0.585 / 0.572) than the encoder groups' do.
  - It passed the 2292 rule, so it was uploaded: **public 0.891** (17b 0.888). 48 test labels differ from 17b (47 real, 1 synthetic).
  - **Submission 20 is the new final pick.**

## Submission 20b: Qwen3-Reranker-0.6B (LoRA) as a third evidence reranker (2026-11-12, run, not adopted)

`analysis/notebook_builders/build_nb20b.py` → `NLP_HW3_NTHU_115065538_submission20b.ipynb`. The user ran it on GPU 1 (training 83.6 min + scoring 27 min).

- **Method:** candidate pool = 16b's top-20 own sentences + hop candidates (dev 30.8 per claim; pool recall ceiling 0.9550). LoRA (r 16, 10.1M trainable of 596M) on `Qwen/Qwen3-Reranker-0.6B`, 1 epoch, lr 1e-4, train only: 173,908 pairs (28,328 gold, 145,580 hard negatives from the top 20). Score = logit(yes) − logit(no). The three rerankers are z-scored on the dev pool and summed with equal weights; 16b's selection rule. Labels are 17b's, unchanged.
- **Predeclared rules:** adopt the new evidence if dev R@5 gains ≥ +0.005; upload if strict ≥ 2292.

| Arm | R@5 | gained / lost vs 16b | strict (17b labels) |
|---|---|---|---|
| 16b (control) | 0.9030 | 0 / 0 | 2277 |
| **three rerankers, 16b rule (primary)** | 0.9075 | 13 / 4 | 2284 |
| three rerankers, pooled top 5 | 0.9075 | 16 / 7 | 2282 |
| LLM reranker alone | 0.9065 | 37 / 30 | 2278 |
| two encoders, pool z-score | 0.9035 | 1 / 0 | 2277 |

- **Result:** R@5 +0.0045 misses the +0.005 gate; strict 2284 misses 2292. The notebook fell back to 16b evidence, so `submission-20b.csv` is byte-identical to `submission-17b.csv`. Not uploaded. 17b stays the final pick.
- The LLM reranker is about as good as the encoders on its own but makes different mistakes (37 gained, 30 lost); in the ensemble the net gain is small. Cache kept: `rerank_scores_sub20b_llm_5b09f5898473.json`.
- **Post-hoc weight check (CPU, from the caches):** raising the LLM reranker's weight in the z-score sum gives R@5 0.9100 at 1.5–2× and 0.9115 at 3×. All of the gain is on one random half of dev (fold 0 stays 854–857 complete), so it is noise. Not used.
- **Rerankers under 1B with Chinese support considered (Hub, 2026-11):**

  | Model | Parameters | License | Notes |
  |---|---|---|---|
  | Qwen/Qwen3-Reranker-0.6B | 596M | Apache-2.0 | chosen |
  | Yuanbao-Search/Yuanbao-Reranker-0.6B | 596M | Apache-2.0 | Qwen3-based |
  | jinaai/jina-reranker-v3 | 597M | CC-BY-NC-4.0 | |
  | mixedbread-ai/mxbai-rerank-base-v2 | 494M | | |
  | BAAI/bge-reranker-v2-m3 | 568M | | |
  | Alibaba-NLP/gte-multilingual-reranker-base | 306M | | |
  | jinaai/jina-reranker-v2-base-multilingual | 278M | | |
  | Yuki131/KaLM-Reranker-V1-Nano | 786M | | |

  Over the 1B limit: zerank-1-small (1.72B), Nemotron rerankers.

## Submission 20c: second-pass conditional LLM reranker (2026-11-12, run; adopted, upload)

`analysis/notebook_builders/build_nb20c.py` → `NLP_HW3_NTHU_115065538_submission20c.ipynb`. The user runs it (GPU 1 by default).

- **Why:** of the 95 dev claims whose gold evidence is in the 20b pool but not in its top 5, 77 need two or more sentences (52 across pages). Single-sentence scoring can't see a sentence that only matters together with another one.
- **Method:** first pass = 20b's three rerankers (read from 20b's cache). The first-pass own top-1 is the "found" sentence; the dev anchor is gold for 1699/2000 claims. A new LoRA adapter on `Qwen/Qwen3-Reranker-0.6B` scores the remaining candidates with the query `claim + <Found>: anchor`. Training uses train only:
  - The anchor is the train encoder top-1. Positives are all other gold sentences; there are 4 hard negatives.
  - For each multi-sentence gold group not containing that anchor, a random group member is the anchor and the other members are positives, plus 2 negatives.
  - Same LoRA settings as 20b; batch 16 peaks at 19.9 GB.
- **Labels:** switched to submission 20's (A+B+L, reconstructed from caches and asserted equal to `submission-20.csv`) after sub 20 scored 0.891. Upload rule (raised by the user on 2026-11-12, during the run): strict ≥ 2311, which is sub 20's 2296 + 15, the same margin as 2292 = 2277 + 15. The running notebook still prints its old 2297 check; apply 2311 when reading the results.
- **Training batch:** 8 × accumulation 2 (effective 16). The user's first run at batch 16 stalled at the start of training holding 23.5 GB of 24 GB.
- **Selection (predeclared):** first-pass own top 3, then 2 from the remaining own + hop candidates by first-pass sum / 3 + z-scored second-pass score.
- **Structure control found on CPU before building:** the same top-3 + 2 layout using first-pass scores alone already reaches R@5 0.9080 (strict 2283). So the adopt rule requires both R@5 ≥ 0.9080 and more complete-evidence claims than that control. Upload rule: see the labels line above.
- The adapter is saved to `bert_student_output/models/sub20c_conditional_lora_<fingerprint>/`. When that folder exists, the notebook loads it instead of retraining.
- The smoke test (`SUB20C_SMOKE=1`: 800 pairs, 50 claims scored) passed end to end; its outputs were deleted.
- **Result (user run, second attempt):** 86,316 training pairs; one epoch took 58 min at 14.0 GB peak; scoring 253,450 pairs took about 38 min.

| Evidence | R@5 | Multi-page complete | Strict (sub 20 labels) |
|---|---|---|---|
| 16b (control) | 0.9030 | 119/244 | 2296 |
| 20b (reference) | 0.9075 | 124/244 | 2302 |
| Top 3 + 2, first pass only (structure control) | 0.9080 | 127/244 | 2301 |
| **Top 3 + 2, first/3 + second pass (predeclared)** | **0.9225** | **142/244** | **2314** |
| Top 3 + 2, second pass only (reference) | 0.9230 | 141/244 | 2313 |
| Top 4 + 1, first/3 + second pass (reference) | 0.9185 | 135/244 | 2308 |

- Against the structure control: 33 claims fixed (23 with multi-sentence evidence), 4 lost. Both adopt conditions hold, and 2314 ≥ 2311 → **upload `submission-20c.csv`**. The notebook printed its old "≥ 2297" check; the decision is the same under 2311.
- The neighbouring variants (second-pass only 2313, top 4 + 1 2308) land close by, so the predeclared choice is not a lucky outlier.
- Test: evidence fields differ from sub 20 for 1,728 real and 1,855 synthetic claims. All 1,999 synthetic claims predicted supports/refutes keep 17b's top-1 sentence. Expected public ≈ 0.891 + 0.5 × 18/3000 ≈ 0.894.
- Saved: `submission-20c-evidence.json` (dev/test evidence lists, used by 20e) and `submission-20c-dev-diagnostics.json`.

## Redundancy check of submission 20's ten members (2026-11-12, CPU)

Dropping one member at a time from A+B+L lowers dev strict in every case:

| Dropped member | Strict change |
|---|---|
| A-RoBERTa | −4 |
| A-MacBERT | −1 |
| A-NLI330M | −7 |
| A-DeBERTa | −5 |
| B-RoBERTa | −8 |
| B-MacBERT | −6 |
| B-NLI330M | −9 |
| B-DeBERTa | −3 |
| Qwen3-0.6B | −10 |
| Qwen3.5-0.8B | −3 |

- Each A model agrees 0.92–0.93 with its B twin (same architecture, different seed), but every twin still adds something.
- **No member is pruned.** Dropping A-MacBERT is kept only as a reference arm in 20d.
- Giving the LLMs more weight was also tested: best +7 strict at 4×, not consistent across random halves of dev. Rejected.

## Error profile of submission 20 on dev (2026-11-12, CPU)

- **704 strict losses:**
  - 321: wrong label with complete evidence in the top 5.
  - 189: NEI claims mislabeled.
  - 110: wrong label with incomplete evidence.
  - 84: right label, incomplete evidence. This is the most that better evidence can fix.
- **Ensemble ceiling:** for 283 of the 620 wrong labels, all 10 members are wrong.
- **Largest bucket:** refutes → NEI with complete evidence, 138 claims, typically an entity swapped for one the evidence never mentions.
- **Upside needed for public 0.90:** about +54 dev strict. The public leaderboard noise is about ±0.009 (≈500 real claims).

## Submission 20d: entity-swap refutes augmentation + group M LLMs (2026-11-12, run; not uploaded)

`analysis/notebook_builders/build_nb20d.py` → `NLP_HW3_NTHU_115065538_submission20d.ipynb` (GPU 0 by default).

- **New refutes rule:** in a supports claim, an anchor text from the gold page's hyperlinks is replaced with another anchor from the same page. Train only; class counts are unchanged (11,085 each).
  - **Constraints:** both the original and the replacement must be entity links (anchor text equals the target page name) and must end in the same character (…國→…國, …天皇→…天皇). The replacement must not appear in the gold sentences or overlap the page title.
  - **Why the constraints:** the first version produced type-mismatched, ungrammatical claims ("擔任過田納西州", "留學於筆名倫敦政經學院").
  - **Counts:** the tightened rule yields 756 entity swaps (cap 2,000); numbers (3,156) and antonyms (60) fill the rest.
- **Group M:** Qwen3.5-0.8B and Qwen3-0.6B with the same LoRA settings as sub 20, seed 2033, trained on the augmented data. LoRA adapters are saved to `models/classifiers/sub20d_*_lora_*`. Group L loads sub 20's caches; the notebook asserts that A+B+L reproduces `submission-20.csv` and strict 2296.
- **Checkpoints:** saved every 1,000 batches and at each epoch end (`models/classifiers/sub20d_*_ckpt_*/trainer_state.pt`: adapter, optimizer, scheduler, scaler, position).
  - Rerunning resumes from the last checkpoint. The shuffle order replays; dropout RNG is not restored.
  - A finished adapter is loaded instead of retraining.
  - The checkpoint folder is deleted once that model's probabilities are cached.
  - A kill-and-rerun smoke test confirmed both resume paths.
- **Prediction (predeclared):** A+B+L+M, twelve members averaged. Upload if strict ≥ 2311.
- **Reference arms:** M alone; A+B+M; each M member; dropping A-MacBERT. The NEI→refutes count is tracked as the risk.
- **Result (user run, GPU 0):** M Qwen3.5-0.8B took 77 min (dev acc 0.7800, the same as its L twin); M Qwen3-0.6B took 85 min (0.7703 vs L 0.7663).

| Members (16b evidence) | Accuracy | Strict | Refutes→NEI (complete evidence) | NEI→refutes |
|---|---|---|---|---|
| A+B+L (sub 20, control) | 0.7933 | 2296 | 138 | 119 |
| **A+B+L+M (predeclared)** | 0.7967 | **2300** | 136 | 116 |
| M alone | 0.7817 | 2262 | 149 | 129 |
| A+B+M (M replaces L) | 0.7930 | 2291 | 138 | 119 |
| A+B+L + M-Qwen3.5-0.8B only | 0.7940 | 2294 | 139 | 120 |
| A+B+L + M-Qwen3-0.6B only | 0.7940 | 2296 | 136 | 116 |
| A+B+L+M without A-MacBERT (reference) | 0.7957 | 2298 | 139 | 121 |

- 2300 < 2311 → **not uploaded**. Against sub 20: 20 fixed, 16 broken. On test, 48 real labels differ, 0 synthetic.
- **The entity swap did not reach its target:** refutes→NEI with complete evidence moved only 138 → 136. A+B+M (2291) is below A+B+L (2296), so M is no better a substitute for L. The +4 of A+B+L+M is about what two extra seeds would give.
- M's errors overlap sub 20's (Jaccard 0.62–0.63) and their L twins' (0.65–0.67) heavily. Each M model gets right about 120 claims that sub 20 gets wrong, but averaging into twelve members recovers few of them.
- Not tried: 20d's labels on 20c's evidence. It would be a post-hoc combination of a run that failed its gate.
- Adapters are kept in `models/classifiers/sub20d_*_lora_*`; the probabilities are cached as `cls_probs_sub20d_*`.

## Submission 20e prepared: partial-evidence NEI augmentation on 20c's evidence (2026-11-12, ready, not run)

`analysis/notebook_builders/build_nb20e.py` → `NLP_HW3_NTHU_115065538_submission20e.ipynb` (GPU 1 by default).

- **Why:** the existing NEI augmentation only removes *all* gold sentences ("evidence absent"). The model never sees related-but-incomplete evidence. Two papers motivate the change:
  - Qiu et al., *Evidence Absence Is Not Evidence Insufficiency* (Findings of EMNLP 2026, arXiv:2605.26663): verifiers trained only on absent-evidence NEI fail on incomplete evidence.
  - MiniCheck (arXiv:2404.10774): partial-evidence hard negatives.
  - With 20c putting more complete multi-sentence sets in the top 5 (multi-page 119 → 142 of 244), the classifier should be able to tell complete evidence from incomplete.
- **New NEI rule:**
  - **Source claims:** train supports claims whose gold group spans two or more pages.
  - **Construction:** remove one random page's gold sentences, keep the rest, and fill to 5 with retrieved non-gold sentences that are not from the dropped page. Label it NEI.
  - **Skip rule:** skip the claim if any gold group stays complete (2 skipped).
  - **Counts:** 1,523 partial-NEI examples plus 3,748 full-removal examples. Class counts are unchanged (11,085 each).
  - **Kept identical:** the rng use is unchanged, so supports/refutes examples are row-for-row identical to L's; an assert checks this.
- **Group N:** both LLMs retrained with L's seed (2030), so N vs L isolates the data change. N predicts on 20c's evidence (`dev`/`test`) and on 16b's (`dev_16b`/`test_16b`).
- **Prediction (predeclared):** A+B+L+N (twelve members) with 20c's evidence. Upload if strict ≥ **2329** (20c's 2314 + 15).
- **Notebook asserts:**
  - A+B+L reproduces the sub 20 and 20c labels.
  - With 20c's evidence it reproduces `submission-20c.csv` exactly.
  - The controls are 2314 (20c evidence) and 2296 (16b).
- **Tracked risk:** verifiable claims with complete evidence predicted NEI. Verifiable claims with incomplete evidence are strict misses anyway, so NEI on them costs nothing.
- **Checkpoints:** same as 20d.
- **Smoke test:** `SUB20E_SMOKE=1` on GPU 1 (240 training rows, full inference) passed end to end; its outputs were deleted.

### 20e revised: M re-predicts on 20c's evidence (2026-11-12, written before any M-on-20c result)

- **Gap found on CPU:** 20c made the evidence complete for 46 dev claims, but 26 of those still have wrong labels: 15 refutes→NEI, 9 supports→NEI, 2 supports→refutes. All of 20c's labels were predicted on 16b's (incomplete) evidence, so for 20e to beat 20c, more members must predict on 20c's evidence.
- **Who can re-predict:**
  - The encoders can't: only ~444 KB of each `cls_model_*` folder remains (weights deleted in an earlier disk cleanup).
  - L can't: sub 20 never saved its adapters.
  - **20d's M adapters were saved**, so they re-predict on 20c's evidence with no training. A check asserts that the reloaded adapter matches 20d's cached 16b predictions (> 99%). The cache is `cls_probs_sub20dx20c_*`.
- **New predeclared final:** A+B+L+M+N (fourteen members; M and N on 20c's evidence) with 20c's evidence. The upload rule stays at strict ≥ 2329.
- **Reference arms:** A+B+L+N (the first 20e design), A+B+L+M, A+B+N, M+N, N alone, plus the count of the 46 newly-complete claims each arm labels correctly.
- The user's 20e run (first design, started 19:34 on GPU 1) is not touched. N's caches and adapters have the same fingerprints in the revised notebook, so after that run finishes, the rebuilt notebook only reads caches. M's inference was run on GPU 0 by Claude (inference only).
- **M inference done (GPU 0, about 7 min):** the reloaded adapters reproduce 20d's 16b predictions 100%. Dev accuracy on 20c's evidence is 0.7813 (Qwen3.5-0.8B, vs 0.7800 on 16b) and 0.7760 (Qwen3-0.6B, vs 0.7703).
- **Reference arm A+B+L+M on 20c's evidence (CPU):** strict **2324** (20c 2314), accuracy 0.7987; 24/46 newly-complete claims are labelled right (20c: 20/46). The same arm with M's 16b predictions scores 2319 (21/46), so reading 20c's evidence is worth +5 by itself. The primary (A+B+L+M+N) waits for N; its rule stays ≥ 2329.

## Submission 20f prepared: every encoder reads 20c's evidence (2026-11-12, written before any 20e or 20f result)

`analysis/notebook_builders/build_nb20f.py` → `NLP_HW3_NTHU_115065538_submission20f.ipynb` (GPU 0 by default). **Run only after 20e has finished**: 20f reads N's caches and asserts that it never trains an LLM.

- **Why:** re-predicting on 20c's evidence gave +5 strict from just 2 of 12 members (20e's M arm). The 8 encoders are the bulk of the ensemble and still read 16b's evidence, but their weights were deleted, so they must be retrained.
- **Encoders:** the four sub-15 models and settings with the same training data (`cls_*`, sub-18 fingerprint checked), group A seed 2026 and group B seed 2027.
  - Weights are saved (`models/classifiers/cls_model_sub20f{A,B}_*`, about 13 GB in total).
  - **Checkpoints:** every 2,000 batches and at each epoch end (`cls_ckpt_sub20f*`, up to ~8 GB for DeBERTa, deleted after the weights are saved).
  - Each encoder predicts on 20c's evidence and on 16b's (to measure retraining noise against the old A/B).
  - About 8 h on one GPU. `SUB20F_GROUPS=A` / `=B` splits the groups across the two GPUs; the final summary needs both.
- **Predeclared final:** fresh A + fresh B + L + M + N (fourteen members) with 20c's evidence. This is the same composition as 20e's final, so 20f − 20e measures "encoders read 20c's evidence".
- **Upload rule:** strict ≥ 2329, or 20e's strict + 15 if 20e passed its own rule (read from `submission-20e-dev-diagnostics.json`).
- **Reference arms:** fresh-only (fresh A+B+M+N), fresh A+B+L, fresh A+B alone, and fresh A+B+L on 16b vs A+B+L on 16b (retraining noise).
- **Smoke test (2026-11-12 20:30–20:47, GPU 0) — interrupted by a GPU failure:**
  - The parameter, data, recipe, partial-NEI, LLM (L cached, smoke N trained) and M cells passed. The first encoder finished epoch 1 and wrote its checkpoint.
  - In epoch 2 it failed with `CUDA error: unspecified launch failure`, and GPU 0 then dropped out of `nvidia-smi` ("Unable to determine the device handle for GPU0: Unknown Error"). This is a hardware/driver fault that needs a reboot or driver reset; it was not retried. The user's 20e run on GPU 1 was unaffected.
  - Still untested: encoder inference, the summary and the CSV cells. Smoke files deleted; the 20f notebook is not built yet.

## Submission 20c public result; ensemble pruning; 20f made lighter (2026-11-12)

- **20c public: 0.89100**, the same as sub 20. The expected gain was about +0.003 (18 dev strict / 3000, halved by the synthetic half), within the public ±0.009 noise, so the tie is neither a confirmation nor a contradiction. 20c is the final pick: tied on public, +18 on dev, and only the evidence changed.
- **Member weights (leave-one-out on 20c evidence, CPU):**
  - In 20c's 10 members, Qwen3-0.6B (L) and Erlangshen-NLI-330M (B) matter most (−8 each); A-MacBERT is redundant (+1).
  - Strength alone does not predict weight: B-DeBERTa is the best single model (0.787) but costs only −3.
  - With M (on 20c evidence) added, B-NLI matters most (−11), then the four LLMs (−5/−6 each); dropping A-DeBERTa gains +7.
- **Pruning (CPU, 20c evidence):**

| Ensemble | Members | Strict | vs A+B+L+M on 40 random dev halves |
|---|---|---|---|
| A+B+L+M | 12 | 2324 | — |
| A+L+M | 8 | 2331 | better 30 / worse 7 / tied 3 |
| B+L+M | 8 | 2334 | better 35 / worse 4 / tied 1 |
| A+B+L (20c) | 10 | 2314 | worse 38 |
| L+M only | 4 | 2301 | worse 38 |
| A+B only | 8 | 2297 | worse 40 |

  - Greedy member-by-member pruning, chosen on one half and scored on the other, averages −1.3: it fits noise. Pruning by structure (one encoder seed group) is robust.
  - Both seed groups work, so the second seed group mainly lets the encoders outvote the LLMs.
- **20f changed accordingly (before running):** one encoder group (seed 2026, 4 encoders, about 4 h, about 7 GB of weights). The predeclared final is new A + L + M + N (ten members). Reference arms: old A + L + M + N (isolates "encoders read 20c's evidence"), new A + L + M, A + L + M, new A + M + N, and new A + L on 16b vs A + L (retraining noise). The upload rule is unchanged.
- **Git:** the two unpushed commits contained 120–130 MB checkpoint files (over GitHub's 100 MB limit). They were re-committed as `a214ed1` without the checkpoints and pushed; `.gitignore` now excludes `*_ckpt_*` folders, smoke-test folders and `_smoke_*.ipynb`.
- **GPU 0 after the reboot:** the 20f smoke test was rerun on GPU 0, first with two encoder groups (stopped by the user's request), then with the light design.

## Calibration test (2026-11-12, CPU, no submission)

Per-member temperature scaling (fit on one dev half, scored on the other, 20 splits × 2 halves) does not help: −1.0 on 12 members, −0.4 / −0.3 on the 8-member ensembles. Encoders and LLMs are about equally overconfident (fitted T 1.8 vs 1.6). An LLM-group weight helps 12 members (+2.0; chosen weight about 2–2.5) but hurts 8 members (−2 to −3, best weight 1). So the imbalance is about head count, and the single-seed-group ensemble already fixes it. 20f keeps a plain average.

## Submission 21 prepared: pairwise (RankNet) first-pass LLM reranker (2026-11-12, queued)

`analysis/notebook_builders/build_nb21.py` → `NLP_HW3_NTHU_115065538_submission21.ipynb` (GPU 1). It is built from the 20c builder's output (`build_nb20c.py` gained `--out`).

- **Why:** Seetharaman et al., *Scaling Laws for Cross-Encoder Reranking* (arXiv:2603.04816) find pairwise > listwise > pointwise training (about 4–5 NDCG@10 at 1B), and pointwise saturates earliest. All our rerankers are pointwise.
- **Change:** 20b's LoRA Qwen3-Reranker-0.6B is retrained with a RankNet loss. Pairs are identical to 20b's (asserted row for row: 173,908 pairs), grouped by claim (≤ 8 positives + 8 hard negatives, about 9.6 sentences per claim), with the same seed, LoRA, learning rate and epoch, and an update every 2 claims.
  - The adapter is saved (`models/sub21_pairwise_lora_*`); checkpoints every 2,000 claims.
  - The rest is 20c's pipeline. 20c's saved second-pass adapter re-scores only claims whose first-pass top sentence changed.
  - Labels are sub 20's, so 20c is the exact control; the notebook asserts that the pointwise path reproduces 20c's evidence (0.9225, 2314).
- **Predeclared:** adopt if dev recall@5 ≥ 20c + 0.005; upload if strict ≥ 2329. Also reports the paper's direct comparison: LLM reranker alone, pointwise vs pairwise (recall@1, recall@5, MRR on own-page candidates).
- **Smoke test** (`SUB21_SMOKE=1`, GPU 0, 60 claims): passed end to end; 20c reproduced exactly; peak 11.0 GB. Files deleted.

## Queue (2026-11-12 23:13)

`analysis/queues/run_queue_20f_21.sh`, started detached with `setsid nohup` (log `analysis/queue_20f_21.log`):

1. Wait until 20e writes `submission-20e-dev-diagnostics.json`.
2. Stop the finished 20e Jupyter kernel on GPU 1 (it holds about 11 GB; the user cannot shut it down).
3. Run 20f on GPU 0 and 21 on GPU 1 in parallel, headless with `nbconvert --execute --inplace`, each once its GPU is free.

## Submission 20e results (2026-11-12 23:44; user run on GPU 1, resumed from the Qwen3-0.6B checkpoint)

| 20c evidence | Accuracy | Strict | Fixed / broken vs 20c |
|---|---|---|---|
| A+B+L (20c, control) | 0.7933 | 2314 | — |
| **A+B+L+M+N (predeclared)** | **0.8000** | **2330** | 45 / 29 |
| A+B+L+M | 0.7987 | 2324 | 26 / 16 |
| A+B+L+N (first design) | 0.7950 | 2318 | 25 / 21 |
| A+B+N (N replaces L) | 0.7917 | 2309 | 21 / 26 |
| N alone | 0.7900 | 2305 | — |

- **2330 ≥ 2329 → upload `submission-20e.csv`.** It passes by one point. 88 real-half test labels differ from 20c; 0 synthetic. Expected public ≈ +0.003 over 20c, within noise.
- **N's single models** (on 16b evidence): 0.7843 / 0.7730, vs L's 0.7800 / 0.7663. But in the ensemble on 16b evidence, A+B+N is 2287 vs A+B+L 2296, and A+B+L+N is 2300. So the partial-evidence NEI data gives slightly better single models but no clear ensemble gain. Most of 20e's gain comes from members reading 20c's evidence (M: +10).
- **Thresholds:** 20e counts as uploaded, so 20f, 21b and 21c (and 21) must reach **2345** (2330 + 15); each reads 20e's diagnostics.

## Submissions 21b (R-Drop) and 21c (trainable head) prepared; second queue (2026-11-12 23:50)

- **21b** (`build_nb21b.py`): group R = N's data, seed and settings + R-Drop (α = 1.0, batch 2 × accumulation 8, so the two dropout passes keep an effective batch of 16). Qwen has no dropout of its own, so the two passes differ through LoRA dropout (0.05). Predeclared final: A+B+L+M+R (20e's final with N → R). Smoke test passed on GPU 0. About 5 h.
- **21c** (`build_nb21c.py`): group H = N plus a trainable 3-way head on the last token, initialised from the A/B/C output-layer rows (equal to N at step 0) and trained in full via PEFT `modules_to_save` (excluded from LoRA). It uses the text-only causal model, because `Qwen3_5ForSequenceClassification` wraps the multimodal model. Source: arXiv:2512.12677 (classification head beats label tokens). Predeclared final: A+B+L+M+H. About 2.5–3 h.
- **Queue** `analysis/queues/run_queue_21b_21c.sh` (log `analysis/queue_21b_21c.log`): once 20f and 21 are running, 21b takes the first GPU that frees up and 21c the other one, in parallel. 21c could not be smoke-tested beforehand (both GPUs busy), so the queue smoke-tests it first on its GPU, then deletes the smoke files and runs the real notebook only if the smoke test passes.
- **First queue:** 20e finished 23:45; its kernel was stopped at 23:46; 20f (GPU 0) and 21 (GPU 1) started 23:47.
- **Upload rule now matches 20e (user, 2026-11-12 23:55):** every new run must reach **2345** = 20e's 2330 + 15. 20f, 21b and 21c already compute this from 20e's diagnostics. Sub 21 was already running with its fixed 2329, so 2345 is applied when reading its result; `build_nb21.py` now says 2345.
- **Predeclared follow-up for sub 21 (user-approved 2026-11-12, before any sub-21 result):** if 21's evidence passes its own gate (dev recall@5 ≥ 20c + 0.005 = 0.9275), score **20e's labels (A+B+L+M+N, unchanged) + 21's dev/test evidence** on CPU, with no other change and no re-prediction. Upload that CSV if strict ≥ 2345. If 21's evidence fails the gate, nothing further is done with it.

## Submission 20e public result; sub 21 rebased on 20e (2026-11-13 00:0x)

- **20e public: 0.89500**, the new best (+0.004 over 20c and sub 20). That is consistent with its +16 dev strict (expected about +0.003), though still within the ±0.009 noise. Final pick: 20e.
- **Sub 21 stopped and rebased (user request):** 21 was stopped at 23:59 after about 12 min. Its pairwise training checkpoint from 23:56 is kept; the training does not depend on the labels, so the fingerprint is unchanged and the run resumes.
  - Labels are now **20e's** (A+B+L+M+N, asserted to reproduce `submission-20e.csv`), not sub 20's, so the control is 20e (20c evidence + 20e labels = 2330, asserted).
  - Rules: adopt 21's evidence if recall@5 ≥ 0.9275; upload if strict ≥ 2345.
  - Labels are not re-predicted on 21's evidence. This builds the predeclared follow-up into 21 itself.
  - The 21b/21c queue was paused (SIGSTOP) while 21 was rebuilt, so it would not take GPU 1.

## Dynamic upload rule (user, 2026-11-13)

- **Rule:** a new run uploads only if its dev strict ≥ **current best's dev strict + 15**. The current best is stored in `bert_student_output/current_best.json`, which starts at 20e: dev 2330, public 0.895, so the threshold is 2345.
- A run that passes writes itself into `current_best.json` (not in smoke tests), so later runs face a higher bar. If a run passes on dev but scores worse on public, `current_best.json` is set back by hand.
- **21b and 21c** read the file at decision time (builders updated; 21b rebuilt before the queue started it; 21c is built by the queue).
- **20f and 21** were already running with fixed rules. Both equal 2330 + 15 = 2345, the same as the dynamic rule today. If the current best changes before they report, the dynamic rule is applied when reading their results.
- 21b and 21c run in parallel and could both read 2330 before either writes. If both pass, the higher one is the pick and the lower must still beat the winner + 15 to count.

## Sub 20 – 20e archived (2026-11-13)

- **Notebooks:** 20, 20b, 20c, 20d, 20e → `past_notebooks/submission20/`.
- **Outputs:** CSV, diagnostics and evidence JSON → `bert_student_output/past_submissions/submission-20{,b,c,d,e}/`.
- **Builders:** `build_nb20c.py`, `build_nb20d.py` and `build_nb20e.py` now read their source notebooks from `past_notebooks/submission20/`; 21, 21b and 21c rebuild identically.
- **Temporary symlinks:** 20f and 21 resolved the old output paths when they started, so symlinks stay at the old locations (git-ignored). `analysis/queues/cleanup_sub20_symlinks.sh` (detached) deletes them once both have finished. 21b and 21c look in `past_submissions/` first.

## Overnight results: 20f, 21, 21b, 21c (2026-11-13; all exit 0; none reached 2345)

| Run | Change | Dev strict (predeclared) | vs 20e 2330 |
|---|---|---|---|
| 20f (23:47–03:30, GPU 0) | 4 encoders retrained on 20c evidence; new A + L + M + N | 2334 | +4 |
| 21 (00:01–01:51, GPU 1) | pairwise RankNet first-pass reranker; 20e labels | 2327 (R@5 0.9215) | −3, evidence not adopted |
| 21b (01:53–06:45, GPU 1) | N + R-Drop: A+B+L+M+R | 2329 | −1 |
| 21c (03:56–06:48, GPU 0, smoke first) | N + trainable head: A+B+L+M+H | 2333 | +3 |

- **20f:** encoders reading 20c's evidence add nothing: new A + L + M + N 2334 vs old A + L + M + N 2333; new A + L 2295 vs A + L 2293 on 16b evidence (retraining noise). One encoder group beats two again (2333–2337 vs 2330). The +10 from re-prediction (20e) was all in the LLMs.
- **21:** the paper's claim holds for the reranker alone. Own-pool R@1 0.849 → 0.869, MRR 0.908 → 0.921, R@5 0.982 → 0.9865; 16b-rule R@5 0.9065 → 0.9100. But in 20c's pipeline the second pass already recovers those claims: R@5 0.9215 vs 0.9225 (fixed 4 / broken 6). Not adopted, so the follow-up (20e labels + 21 evidence) does not apply.
- **21b:** R members 0.7840 / 0.7730 (N 0.7827 / 0.7783); no effect.
- **21c:** H members 0.7853 / 0.7767; +3 in the ensemble, within noise.
- **Plateau:** every label-side change since 20e lands within ±5 of 2330 while fixing and breaking 20–30 claims each; the members reshuffle the same borderline claims.
- **Sub 22** started on its queue at 07:25. Predeclared choices from these results: recipe **H** (2333 > N 2330 > R 2329) and encoders = 20f's retrained group (2334 ≥ 2333). Final new A + L + M + H + P (P = H recipe, seed 2034). Rule ≥ 2345.

## Submissions 22 and 22b (2026-11-13)

- **22** (`build_nb22.py`, queue `run_queue_22.sh`): LoRA-ensemble follow-up (Wang, Aitchison & Rudolph, arXiv:2310.00035). Predeclared choices, computed from the diagnostics: recipe H (21c 2333 > 20e 2330 > 21b 2329) and encoders = 20f's retrained group (2334 ≥ 2333). New group P = H recipe, N's data, seed 2034, on 20c evidence. Final: new A + L + M + H + P. Smoke passed 07:49; full run on GPU 0 since 07:49.
- **22b** (`build_nb22b.py`, `run_22b.sh`): a non-Qwen family, because all six LLM members are Qwen and the last big jump (sub 20) came from a new family. Group F = `baidu/ERNIE-4.5-0.3B-PT` (361M) + `tencent/Hunyuan-0.5B-Instruct` (539M).
  - Both load natively (no remote code); A/B/C are single tokens. `openbmb/MiniCPM4-0.5B` was skipped because it needs `trust_remote_code`; `Qwen/Qwen2.5-0.5B` was skipped as the same family.
  - Same Chinese A/B/C question inside each model's own chat template (thinking off for Hunyuan), built from the tokenizer.
  - H recipe, N's data, seed 2030, 20c evidence. Final: 22's final + F. 22b trains F first, then waits for 22 and reads P's cache (asserting it reproduces 22's score).
  - Smoke (GPU 1) passed: both families trained and predicted. Full run on GPU 1 since 10:12.
- Both use the dynamic upload rule (current best 20e: 2330 → threshold 2345).
- **22 result:** dev strict **2337** (a+L+M+H without P: 2334; A+B+L+M+H+P: 2336; P alone 2298). Below 2345 → not uploaded by the rule, but uploaded by the user as a probe: **public 0.90100** (+0.006 over 20e, within the ±0.009 noise but in the same direction as dev). New final pick.
- **22c** (`build_nb22c.py`, `run_queue_22c.sh`): targets the largest failure buckets (197 verifiable claims with complete evidence predicted NEI; 292 REFUTES↔NEI confusions). 22's final + S (M's adapters judge each top-5 sentence alone; max sup / max ref / min NEI; KGAT, HESM) + X (CrossAug-style evidence-side REFUTES replace half the claim-side synthetic REFUTES; H recipe, seed 2035). Smoke passed; full run on GPU 0 since 11:08.


## Sub 22 public result, error analysis, 22c and 22d, archive (2026-11-13)

- **Sub 22 public: 0.90100**, the best so far and above the 0.9 goal. Dev 2337 (+7 over 20e). It missed the 2345 rule and was uploaded as a probe. Dev and public both favour it over 20e, so it is the new **final pick**. `current_best.json` stays at 20e (bar 2345) because 22 did not pass the +15 rule.
- **Error analysis of 20f on dev** (666 strict misses; same picture for 22):

  | Failure | Claims |
  |---|---|
  | Gold SUPPORTS/REFUTES, complete gold evidence in the top 5, predicted NEI | 197 |
  | Gold NEI predicted REFUTES (123) or SUPPORTS (66) | 189 |
  | SUPPORTS ↔ REFUTES swaps (61 + 89) | 150 |
  | Label right, evidence incomplete | 75 |
  | Predicted NEI, evidence incomplete | 55 |

  REFUTES is the weakest class (recall 0.742); REFUTES↔NEI confusion costs 292 claims. Multi-page claims are complete only 142/244 times; the candidate pool caps R@5 at 0.955 (we reach 0.9225).
- **Existing synthetic REFUTES:** every LLM group's training data already has 3,972 claim-side synthetic REFUTES (3,365 number changes, 607 antonyms), so more claim-side edits were not tried.
- **22c** (`build_nb22c.py`, `run_queue_22c.sh`; GPU 0, full run since 11:08): 22's final + two groups aimed at the two largest buckets.
  - **S** (inference only): per-sentence verification then aggregation (KGAT, Liu et al. ACL 2020; HESM, Subramanian & Lee EMNLP 2020). M's adapters (20d; no partial-evidence NEI in their data) judge each top-5 sentence of 20c's evidence alone; per claim normalise(max P(sup), max P(ref), min P(NEI)); claims with no evidence fall back to M.
  - **X** (trained): CrossAug-style evidence-side REFUTES (Lee et al. 2021). 3,035 SUPPORTS claims share a number with their gold evidence; the number is changed in every top-5 sentence (claim unchanged) → REFUTES. Half of the claim-side synthetic REFUTES are replaced, so class counts are unchanged. H recipe, seed 2035.
  - Predeclared final: 22 + X + S; diagnostics also report 22 + X, 22 + S and the failure buckets per arm. Smoke passed.
- **22d** (`build_nb22d.py`, `run_22d.sh`; CPU, no training, runs after 22b and 22c): combines cached probabilities. Rule written before 22b/22c reported: F, X, S are each added only if "22 + that group" scored strictly above 22 (2337) in its own run; if none qualifies, 22d equals 22. It first reproduces 22's dev strict, all 6,000 test labels and the whole CSV (checked on CPU before queuing). Upload rule: dynamic (≥ 2345).
- **Archived:** notebooks 20f → `past_notebooks/submission20/`; 21, 21b, 21c → `past_notebooks/submission21/`; 22 → `past_notebooks/submission22/`. Outputs (CSV, diagnostics, 21's evidence) → `bert_student_output/past_submissions/submission-<name>/`; running notebooks find them through `find_output`. `past_submissions/record` updated with the public scores of 19d, 20, 20c, 20e and 22.

## Results: 22b, 22c, 22d, 22e, 22f (2026-11-13 afternoon; none beat 22)

| Run | What it adds to 22 (a+L+M+H+P, 2337) | Dev strict | Notes |
|---|---|---|---|
| 22b | F = ERNIE-4.5-0.3B + Hunyuan-0.5B (H recipe) | 2332 | F members weak alone (73.9%, 74.6% vs 77–78.5% for Qwen); F replacing P: 2336 |
| 22c | X (evidence-side REFUTES) + S (per-sentence, M adapters) | 2324 | 22+X 2332, 22+S 2329. S alone 1694: single sentences → NEI (967 complete-evidence claims called NEI), so S pushed the ensemble toward NEI (218 vs 193). X members 77.4%, more NEI→REFUTES |
| 22d | each of F/X/S that beat 22 in its own run | 2337 (= 22) | none qualified; CSV identical to 22 |
| 22e | T = per-sentence H and P adapters, only if 22d chose S | 2337 (= 22) | S not chosen → T not added (22+T would be 2314; T alone 1688) |
| 22f | M, H, P averaged over 3 evidence page orders (original, reversed, seeded shuffle) | **2305** | reversing the page order changed ~1,000 of the ~2,600 changeable dev predictions per model; order-averaged M alone 2007 vs 2295 |

- **Finding from 22f: the LLM members depend heavily on the evidence order.** When the proof is not first, they answer NEI (complete-evidence → NEI rose 193 → 279). Cause: the training recipe (`gold_first_evidence`) always puts the gold sentences first, so the models learned "the proof is at the start". At test time the reranker usually puts the best sentence first, so this mostly works; permuting the order breaks it. Reload checks passed (≥ 0.993 agreement), so this is not a bug.
- **Lesson from 22b–22f:** members weaker than the current ones (other families, per-sentence reading, order-permuted reading) dilute the ensemble; none of the failure-targeted ideas moved its target bucket in the right direction.
- **Final pick unchanged: sub 22** (public 0.90100, dev 2337).

## Submission 23 prepared: train on shuffled evidence order (2026-11-13)

- **Check first (CPU):** putting training evidence in reranker order instead of gold-first would change only 870 of 18,198 verifiable training contexts (4.8%), because the train rerankers already rank a gold sentence first for 87% of claims. Too small to matter, so the idea was changed to shuffling.
- **Group O** (`build_nb23.py`, queue `run_queue_23.sh`): N's data with each training context's pages in a seeded random order (sentences within a page keep their order); claims, sentences and labels identical to N (asserted). Recipe H, seed 2030 (same as H), so O vs H isolates the training order. Test-time evidence unchanged.
- **Predeclared final:** 22 + O. Reference arms: O replacing H, O alone, H alone. Upload rule ≥ 2345.
- **Cleanup:** 22b–22f notebooks → `past_notebooks/submission22/`; their CSVs and diagnostics → `bert_student_output/past_submissions/submission-22x/`; an empty unexecuted rebuild of 20f in the root (written 12:48) was deleted.

## Submissions 23b, 23c, 23d prepared (2026-11-13; queue `run_queue_23bcd.sh`)

- **23b** (`build_nb23b.py`) — claim-only bias test + debiasing (Schuster et al. 2019; Clark et al. 2019; Utama et al. ACL 2020). A claim-only Qwen3-0.6B (empty evidence) is trained 2-fold within the train set (folds by claim text) for out-of-fold probabilities. **Gate (predeclared): claim-only dev accuracy ≥ 0.50.** If it passes, group D = H recipe, N's data, seed 2030, each example weighted by 1 − p_bias(gold) (mean 1); final 22 + D. If not, 23b = 22.
- **23c** (`build_nb23c.py`) — "Lost in the Middle" (Liu et al., TACL 2024) follow-up to 23: group Y = P's recipe/data/seed 2034 with shuffled page order. Final (predeclared): encoder + L + M + O + Y (H → O, P → Y). Trains Y first, then waits for 23 and reads O's cache (asserting 23's score is reproduced).
- **23d** (`build_nb23d.py`) — provided data only: group K = H recipe, seed 2030, trained on the original train claims only (no synthetic NEI or REFUTES); classes balanced by repeating real examples. K vs H isolates the synthetic data. Final (predeclared): 22 with H → K. Only one group is retrained; redoing all 12 members without synthetic data would take about 15 GPU hours.
- All three use the dynamic upload rule (≥ 2345). GPUs are claimed with lock directories (`analysis/.gpuN.lock`); GPU 0's lock is held for sub 23 until its queue is done.

## Wider hyperlink hops and link-text aliases: ceiling check (2026-11-13, CPU, not built)

- `wiki_pages.jsonl` lines carry hyperlinks as (link text, target page) pairs after the sentence. Of 62 dev claims whose gold page is never retrieved: 17 have it linked from a top-5 evidence page (any sentence, not only the top 3 the 16b hop follows), 22 from any candidate page, and 9 more are reachable through link-text aliases (e.g. 蔣介石 → 蔣中正); 28 in total.
- But completing a proof needs the right *sentence* in slots 4–5. With the new pages' sentences pre-filtered by character overlap, the dev ceiling (perfect selection) is only 9 / 10 / 13 claims at 10 / 30 / 100 candidates per claim. Many reachable claims miss two or more sentences. Realistic gain ≈ +2 to +5 strict, so this was not built.
- Error split of sub 22's 663 dev misses: ~589 have a wrong label, ~74 have the right label with incomplete evidence. Evidence is complete for 92.25% of verifiable claims (pool ceiling 95.5%), so the remaining headroom is mainly in reading the evidence.

## Submission 24 prepared: OCNLI warm-up for an LLM group (2026-11-13; queue `run_queue_24.sh`)

- Intermediate-task training: NLI (entailment / contradiction / neutral) maps onto supports / refutes / NEI. In 18b an OCNLI warm-up of the encoders gave +6 strict; never tried for the LLM members.
- **Group W** (`build_nb24.py`): H recipe, N's data, seed 2030 (same as H). Before the usual CFEVER training, the LoRA adapter and 3-way head train 1 epoch on OCNLI (≈50k pairs, downloaded in code from github.com/CLUEbenchmark/OCNLI as in 18b, converted to traditional Chinese), with the same prompt: premise = 證據, hypothesis = 敘述. The notebook prints OCNLI dev accuracy after the warm-up. W vs H isolates the warm-up.
- **Predeclared final:** 22 + W; references W replacing H, W alone, H alone. Upload rule ≥ 2345. Queued to take the next free GPU after 23d.

## Submission 24b prepared: hard distractors before the gold evidence (2026-11-13; queue `run_queue_24b.sh`)

- Motivation: training contexts always put the gold first and distractors after (22f: models rely on "answer first"); EMNLP 2024 (2024.emnlp-main.507): more distracting context in fine-tuning (up to 50%) → better at ignoring it.
- **Group Z** (`build_nb24b.py`): H recipe, N's data (claims/labels identical, asserted), seed 2030. For half of the supports/refutes examples (fixed seed), 1–2 of the reranker's top-5 non-gold sentences (excluding near-duplicates of a gold sentence, character Jaccard > 0.8) are placed before the gold; remaining slots from ranks 5–20 at random. Other half unchanged. Test evidence unchanged.
- **Predeclared final:** 22 + Z. Upload rule ≥ 2345. Queued after 24.

## REFUTES-vs-NEI decision rule using evidence relevance (2026-11-13, CPU, rejected)

- Idea: when sub 22 predicts NEI, the REFUTES probability is close, and the rerankers rate the evidence highly relevant (max z-scored RoBERTa+DeBERTa score over the top 5), switch to REFUTES.
- The signal does not separate the classes: among claims predicted NEI, median relevance is 10.83 for gold REFUTES (n=166) and 10.75 for gold NEI (n=810). CFEVER's NEI claims are written about the same pages, so their evidence is just as on-topic.
- Best rule fitted on all of dev gains 0; split-half (fit on 1,500, test on 1,500, 40 splits): mean −1.4 per half, 0/40 positive. Rejected.

## Submissions 24b, 24c prepared; hard distractors renamed 24d (2026-11-13 evening; queue `run_queue_24bcd.sh`)

- **Early 23/23c finding (Qwen3.5 members):** shuffled-order training did not make better readers. O 0.7707 vs H 0.7853 (REFUTES→NEI 205 vs 172); Y 0.7813 vs P 0.7817 (183 vs 176). Proof-first order is a useful habit because the reranker really does put the best sentence first.
- **24b — point, then answer** (`build_nb24b.py`), group **Q**: sub 24's recipe (H + 1 epoch OCNLI warm-up), N's data, seed 2030; evidence sentences numbered [1]…; a second head (ptr_head, none / sentence 1–5) on the same final hidden state learns the first gold sentence (none for NEI); loss = label CE + 0.5 × pointer CE. Test time reads only the label head (numbered evidence). Final 22 + Q.
- **24c — contrast triplets** (`build_nb24c.py`), group **U**: for up to 3,000 SUPPORTS training claims, three examples differing only in what decides the label: SUPPORTS (claim + gold), REFUTES (one detail changed, same gold evidence), NEI (claim, gold removed). Edits tried in order: linked-entity swap (a hyperlink text of the gold sentence that appears in the claim → another link text from the same page, not in any gold sentence, same last character, similar length), number change, antonym. N's data + triplets (balanced), H recipe, seed 2030. Final 22 + U.
- **24d** = the hard-distractor run formerly named 24b (unchanged otherwise).
- Queue order: 24 → 24b → 24c → 24d, each taking the next free GPU; upload rule ≥ 2345 for all.

## 23d early result and submission 25 prepared: half the synthetic NEI (2026-11-13 night)

- **23d's Qwen3.5 member (K, provided data only) vs H (same recipe, seed, with synthetic data):** accuracy 0.7793 vs 0.7853; recall S/R/N 0.864/0.767/0.707 vs 0.821/0.729/0.806; REFUTES→NEI 123 vs 172; NEI→REFUTES 170 vs 122. The synthetic NEI drives much of the REFUTES→NEI error but also supports NEI recall: a trade, not a free gain.
- **Group J** (`build_nb25.py`): H recipe, seed 2030, N's data with a random half (fixed seed) of the synthetic NEI (removed-evidence and partial-evidence) replaced by repeats of original NEI examples; class counts unchanged. H / J / K = 100% / 50% / 0% synthetic NEI.
- **Predeclared final:** 22 with H → J (same design as 23d). Upload rule ≥ 2345.
- **Queue restarted** as 24b → 24c → 25 → 24d (hard distractors moved last after the shuffled-order results).

## Submissions 25b and 24e prepared; queue re-ordered (2026-11-13 night; queue `run_queue_25.sh`)

- **23d final:** 2333 (22 + K 2332; K alone 2280 vs H alone 2302) → not uploaded. **24's Qwen3.5 member W (OCNLI warm-up):** 0.7810 vs H 0.7853; REFUTES→NEI 204 vs 172 (worse).
- **25b** (`build_nb25b.py`): as 25 but no synthetic NEI at all (all replaced by repeats of original NEI); synthetic REFUTES kept. Separates the synthetic-NEI effect from 23d, which removed both. Final 22 with H → J.
- **24e** (`build_nb24e.py`): as 24 but the OCNLI warm-up uses only entailment and contradiction pairs (no neutral), in case neutral reinforced "related but different → NEI". Final 22 + W.
- **Queue:** 24b (GPU 0, running) → 24c → 24e → 25b → 25 → 24d, each on the next free GPU (24e moved ahead of 25 by the user).

## Overnight results: 24, 24b, 24c, 25b (2026-11-14 morning; none beat 22)

| Run | Idea | Final (predeclared) | Dev strict | New group replacing H | New group alone (H alone 2302) |
|---|---|---|---|---|---|
| 24 | OCNLI warm-up (W) | 22 + W | 2330 | 2333 | 2290 |
| 24b | point at the proof, then answer, on 24's warm-up (Q) | 22 + Q | 2336 | 2337 | 2296 |
| 24c | contrast triplets (U) | 22 + U | 2333 | 2337 | 2287 |
| 25b | no synthetic NEI, synthetic REFUTES kept (J) | H → J | 2330 | — (22 + J: 2336) | 2258 |

- None reaches 2345; nothing uploaded by rule. Final pick stays **sub 22** (public 0.90100). The user must use one more upload before 08:00; recommended **24b** (dev 2336, 40 real test labels differ from 22) as a probe, keeping 22 as the final selection.
- **Synthetic-NEI dose (Qwen3.5 member, same recipe/seed):** 100% (H) acc 0.7853, NEI recall 0.806, REFUTES→NEI 172; 50% (25) 0.7807, 0.781, 168; 0% (25b) 0.7727, 0.697, 127; none at all incl. REFUTES (23d's K) 0.7793, 0.707, 123. Removing synthetic NEI trades REFUTES→NEI errors for NEI recall and loses accuracy at every step: the full dose is best.
- **24e incident:** the 24e builder was copied from 24's with only the first notebook-name mention renamed, so it overwrote sub 24's executed notebook and the queue found no 24e notebook (exit 255, nothing trained). Fixed (all mentions renamed); sub 24's notebook was rebuilt and re-run on CPU from caches (strict results and test summary identical to the original diagnostics); 24e re-queued after 25.
- **Still running at commit time:** 25 (GPU 1), 24d (GPU 0); 24e queued.
- **Archived:** notebooks 23, 23b, 23c, 23d → `past_notebooks/submission23/`; 24, 24b, 24c → `past_notebooks/submission24/`; 25b → `past_notebooks/submission25/`; their CSVs and diagnostics → `bert_student_output/past_submissions/submission-<name>/`.
- **24b public: 0.89900** (−0.002 vs 22's 0.90100), consistent with its dev 2336 vs 2337 and within the ±0.009 noise. Final pick stays **sub 22**.
- **24b vs NEI errors (dev):** Q alone made 223 "NEI despite full proof" errors vs H 222 and W (24's warm-up only) 241; in the ensemble 24b 200 vs 22's 193. The pointer loss cancelled the warm-up's damage but gave no net gain.
- **25c prepared** (`build_nb25c.py`, queue `run_queue_25c.sh`, after 24d): pointer only. 24b's group without the OCNLI warm-up (recipe "HP" = H + numbered evidence + pointer head, loss + 0.5 × pointer CE), seed 2030; final 22 + Q. Isolates the pointer's own effect.

## Submissions 26, 26b, 26c prepared: aimed at REFUTES → NEI (2026-11-14; `build_nb26.py --variant`, queue `run_queue_26.sh`)

Each adds one group trained like H (recipe H, N's data, seed 2030), so each is compared with H.
- **26 (group E):** claim characters not covered by any evidence bigram are wrapped in 【】 (training and test), e.g. 「SEVENTEEN【總共有3名】成員」, 「格切尼克【是亞洲人】」. Final 22 + E.
- **26b (group G):** real REFUTES weighted 2× synthetic REFUTES in the loss, REFUTES class total weight unchanged (real 1.218, synthetic 0.609). Final 22 + G.
- **26c (group X):** REFUTES-vs-NEI specialist trained only on N's REFUTES and NEI examples; where 22's top two classes are REFUTES and NEI, the specialist orders them. Final 22 with that override.
- Upload rule ≥ 2345. Queued after 25c.
- **24d / 24e Qwen3.5 members (early):** 24d Z (hard distractors) 0.7803, REFUTES→NEI 211 (worse than H's 172); 24e W (warm-up without neutral) 0.7837, 192 (better than 24's W 0.7810 / 204, still below H 0.7853 / 172).
- **26d prepared** (`build_nb26d.py`, queue `run_queue_26.sh`; order 26 → 26d → 26c → 26b after the user swapped 26b and 26d): combines the two parts that each helped: 24e's OCNLI warm-up without neutral + 24b's numbered evidence and pointer head (recipe "HNP" on 24e's base), seed 2030. Final 22 + Q.

## 24e beats 22 on dev; 26b replaced; 26c dropped (2026-11-14)

- **24e (22 + W, warm-up without neutral): 2341** dev strict (+4 over 22; below 2345). W replacing H 2340; W alone 2305 vs H alone 2302, the first new group to beat H alone. Gain mostly NEI recall (0.810 → 0.815).
- **24d (hard distractors): 2335** (Z replacing H 2333; Z alone 2287). **25c first member (pointer only, Qwen3.5):** 0.7770 vs H 0.7853.
- **Dropped before running:** 26c (REFUTES-vs-NEI specialist) and the old 26b (real REFUTES ×2): both re-decide or re-weight the same boundary where calibration, the relevance rule and the synthetic-NEI doses only traded errors.
- **New 26b** (`build_nb26b.py`, queue `run_queue_26b.sh`, after 26d): a second seed of 24e's recipe. Group K = W's recipe and data, seed 2034; W read from 24e's cache. Final 22 + W + K; references 24e, H→W & P→K, K alone. Upload rule ≥ 2345.
- **25 (half synthetic NEI): 2336** (22 + J 2330; J alone 2294). **24e upload advice:** upload as a probe if a slot is spare (switch the final pick to 24e only if its public ≥ 0.901); with a single slot, wait for 26b and upload whichever scores higher on dev.
- **Archived:** 24d, 24e → `past_notebooks/submission24/`; 25 → `past_notebooks/submission25/`; their CSVs and diagnostics → `bert_student_output/past_submissions/submission-<name>/` (24e's CSV is now at `past_submissions/submission-24e/submission-24e.csv`).
- **24e public: 0.90200** (+0.001 over 22). Dev (2341 vs 2337) and public both favour 24e → **new final pick: sub 24e**. `current_best.json` stays at 20e (24e did not pass +15), so the upload bar stays 2345.

## Results: 25c, 26, 26b, 26d; 26e skipped; submission 27 (2026-11-14 afternoon)

| Run | Change | Dev strict |
|---|---|---|
| 25c | pointer head only (no warm-up) | 2333 |
| 26 | 【】 marks claim spans not covered by evidence | 2326 |
| 26d | 24e's no-neutral warm-up + pointer (group Q) on top of 22 | 2332 (Q alone 2302 = H alone) |
| 26b | 24e + K (W recipe, seed 2034) | 2341 (tie with 24e); reference H→W, P→K = 2346; K alone 2296 |

- 26d's first member reduced REFUTES→NEI (192 → 176), but the ensemble did not gain. 26e (a second seed of 26d, `build_nb26e.py`,
  `run_queue_26e.sh`) was conditional on 26d > 2341 and did not run.
- **Submission 27** (`build_nb27.py`) = a + L + M + W + K: 22 with both H-recipe groups replaced by W-recipe seeds; no training,
  all from caches. Dev 2346, reproducing 26b's reference arm. Because this combination was chosen after seeing its dev score, it is
  a public-only probe: it does not update `current_best.json`, and it becomes the final pick only if public > 0.902.
- Per-class recall (supports / refutes / NEI): 22 0.856 / 0.745 / 0.810; 24e 0.855 / 0.746 / 0.815; 27 0.860 / 0.746 / 0.816.
  REFUTES recall has not moved since 22; the gains come from SUPPORTS and NEI.
- Literature for REFUTES→NEI (for 27b): Qiu, Han & Huang, *Evidence Absence Is Not Evidence Insufficiency* (arXiv:2605.26663,
  Findings of EMNLP 2026): NEI built by deleting evidence teaches a construction shortcut; harder NEI (BM25 near-miss, cited
  non-rationale sentences) transfers better. Also CrossAug (CIKM 2021, negative-claim generation), CLEVER (ACL 2023, counterfactual
  debiasing at inference), Schuster et al. 2019 (FEVER-Symmetric, re-weighting).
- **Submission 27 public: 0.90100** (24e 0.90200). Dev +5 did not carry to public: the post-hoc choice was dev overfitting, as
  expected. 24e stays the final pick.
- CRFV check (Zhao et al., *Knowledge-Based Systems* 2025: logits − β × claim-only logits) on 27's dev probabilities with 23b's
  claim-only model: every β > 0 lowered strict (β 0.05: 2342; 0.5: 2330) while REFUTES→NEI fell only 168 → 161; β chosen on one
  dev half and scored on the other: mean −2.9 strict (40 splits, never positive). The claim alone predicts NEI for only 31% of
  gold REFUTES, so little claim-wording bias exists to remove. Rejected.

## Results: 27b (passes the upload rule), 27c; 27d and 27e started (2026-11-14 night)

| Run | Change (vs 27's layout a + L + M + two W-recipe groups) | Dev strict | REFUTES recall | NEI recall | REFUTES→NEI |
|---|---|---|---|---|---|
| 27 | W, K (reference; chosen after seeing dev) | 2346 | 0.746 | 0.816 | 168 |
| **27b** | X, Y: the 1,471 synthetic NEI built from REFUTES claims dropped, no replacement | **2348** | **0.755** | 0.807 | **159** |
| 27c | E, F: REFUTES class weight 1.3 in the CFEVER loss | 2337 | 0.752 | 0.807 | 165 (NEI→REFUTES 112 → 126) |

- 27b is the first run since 22 to move REFUTES recall (0.746 → 0.755); NEI recall cost 0.009; accuracy 0.8093 (best).
  It passed the predeclared rule (≥ 2345) and updated `current_best.json` (new bar 2363). Upload pending.
- 27c: seed noise dominates (E alone 2289, F alone 2304); net below 27. Not pursued.
- REFUTES→NEI error analysis (sub 27, 168 errors; 140 with the proof in the top 5), keyword buckets: word/entity swap ~55%,
  number/date ~20%, retrieval miss ~17%, negation ~8%. Most are one-word / one-character swaps of a true sentence.
- 27d (27b + diff hint) and 27e (27 + diff hint): CKIP word segmentation + POS (ckiplab/bert-base-chinese-ws/-pos);
  claim aligned word by word with each evidence clause; same-kind content-word swaps listed before the evidence,
  e.g. 【差異】盜賊↔知縣. On the 168 errors: character-level diff gave a hint for 53 (about half noise); the POS version
  for 26 (mostly real swaps), so the POS version was used. Hint rate: dev 21%; training (27e sample) supports 31%,
  refutes 30%, NEI 10%. CPU check of the hint code passed; dev/test hints cached. Queued on GPU 0 / GPU 1 after 27b / 27c.
- A CRFV-style claim-only subtraction and a single-model probe (27c F alone, dev 2304) were checked and dropped.
- **27b public: 0.90000** (24e 0.90200, 27 0.90100). Dev +7 over 24e did not carry to public; 24e stays the final pick
  (rule: final pick needs both dev and public better). README and the Kaggle package stay on 24e (a 27b package was built
  and verified identical to submission-27b.csv in a Kaggle-like layout, then reverted). `current_best.json` keeps 27b's dev
  2348 as the bar (2363) for new runs.

- 27d 2339, 27e 2338, 27f 2335 (diff hints), 28 2342 (18-model ensemble): none beat 24e on dev.
- REFUTES/NEI specialists with a predeclared AUC gate on the 1,471 hard dev claims (24e's REFUTES share AUC 0.913):
  28b trained Erlangshen-NLI + RoBERTa-large 0.895; 28c Erlangshen zero-shot per sentence 0.709; 28d fine-tuned per
  sentence 0.869; 28e mDeBERTa XNLI zero-shot 0.724; 28f average of 28c/28e 0.743; 28g (28b as a last-step re-check of
  24e's NEI) would fix 53 and break 77. All failed, so all equal 24e. A 0.7/0.3 mix test (28l preview) raised AUC to 0.915
  but dev fell to 2333 (R->NEI 196): the mix moved the boundary toward NEI.
- Queued: 28h (28b + POS hint), 28i (reranker specialists), 28j/28k (LoRA LLM specialist: label words / reason then label),
  28m/28n (MiniCheck-style contrast pairs: 1,616 train-only REFUTES/NEI pairs written by Claude, second-pass verified).
- Manual read of test claims where 24e and 27b disagree: when 24e says NEI and 27b does not, 27b looked right in most cases
  (evidence retrieved, one-word swaps); when 24e says SUPPORTS and 27b says REFUTES, 24e looked right. 28o = 24e with 27b
  on those claims: dev 2348 (R->NEI 154, best). Manual read of all 29 changed test claims: about 23 right, 3 wrong, 3 unclear.
- **28o public: 0.90100** (24e 0.90200). Even a change that looked right on about 23 of 29 test claims did not move public;
  public differences of 0.001 are within noise. 24e stays the final pick.

- Swap detector on 28o's NEI predictions (REFUTES are written by swapping a word, NEI by adding one):
  29 character-level rule 2347 (1 dev flip, wrong); 29b + model doubt + CKIP word-level swap 2347 (1 flip: 是來自↔起源於,
  a paraphrase); 29c looser + paraphrase filter (containment, numbers incl. 民國年, HIT 同義詞詞林 "=" codes via OpenCC t2s,
  page aliases) 2349 (5 flips: 3 right); 29d function words stripped before the 詞林 lookup 2349; 29e paraphrase pairs
  dropped one by one instead of vetoing the claim 2350 (4 flips: 3 right; R->NEI 151). Test: 2 flips (both look right),
  臺南↔臺南市 blocked. Below the 2363 bar; tuned over four rounds after seeing dev, so not adopted.
- Breakdown of 29e's 151 dev REFUTES->NEI errors (analysis/reviews/refutes_to_nei_29e.md): retrieval miss / partial 18%;
  visible one-word swap with the proof found ~28%; needs inference or world knowledge ~21%; negation / quantifier 14%;
  numbers / counting 13%; multi-sentence reasoning 5%. Test samples look similar, with visible swaps dominating.

- More specialists, all below 24e's AUC 0.913 (so all = 24e): 28h (28b + POS diff hint) 0.891; 28i (Qwen3-Reranker +
  bge-reranker) 0.854; 28j (LoRA Qwen answering 反駁/不足) 0.894; 28k (LoRA Qwen, difference then label) 0.894;
  28m (28b + 1,616 contrast pairs) 0.898 (best specialist).
- Other error types of 29e on dev (besides 151 R->NEI): NEI->R 127 (much looks like annotation noise), R->S 87 (one
  subtle wrong word), S->NEI 74 (multi-sentence / inference), NEI->S 72 (one unverified extra detail ignored), S->R 60
  (paraphrase / arithmetic), and 79 right labels with incomplete evidence.
- Evidence: of the 79, 68 miss exactly one proof sentence; 38 are absent from every cached candidate pool. Re-selecting
  from cached pools by claim coverage: +2. Scorer counts only the first 5 sentences (FEVER convention).
- 30: candidate pool expanded (first-pass ranks 21-60, +-2 lines around each output sentence, first 3 lines of each
  output page; 364k new candidates, 82 min) and scored by 20c's conditional reranker; slot 5 = best conditional score.
  Dev complete evidence 1845 -> 1859; strict with 29e labels 2350 -> 2356 (14 fixed, 8 broken). Labels unchanged.
  submission-30.csv = 28o labels + this evidence (test: evidence differs on 2,148 claims).
- 30b: up to 8 candidates, keep the 5 whose removal most lowers the a-group RoBERTa's probability of the predicted label
  (ERASER-style erasure): dev 2335 (9 fixed, 24 broken). Model reliance is not the gold proof; not used.
- **30 public: 0.89900** (28o 0.90100, same labels). The +6 dev evidence gain did not carry over; slot 5 also changed on
  1,091 template test claims (ids >= 32000), which dev cannot measure. 24e + 28o stay the final picks.
- **29e public: 0.90100** (28o 0.90100, 24e 0.90200). Dev 2350 vs 28o's 2348; only 2 test labels differ from 28o (both
  judged correct by manual reading) and they did not move public. A tie does not beat 28o on public, so the final
  picks stay **24e + 28o**.
- 35 (queued on GPU 1 after 33): group E = W recipe and seed + ~8k rule-made negation / number examples from train
  (analysis/notebook_builders/nb35_aug.py); primary = 29e's rule with E in place of W.
- **35b (CPU): number and negation consistency checks on 29e's NEI predictions** (rules fixed before the dev run):
  dev 0 changes (2350 = 29e); test 1 change, and it is wrong (北理工 近200個科學家 vs 近200個科研機構 → supports, the
  number matched but the noun did not). Diagnostic: of 29e's 151 dev R->NEI, 77 contain a number but none differs from
  its best sentence only in that number (best coverage 0.20-0.78, mostly a swapped word or a fact from another page);
  the 23 negation claims (從未加入其他公司, 一生未離開亞洲) need inference: no sentence states the opposite. Not uploaded.

## 2026-11-16: 33, 34, 35, 36, evidence checks, 30e (none passes the 2363 bar); 37 / 37b running

Final picks unchanged: **24e (public 0.902) + 29e (public 0.901)**. Dev strict, 29e = 2350:

| Run | Idea | Dev strict | Notes |
|---|---|---|---|
| 33 | 27b + two more seeds of the X recipe (U, V; seeds 2031 / 2035) | 2333 | U 2286, V 2292 alone (X 2295, Y 2305); R->NEI 159 = 27b. 33o (24e, else 33) 2340 |
| 34 | 29e's rule with every LLM group seed-averaged (S, T = W recipe seeds 2031 / 2035) | 2340 | 24e' 2338, 27b' 2337, 28o' 2339; R->NEI 155. 29e reproduced exactly |
| 35 | group E = W + ~8k rule-made negation / number examples, in place of W | 2340 | E alone 2263 vs W 2305; no gain on negation or number claims |
| 36 | sub-claims: 16 saved models re-read each clause; 29e NEI + a clause refuted at P >= 0.6 -> REFUTES | 2347 | 49 changed: 23 right, 26 wrong; R->NEI 151 -> 128, NEI->R 127 -> 152. Thresholds 0.4-0.9: 2337-2350 |

- **Seeds (33, 34):** more seeds of existing recipes lower dev by 10-17; the original seeds were probably a little lucky.
- **36:** splitting finds refuted claims but mislabels as many gold-NEI claims whose clause is not covered by the evidence;
  the voters cannot tell "contradicted" from "not covered". The comma split also cuts numbers ("1,800").
- **Evidence (CPU):** of 29e's 79 right-label / incomplete-evidence dev claims only 8 have the proof inside the top-20
  pool; 69 need 2+ sentences. Complete evidence by gold size: 1 sentence 98.1%, 2 87.1%, 3+ 69.6%. 54 dev / 138 test
  top-5 lists hold a duplicated sentence; filling the slot gains 0 on dev (83 of the 138 are template claims): not changed.
- **30 vs 29e on test:** identical except slot 5 on 2,148 claims (and 29e's 2 swap flips). On template claims 30's slot 5
  is junk (year / date pages, markup, disambiguation lines) for 310 (29e: 46) and a page's first line for 480 (29e: 583).
- **Guards on 30's slot-5 swap (29e labels):** never drop a named page's first line 2354; junk filter 2357; swap only weak
  slots 2349; all three (the predeclared rule) **2349**: the weak-slot guard removes the gains (30's fixes mostly replace a
  same-page sentence). Not adopted.
- **30e (probe, chosen after seeing dev):** 29e labels + 30's slot 5 with the junk filter on real claims only; template
  claims keep 29e's evidence exactly. Dev 2357 (14 fixed, 7 broken), the highest dev so far; test evidence differs from
  29e on 928 real claims, labels identical. `past_submissions/submission-30e/submission-30e.csv`. Below the bar.
- **37 / 37b (running since 08:15):** W recipe and seed + VitaminC-style contrast sets from train
  (`nb37_aug.py`, using the cached diff hints): REFUTES evidence rewritten to the claim's word -> SUPPORTS (472); the
  clause holding that word deleted -> NEI (471, 37 only); SUPPORTS evidence with a shared word replaced -> REFUTES (500).
  37 = group Z (all three), 37b = group Q (no NEI leg). Primary: 29e's rule with the new group in place of W.
- **30e public: 0.89800** (29e 0.90100; identical labels, identical template-claim evidence, slot 5 differs on 928 real
  claims). So the slot-5 swap itself loses on real test claims, and 30's 0.899 was not caused by template claims as
  assumed. Dev and real-test swaps look alike (first-line rate 0.43 -> 0.36, page overlap with train 4-5% in both), so no
  structural cause was found. On dev only 22 of 900 swaps changed the score (14 fixed on 11 pages, 8 broken on 8 pages);
  dev has 448 distinct top pages for 3,000 claims, so the +6 / +7 was a few pages' worth of evidence. Evidence stays 20c's.
- **37d (CPU): 31's combiner + 15 text features** (coverage, diff-hint swap, numbers missing from the evidence, negation,
  length) on 29e's groups. Out-of-fold dev strict (3 fold seeds): **2327** (2334 / 2321 / 2326); probabilities only 2329;
  text features x (log p_R - log p_N) 2334. All below 29e (2350) and the bar. R->NEI 151 -> ~131 but NEI->R 127 -> ~164.
  The features do separate the classes on their own (best-sentence coverage: refutes 0.54, NEI 0.41, supports 0.56;
  numbers missing from the evidence: NEI 0.21 vs refutes 0.06), but their fitted weights are near zero: the models already
  use that information. A combiner fitted on 2,400 claims also loses ~20 to the fixed average plus 29e's override and swap
  rules. Test (not uploaded): 138 real labels would change vs 29e.
- **37 / 37b (contrastive evidence):** dev strict **2350** (37, group Z) and **2347** (37b, group Q), vs 29e 2350; bar 2363.
  Z alone 2276 and Q alone 2286 vs W alone 2305. 37's NEI leg made the group lean NEI (Z: R->NEI up); 37b without it
  traded R->NEI down for NEI->R up (Q's Qwen3.5: 192 -> 170 and 124 -> 151 vs W). In 29e's rule both land on 29e:
  R->NEI 152 / 150. Test: 21 / 23 real labels differ from 29e. Not uploaded.
- **Number / date checker (CPU ceiling check, 2026-11-16, not built):** on 29e's 1,026 dev NEI predictions, a rule that
  parses Arabic and Chinese numerals (萬／億), aligns claim and evidence numbers by surrounding characters, and flips
  NEI -> REFUTES when the aligned evidence number differs would flip 5 gold REFUTES and 31 gold NEI (net **-26**; -25 if
  limited to second choice REFUTES). Ceiling: of 151 REFUTES->NEI errors only 74 have a number, and 41 of those have
  every claim number in the evidence (the refuted part is not the number); just 13 have complete evidence and a claim
  number missing from it, against 204 gold-NEI claims in the same bucket. NEI claims sit on the same pages, whose
  evidence mentions other years and counts, so a different number is no signal. Script: scratchpad `numcheck.py`.
- **Antonym and negation rules (CPU check, 2026-11-16, not built):** on 29e's dev non-REFUTES predictions, flip to REFUTES
  when the claim word's antonym sits in the same 2-character context in an evidence sentence: 2-character pairs fire 4
  times (net -2), all pairs incl. single characters (東/西, 大/小, …) 29 times (+4 -18 = -14). Negation-count mismatch with
  the best-covering sentence (coverage >= 0.6, >= 0.8 after removing negation): fires 2 times, net 0. The training data's
  synthetic REFUTES are exactly antonym swaps and 是→不是, so the models already catch the clear cases; what is left is
  mostly a different entity / clause in the same sentence. Script: scratchpad `rules2.py`.
- **Sibling-claim rule (CPU check, 2026-11-16, not built):** dev has 5,358 similar claim pairs (bigram Jaccard >= 0.5);
  one-short-replacement pairs are mostly refutes/supports (445 of 1,239) but also NEI/NEI (361) and NEI/supports (139).
  Rule "sibling predicted supports at >= 0.9, one short replacement, this claim predicted NEI -> REFUTES" flips 13 gold
  REFUTES and 26 gold NEI: negative. Script: scratchpad `sib.py`.
- **Weighted group combination (CPU check, 2026-11-16):** 8 groups of 29e (aLMHPWXY), member-level group weights. Equal
  weights over all 18 models: 2343. In-sample fits (optimistic): log-loss weights 2345, strict coordinate search
  (weights 0–3) 2354. Split-half (fit on 1,500, score on the other 1,500, 40 splits x 2): log-loss weights −0.3 per half
  (37 better / 40 worse of 80), strict search −3.7 per half (10 / 66). The in-sample 2354 is overfitting; equal weights
  stay. Agrees with the 2026-11-12 calibration test and 31 / 37d. Script: scratchpad `weights.py`.
- **Per-type combination choice (CPU check, 2026-11-16):** for each claim type pick the best of 12 combinations (28o,
  24e, 27b, all 18 models, 24e / 27b minus one group) on one dev half, score the other half (40 splits x 2), vs 28o.
  Types: has number, has negation, clause count, claim length, number x clauses, domain (dev only; test has no domain
  field). In-sample gains +3 to +13, split-half −2.2 to −4.7 per half, worse in 56–74 of 80 splits for every type.
  Per-type choices fit noise even more than global weights (fewer claims per type). Script: scratchpad `typew.py`.
- **More splits and weight stability (CPU, 2026-11-16):** per-bucket choice among 14 combinations by 28o's predicted
  label, confidence margin, encoder-vs-LLM agreement, evidence page count, number, clauses: split-half −3.8 to −5.4 per
  half, never better in more than 14/80. The top two margin terciles always keep 28o (80/80); all the room is in the
  lowest tercile (strict acc 0.578) and the 326 encoder/LLM disagreements (0.472), where no combination wins consistently.
  Global log-loss weights across 80 half fits are stable: encoders a 1.69 ± 0.24 (never below 1.13), Y 1.52, L 1.31;
  H 0.23 and P 0.16 (below 0.5 in 66 / 71 of 80); W 0.82. H and P (same recipe, two seeds; W is the same recipe plus
  warm-up) are redundant and overconfident, so log-loss pushes them down, but the same weights move strict by only −0.3
  per half: the reweighting fixes probabilities, not the argmax on the hard claims. Script: scratchpad `typew2.py`.
- **Post-hoc verifier ceiling (CPU, 2026-11-16):** claims whose 28o top two are REFUTES/NEI: 1,519; a perfect binary
  verifier would fix 217. In the hard part (margin < 0.2: 140 decidable claims) 29e is right on 59.3%, so a verifier must
  beat 59% there; each existing group alone scores 45–61% (best Y 61.4%, about +3 claims; all others below 29e). Same for
  supports/NEI (needs > 70% at margin < 0.2) and supports/refutes (> 56%). A verifier trained on the same data and inputs
  (26c's design) would be one more correlated reader; not built. Script: scratchpad `verif.py`.

## 2026-11-16 evening: 37f, 37c, Kaggle reports, 38 / 38b (zero-shot Qwen re-check)

- **37f (group G, W recipe on 8 evidence sentences):** dev strict **2347** (29e 2350; bar 2363); G alone 2296 vs W 2305;
  R->NEI 153. 21 real test labels differ from 29e. Longer evidence did not help. Not uploaded.
- **37c (h, p, w, x, y retrained on train + dev, 29e's rule):** 29e reproduced from the caches; dev 2500 is invalid (dev is
  training data). Test: 61 real / 0 template labels differ from 29e (NEI->R 12, NEI->S 8, R->NEI 11, R->S 15, S->NEI 7,
  S->R 8); real label mix 1052 / 1011 / 940 (N / S / R) vs 29e 1050 / 1019 / 934. Recommended as the next public probe;
  replaces 29e only if public >= 0.902. Files in `past_submissions/submission-37c/`.
- **Kaggle report cells:** full homework report (retrieval Recall@N, evidence Recall@5, classifier accuracy, ablation
  table, failed methods with reasons, AI statement) in `analysis/kaggle/report_{24e,29e}.md`; `build_nb_kaggle.py` puts
  them in the last cell. Dev numbers: document R@1/2/3/5 0.8585 / 0.931 / 0.9505 / 0.958, evidence R@5 0.9225,
  accuracy 0.8053 (24e) / 0.8097 (29e).
- **Zero-shot Qwen3-0.6B without thinking (CPU, 425 dev claims):** answers supports for 298 of 300 random claims
  (accuracy 0.357); 49.3% on the 140 hard R/N claims. Useless as a classifier.
- **38 (`build_nb38.py`):** re-check 29e's likely-wrong labels (real claims with 28o margin < 0.2 or encoders vs LLMs
  disagreeing: dev 416, 29e strict-right 49.5%; test 400) with zero-shot Qwen3-0.6B and Qwen3.5-0.8B in thinking mode
  (up to 1,024 reasoning tokens, then A / B / C letter logits). Primary: replace where both agree on a different label.
  First run: Qwen3-0.6B finished; Qwen3.5-0.8B ran out of memory in the scoring pass (full-vocabulary logits at every
  position, 248k vocabulary x 16 sequences x ~2k tokens). Fixed with `logits_to_keep=1` and batches of 4 (1.9 GB);
  restarted on GPU 1 reusing the Qwen3-0.6B cache.
- **38b (`build_nb38b.py`), queued after 38:** same flagged claims; step-by-step fact-checking prompt, 4 sampled reasoning
  paths per model (temperature 0.6, top-p 0.95), re-classification between the ensemble's top two labels. Primary:
  29e's second choice when the retry's share for it is >= 0.65. Arms: each model alone, 3-way majority (>= 6 of 8),
  equal blend with 28o, thresholds 0.55–0.8 (reference).
- **37c public: 0.89800** (29e 0.90100). About 10 of its 61 changed real claims are public, so −0.003 is about 3 claims
  net worse: within noise, but the wrong direction and below the 0.902 rule. Not adopted; final picks stay 24e + 29e.
  Adding dev to training (about 10% more real claims) did not help on public.
- **38 result:** primary (both agree) dev strict **2316** (129 changed: 25 fixed, 59 broken); Qwen3-0.6B alone 2273,
  Qwen3.5-0.8B alone 2273; "both agree on 29e's second choice" 2345. On the 416 flagged dev claims: accuracy 35.6% /
  37.3% vs 29e 55.0%; ordering the top two (369 claims): 51.2% / 58.0% vs 29e 62.1%. Qwen3-0.6B answers supports 287
  times; Qwen3.5-0.8B never closes its thinking within 1,024 tokens (mean 3,150 chars) and almost never answers NEI (2).
  Test: 148 labels would change (mostly toward supports). Not uploaded.
- **Two-option prompt (CPU, Qwen3-0.6B, no thinking, 369 flagged dev claims with gold in the top two):** right 55.8%
  (29e 62.1%); with 29e's probabilities shown in the prompt 55.3%, agreeing with 29e only 52.6%: the model ignores them.
  Optimistic dev strict (only those claims replaced) 2326 / 2324.
- **38b stopped** before finishing (replaced by 38c); no results.
- **38c (`build_nb38c.py`):** Qwen3.5-0.8B only, thinking budget 3,072 tokens, 2 sampled paths, two-option prompt
  (the ensemble's top two labels in fixed label order, with refutes = contradiction and NEI = missing but not contradicted
  spelled out). Thinking closed 0.0% of the time even at 3,072 tokens (mean 9,128 chars). Choosing between the top two
  (369 flagged dev claims): **56.4%** vs 29e 62.1% (38: 58.0%). Primary (switch at mean prob >= 0.65): dev strict
  **2348** (86 changed: 34 fixed, 36 broken); single path 2340; thresholds 0.5 / 0.55 / 0.6 / 0.7 / 0.75 / 0.8:
  2326 / 2333 / 2337 / 2352 / 2350 / 2348 (all noise around 29e's 2350). Test: 90 labels differ from 29e. Not uploaded.
  Conclusion: sub-1B zero-shot models cannot re-judge the hard REFUTES/NEI claims better than the ensemble; stop this line.
- **37e (pseudo-labels, group T):** W recipe plus 1,572 confident real test claims (28o prob >= 0.9 and agreeing with
  29e) as extra training data. T alone 2292 (W 2305); 24e with W -> T 2336 (24e 2341); in 29e's rule **2350** (= 29e).
  Test: 31 real labels differ from 29e. Not uploaded (bar 2363).
- **37e public: 0.90100** (= 29e, 28o, 27; 24e 0.902). 31 real labels differ from 29e (S->R 16, R->NEI 6, R->S 4,
  NEI->S 3, NEI->R 2); 24e and 28o side with 29e on all 31. Reading the evidence of 14 of them: 37e right on about 5
  (10055 生日, 29762/29771 女性陰莖, 27050 三年停刊, 23693), 29e right on about 8 (10049 忌日, 6508 妻子, 25184 關係小調,
  26219, 15943 父母親↔心裏, 16873 田納西↔印地安納, 28119/28123 前夫), so 37e is probably slightly worse; tied on public
  because only about 5 of the 31 are public. Pseudo-label self-training pushes supports toward refutes. Not adopted.
- **39 (trained validator) started 07:35:** 39a / 39b out-of-fold Y-recipe Qwen3.5-0.8B on 4 train folds (claim groups:
  id block of 20 + identical text; a first attempt that also linked shared evidence sentences made one group of 19,469
  claims and was stopped), then 39v trains the validator on GPU 0.
- **40 (`build_nb40.py`), queued on GPU 1 after 39b:** the encoders as the validator. Same examples as 39v (real train
  claims with gold in the out-of-fold top two); group a's four 20f encoders fine-tuned 1 more epoch (half LR) on
  (claim + "候選：X（p）或Y（q）", evidence) with cross-entropy over the two candidate labels only. Primary: mean of the 4,
  28o margin < 0.2, switch at >= 0.5; bar 2363. Replaces the planned group e (encoders on Y's data as a 9th member).
- **39a / 39b done (09:45 / 09:52):** four Y-recipe Qwen3.5-0.8B fold models, 64–69 min each. Held-out train accuracy
  0.7818 / 0.7844 / 0.7783 / 0.7834 (dev 0.7767–0.7890; Y's Qwen3.5-0.8B 0.7870), so the out-of-fold predictions are
  as good as dev predictions: about 5,200 real out-of-fold errors on train. 39v and 40 first failed their smoke tests
  (`torch.flatnonzero` missing in this PyTorch); fixed with `torch.nonzero(...).flatten()` and relaunched 10:00.
- **Dev NEI by construction type (Qiu et al. 2026 recommendation; CPU):** gold NEI 1,000. By evidence: the retrieved top 5
  holds a gold sentence of an S/R sibling claim ("insufficient", n=487): NEI recall 0.67 (29e -> R 101, -> S 59);
  no such sentence ("absent", n=513): 0.92–0.94. By claim edit vs its SUPPORTS sibling: substitution (same length,
  bigram Jaccard >= 0.5; n=200): recall **0.49** (-> R 61, -> S 42); added detail (n=20): 0.70; other (n=780): 0.88.
  Every group has the same profile (substitution 0.44–0.51). So 160 of 29e's 199 NEI errors are "relevant evidence
  retrieved" claims, and 103 are one-word substitutions that annotators marked NEI but look like REFUTES or SUPPORTS.
- **41a / 41b (`build_nb41.py`), queued after 39v / 40:** W recipe and seed, new group in place of W in 29e's rule.
  41a (group J): soft REFUTES/NEI targets 0.85 / 0.15 on the CFEVER loss (AmbiFC; label-noise study). 41b (group D):
  3,000 synthetic NEI replaced by NEI made by deleting the clause of a gold sentence that holds claim content found
  nowhere else (Atanasova et al. 2022; SUPPORTS claims only; CPU dry run built 3,000, classes stay balanced).
- **39v done (11:41) — Qwen3.5-0.8B validator, not uploaded:** trained 27 min on 22,393 out-of-fold train claims whose
  gold label is in the fold model's top two (16.1% where the answer is not the more confident candidate). On the
  decidable hard dev claims (28o margin < 0.2, n=263) the validator is right on 62.0%, 29e on 62.0%; REFUTES/NEI
  pairs (n=146) 61.0% each. Primary (margin < 0.2, switch at >= 0.5): dev strict **2346** (29e 2350; changed 113,
  fixed 47, broke 51). Arms 2320–2352 (best: margin < 0.2, >= 0.7 = 2352). 128 test labels differ from 29e.
- **40 done (12:21) — 4-encoder validator, not uploaded:** started from group a's weights, 1 epoch at half learning
  rate (10–35 min each). Hard dev claims (n=263): RoBERTa 58.6%, MacBERT 51.0%, Erlangshen-RoBERTa 56.7%,
  Erlangshen-DeBERTa 62.4%, mean 61.6% (29e 62.0%). Primary: dev strict **2349** (changed 105, fixed 39, broke 40).
  Arms 2332–2353 (margin < 0.1 and margin < 0.2 / >= 0.6 both 2353). 117 test labels differ from 29e.
  Conclusion: a trained validator on real out-of-fold errors, LLM or encoder, is no better than the ensemble on the
  claims the ensemble is unsure about (fixes about as many as it breaks). Bar 2363 not reached.
- **Rule features as a final check after validator 40 (CPU, `scratchpad/rulefeat.py`, not built):** 21 features per
  claim (bigram Jaccard, claim coverage, best-sentence coverage, CKIP POS class of claim words missing from the
  evidence, number mismatch, negation mismatch) fed to gradient boosting with the fold model's two probabilities.
  Trained on train out-of-fold rows only: dev 2344 alone (2345 without the rule features), mean with validator 40
  2347, veto on validator 40 2351 (29e 2350); arms 2318–2356. Probabilities carry 86% of the gain; no rule feature
  above 1.3%. Fitted on dev by 5-fold cross-validation the rule features add about 11 claims over the same model
  without them (2353.2 vs 2342.4 mean of 5 seeds, margin < 0.2) but only reach 29e + 3. Bar 2363 not reached.
- **Manual read of the 110 test claims where the top-10 uploads disagree (85 judged, 25 unclear):** 29e 62, 37e 62,
  28o 60, 27b 48, 27 44, 24e 39, 22 39, 24b 35. 29e vs 24e 23–0; 29e vs 37e 12–12; 29e vs 28o 2–0.
  24e's errors are mostly NEI where the evidence settles the claim (29 of 46).
- **Dev-fitted rule step on test (CPU, `scratchpad/rulefeat_test.py`):** fitted on all 746 judged dev claims and applied
  to test (margin < 0.2, 310 real claims): 114 labels differ from 29e (106–118 per seed; 88 in all 5 seeds).
  R->N 30, N->R 26, S->R 26, N->S 16, R->S 11, S->N 5. 44 fall on the 110 manually read claims: of 37 judged,
  the change is right on 10 and 29e on 25. Not adopted.
- **Stricter gate for the rule step (CPU, `scratchpad/rule_sweep.py`):** entry margin 0.02–0.2 x switch confidence
  0.5–0.8, dev by 5-fold CV (5 seeds). Tighter entry gates lower the dev gain (margin < 0.02: 2348–2351; < 0.05:
  2349–2352; < 0.1: 2351–2355; < 0.15 and < 0.2 with switch >= 0.7: 2358 mean, range 2354–2362). On the manually
  read test claims the new label loses at every setting with more than 6 changes (e.g. margin < 0.15, >= 0.7:
  30 test changes, 3 right vs 29e 10 right). Not adopted.
- **submission-41c (most conservative rule step; first built as a CSV from scratchpad scripts, then as a notebook: `build_nb41c.py`, run with `analysis/queues/run_41c.sh`):** 29e, but
  claims with 28o margin < 0.2 are re-judged by the dev-fitted gradient-boosting step (validator 40 + Y probabilities
  + 21 rule features) and switched only at confidence >= 0.8. Dev by 5-fold CV: 2349–2352 (29e 2350). 6 test labels
  differ from 29e: 31325 R->N, 10055 S->R, 4991 N->R, 13865 S->R, 10049 S->R, 31297 N->S. Manual read: 5 look
  right (two of them probable), 10049 is wrong. Bar 2363 not reached.
  Notebook run (14:43, GPU 1 next to 41b, caches of 39a / 39b / 40): dev CV [2350, 2349, 2352, 2351, 2352], mean 2350.8;
  `submission-41c.csv` is identical to the scratch CSV (same 6 test changes). The smoke test was skipped: it retrains
  the encoder validators and ran out of GPU memory beside 41b; the full run only reads their caches.
- **41c: public 0.90100** (= 29e; 6 labels differ, about one in the public part).
- **Kaggle package for 37e (2026-11-17):** `build_nb_kaggle.py --base 37e` -> `NLP_HW3_NTHU_115065538_kaggle_37e.ipynb`,
  report `analysis/kaggle/report_37e.md`. Manifest gains group T's two prediction caches and `submission-29e.csv`
  (source of the pseudo-labels); dataset zip rebuilt (103 files, 34 MB). Kaggle-layout test (CPU, no OpenCC, Hugging
  Face offline) reproduces `submission-37e.csv` byte for byte. Recommended final picks: 29e + 37e (the user reports
  private has a lower NEI share than public, which discounts 24e's extra NEI answers); 24e + 29e if test claims may
  not be used for self-training.
- **Kaggle package for 41c (2026-11-17):** `build_nb_kaggle.py --base 41c` -> `NLP_HW3_NTHU_115065538_kaggle_41c.ipynb`,
  report `analysis/kaggle/report_41c.md`. The 41c notebook now caches its rule features and the final step's
  probabilities (`cache/rule_step/`), so Kaggle needs neither CKIP, OpenCC nor a matching XGBoost version; the CKIP
  tokenizer is loaded only on a cache miss. Manifest gains the 4 fold and 4 validator prediction caches, group a's
  four `config.json` (folder names feed the validator fingerprint), the 3 rule-step caches and
  `data/dev_predictions_29e.json` (119 files). Kaggle-layout test (CPU, no OpenCC, Hugging Face offline) reproduces
  `submission-41c.csv` byte for byte; the 37e test was run on the earlier 103-file dataset (the new one only adds files).
- **Kaggle notebooks rewritten for a first-time reader (2026-11-17):** `analysis/kaggle/make_reports.py` generates the
  four reports (24e, 29e, 37e, 41c) from one shared text; methods and all results are inside the report, and nothing
  refers to a run number (combinations are named 組合甲 = a+L+M+H+P+W, 組合乙 = a+L+M+X+Y, 甲乙合併, 替換偵測, T 組,
  最後檢查). `kaggle_first_reader.py` (called by `build_nb_kaggle.py`) rewrites the other markdown cells and the
  comments, messages and combination labels of the code cells; logic, file names and cache prefixes are unchanged.
  The reports' test-difference section now uses the 110-claim read with its caveat (public does not support
  "組合甲 is much worse"). All four notebooks reproduce their CSVs byte for byte in the Kaggle-like layout.
- **41a / 41b finished (15:50 / 16:18), not uploaded:** 29e's rule with W replaced by J (soft R/N targets) dev 2346,
  by D (partial-deletion NEI) dev 2345 (29e 2350). J alone 2297, D alone 2305 (W 2305). Errors alone (gold->pred):
  W R->N 187 / N->R 114 / S->N 95; J 196 / 112 / 85; D 196 / 104 / 108. Both made REFUTES->NEI slightly worse.
  Using their labels only where the ensemble margin < 0.02–0.2: dev 2346–2348; on 41c / 37e the manually read test
  changes tie or lose at every gate.
- **41d check (CPU, not built): group J as a verifier after 41c.** Where 41c's merged margin < gate, switch to the other
  top-two label if J's two models give it >= share of the two-label mass. Dev (on 41c's 5 CV seeds, 41c mean 2350.8):
  gate 0.05 / share 0.8 = 2351.8 (1 dev change), every other setting 2344.8–2350.8. Test: 1–28 changes; on manually
  read claims J's label is right less often than 41c's at every setting (e.g. 0.2 / 0.7: 3 vs 12 of 15). Not adopted.
- **42 (`build_nb42.py` -> `build_nb41.py` variant "v"), launched 2026-11-17 on GPU 0:** group V = W recipe and seed, but
  the warm-up set is OCNLI (entailment / contradiction) + 30,000 VitaminC pairs (Schuster et al., NAACL 2021) from real
  Wikipedia revisions only (no synthetic), contrastive cases only (a case_id with >= 2 labels; 80,939 such cases),
  all three labels (S 14,998 / R 8,626 / NEI 6,376), English as is (no translation). Downloaded in code from the
  Hugging Face dataset tals/vitaminc. Fixed in advance: primary = 29e's rule with V in place of W; bar 2363.
- **42t (`build_nb42t.py` -> `build_nb41.py` variant "t"), launched 2026-11-17 on GPU 1:** group U = 42's VitaminC
  selection machine-translated to Chinese with Helsinki-NLP/opus-mt-en-zh (78M Marian translation model, not an LLM;
  beam 4; OpenCC s2t), cached in `data/vitaminc/zh_*.json`. Filters fixed in advance: every number of the source in the
  translation; translation does not end mid-sentence; within a case the translated evidence texts stay near-identical
  (difflib ratio >= 0.6). A spot check showed opus-mt can drop a clause ("was the 5th most populous English district"),
  hence the filters. Note for the report: this is machine-translated (generated) training data and must be disclosed.
- **Adding the spare groups to the ensemble (CPU check, 2026-11-17):** in 29e's rule, adding T / J / D / K to 組合甲:
  2344–2350 (29e 2350); one flat average of all groups: 2336–2343. More Qwen variants are near-copies (93–94% agreement).
- **43a / 43b (`build_nb43.py`), queued behind 42 (GPU 0) and 42t (GPU 1):** new encoder group e added to group a in BOTH
  ensembles of 29e's rule, then the same merge rule and swap detector. 43a: hfl/chinese-electra-180g-large-discriminator
  (lr 1e-5) + BAAI/bge-reranker-v2-m3 (lr 1e-5). 43b: the two plus IDEA-CCNL/Randeng-T5-784M-MultiTask-Chinese
  (T5ForSequenceClassification, 752M, lr 5e-5). Group a's recipe otherwise (cls_* training data, 2 epochs, batch 4 x 4,
  length 512, seed 2026). 43b trains the T5 and waits for 43a's caches for the other two.
- **43c (`build_nb43c.py`), queued on GPU 0 behind 42 and 43a:** 43a's two models + nghuyong/ernie-3.0-xbase-zh (296M,
  lr 2e-5; 0.12% unknown tokens on traditional text, so no simplified conversion). Trains ERNIE only, reuses 43a's caches.
- **Idea 44 pre-check: memory of labelled training claims (CPU, `scratchpad/memcheck.py`, not built):** on the 263
  decidable hard dev claims (margin < 0.2; 29e right 62.0%). Edit-pattern nearest neighbours over train (21 rule
  features, no model probabilities, restricted to the candidate pair): k = 10 / 25 / 50 / 100 -> 48.7 / 49.8 / 56.3 /
  54.0% (edit columns only 49.0 / 54.4%); "always the more frequent train label" 54.4%. Where the k=50 vote disagrees with
  29e (119 claims): memory right 52, 29e 67. REFUTES/NEI pairs (146): 54.8% vs 61.0%. Near-duplicate train claims
  (bigram Jaccard >= 0.5) exist for 1 of 263; gold evidence page also in train for 7 of 263. A knowledge graph from
  train has almost nothing to retrieve for these claims, and the edit-pattern memory is near the label prior. Not built.
- **Claim-vs-evidence graph pre-check (CPU, cached CKIP alignment hints of 29e's swap detector, not built):** a "graph
  conflict" = an aligned same-type substitution (claim says a where the evidence says b). On the 1,472 dev claims whose
  top two are REFUTES/NEI: conflict 235 claims, 71% gold REFUTES; no conflict 1,237, 40% REFUTES. Rule "conflict ->
  REFUTES, else NEI" 62.2% vs 29e 83.6%. On the 146 hard ones (margin < 0.2) the signal reverses: conflict 23 claims,
  39% REFUTES; rule 43.2% vs 29e 61.0%. The models already use the conflict signal; on the hard claims a conflict is
  as often an annotator NEI as a REFUTES. Not built.
- **44a / 44b (CPU check, `scratchpad/kg44.py`; CKIP segmentation + Stanza zh-hant dependency parse, not built):**
  44a extracts (subject, predicate, object/modifier) triples from claim and top-5 evidence (pronoun / missing subject ->
  page title; predicate match by identity, 同義詞詞林 or bigram overlap) and calls a claim conflict / missing /
  supported. 44b flags a claim that adds a scope or quantity expression (超過, 以上, 第一, 唯一, 至今, 最, 千多年 ...)
  absent from the evidence. On 1,472 REFUTES/NEI top-two dev claims: conflict 397 (52% gold REFUTES), missing 946 (39%),
  supported 67 (76%); scope flag 156 (31% REFUTES). On the 146 hard ones (margin < 0.2): conflict 36 (69% REFUTES, 29e
  right 67%), missing 93 (52%), scope flag 9 (67% REFUTES, opposite of the hypothesis). Rules fixed in advance on 29e's
  hard R/N claims: 44a (conflict -> R, missing -> N) dev 2340, changed 80, fixed 32 / broke 42; test 83 changes, on
  manually read claims new right 1 vs 29e 20. 44b (flag -> N) dev 2347, test 14 changes, read 5: new 0 vs 29e 5.
  Follow-up chosen after seeing results: conflict-only -> REFUTES dev 2351 (6 fixed / 5 broken), 21 test changes, none
  manually read. Triples separate REFUTES/NEI on hard claims better than word alignment (69% vs 39% REFUTES among
  conflicts) but "missing" is not evidence of NEI, and parses are noisy. Not built.

### 44c (CPU check, not built): triples as a SUPPORTS/REFUTES verifier
- Same triple extraction as 44a (CKIP + Stanza, page-title subject fallback), applied to claims whose 28o top two are SUPPORTS/REFUTES.
- Dev, all 544 S/R top-two claims: conflict 182 (55% gold REFUTES), missing 307 (53%), supported 35 (49% REFUTES). Hard (margin < 0.2) 52: conflict 13 (54% REFUTES, 29e right 69%), supported 1.
- Rule fixed in advance (hard claims: conflict -> REFUTES, supported -> SUPPORTS):
  - on 29e: dev 2349 (29e 2350), test 18 changes, judged 4 vs 4.
  - on 41c (5 CV seeds rebuilt from the rule_step cache; test rebuild matches the csv): dev 2349.8 vs 41c 2350.8; test 15 changes, judged 3 vs 3.
  - conflict only on 41c: 2348.8; supported only on 41c: 2351.8 (1.2 changes per seed, 8 test changes, judged 0 vs 2).
- Conclusion: no S/R signal (conflict and supported are both ~50% REFUTES). Not built.

### Error distribution and evidence-miss check (CPU, 29e dev)
- 650 strict errors: 495 label wrong with evidence found or gold NEI, 76 label wrong + evidence missed, 79 label right + evidence missed.
- Label confusions: R<->N 278, S<->R 147, S<->N 146. Margin < 0.2 holds 294 claims / ~146 errors; ~500 errors are at margin >= 0.2.
- Evidence misses (gold S/R): single-sentence gold sets 24/1273, multi-sentence 131/727. Retrieval keeps exactly 5 (no rank 6+).
- 193 missing gold sentences: 84 on a page already in the top 5 (71 claims need only that), 24 on a page linked from a top-5 sentence, 28 page title in top-5 text, 8 title in claim, 39 unreachable by these rules.
- Same-page missing line vs nearest retrieved line: ±1 35, ±2 11, ±3 8, line 0 11, ±4+ 19.
- Every missed claim has >= 1 non-gold slot in its top 5 (mostly 3-4), but dropping rank 5 for all claims loses 28 found claims.
- Naive swaps of rank 5 (rank-1 page next line / previous line / line 0): dev 2344 / 2350 / 2350. No gain without a scorer that sees context.

### 45 (running): context-aware evidence slot-filler
- Cross-encoder hfl/chinese-macbert-large (lr 2e-5, 1 epoch, bs 16, max 256), input = claim || title｜anchor sentence｜candidate.
- Candidates: the top-5 sentences, lines ±1..±3 around them, line 0 of their pages. Anchor = the top-5 sentence the candidate sits next to.
- Train only: simulated top 5 = sub15 DeBERTa pool top 5 (99.6% contain a gold sentence, so only 304 positives fell outside it);
  added a second view per multi-sentence gold set (keep one gold sentence, drop the rest, back-fill from the pool) -> 190,210 pairs, 41,539 positive, 7,198 outside the top 5.
- Labels stay 29e's; only evidence changes. Primary rule fixed in advance: <= 2 swaps/claim, replace a rank 3-5 slot scoring <= 0.2 with a new candidate scoring >= 0.5.
- Runs through the GPU lock (analysis/queues/run_45.sh), exclusive GPU; delays 43a or 43b by ~1.5-2 h.

### 42 / 42t results (finished 11-18 00:25 / 00:09)
- 42 (V = W recipe + OCNLI + 30k English VitaminC warm-up): V alone 2295 (W 2305); 29e rule with V for W: dev 2349 (29e 2350). Test 23 changes vs 29e; judged 19: new right 7, 29e right 11.
- 42t (U = same, VitaminC translated by opus-mt-en-zh + OpenCC; 8,058/30,000 kept, 2,699 cases): U alone 2288; 29e rule with U: dev 2352. Test 21 changes; judged 16: new right 8, 29e right 7.
- Neither reaches 2363. 42t's +2 is within noise (test reading 8 vs 7).

### 45 result (finished 11-18 00:57)
- Primary rule: dev 2351 (29e 2350), evidence changed on 29 dev claims, fixed 2, broke 1. Test: 47 claims' evidence changed.
- Diagnostics: best 2352 (cand >= 0.3). The model is too conservative on the target case: of 67 missing gold sentences that were candidates, median score 0.01, only 12% >= 0.5. Non-gold new candidates >= 0.5: 0.1%.

### GPU failure (11-18 ~01:24)
- GPU 0 fell off the bus during 43a's full run ("CUDA error: unspecified launch failure"); nvidia-smi: "Unable to determine the device handle for GPU0: Unknown Error".
- 43b (GPU 1) failed its smoke test with "CUDA driver error: unknown error"; 43c had no GPU 0. CUDA now fails to initialise on GPU 1 too. Needs a GPU reset / reboot (admin).
- 43a/43b/43c not requeued.

### 42t public: 0.90000 (11-18)
- 29e / 41c / 37e 0.901, 24e 0.902. 21 real labels differ from 29e (about 4 in public); -0.001 is about one claim, within noise.
- Rule fixed before the score (public >= 0.901 -> 41c + 42t): not met. Final picks stay 41c + 37e (41c + 24e if self-training on test claims may break the rules).

### 43a-c requeued after the reboot (11-18 08:42)
- Removed the 5-minute ELECTRA checkpoint from the crashed 43a run and the 43b smoke leftovers; crash-time logs kept as analysis/queue_43{a,b,c}.gpucrash.log.
- run_43c_after_43a.sh now waits for "43a ... (exit 0)" and stops if 43a fails (the old log's "(exit 1)" would have started it at once).
- 43b smoke test ran out of memory on Randeng-T5 (752M, full fine-tune, batch 4 x 512). build_nb43.py now enables gradient checkpointing
  for encoder-decoder models only (same gradients, slower): peak 14.6 GB in a 3-step test. 43a/43c unaffected; 43b requeued 09:31 (OOM log: queue_43b.oom.log).

### 43a / 43b / 43c results (finished 11-18 10:43 / 12:13 / 12:05)
- Group e (new architectures) added to group a in both 24e and 27b, then 29e's rule. Dev strict (29e 2350; bar 2363):

| Run | e members (dev accuracy) | e alone | a+e (a alone 2308) | 28o+e (28o 2348) | Primary |
|---|---|---|---|---|---|
| 43a | ELECTRA-large 0.766, bge-reranker-v2-m3 0.771 | 2272 | 2304 | 2344 | 2345 |
| 43b | + Randeng-T5 0.708 | 2270 | 2304 | 2334 | 2336 |
| 43c | + ERNIE 3.0 xbase 0.782 | 2298 | 2305 | 2346 | 2347 |

- Test vs 29e: 43a 39 changes (judged 17: new 9 / 29e 7); 43b 47 (9 / 12); 43c 53 (11 / 10).
- All below 29e. The new encoders are weaker than group a's members and add no diverse signal: a+e is below a alone.
  Randeng-T5 (0.708) drags 43b down. ERNIE is the best single new model (0.782) but 43c still loses 3.
- Archived in past_notebooks/submission43 and past_submissions/submission-43{a,b,c}. Final picks unchanged.

### 46 (CPU check, not built): 43c's ERNIE merged with other methods
- analysis/cpu_checks/merge46.py; cached outputs only. Reproduces 43c's 28o+e (2346). 29e's swap flips copied (dev 4, test 2).
- Combinations fixed before results (dev strict, 29e 2350 / 41c 2350.8):
  - A: ERNIE alone added to group a: 2340 (test 29 changes vs 29e; judged 14: new 5 / 29e 8)
  - B: A + 42t's U for W: 2349 (36; 9 / 10)
  - C: A + 41c switches: 2340.2 (5 seeds)
  - D: B + 41c switches: 2348.2 (39; 10 / 10)
- ERNIE alone is worse than 43c's three new models together (2340 vs 2346): one extra member over-weights the encoder side.
  No combination reaches 29e. Not built.

### 46b (running, started 11-18 13:50 on GPU 0): W trained 3 epochs (group Z)
- build_nb46b.py (variant "e" of build_nb41.py): W exactly (N data, seed 2030, H head, 1-epoch OCNLI warm-up, LoRA, lr), but the CFEVER
  training runs 3 epochs instead of 2 (linear decay over 3). Recipe "HN3" adds ("CFEVER epochs", 3) to the fingerprint, so W's caches are not reused.
- Fixed in advance: primary = 29e's rule with Z in place of W; bar 2363. Read-out: if Z alone beats W alone (2305) by more than ~10,
  retraining the other groups for 3 epochs may be worth it; otherwise 2 epochs is enough.

### 46c / 46d (queued 11-18 14:06 on GPU 1, in order): Y and X trained 3 epochs (groups F / I)
- build_nb41.py generalised: REPL = the group replaced (W for 46b; Y for 46c; X for 46d), its data (x data for X/Y) and seed
  (Y 2034, X 2030) are kept; recipe HN3 (3 CFEVER epochs). The new group replaces Y / X on the 27b side of 29e's rule (W stays).
- Checked: all variants (41a, 41b, 42, 42t, 46b-d) build; 41a-42t unchanged; 46b's rebuild differs from the running build only in a
  comment and an equivalent p27b expression. Runner: analysis/queues/run_46cd.sh.
- Afterwards (CPU): all three 3-epoch groups together (Z for W, F for Y, I for X) in 29e's rule.

## 46b / 46c results (3-epoch LLM groups) — 2026-11-18

| Run | Group swapped | New group alone | 2-epoch original alone | Primary dev strict (29e = 2350) |
|---|---|---|---|---|
| 46b | W → Z (nei data, 3 ep) | 2284 (acc 0.784) | 2305 (acc 0.791) | 2341 |
| 46c | Y → F (x data, P_SEED 2034, 3 ep) | 2276 (acc 0.783) | 2305 (acc 0.796) | 2345 |

Member dev accuracies all dropped by 0.3–2 points (e.g. Z Qwen3.5 0.767 vs W 0.784; F Qwen3.5 0.777 vs Y 0.787).
The third epoch overfits CFEVER. Neither run is near the upload bar (2363); not uploaded.
Power caps (GPU 0 250 W, GPU 1 300 W) held temperatures at 76–81 °C with no thermal slowdown.

## 46d cancelled; 46e / 46f setup (lower CFEVER learning rate) — 2026-11-18

- 46d (X for 3 epochs) was cancelled during its smoke test (log kept as `analysis/queue_46d.cancelled.log`); 46b/46c already showed 3 epochs hurts.
- build_nb46e.py / build_nb46f.py (variants "l" / "m" of build_nb41.py, recipe "HNL"): W exactly (nei data, seed 2030, H head, 1-epoch OCNLI warm-up at 2e-4, LoRA, 2 epochs), but the CFEVER training uses learning rate 1e-4 (46e, group O) / 5e-5 (46f, group C) instead of 2e-4. They replace W in 29e's rule.
- Fixed in advance: primary = 29e's rule with W → O / C. Read the trend from the groups alone (W alone = 2305).
- Started 19:55: 46e on GPU 0 (250 W cap), 46f on GPU 1 (300 W cap).

## 46e / 46f results (lower CFEVER learning rate) — 2026-11-18

| Run | CFEVER LR | New group alone | W alone (2e-4) | Member acc (Qwen3.5 / Qwen3) | Primary dev strict (29e = 2350) |
|---|---|---|---|---|---|
| 46e (O) | 1e-4 | 2312 (acc 0.795) | 2305 (acc 0.791) | 0.784 / 0.773 (W: 0.784 / 0.774) | 2347 |
| 46f (C) | 5e-5 | 2313 (acc 0.797) | 2305 | 0.785 / 0.768 | 2346 |

The group alone gains +7/+8, but member accuracies are unchanged (within ±0.6 points), so this is within seed noise.
In the ensemble both are below 29e (−3 / −4). No trend across learning rates; 2e-4 at 2 epochs is kept. Not uploaded.

### 47 (CPU check, not built): today's extra LLM groups averaged into 29e's slots — `analysis/cpu_checks/merge47.py`

Fixed before results. Per-model mean inside a slot keeps the slot's weight.

| Combination | Dev strict | Test changes vs 29e | Judged: new / 29e |
|---|---|---|---|
| A: W slot = W+O+C | 2347 | 13 | 3 / 7 |
| B: W slot = W+O+C+Z, Y slot = Y+F | 2343 | 17 | 3 / 8 |
| C: O, C as extra members | 2348 | 27 | 5 / 5 |
| D: A + 41c switches (5 seeds) | 2347.4 | 19 | 5 / 8 |
| E: B + 41c switches | 2344.2 | 22 | 5 / 8 |

None beats 29e (2350) / 41c (2350.8). Seed or recipe averaging of the same LLMs adds nothing.

### LLM evidence truncation check (CPU)
Qwen tokens of the 20c top-5 evidence context on dev: median 268, p90 392, p99 529, max 709. Only 47 claims (1.6%) exceed MAX_CONTEXT_TOKENS = 512, and 29e's error rate on them (17.0%) is not above average (19.0%). A longer context is not worth a run.

### 46g / 46h setup (LoRA capacity and full fine-tuning) — 2026-11-19
- build_nb46g.py (variant "r", recipe "HNR", group I): W exactly, but LoRA rank / alpha 64 / 128 (W: 16 / 32), warm-up and CFEVER.
- build_nb46h.py (variant "f", recipe "HNF", group Q): W exactly, but full fine-tuning (no LoRA), gradient checkpointing,
  lr 2e-5 for the OCNLI warm-up and CFEVER (fixed in advance). Because the disk has only ~20 GB free, no mid-training
  checkpoint is written (a full checkpoint with AdamW state is ~10 GB); the final weights are saved in bf16 (~1.6 GB per model).
- Both replace W in 29e's rule (primary fixed in advance). Smoke tests started 07:23 and passed (46h peak GPU memory 15.2 GB); full runs started 08:17 (46g, GPU 1) and 08:20 (46h, GPU 0).

### 46g / 46h results (finished 11:19 / 12:19) — both clearly worse

| Run | Change | New group alone | Member acc (Qwen3.5 / Qwen3) | OCNLI dev after warm-up | CFEVER epoch-2 train loss | Primary dev strict (29e = 2350) |
|---|---|---|---|---|---|---|
| W / 46e (reference) | LoRA r16, 2e-4 | 2305 / 2312 | 0.784 / 0.774 | 0.933 / 0.932 (46e) | 0.29 / 0.34 (46e) | 2350 |
| 46g (I) | LoRA r64 / alpha 128 | 2202 | 0.739 / 0.749 | 0.911 / 0.916 | 0.45 / 0.41 | 2336 |
| 46h (Q) | full fine-tuning, 2e-5 | 2205 | 0.745 / 0.757 | 0.909 / 0.912 | 0.38 / 0.35 | 2344 |

Both alone drop about 100 strict (3–4 points of accuracy per model). Rank 64 at the same lr trains worse (higher loss);
full fine-tuning reaches a similar training loss but generalises worse. LoRA r16 at 2e-4 for 2 epochs stays. Not uploaded.
46h's bf16 weights (3.4 GB) are kept in bert_student_output/models/classifiers/sub46hQ_*.

### 46i setup: CHEF added to the warm-up — 2026-11-19
- build_nb46i.py (variant "c", recipe "HNC", group G): W exactly, but the 1-epoch warm-up set is OCNLI (entailment / contradiction, as W)
  + CHEF (Hu et al., NAACL 2022; https://github.com/THU-BPM/CHEF), downloaded in code from the authors' Google Drive link.
- Fixed in advance: CHEF train + dev (not test); claims with no gold evidence dropped (train keeps 6,450 of 8,002, dev 689 of 999;
  about 7,139 in total: S 2,854 / R 3,842 / N 443); evidence sentences joined in order; the article title is not used (it often states
  the verdict); OpenCC s2t; labels 0/1/2 = supported/refuted/NEI.
- Primary = 29e's rule with W → G. Started on GPU 1.

### 46i result (finished 17:08) — CHEF warm-up does not help
- Warm-up set: 40,394 pairs (OCNLI 33,255 + CHEF 7,139); OCNLI dev after warm-up 0.935 / 0.931 (46e: 0.933 / 0.932). CFEVER training loss as W.
- G alone 2292 (acc 0.786) vs W alone 2305 (0.791); members 0.774 / 0.773 vs W 0.784 / 0.774.
- Primary (29e's rule, W → G) 2339 vs 29e 2350; 22 real test labels differ from 29e. Not uploaded.
- Same pattern as VitaminC (42): an extra same-task warm-up set does not transfer to CFEVER. The planned follow-ups (CHEF mixed into the CFEVER training, CHEF warm-up for the encoders) are dropped.

### 46j / 46k setup: early stopping and reduce-on-plateau — 2026-11-19
- build_nb46j.py / build_nb46k.py (variants "j" / "k", recipes "HNE" / "HNP", groups E / T): W exactly (nei data, seed 2030, OCNLI warm-up,
  LoRA r16, lr 2e-4), but the CFEVER training uses `train_llm_dyn` with a validation set. Fixed in advance:
  - validation = 5% of W's training claims (by claim text, with every row made from them; seed SEED+45); CFEVER dev is not used;
  - validation cross-entropy every 250 updates (~8 per epoch), at most 3 epochs, the best adapter is restored, curve saved to
    `bert_student_output/cache/dyn_history/`;
  - 46j: warm-up as W, then linear decay over 3 epochs; stop after 3 checks without improvement;
  - 46k: warm-up as W, then constant lr; halve after 2 checks without improvement, at most 3 times, then stop at the next plateau.
  - No mid-training checkpoints (an interruption retrains that model). The smoke test validates every 3 updates so the logic runs.
- Smoke tests started 20:10: 46j on GPU 0, 46k on GPU 1.

### 46j result (finished 23:11) — early stopping stops too early
- Both models stopped at epoch 1.14 and restored the best checkpoint at epoch 0.76 (validation loss 0.471 / 0.481).
- The validation loss is noisy (~1,600 rows; e.g. 0.471 → 0.496 → 0.514 → 0.508 after the best), so patience 3 ends training at about half of W's length.
- E alone 2225 (acc 0.769; members 0.749 / 0.763) vs W 2305 (0.784 / 0.774); primary (W → E) 2339 vs 29e 2350. Not uploaded.
- 46k's first model (Qwen3.5) kept training: lr halved at epochs 0.76, 1.27, 2.03; best at epoch 1.65 (val loss 0.409, acc 0.845).

### 46l setup: 46j with fixed early stopping — 2026-11-19
- build_nb46l.py (variant "s", recipe "HNE", group J): identical to 46j (same 5% validation split, linear decay over at most 3 epochs), plus three
  fixes fixed in advance: stop on the mean of the last 3 validation losses (the restored checkpoint is the one where that mean was lowest);
  no stop and no restored checkpoint before epoch 1.5; patience 6 checks (~0.75 epoch). 46j / 46k behave exactly as before (smoothing 1, minimum 0).
- Smoke test started 11-19 23:23:36 on GPU 0.

### 46k / 46l results (finished 00:30 / 04:27) — dynamic schedules do not beat the fixed 2-epoch decay

| Run | Best checkpoint (epoch, Qwen3.5 / Qwen3) | Group alone | Members (Qwen3.5 / Qwen3) | Primary dev strict (29e = 2350) |
|---|---|---|---|---|
| W (fixed linear decay to 0 at epoch 2) | 2.00 (fixed) | 2305 | 0.784 / 0.774 | 2350 |
| 46j early stopping | 0.76 / 0.76 | 2225 | 0.749 / 0.763 | 2339 |
| 46k reduce-on-plateau | 1.65 / 1.90 | 2272 | 0.771 / 0.774 | 2345 |
| 46l fixed early stopping | 1.90 / 1.90 | 2244 | 0.760 / 0.769 | 2338 |

- The fixed early stop worked as designed (best at epoch 1.90, stopped at 2.66), but the group is still below W.
- In every dynamic run, validation loss jumps at the start of the third epoch (e.g. 46l Qwen3.5 0.435 → 0.642 at epoch 2.03): the models overfit as soon as they see the data a third time, which matches 46b/46c.
- The selected checkpoints sit at a learning rate that has not decayed to 0 (46l: linear decay over 3 epochs), and train on 95% of the data. W's schedule, which anneals to 0 exactly at epoch 2, beats every checkpoint picked on the validation set.
- None uploaded. LLM training settings are final: LoRA r16, lr 2e-4, linear decay over 2 epochs.

### 48 (CPU check, not built): more OCNLI-warmed LLM groups in 29e's 24e side — `analysis/cpu_checks/ocnli48.py`
H and P have no OCNLI warm-up; K (26b) is W's recipe with P's seed. Fixed before results:
A: P → K 2346 (judged 8 / 29e 6) · B: H → K 2350 (6 / 9) · C: K added 2350 (3 / 6). No gain over 29e (2350).

### 46m / 49 setup: more uses of OCNLI — 2026-11-20
- **46m** (build_nb46m.py, variant "o" of build_nb41.py, recipe "HNM", group U): W's data and recipe, but no separate warm-up;
  OCNLI entailment / contradiction (the same 33,255 pairs) is mixed into the CFEVER training data and trained together for 2 epochs
  (multi-task). Replaces W in 29e's rule. Smoke test started 06:50 on GPU 1.
- **49** (build_nb49.py, based on build_nb43.py, group n): group a's four encoders retrained exactly as in 20f (models, learning
  rates, inputs, training data, seed 2026, 2 epochs), each first warmed up 1 epoch on OCNLI entailment / contradiction (no neutral;
  18b's encoder warm-up kept neutral, and neutral is what hurt the LLM warm-up in 24 vs 24e). n replaces a in both ensembles of
  29e's rule (fixed in advance). Final encoder weights are not saved (disk); probabilities are cached. Started on GPU 0.

### 46m / 49 results (finished 12:05 / 11:57)

**46m (OCNLI multi-task, group U): no gain.** U alone 2288 (acc 0.788; members 0.780 / 0.768) vs W 2305 (0.784 / 0.774);
primary (W → U) 2347 vs 29e 2350; 22 real test labels differ from 29e. Not uploaded. Sequential warm-up stays.

**49 (group a's encoders + OCNLI warm-up without neutral, group n): small gain, within noise.**

| | a (20f) | n (49) |
|---|---|---|
| DeBERTa-710M / Erlangshen-NLI / MacBERT-L / RoBERTa-L dev acc | 0.787 / 0.784 / 0.773 / 0.767 | 0.789 / 0.777 / 0.779 / 0.770 |
| Group alone strict | 2308 | 2312 |

- Primary (29e's rule, a → n on both sides): **dev 2353** (29e 2350); 24e‴ 2347 (24e 2341), 27b‴ 2352 (27b 2348), 28o‴ 2353 (28o 2348).
- Upload bar 2363 not reached; not uploaded.
- `analysis/cpu_checks/check49.py`: 47 real test labels differ from 29e (51 from 41c); judged sample 20: 49 right 9, 29e right 11.
  49 + 41c's switches: dev mean 2354.6 over 5 seeds (2353–2356); judged 22: new 10 / 29e 12.
  (Copying 29e's swap flips instead of 49's own swap detector gives dev 2355 with identical test labels; the fixed primary is 2353.)
- Every 28o-level arm gains 4–5 over its 29e counterpart, but n alone is only +4 over a and member accuracy moves ±0.7 points, so a single
  seed cannot separate this from noise. Neutral-free warm-up is at least not harmful for the encoders (18b with neutral: +3).

### 49 public: 0.90100 (11-20)
Uploaded by the user as a look (below the 2363 bar). Same range as 24e 0.902 / 42t 0.900 / 27b 0.900; consistent with a +3 dev change
that public (~1,000 claims, ~8 of 49's 47 changed claims) cannot resolve. Final picks unchanged.

### Should 49 be a final pick? (CPU, `analysis/cpu_checks/pick49.py`) — no
Judged sample (85 hand-read test claims, 40 marked confident; built from claims where earlier candidates disagreed):

| Candidate | Judged right (all / confident) | Real labels differing from 29e / 41c |
|---|---|---|
| 29e | 62 / 34 | 0 / 6 |
| 41c | 63 / 34 | 6 / 0 |
| 37e | 62 / 31 | 31 / 33 |
| 42t | 63 / 32 | 21 / 25 |
| 49 | 60 / 27 | 47 / 51 |
| 49 + 41c switches | 60 / 26 | 52 / 46 |

- On the confident claims 49 is 7 behind 41c (27 vs 34); on the 21 judged claims where 49 and 41c differ: 49 right 9, 41c right 12.
- Vote of 39 other strong runs (dev >= 2340): they side with 41c on 46 of 51 differing claims, but every voter shares group a,
  which is exactly what 49 changes, so the vote is biased toward 29e/41c and only weak evidence.
- Public: 49 0.901 = 41c. Decision: final picks stay 41c + 37e; the second-seed probe is not needed for the pick.

### 49b / 49c setup: seed check of 49 — 2026-11-20
- build_nb49b.py / build_nb49c.py (variants "b" / "c" of build_nb49.py): seed 2027 for group a's four encoders.
  49b = 49's recipe (OCNLI warm-up without neutral); 49c = control without warm-up (the 20f recipe with the new seed).
  Both replace a in both ensembles of 29e's rule. 49's own build is unchanged (same fingerprint and caches).
- Rule fixed before results: the encoder warm-up counts as real if 49b's primary dev strict beats 49c's by >= 3
  (49 vs 29e was +3 at seed 2026). Then 41c + 49 become the final picks; otherwise 41c + 37e stay.
- Manual reading of the 30 unjudged test claims where 49 and 41c differ: 49 right 17, 41c right 11 (2 unclear / neither);
  with the 21 judged earlier, 49 26 vs 41c 23 over all 51.

### 49b / 49c results (finished 17:40 / 16:51) — the encoder warm-up holds on a second seed

| Seed | Encoders | Group alone | Primary dev strict (29e's rule, a replaced) | Members (RoBERTa / MacBERT / NLI / DeBERTa) |
|---|---|---|---|---|
| 2026 | a (20f, no warm-up) | 2308 | 2350 (29e) | 0.767 / 0.773 / 0.784 / 0.787 |
| 2026 | 49 (warm-up) | 2312 | 2353 | 0.770 / 0.779 / 0.777 / 0.789 |
| 2027 | 49c (no warm-up, control) | 2278 | 2331 | 0.772 / 0.758 / 0.780 / 0.772 |
| 2027 | 49b (warm-up) | 2304 | 2341 | 0.770 / 0.773 / 0.770 / 0.785 |

- Warm-up effect: +3 at seed 2026, **+10 at seed 2027** (group alone +4 / +26). The rule fixed in advance (49b ≥ 49c + 3) is met.
- The encoder seed alone moves the ensemble by 19 (2350 → 2331): 29e's 2350 rests partly on a good seed for group a.
- Decision (by the rule): **final picks 41c + 49.** 49b (57 real test labels differ from 29e) is not a pick; it only confirms the effect.

### 50 (CPU check, not built): averaging the two warmed encoder seeds — `analysis/cpu_checks/seedavg49.py`
29e's swap flips copied (so 49 shows 2355 here vs its own 2353). Fixed before results:
A: encoder slot = per-model mean(49, 49b) 2349 (judged 6 / 29e 14) · B: A + 41c switches 2349.0 · C: 49 + 41c switches 2354.6 (49 alone 2355).
Seed averaging does not help (as with the LLM groups in 47), and 41c's switches add nothing on top of 49. 49 stays as is.

### 49d / 49e setup: more of the encoder warm-up — 2026-11-20
- build_nb49d.py / build_nb49e.py (variants "d" / "e" of build_nb49.py), seed 2026 like 49, replacing a in 29e's rule:
  - 49d: warm-up = OCNLI (33,255) + 70,000 CMNLI pairs (CLUE cmnli_public.zip, downloaded in code; entailment / contradiction only,
    sampled with seed SEED+49), 1 epoch. CMNLI was dropped in 19 when it kept neutral and pulled predictions toward refutes.
  - 49e: warm-up = OCNLI only, 2 epochs.
- Rule fixed before results: a run replaces 49 as a final pick only if its primary dev strict is >= 2356 (49's 2353 + 3).

### 49f / 49g queued (start after 49e on GPU 1 / 49d on GPU 0) — 2026-11-20 night
- build_nb49f.py (variant "f"): encoder warm-up = OCNLI + 70,000 CMNLI (no neutral), **2 epochs** (49d's data with 49e's length).
- build_nb49g.py (variant "g"): as 49f with 1.5x the warm-up data: OCNLI + 121,627 CMNLI (total ~154,900 pairs), 2 epochs.
- Seed 2026, a replaced in both ensembles; same rule as 49d/49e: replaces 49 as a final pick only if primary dev strict >= 2356.

### 49d / 49e results (finished 02:06 / 00:50)

| Run (seed 2026) | Encoder warm-up | Group alone | Members (RoBERTa / MacBERT / NLI / DeBERTa) | Primary dev strict |
|---|---|---|---|---|
| a (20f) | none | 2308 | 0.767 / 0.773 / 0.784 / 0.787 | 2350 (29e) |
| 49 | OCNLI, 1 epoch | 2312 | 0.770 / 0.779 / 0.777 / 0.789 | 2353 |
| 49d | OCNLI + 70k CMNLI, 1 epoch | **2321** | 0.779 / 0.776 / 0.782 / **0.796** | 2350 |
| 49e | OCNLI, 2 epochs | 2302 | 0.770 / 0.770 / 0.766 / 0.791 | 2346 |

- 49d gives the strongest encoder group so far (+13 over a, +9 over 49; DeBERTa 0.796 is the best single encoder), but the ensemble does not
  improve (2350 < 49's 2353): the LLM-heavy average does not pass the encoders' gain through.
- 49e: a 2-epoch warm-up hurts (group alone -10 vs 49). Neither reaches the 2356 bar; 41c + 49 stay. 49f / 49g still running.

### 49d vs 29e on test (both dev 2350), manual reading — `analysis/cpu_checks/dump49d.py`, verdicts in `judged49.json`
51 real test claims differ. Judged before (judged110 + judged49): 49d 11 / 29e 19; 20 newly read: 49d 11 / 29e 2 (4 neither, 3 unclear).
Total 49d 22 vs 29e 21: a tie, matching the tied dev score. (49 vs 41c was 26 vs 23.) Picks unchanged: 41c + 49.

### 49d public: 0.90000 (11-21)
49 0.901, 41c 0.901, 29e 0.901. -0.001 is about one public claim (noise). Picks unchanged: 41c + 49.

### 49f result (finished 08:46) — MacBERT diverged; no candidate
- MacBERT-L diverged during the warm-up (epoch 1: loss 0.41 at step 8,000, then rising to 0.61; epoch 2 flat at 0.697 = ln 2) and never
  recovered on CFEVER (loss 1.11 ≈ ln 3): dev accuracy 0.3333, every claim predicted NEI. The other three encoders are healthy
  (RoBERTa 0.778, NLI 0.780, DeBERTa 0.795).
- Primary (with the dead MacBERT) 2347; diagnostic without MacBERT (3 encoders, not fixed in advance) 2346. Below 2356 either way; not rerun.
- 49g's MacBERT (same data family, 1.5x, 2 epochs) is healthy (0.781); 49g's DeBERTa is still training.

### 49f + 49's MacBERT (diagnostic, chosen after the divergence) — `analysis/cpu_checks/mix49f.py`
Encoder group alone 2311 (49: 2312); ensemble 2346 with copied swap flips (49: 2355 the same way). No gain.

### 49g result (finished ~13:xx) — strongest encoder group, no ensemble gain
- Warm-up OCNLI + 121,627 CMNLI (no neutral), 2 epochs. Members RoBERTa 0.783 / MacBERT 0.781 / NLI 0.771 / DeBERTa 0.790 (all healthy).
- Encoder group alone **2327** (best so far; a 2308, 49 2312, 49d 2321), but primary dev 2346 (49: 2353). Below 2356; not a pick.
- Summary of the encoder warm-up series: more NLI data keeps raising the encoders alone (2308 → 2312 → 2321 → 2327), but the ensemble
  peaks at 49 (2353); the stronger encoders agree more with the LLM groups and add less to the average. Final picks: 41c + 49.

### 51 (CPU check, not built): equal weight for the encoder group — `analysis/cpu_checks/encweight51.py`
Weight fixed before results: each side of 29e's rule = 0.5 x mean(4 encoders) + 0.5 x mean(LLM members) (flat mean: encoders ~1/4).
Bar fixed before results: >= 2358 (49 flat measured the same way, 2355, + 3). 29e's swap flips copied.

| Encoders | Flat | Encoders 50% |
|---|---|---|
| a (20f) | 2350 | 2346 |
| 49 | 2355 | 2356 |
| 49d | 2351 | 2356 |
| 49g | 2348 | **2362** |

- 49g at 50% clears the bar (2362; one short of the 2363 upload bar). The stronger the encoders, the more the weight helps.
- It changes 104 real test labels vs 29e (R→N 26, N→R 20, S→R 16, R→S 16, N→S 15, S→N 11).
- Judged claims split by source: judged110 (38 of the 104): weighted 11 / 29e 22; judged49 (24 more): weighted 17 / 29e 6.
  Combined 28 vs 28; 42 changed claims unjudged. Not a pick yet; needs the remaining claims read before replacing 49.

### 51 follow-up: manual reading of the weighted 49g's changed test claims — `analysis/cpu_checks/dump51.py`
40 unjudged claims read (verdicts added to judged49.json): weighted 49g 18 / 29e 16 (3 neither, 3 unclear).
All 104 changed claims: weighted 49g 46 vs 29e 44 — a near-tie for twice as many label changes as 49 (49 vs 41c: 26 vs 23 over 51).
The +9 dev over 49 does not show on test. Not a pick; final picks stay 41c + 49.

### 52 (CPU check): cross-validated encoder weight — `analysis/cpu_checks/cvweight52.py`
Grid fixed before results: flat, w ∈ {0.3, 0.4, 0.5, 0.6, 0.7}; 200 random 50/50 dev splits; tune on one half, score on the other vs flat.

| Encoders | Full-dev strict (flat / 0.3 / 0.4 / 0.5 / 0.6 / 0.7) | Out-of-sample gain of tuned vs flat (per 1,500-claim half) |
|---|---|---|
| a (20f) | 2350 / 2347 / 2342 / 2346 / 2341 / 2332 | −2.3 (better 0%, worse 30%) |
| 49 | 2355 / 2354 / 2355 / 2356 / 2354 / 2352 | −2.8 (better 0%, worse 70%) |
| 49g | 2348 / 2346 / 2354 / 2362 / 2361 / 2360 | **+4.1** (better 80%, worse 10%) |

- For 49g the weight effect is real within dev (+~8 on full dev over 49g flat, i.e. ~2356 out of sample), but that only brings it level
  with 49 flat (2355), matching the manual test reading (46 vs 44). For a and 49, tuning hurts. Picks unchanged: 41c + 49.

### 49g-weighted public: 0.89500 (11-21)
−0.006 vs 49 / 41c / 29e (0.901): about 6 public claims worse, among the ~17 of its 104 changed labels that fall in the public part.
Bar fixed before upload (>= 0.904 for a second look) not met. Confirms the test reading (tie) and dev-overfit risk. Picks: 41c + 49.

### Kaggle package for 49 (2026-11-21)
- `build_nb_kaggle.py --base 49` -> `NLP_HW3_NTHU_115065538_kaggle_49.ipynb`; report `analysis/kaggle/report_49.md` (make_reports.py: 49 added;
  the four existing reports and Kaggle notebooks rebuild byte-identical). kaggle_first_reader.py gains 49-only rewrites (R49) for the encoder
  warm-up cell and its combination labels; logic unchanged.
- Manifest + the 4 n-group caches (`cls_probs_sub49n_*`); dataset rebuilt (123 manifest files, 159 zip entries, 35 MB zip).
- New `analysis/kaggle/test_kaggle_layout.sh BASE DIR` (competition files + packaged dataset as inputs, no GPU, OpenCC shim, Hugging Face
  offline): 49 and 41c both reproduce their CSVs byte for byte; 49 trains nothing and reads its 4 encoder caches.
- README: final picks section (41c + 49), history rows, Kaggle paragraph updated.

### 53 (CPU check): 41c's final step with LightGBM / CatBoost — `analysis/cpu_checks/boost53.py`
Same features (dumped from the 41c Kaggle notebook run on CPU), folds, 5 seeds and rule (margin < 0.2, >= 0.8); matching settings
(depth 3, lr 0.05, 120 rounds, 0.8 sampling). Bar fixed before results: CV mean >= 2353.8. The harness reproduces 41c exactly.

| Model | CV dev strict (5 seeds) | Mean | Test labels changed vs 29e |
|---|---|---|---|
| XGBoost (41c) | 2350 2349 2352 2351 2352 | 2350.8 | 6 |
| LightGBM | 2348 2350 2352 2353 2350 | 2350.6 | 7 (6 shared with 41c + 1) |
| CatBoost | 2349 2351 2349 2350 2349 | 2349.6 | 1 |

No gain: the final step's signal is weak (86% of its information is the ensemble's own probabilities), so the learner hardly matters.
lightgbm 4.7.0 and catboost 1.2.10 were installed into nlp-hw3 with uv for this check (not needed by any notebook).

### 54: RWKV-7 World 0.4B (attention-free) as extra LLM members (2026-11-21 22:2x → 11-22 ~00:40)
- Model: `RWKV/RWKV7-Goose-World2.9-0.4B-HF` @ e94655a, loaded through fla 0.6.0 (no remote model code), own World tokenizer (`analysis/rwkv/`).
- Recipe: Qwen groups' recipe (LoRA r16, 3-way head from " A"/" B"/" C", lr 2e-4, seed 2030), 1 epoch OCNLI without neutral, then 2 CFEVER epochs.
- Runs: V on W's data (GPU 0, 128.5 min); VX on X's data (GPU 1, 120.2 min). Inputs come from the Kaggle-49 notebook dump.

| | OCNLI dev (2-way) | CFEVER loss ep1 / ep2 | dev accuracy (single model) |
|---|---|---|---|
| V | 0.9145 | 0.692 / 0.379 | 0.7463 (W: 0.774 / 0.784) |
| VX | 0.9145 | 0.686 / 0.367 | 0.7533 (X: 0.777 / 0.782) |

**Ensemble check (`analysis/cpu_checks/rwkv54.py`), fixed before results:** V joins the 24e side and VX the 27b side of 49's rule, with 29e's swap flips copied.
- The bar was 49 + 3. Measured this way 49 is 2355, so the effective bar is 2358.
- Result: dev **2351** (49: 2355). Fails.
- Test: 29 real labels change vs 49. On 24 judged claims, 54 is right on 8 and 49 on 15.

**Not built.** At 0.4B, RWKV is ~3 points weaker than the Qwen members and pulls the ensemble down. Picks unchanged: 41c + 49.

### 49s / 49a setup: SWA and FGM on 49's encoder group (2026-11-22)
- build_nb49s.py / build_nb49a.py (variants "s" / "a" of build_nb49.py): 49 exactly (seed 2026, 1-epoch OCNLI warm-up without neutral, then 2 CFEVER epochs, n in place of a on both sides), plus one change in the CFEVER training:
  - 49s: SWA. Weight snapshots every 1000 batches of the final epoch, plus the final weights, averaged before prediction.
  - 49a: FGM adversarial training. After each normal backward, perturb the word embeddings by epsilon 1.0 along the normalised gradient, backward the perturbed loss, then restore. The warm-up is unchanged.
- Rule fixed before results: CPU check with 29e's swap flips copied (49 = 2355 that way). A run replaces 49 only if dev >= **2358** and it is not worse than 49 on the judged test claims it changes.
- Runs: 49s on GPU 0, 49a on GPU 1 (`analysis/queues/run_one_gpu.sh`, smoke test first).

### Kaggle notebooks 41c / 49 tidied (2026-11-22)
- New `analysis/notebook_builders/kaggle_polish.py`, called by `build_nb_kaggle.py` after `kaggle_first_reader`. Applies to 41c and 49 only.
- Removes experiment machinery the final run never uses:
  - smoke-test switches (`SMOKE`, `TRAIN_LIMIT`);
  - GPU scheduling (`CUDA_VISIBLE_DEVICES` default, waiting for another GPU's caches);
  - the dynamic upload threshold (`current_best.json` read/write);
  - in 49's encoder cell, the switched-off options (CMNLI, the no-warm-up control, SWA, FGM).
- Layout:
  - 49: long cells split at natural boundaries (longest 276 → 135 lines), a heading with a one-line explanation on every code cell, and the n-group encoder cells moved into their own section ("6. Encoder 分類器：n 組"). Sections renumbered.
  - 41c: headings added to its two unlabelled cells.
- Safety: every edit must match exactly once. A final check fails the build if any removed name is still in the code.
- Offline Kaggle-layout test (no GPU, no OpenCC, Hugging Face offline): **41c and 49 both reproduce their submitted CSVs byte for byte**. The dataset zip is unchanged.

### 49s / 49a results (finished 11-22 23:11 / 23:01) — `analysis/cpu_checks/swafgm55.py`
- 49s ran out of GPU memory on DeBERTa at the first SWA snapshot (the running average was kept on the GPU). Fixed by keeping it in CPU memory, then resumed from DeBERTa's epoch-2 checkpoint; 9 snapshots averaged.

| | Encoder dev accuracy (RoBERTa-NLI / DeBERTa / RoBERTa-wwm / MacBERT, sorted file order) | Notebook primary | CPU check (49 = 2355) | Judged test claims changed vs 49 |
|---|---|---|---|---|
| 49 | 0.789 / 0.777 / 0.779 / 0.770 | 2353 | 2355 | — |
| 49s SWA | 0.786 / 0.776 / 0.777 / 0.774 | 2347 | **2348** | 32 changed; judged 29: 49s 13 / 49 15 |
| 49a FGM | 0.787 / 0.786 / 0.792 / 0.777 | 2349 | **2349** | 55 changed; judged 40: 49a 13 / 49 23 |

- Both fail the bar fixed in advance (2358) and the judged-claims condition.
- FGM makes every encoder stronger on its own (+0.2 to +1.4 points), yet the ensemble gets worse. This matches 49d–g: a stronger encoder group pulls the average toward the encoders' errors.
- SWA changes nothing useful, as expected with a learning rate that already decays to 0.
- Not built. Picks unchanged: 41c + 49.

### 57 setup: classifier-guided evidence completion (2026-11-23) — `analysis/evidence57/`
- Idea: 45's separately trained slot-filler scored the missing gold sentences far too low (median 0.01). Here the saved LLM classifiers of groups W, X, Y (trained on gold-first evidence) choose instead. Inference only, no training. Labels never change; only `predicted_evidence` does.
- Candidates (prep57.py):
  - The base set is the final top 5 (20c, identical to 49's and 41c's S/R evidence).
  - Each alternative replaces slot 5 with a sentence on a page already in the top 5: line 0, or within ±3 lines of a top-5 sentence on that page.
  - Dev: 3,000 claims, 20,412 alternatives. Test: 1,972 real claims labelled S/R by 49 or 41c, 12,919 alternatives.
  - Ceiling: of 155 dev S/R claims missing gold evidence, 54 are completed by one such swap.
- Scoring (score57.py): the 6 saved adapters (W, X, Y × Qwen3.5-0.8B, Qwen3-0.6B). Check: the base sets must reproduce each cached dev prediction (argmax agreement > 0.99).
- Rule fixed before results (decide57.py), for a claim whose final label ℓ is supports or refutes:
  - gain(c) = mean over the 6 models of P(ℓ | set with c) − P(ℓ | base set);
  - take the best c if gain ≥ **0.10**, otherwise keep the base set. At most one swap per claim.
- Dev is scored with 49's dev labels (2355 measured the CPU way). Adopt if dev strict ≥ **2358**; then apply the same rule to the test S/R rows of both 49 and 41c, each with its own labels.
- Gains 0.02 / 0.05 / 0.20 are reported as diagnostics only.

### 57 result: classifier-guided evidence completion — ADOPTED by the rule (dev +10)
- Scoring: 6 adapters, ~10 min each. Base sets match the cached dev predictions on 0.995–0.998 of claims (the gap is GPU batching noise).
- Dev, 49's labels (base 2355):

| Gain threshold | Dev strict | Evidence changed | Gold sets completed | Gold sets broken |
|---|---|---|---|---|
| **0.10 (primary, fixed in advance)** | **2365 (+10)** | 95 | 10 | 0 |
| 0.02 (diagnostic) | 2362 (+7) | 617 | 16 | 9 |
| 0.05 (diagnostic) | 2368 (+13) | 311 | 16 | 3 |
| 0.20 (diagnostic) | 2360 (+5) | 24 | 5 | 0 |

- 41c's labels: +10 on each of the 5 seeds (2350.8 → 2360.8).
- Test: evidence changed on 128 (49) / 125 (41c) real S/R claims. Labels identical, one new sentence per changed row (a few base lists had a duplicate sentence in slot 5).
- Files: `past_submissions/submission-57-49/submission-57-49.csv` (dev 2365) and `submission-57-41c/submission-57-41c.csv` (dev 2360.8). Check script: `analysis/evidence57/check57.py`.
- Every threshold helps, so the gain does not depend on the choice of 0.10. It is the first gain since 49 that clears the original upload bar (2363).
- Limit: only 54 of the 155 dev evidence misses are reachable by a single slot-5 swap on a top-5 page.
- **Public leaderboard (2026-11-23): submission-57-49 = 0.901, the same as 49.** Only 128 of 6,000 rows differ. At dev's rate (net +10 per 95 changed rows) that is about +13 rows on the whole test, and only part of them fall in the public split. A gain that small can disappear in the 3-decimal rounding, so the public score neither confirms nor rules out the dev gain.
- **Manual read of all 128 changed test rows (57-49):** in nearly every row the sentences that support the label sit in slots 1–4 and stay. The swap only exchanges one side sentence in slot 5 for another, which can't change the strict score. About 6 swaps look like they add the missing gold sentence (clearest: #666 and #788, which replace the wrong 科林斯 page's line 1 with line 1 of the Walker County page; also #2013, #2150, #2390, #1038). About 2–3 might remove part of a gold group (#2834 drops 1949年臺灣 0; #507 drops 自鴆 0). The likely net is a few rows gained on the full test, the same direction as dev. Several rows are the same claim template (the five 冠狀溝 claims), so the changes are not independent.

### 58 setup: wider candidate pool for evidence completion (2026-11-23) — `analysis/evidence58/`
- Reachability first (reach58.py, CPU, no model), on the 155 dev S/R claims with no full gold group in the top 5:
  57's scheme reaches 54 (6.8 sets per claim). Slot 4 or 5: 56. Whole top-5 pages: 66 (20.4). Reranker pool ranks 6–20: 49.
  **57 + pool 20 (scheme E): 71 (19.9).** Slot 4 or 5 with E: 74 (39.8). E + claim-title pages: 77 (58.9). Two-sentence swaps: 54–65 (32–76).
  Only 65 of the 155 have a gold group inside the top 5 + pool top 100; 129 of the 155 lack exactly one sentence.
- Chosen from that table alone: scheme E (best reach per scoring cost).
- Same scoring as 57 (6 W/X/Y adapters) and the same rule (gain ≥ 0.10 in the mean P(label), labels unchanged).
- **Adopt only if dev strict ≥ 2368 (57's 2365 + 3), using 49's labels.** 41c's 5-seed mean is reported as a check.
- Public and private leaderboard scores are not used for this decision.

### 58 result: wider candidate pool — NOT adopted (dev 2365, same as 57)
- Scoring: 6 adapters, ~26–28 min each. With the original 5 sentences, each classifier gives the same dev label as its cached run on 0.995–0.999 of claims.
- Dev, 49's labels (base 2355):

| Gain threshold | 57 | 58 | 58: evidence changed / completed / broken |
|---|---|---|---|
| **0.10 (primary)** | 2365 | **2365** | 162 / 12 / 2 |
| 0.02 | 2362 | 2360 | 798 / 16 / 11 |
| 0.05 | 2368 | 2366 | 435 / 16 / 5 |
| 0.20 | 2360 | 2360 | 43 / 5 / 0 |

- 2365 < 2368, so 58 is not adopted, and no CSV was written. Test: evidence would change on 192 (49) / 191 (41c) real S/R claims.
- The reranker-pool candidates complete 2 more gold groups but break 2 that were already right. 58 changes 162 claims against 57's 95 for the same score, and it is no better than 57 at any threshold.
- Conclusion: the extra reach (71 vs 54) is not usable. The classifiers can't reliably prefer a sentence from a page outside the top 5. Final picks stay 57-49 and 57-41c.

## 59: set fill and evidence-text second hop, ceiling check (2026-11-23, CPU, rejected)

`analysis/evidence59/diag59.py` (log `diag59.log`). Base: 57's dev evidence with 49's labels, dev strict 2365 (CPU replication); 145 S/R misses, 71 of them with the right label. Both ideas had earlier versions (19b probe on 17b evidence; wider-hop ceiling of 2026-11-13); this rechecks them on the current evidence.

- **Set fill** (single-page top 5 → slot 5 := best sentence from another page). Rules fixed before scoring, bar +3:
  - R1, by conditional score: 363 changed, 1 completed, 9 broken, **−5**.
  - R2, by sub14 pool rank: −5.
  - R3, R1 only if it beats slot 5's conditional score: −2.
  - Only 21 of the 145 misses have a single-page top 5. Rejected.
- **Second hop from the evidence text** (pages not yet retrieved that are linked from, or whose title (≥ 3 characters) appears in, any top-5 sentence):
  - A gold page is among the hop pages for 22/145 misses (links alone 6; title mentions 20). There are about 138 hop sentences per claim.
  - With perfect selection, the number of misses completable by a slot-5 (or slots 4+5) swap that uses a hop sentence is 9 / 12 / 14 / 16 / 18 for the top 5 / 10 / 20 / 50 / all hop sentences by claim-bigram overlap.
  - Of those, only **1 / 2 / 3 / 5 / 7** already have the right label, so the dev strict ceiling is about +2 to +7 even with perfect selection. 57's classifier gate captured about 10 of 54 reachable claims, and 58 broke 2, so the realistic gain is about 0 to +1. Not built (it would cost GPU scoring of about 50 sets per claim).
- **Conclusion:** evidence recall is close to its practical ceiling for this pipeline. The remaining strict misses are label errors (about 570 vs 71 evidence misses with the right label).

### 59b: NEI rescue with the scored alternative sets (2026-11-23) — `analysis/evidence59/nei59.py`, `prep59.py`, `score59.py`, `decide59.py`
- Idea: 57 only used its scored alternative evidence sets on supports / refutes claims. If, for a claim the ensemble labels NEI, a nearby sentence makes the W/X/Y adapters confident in S or R, the claim may simply have been missing that sentence.
- Rule (fixed before the dev check): for a claim 49 labels NEI, pick the alternative set (57's candidates) maximising mean P(S or R) over the 6 adapters. If that probability ≥ 0.5 and it rose ≥ 0.10 over the base set, switch the label to that class and the evidence to that set. Bar: dev ≥ 2368 (57's 2365 + 3).
- **Dev (CPU):** 27 switched (18 to the gold label), **2374 (+9), passes.** Diagnostics are all positive: τ 0.6 +6, τ 0.7 +3; 58's wider sets +7 / +7 / +4.
- Test: 1,068 real claims labelled NEI by 49 or 41c (7,538 alternative sets), scored on both GPUs. The rule is applied unchanged to submission-57-49 / 57-41c and written as submission-59-49 / 59-41c.
- **Test (decide59.py):** all 6 adapters reload exactly (base-set dev agreement 0.996–0.999). The rule switches 43 real NEI rows in 57-49 (15 → supports, 28 → refutes) and 45 in 57-41c. Wrote `submission-59-49` / `submission-59-41c` (+ `switched.json`).
- **Manual read of 49's 43 switches** (dump: scratchpad `dump59.txt`):
  - About 25 look right, many with the deciding sentence added by the swap: #641 終身未婚, #2452 喬治亞州州長, #2527 居住在臺灣, #2384, #2007, #238 臺灣銀行, #2672 Oct ceremony. The rest were already supported in the top 5 and the ensemble had said NEI (三育 ×3, 穴水町, 木衛六 ×2, 臺東高中 ×3, …).
  - About 6 look wrong: #76 (世界最大), #645 (50%), #1006 (身高), #2340 (已解散), and #1305 / #2408 (臺東縣 original-wording claims switched to refutes).
  - About 11 unclear.
  - Only the wrong switches whose gold is NEI cost a point (S/R gold already scored 0 as NEI). The clear-call ratio (25 : 6) is better than dev's (18 : 9).
- Decision: candidate for upload (user's call). Kaggle notebook not yet updated (would need the test NEI scores cached like 57's).
- **Public: 59-49 0.89400 (57-49: 0.901), −7 claims.** The file is valid (43 rows differ, all NEI → S/R; same ids, format and line endings as 57-49), so the loss is real: most switched rows in the public part are gold NEI.
- **Why (`analysis/evidence59/infobox59.py`):** CFEVER annotators almost never cite infobox lines ("| key = value"). They are 12.7% of page lines but 0.44% of gold evidence sentences (train 126 / 28,505; dev 17 / 3,063).
  - A claim supported only by the infobox is therefore likely gold NEI. Even if its gold label is S/R, the infobox-based evidence cannot match the gold evidence, so the switch can never gain.
  - 8 of the 43 test switches rest on ≥ 2 infobox lines: 三育高中 ×3, 臺東高中 ×3, 穴水町, 中國銀行. These were counted "right" in the manual read.
  - Dev had only 1 such switch of 27, so the dev check did not test this case.
- Revised read: about 17 plausible gains vs about 14 likely losses (8 infobox + 6 wrong) plus 11 unclear — a wash at best, consistent with public −7.
- **Decision: 59 not a pick; final picks stay 57-49 + 57-41c.** An infobox-filtered variant would be a post-hoc fix chosen after the public score; not made.

## 60: wiki line types (2026-11-23, CPU, rejected) — `analysis/evidence60/diag60.py`
- Train gold vs all lines of the same pages:
  - Text lines: 99.1% of gold vs 77.6% of all lines.
  - Infobox: 0.44% vs 20.5%. Fragments (< 6 characters): 0.20% vs 1.7%. Disambiguation pages: 0.24% vs 0.27% (not avoided).
  - Line 0 is 3.2× over-represented and lines 6+ are under-represented. The rerankers already learn this.
- Our dev top 5 (57) has 358 infobox, 105 fragment and 236 disambiguation slots (462 claims). But dev gold does use them (17 infobox, 41 fragment, 23 disambiguation lines), and the pipeline finds exactly those.
- **Rule A** (replace every such slot by the next text line in the conditional-reranker order, fixed before scoring): 455 changed, 1 completed, **37 broken** (15 infobox, 14 disambiguation, 10 fragment gold lines removed), dev **−31**. Rejected.
- Labels: dev S/R predictions whose top 5 has ≥ 2 infobox lines are mostly gold S/R (S 25, R 20, NEI 8), so "infobox-based → NEI" does not hold on dev either.
- This weakens the infobox explanation of 59-49's public drop. Uploading 59c-49 settles it (59i is then 59-49 − 59c).

## 61: evidence-set averaging (test-time augmentation) for the W/X/Y members (2026-11-23, CPU) — `analysis/evidence61/`
- Synthetic-half guard first: 49, 57-49 and 59c-49 differ from 17b on synthetic labels only at id 34954 (the known exception), and every synthetic S/R row keeps 17b's top-1 sentence.
- Rule (fixed before results): each of the 6 W/X/Y members' probabilities := mean over all of its scored evidence sets (57's base + alternatives; test uses evidence57 + evidence59 sets, which together cover every real claim); everything else in 49's rule unchanged. Bar: dev ≥ 2368.
- **Dev: 2368 (+3, exactly the bar)**, 13 labels changed; diagnostic (base 50% / alternatives 50%) +2.
- Test (`build61.py`): the unchanged ensemble reproduces 57-49's labels exactly. 18 real labels change, 0 synthetic; written as `submission-61-49`.
- Manual read of the 18: 61 right on about 5–6 (#603, #656, #1281, #2119, #2712, maybe #2657); 49 right on 5 (#57, #556, #783, #1969, #2876); about 7 unclear. A tie, as expected for +3 on dev.
- **Not a pick, upload not recommended**: same profile as 49g-weighted (dev gain at the bar, tie on test), which lost 0.006 on public.

## 62: learned slot-5 completion, cross-fitted on dev (2026-11-23, CPU, rejected) — `analysis/evidence62/`
- Target (`target62.py`): 71 dev claims where recall can pay (S/R, label right, no full gold group in the top 5).
  - 59 of them miss exactly one sentence.
  - The missing sentences are in the sub14 pool for 30 of the 71 claims (15 at ranks 6–10, 9 at 11–20, 6 at 21–50); on a never-retrieved page for 39; on a retrieved page but outside the pool for 21.
  - 57/58's classifier gate cannot fire on these: the label is already right and confident, so P(label) cannot rise by 0.10.
- Method (`learn62.py`; fixed before results): XGBoost on cached features (conditional / sub14 scores and ranks, slot 5's scores, page and line position, claim-bigram coverage gain over the top 4, …).
  - Options per claim: keep, or swap slot 5 for a near / pool-20 / conditional-list candidate.
  - Folds: id blocks of 20, 5 folds × 5 seeds (as 41c).
  - Rule: swap if P(best) − P(keep) ≥ 0.20. Bar: mean ≥ 2368.
- First run had a target bug: claims whose top 4 is already complete made every option positive (41,560 positives), so the model learned nothing (mean 2365.0, 3 swaps). Fixed by training only on claims whose top 4 is incomplete; nothing else changed.
- **Fixed run: mean 2364.8 (−0.2)**, 47 swaps, 0.2 completed / 0.4 broken. Diagnostics: δ 0.1 −1.2, δ 0.3 +0.2. Not adopted.
- Cause: only 104 positive rows in all of dev (66 candidate completions). That is too few to learn from. Train claims cannot supply more, because the rerankers saw them (45's problem): an honest training set needs cross-fitted reranker scores on train, i.e. retraining the sub14 rerankers in folds (many GPU hours) for a ceiling of about 15 claims.

## 63: sibling-consensus slot-5 swap (2026-11-23, CPU; ADOPTED by the rule) — `analysis/evidence63/`
- Context: the competition deadline was extended (user). A submission may list at most 5 sentences (task description), so a rank 6–10 sentence can only get in by replacing one.
- Idea: CFEVER writes 7 claims per source passage (slide 4), and siblings have consecutive ids in dev and test. A sentence that sits in the top 3 of several siblings is likely the shared source sentence.
  - Sub 16's sibling attempt merged siblings' evidence wholesale (−2 to −37). This one only replaces slot 5.
- Rule (fixed before results): siblings = claims within ±6 ids sharing a top-5 page; votes = number of siblings with the sentence in their top 3. For a claim predicted S/R, the most-voted sentence outside its top 5 replaces slot 5 if it has ≥ 2 votes and slot 5 has 0. Labels unchanged. Bar 2368.
- **Dev: 2369 (+4)**: 481 changed, 9 completed, 4 broken. Diagnostics: ≥ 3 votes **+6** (303 / 8 / 1); ±3 window +4.
  - Ceiling: 25 of the 71 payable claims can be completed by one sentence from a sibling's top 5 (rank 6–10 swaps: about 15).
- Test (`build63.py`): siblings among real claims only (id < 32000); the top 5 is the submission's evidence for S/R rows and 20c's for NEI rows.
  - The id-gap distribution matches dev (gap 1: 2,293 vs 2,278; gap 2: 223 vs 224).
  - Evidence changed on 439 (63-49) / 448 (63-41c) real S/R claims.
  - Spot check of 8: several bring in the deciding sentence (義勇軍進行曲 for 國歌, 明朝 for 秦朝, 辛德勒的名單 for 奧斯卡).
- Files: `submission-63-49`, `submission-63-41c` (+ `changed_ids.json`).
- **63b (≥ 3 votes, ±6 ids), built at the user's request after seeing the diagnostics: chosen after results.** Dev 2371 (+6): 303 changed, 8 completed, 1 broken.
  - Test: evidence changed on 260 (63b-49) / 267 (63b-41c) real S/R claims. These are a subset of 63's swaps with the same sentences; labels unchanged.
  - Same parent script (`build63.py`, `SIB_V=3`); 63-49 rebuilt byte-identical.

## 64: GPU re-read of the final evidence (2026-11-24, rejected) — `analysis/evidence64/`
- Idea: labels were chosen on 20c's evidence; after 57 + 63 the evidence differs on 547 dev / 517 test claims, sometimes with the deciding sentence (e.g. test 28067). Let the ensemble re-read it.
- Re-scorable members: M (sub20d, A/B/C lm_head rows), H, P, W, X, Y (cls_head) = 12 LLM adapters.
  - n (49's encoders) has no saved weights (`retrain49n` never run), and L (sub 20 LLMs) has no adapter, so these 6 keep cached probabilities.
  - Every member reproduced its cached dev predictions on the 20c contexts (agreement 0.995–0.999), about 1.2 min each.
- Rule (fixed before results): those 12 take new-context probabilities on the changed claims; 49's rule unchanged; dev scored with 63's evidence (2369). Bar ≥ 2372.
- **Dev 2368 (−1)**: 10 labels changed (now right 3, were right 7), all on 63-changed claims; 57's changes move no labels.
- Test would change 12 labels vs 63-49, mostly S/R → NEI; 29427 and 3963 are the same claims 61 wrongly moved. Not adopted.
- Reading: a swapped-in sibling sentence is usually neutral context, and when it moves a label it pushes toward NEI (more off-claim text), not toward the right class.

## 65 setup: cross-fitted sub14 rerankers on train → slot-5 selector (2026-11-24, written before any result) — `analysis/crossfit65/`
- Why: 62's dev-only selector had 104 positives; train claims could not be used because the rerankers saw them (45's failure). Out-of-fold rerankers give train claims realistic misses.
- Step 1, GPU (`crossfit65.py`, queue `run65.sh`): sub14's recipe (pairs: gold + 8 pool negatives, seed 2026; RoBERTa-L lr 2e-5; DeBERTa-710M t2s fp32 lr 1e-5; 2 epochs, batch 16, length 128, bf16).
  - 4 folds by train id blocks of 20 (siblings together). Each fold's verifiable claims are scored on their cached 100-candidate sub15 pools by the models trained on the other 3 folds.
  - Weights are not saved (43 GB free disk). Smoke tests passed for both architectures (2,000 pairs, 50 claims: R@5 0.94 / 0.90).
  - Estimate: RoBERTa about 1 h / fold, DeBERTa about 2.5 h / fold, about 7 h on 2 GPUs. Started 2026-11-24 ~00:0x.
- Step 2, CPU (`select65.py`, rule in its docstring):
  - Simulated train top 5 = OOF mean-rank top 5. Rows from claims whose top 4 is incomplete; target = option completes a gold group.
  - Features = 62's without the 20c conditional score. Model: XGBoost depth 4, 300 rounds.
  - Applied to dev on 63's evidence with the real sub14 dev scores: swap if P(best) − P(keep) ≥ 0.20 (diagnostics 0.10 / 0.30). **Bar: dev ≥ 2372** (63's 2369 + 3).
  - Test on 63-49 → `submission-65-49`. Code path smoke-tested on CPU.
- **63b-49 public: 0.90100** (57-49: 0.901, tie; about 45 of its 260 changed rows fall in the public part).
- **Manual read of all 260 changed test rows vs 57-49** (labels identical; scratchpad `dump63b.txt`, rows sorted by claim-bigram coverage unique to the added vs removed sentence):
  - About 8 likely completions:
    - #459: 孤星之州 for "由南美洲獨立".
    - #1064: 營救出被軟禁的墨索里尼 for "一生都被軟禁".
    - #2983: 與宙斯有三個兒子.
    - #534, #762, #921: 墨索里尼之死 20, body hidden for 11 years.
    - #1054: 意識報 blog for "只有紙本".
    - #2141: 蛇皮 for "貓皮".
  - About 3 more possible completions (#811, #1519, #2157).
  - 1 likely break: #2390, a supports claim that loses 妙爾尼爾 6 "北歐神話中最強的武器之一" to 瑞典 0.
  - 5 possible breaks: #60, #974, #1683, #2377, #2220.
  - 2 swaps replaced a duplicated slot-5 sentence (no risk). The other ~240 are neutral: either the proof is already in the top 4, or a generic page lead is swapped for another.
  - Expected net ≈ +4 to +8 real test claims, mostly in the private part; consistent with dev +6 and with the public tie.

## 66: evidence de-duplication (2026-11-24, CPU; adopted, cannot hurt) — `analysis/evidence66/dedup66.py`
- 20c's lists sometimes repeat a sentence (first and second pass), and nothing since (57, 63, 63b) de-duplicated: 34 S/R rows in 63b-49 (23 real) used only 4 distinct slots.
- Rule: keep first occurrences; fill freed slots with the best sub14 pool sentences not already listed. No listed sentence is removed, so no gold set can break.
- Dev (63b evidence): 23 rows, 0 completed, 2371 (+0); adopted since it cannot lose. Test: 34 rows filled → `submission-66-49` = 63b-49 + de-duplication (labels identical; every S/R row now lists 5 distinct sentences).

### Kaggle notebook for 66-49 (2026-11-24) — `analysis/notebook_builders/build_nb_kaggle_66.py`
- `NLP_HW3_NTHU_115065538_kaggle_66-49.ipynb` = the 57-49 notebook plus section 9 (63b sibling-consensus slot 5 + de-duplication + an assert that every S/R row lists 5 distinct sentences); the CSV step is now section 10.
- Dataset: `analysis/kaggle/manifest.txt` now lists 57's six evidence57 caches (until now only hand-copied, so a repackage would have dropped them) and the two sub14 test reranker score files. Repackaged with `package_dataset.py`: 260 MB, 131 files. The user must re-upload it; the old zip is stale.
- Kaggle-layout test (CPU, offline): parsed rows identical to `submission-66-49.csv`. The byte check differs only in line endings (pandas LF vs csv CRLF), as for 57.
  - Notebook printout: 57 dev 2353 → 2363 (+10), test 128; siblings dev 303 swaps → 2369 (+6), test 260; de-dup dev 23 (+0), test 34.

## 67 setup: one-vs-rest LoRA adapters (user idea; 2026-11-24, written before any result) — `analysis/ovr67/`
- **Idea (user):** one LoRA adapter per label (supports / refutes / NEI vs the rest) instead of one 3-way classifier.
- **Prior evidence against:** binary REFUTES-vs-NEI specialists 28b–28m (incl. LoRA Qwen 28j / 28k, AUC 0.894) never beat the
  ensemble's own AUC. Tested anyway as a cheap gated step.
- **Step 1, refutes-vs-rest only** (`train_ovr67.py`, OVR_CLASS=1): group X's Qwen3.5-0.8B member exactly (W recipe, seed 2030,
  X's data, same prompt, from the 49 notebook's dumped inputs `rwkv54/rwkv_inputs.pkl`), except a 2-way head (rest / refutes),
  initialised from mean(A, C) and B rows. OCNLI warm-up targets = contradiction (the NEI adapter, if ever run, skips the warm-up).
- **Gate** (`gate67.py`): on the dev claims with gold REFUTES / NEI and 49-ensemble top-2 {REFUTES, NEI} (1,465 claims, 657
  REFUTES), the adapter's P(refutes) AUC must exceed both same-recipe 3-class members' P(R) / (P(R) + P(NEI)) AUC
  (X 0.9030, Y 0.9038; ensemble 0.9146 for context). Fail -> stop. Pass -> train the supports and NEI adapters, then test the
  three-adapter group against dev strict 2374 (63b / 66 + 3).
- Queue `run67.sh` waits for the first GPU the 65 cross-fit queue frees, runs a smoke test, the full run, then the gate.
  Log: `bert_student_output/data/ovr67/queue67.log`.

## 66-41c built; 68: dev Recall@N table for the report (2026-11-24, CPU)
- `dedup66.py` now takes `LABELS=49|41c` (66-49 re-run reproduces the CSV byte for byte). **submission-66-41c** = 63b-41c +
  de-duplication: 34 test rows (23 real), labels = 41c's, every S/R row lists 5 distinct sentences; 51 labels differ from 66-49.
- **68** (`analysis/recall68/recall68.py`, tables in `recall68.md`): 2,000 verifiable dev claims (727 multi-sentence).
  - Candidate pool (100 per claim): Evidence R@100 0.9380, Document R@100 0.9485 = the ceiling for everything after it.
  - sub14 mean rank: R@1 0.504, R@3 0.837, R@5 0.895, R@10 0.921, R@20 0.932.
  - Final top 5: 20c 0.9225 -> 57 0.9275 -> 63 0.9300 -> 63b / 66 **0.9310** (single-sentence 0.985, multi-sentence 0.836).
    The final R@5 is 0.007 below the pool's R@100, so almost all remaining evidence loss is upstream (page retrieval / pool).

## 69 bridge search and 70 larger first pass: ceiling check (2026-11-24, CPU, dev) — `analysis/bridge69/diag69.py`
- Targets: 53 dev claims predicted S/R with the right label whose final (66) top 5 lacks exactly one gold sentence.
- Where the missing sentence is (generators, sentences not already listed; median candidates per claim):
  P first-pass pool 22 (95; 17 at ranks 6-20) | S other lines of top-5 pages 27 (15) | T lines 0-2 of pages whose title
  occurs in the claim or top-5 text 27 (288) | H lines 0-2 of pages linked from top-5 sentences 13 (21) | union 44.
  Not in the pool: 31, of which 10 are on a top-5 page (S; experiment 30's generator covered these) and 11 only via T / H.
- **69 bridge search rejected at the ceiling:** wiki-wide line 0-2 sentences containing a rare (df <= 2,000) uncovered
  claim trigram reach 4 / 53 targets among ~650 candidates per claim; ranked by uncovered-trigram count, 0 in the best 10
  (with the anchor filter: 2 in the best 10 of 28). No rule can gain; not built.
- **70 (title + hyperlink pages added to the pool):** new reach 11 / 53 for ~300 extra candidates per claim, which the
  20c conditional reranker would have to score (GPU; test ~6,000 x 300). Experiment 30's similar expansion gained +6 dev
  (14 fixed, 8 broken) and its public fell 0.901 -> 0.899. Expected here: a few dev claims; not queued pending the user.

## Kaggle notebook for 63b-49; run-time check (2026-11-24)
- `build_nb_kaggle_66.py --variant 63b` -> `NLP_HW3_NTHU_115065538_kaggle_63b-49.ipynb` (sibling swap only, no de-duplication);
  the 66-49 notebook rebuilds unchanged.
- `test_kaggle_layout.sh` now prints the run time and accepts a CSV whose parsed rows match when only line endings differ.
- Kaggle-like layout (packaged dataset only, no GPU, Hugging Face offline): 57-49 26 s, 63b-49 25 s, 66-49 27 s; every row of
  each submitted CSV reproduced. No cache miss, so nothing is trained or scored on Kaggle; far below the 12-hour limit.

## Retraining encoder groups n (49) and a (20f) to save their weights (2026-11-24, queued)
- User request: checkpoints for the encoder groups whose weights are missing (n: 49 saved only probabilities; a: weights deleted
  by mistake on 2026-11-22). Uses the existing notebooks `NLP_HW3_NTHU_115065538_retrain49n.ipynb` / `..._retrain20fA.ipynb`
  (builders in `analysis/notebook_builders/build_retrain*.py`): same recipe and data, asserted by the original fingerprints;
  probabilities go to `*.retrain.pt`, so the caches used by every submission stay untouched. GPU nondeterminism means the
  retrained weights will be close to, not identical with, the originals.
- `analysis/queues/run_retrain_ckpt.sh`: 49n on the GPU 67 does not take (after its 65 queue), 20fA on 67's GPU after 67; each waits
  for >= 20 GB free disk (39 GB free at start; ~7 GB of weights each, plus up to ~8 GB of temporary checkpoints). No smoke
  test (smoke mode saves full-size weights under other names). Logs: `analysis/queue_retrain{49n,20fA,_ckpt}.log`.
- Queued after the retrains (`analysis/kaggle/add_retrained_weights.sh`, log `analysis/kaggle/add_retrained_weights.log`): stop
  unless both notebooks exit 0 and all 8 `model.safetensors` exist; append the 8 weight folders to `manifest.txt`; repackage
  (`package_dataset.py` now hard-links files >= 50 MB, so the weights take no extra disk; dry run identical to the current
  folder); re-run the 57-49 / 63b-49 / 66-49 layout tests (`test_kaggle_layout.sh` now uses `cp -rl`); zip the folder
  (zip64, tested with `zip -T`) and replace the stale `kaggle_upload/cfever-saved-results.zip` (35 MB, 2026-11-21).

## 65 rebased (2026-11-24 14:5x, after the 8 folds finished, before running the selector)
- OOF R@5 per fold: DeBERTa 0.918 / 0.913 / 0.909 / 0.909, RoBERTa 0.914 / (fold 1) / 0.897 / 0.898 (real sub14 dev: 0.892 / 0.885).
- `select65.py` now starts from 66's dev evidence (base 2371) and 66-49 on test; bar dev strict >= 2374. Selector, features,
  threshold 0.20 and everything else unchanged.

## 65 and 67 results (2026-11-24 evening; both rejected)
- **Loader fix first:** the retrain notebooks' `*.retrain.pt` files matched the `cls_probs_<prefix>_*.pt` globs of the CPU
  analysis scripts (cell1.py, merge46, mix49f, score57/58/59/64, gate67), so `_base59.py` read 2357 instead of 2365 and 67's
  gate crashed at 15:49. Globs now end in `_*[!n].pt` (hex fingerprints never end in "n"). Submissions and the Kaggle package
  were never affected (the package copies only manifest files).
- **67 (refutes-vs-rest LoRA):** trained in 80 min (OCNLI dev 0.938 after the warm-up; R-vs-rest dev accuracy 0.838). Hard-set
  AUC **0.8887** vs X 0.9030 / Y 0.9038 (ensemble 0.9146; 0.5 mix with the ensemble 0.9093, lower). All-dev R-vs-rest AUC
  0.8985 vs 0.9016 / 0.9028. **Gate failed**: the supports / NEI adapters are not trained. The per-class target is worse than
  the 3-class target with everything else equal, as 28j / 28k suggested.
- **65 (OOF cross-fitted slot-5 selector):** train OOF R@5 0.9136 (18,198 claims; 1,867 with an incomplete top 4; 39,216 rows,
  1,050 positives). Dev on 66's evidence: **2368 (−3)** at delta 0.20 (265 changed, 2 completed, 5 broken); 0.10: 2366;
  0.30: 2370. Below 2374; not adopted, no test file. Realistic training misses did not fix the selector: the slot-5 choices of
  20c / 57 / siblings already take the easy completions, and what is left breaks more than it completes.

## Packaging the retrained weights; Kaggle copy step fixed (2026-11-24 evening)
- Both retrains finished (49n 19:03, 20fA 19:15, exit 0); the 8 weight folders were added to `manifest.txt` and the upload folder rebuilt (13 GB).
- The first zip attempt stopped: the Kaggle notebooks `copytree` the whole dataset into the working folder, so each layout test made a real
  13 GB copy and the disk filled (0 bytes free). The three test folders in the scratchpad were deleted with the user's approval.
- Fix (all 8 `NLP_HW3_NTHU_115065538_kaggle_*.ipynb` and `build_nb_kaggle.py`): files >= 50 MB are symlinked instead of copied. On Kaggle this
  also keeps `/kaggle/working` (20 GB limit) small. Layout tests re-run: 57-49 / 63b-49 / 66-49 reproduce every row, 25-27 s, working folder 265 MB.
- Zip rewritten from the 13 GB folder (`kaggle_upload/cfever-saved-results.zip`).

## 71 setup: encoders trained on realistic retrieval noise (2026-11-24, written before any result) — `analysis/notebook_builders/build_nb71.py`, `analysis/noise71/`
- Idea (RetRobust, Yoran et al. 2023; RAAT): the classifiers are trained on gold-first contexts, so every original S/R training claim sees a
  complete gold group, while at test time about 9% of verifiable claims have none in the top 5. 65's out-of-fold rerankers give train claims
  realistic top-5 lists without the rerankers having seen them.
- Recipe: 49's encoder group n unchanged (four encoders, seed 2026, OCNLI warm-up without neutral, 2 epochs, 20c evidence at inference) except
  the contexts of original train claims: verifiable claims ranked by the OOF RoBERTa + DeBERTa scores (z-scored per arch and fold); an S/R claim
  whose OOF top 5 lacks every complete gold group gets that top 5 and label NEI (1,564 claims: 1,058 S, 506 R; 8.6%). Augmentations and class
  balancing unchanged. No checkpoints and no weights saved (disk). Probabilities: `cls_probs_sub71r_*.pt`.
- Rule (fixed now): 71r replaces n everywhere in 49's rule; evidence chain 57 → 63b → 66 recomputed with the new labels (`score71.py`).
  **Bar: dev strict >= 2374** (66-49's 2371 + 3). Test files only if it passes.
- Queue `analysis/noise71/run71.sh` (GPU 0, after the zip); logs `analysis/noise71/queue71.log`, `train71.log`. Estimate about 4 h.

## Upload notebooks: 66-49 and new 66-41c, cache first with the uploaded weights as fallback (2026-11-24 night)
- User request: notebooks read the saved results first and use other methods as fallbacks, with an option to use the uploaded weights.
- Order everywhere: cache → uploaded weights (cache missing, or `USE_SAVED_WEIGHTS = True` / env `USE_SAVED_WEIGHTS=1`) → training.
  Default `False` reproduces the submitted CSVs exactly (layout tests: 66-49 27 s, 66-41c 24 s, every row).
- CPU preview of the weights mode for 66-49 (retrained n and a probabilities in place of the caches; `RETRAIN=1` in cell1 / merge47 /
  _base59 / recall68): dev strict 2368 (66-49: 2371), 32 dev labels change (now right 11, were right 15), 48 real test labels change.
  The retrained encoders agree with the originals on 91-95% of dev and 96-98% of test argmaxes per member. Hence the default stays cached.
- `build_nb_kaggle_weights.py` (66-49): helper `saved_encoder_probs` (uploaded weights → dev / test probabilities on 20c evidence) for
  groups n and a; checks against earlier cached results skipped in weights mode; output `<tag>-weights.csv`.
- `build_nb_kaggle_66_41c.py` (new `NLP_HW3_NTHU_115065538_kaggle_66-41c.ipynb`): the Kaggle 41c notebook + a bridge cell + the 66-49
  evidence sections (57 completion, 63b sibling swap, 66 de-duplication) unchanged. Weights mode recomputes group a; 41c's verifier
  (fine-tuned from the uploaded group-a weights), CKIP features and XGBoost step follow through their own fallbacks; 29e's labels stay stored.
- Dataset additions: the 6 W / X / Y LoRA adapters (57's completion fallback), 41c-keyed completion caches (`LABELS=41c make_kaggle_cache57.py`),
  and t2s conversions of every dev / test claim and 20c context (DeBERTa inputs without OpenCC on Kaggle).
- **Weights-mode test of the 66-49 notebook (GPU 1, Kaggle layout, no OpenCC / no internet): passed end to end in 68 min.** The 8 uploaded
  encoders load and run (dev accuracy n 0.765 / 0.778 / 0.780 / 0.785, a 0.772 / 0.770 / 0.780 / 0.781; 0.7-2.6 min each); 57's completion
  re-scored every candidate set with the 6 uploaded adapters (~9.7 min each). Dev: completion 2350 → 2359, sibling swap 2366, de-duplication
  2366 (cached mode: 2371). Test: 35 real labels and 39 evidence lists differ from submission-66-49. Default stays cached.
- 66-41c notebook (cached) prints dev 2366 with 41c's first-seed labels (completion +10, sibling swap +6, de-duplication +0).

## 71 result: realistic retrieval noise for the encoders — REJECTED (2026-11-24 23:26)
- Training finished 23:26 (3 h 40 min on GPU 0). The first scoring run stopped on `_base59.py`'s baseline assertion (it did not skip
  when another encoder group is swapped in); fixed and re-run.
- Members: dev accuracy 0.777 / 0.759 / 0.774 / 0.764 (n: 0.789 / 0.777 / 0.779 / 0.770); group mean 0.7880 (n 0.7947).
- **Dev strict with 71r in place of n: 2359 (−12 vs 2371), below the bar 2374.** 61 dev labels change (now right 17, were right 36);
  gold-R → NEI rises 146 → 163, gold-S → NEI 74 → 87. Relabelling realistic misses as NEI pushed the encoders toward NEI, the same failure
  as the earlier NEI-heavy data changes (24b, 25). No test files built.

## 66-49 vs 66-41c: public 0.901 both; manual read of their 51 differences; NEI-union rule rejected (2026-11-25)
- Public: 66-49 0.90100, 66-41c 0.90100. They differ only in labels, on 51 real test rows (46 from 49's encoder warm-up, 5 from 41c's
  last check); evidence is identical where labels agree.
- Manual read (`analysis/cpu_checks/judged66.json`): 66-49 right 21 (+1 leaning), 66-41c right 20 (+5 leaning), 4 unclear: a tie,
  consistent with the equal public score. By type: S vs R 6 : 7; one side NEI (37 rows): the S/R side looked right 30, the NEI side 4.
- That suggested a third file (66-49's labels, taking 66-41c's S/R label where 66-49 says NEI). Since it came from reading test rows, it
  had to pass on dev on its own first: **dev 2365-2367 vs 2371 (−4 to −6) on all 5 of 41c's seeds**; the switched claims are mostly gold
  NEI (11-12 of 19-22). Rejected. The manual tally reflects my known bias toward S/R on one-word substitutions (same as 59-49's public −7).

## 72: retrieval headroom and an alias-index ceiling (2026-11-25, CPU, dev; rejected at the ceiling)
- Dev errors after 66-49: wrong label 564; right label but evidence incomplete 65 (59 of them multi-sentence). Of the 65: page never
  retrieved 34, all missing sentences in the 100-candidate pool but not in the top 5 = 23, page retrieved but sentence not pooled 8.
- The 34 missing pages are mostly background pages the annotators cite next to the main page: countries / provinces / cities
  (英國, 德國, 江蘇省, 南京市, 海德堡, 紐約, 沙特阿拉伯, 中華人民共和國), class pages (羊膜動物, 土星), job titles (政治家, 總理). The claim
  rarely names them; they are needed to complete the proof of a location or category fact.
- Alias index from lines 0-2 of every page (又稱 / 亦稱 / 又譯 / 簡稱 / 或稱 / 俗稱 / 原名 / 別名 …; 137,854 alias strings): the missing
  gold page is reachable for 1 / 34 via the claim, 6 / 34 via claim or top-5 text, at a median 45 new pages per claim. Below the +3 bar
  after any realistic selection; not built.

## 73: alias-index slot-5 candidates (user request; 2026-11-25) — stopped at the ceiling, GPU scoring not run — `analysis/alias73/prep73.py`
- Rule written before results in prep73.py's docstring (candidates: lines 0-2 of alias-matched pages not in the top 5, 10 per claim by
  bigram overlap with claim + top-5 text; 57's scorer and 0.10 gain; bar dev >= 2374).
- Sets built: dev 24,730, test 21,594 (score57.py now takes SETS_DIR). **Ceiling: 2 dev claims** (right label, incomplete evidence) are
  completed by any candidate set, so even a perfect selector reaches 2373 < 2374. Scoring on the GPUs was not run.
- **73 run anyway (user request: both GPUs, applied to both finals as new versions), 00:40-01:34.** All 6 adapters reproduce their
  cached dev predictions on the 20c base sets (agreement 0.996-0.999). **Dev 2370 (−1)** at the fixed gain 0.10: 56 changed, 0 completed,
  1 broken; diagnostics 0.05 → 2368 (−3), 0.20 → 2371 (+0). Below the bar 2374: not a candidate.
- Written as requested: `submission-73-49` (slot 5 replaced on 41 real S/R test rows vs 66-49) and `submission-73-41c` (42 rows vs 66-41c).
  Labels identical to 66-49 / 66-41c. Recommendation: do not select them.

## 74: using the source data's own structure (2026-11-25, CPU, dev; rejected) — `analysis/sibling74/pair74.py`
- Train siblings as evidence / label memory: dev and test ids interleave with train (nearest train id 1-8 away), but only 49 of 2,000
  verifiable dev claims share their gold pages with train: the splits are disjoint by source passage, so train has no siblings of dev /
  test claims (0 of the 65 right-label evidence misses reachable).
- Siblings within dev: 4,008 near-duplicate pairs (|id diff| <= 6, char ratio >= 0.8). Gold pairs NN 1265, RS 1119, RR 464, SS 425,
  NR 400, NS 335. Of 515 pairs both predicted S, gold is SS in 308, one S in 172, neither in 35.
- Mutation rule (pair both predicted S; the side whose differing span is absent from its own top-5 evidence is the mutation → its
  second label): 207 claims flipped, fixed 44, broken 135, **net −91**. Paraphrased S claims also use wording absent from the evidence.
  By P(S): only < 0.5 nets +4 (23 claims), a post-hoc slice within noise; not pursued.

## 75: infobox-reliance rule (2026-11-25, CPU, dev; rejected) — `analysis/infobox75/infobox75.py`
- Rule fixed before results: an S/R claim whose best infobox line covers more claim bigrams than its best prose line → NEI
  (annotators cite infobox lines for 0.44% of gold sentences). Bar 2374.
- **Dev 2369 (−2)**: only 2 claims qualify (both currently right, neither gold NEI); margins 0.1 / 0.2: 1 / 0 claims. The rerankers
  already keep infobox lines out of the top 5, so the 59-49 problem (infobox-based NEI → S/R switches) does not arise in 66's labels.

## Reports updated; Kaggle end-to-end check (2026-11-25)
- Report cells of the 66-49 / 66-41c notebooks brought up to date (`update_reports_final.py`: final Recall@N, dev 2369 / 2366, step
  table, later experiments, error budget, final picks, uploaded weights). Both notebooks still reproduce their CSVs.
- User ran both notebooks on Kaggle (default mode) and submitted the produced submission.csv: **public 0.901 for both**, i.e. the
  uploaded dataset + notebooks reproduce the submissions end to end. Added to both reports.
- Multi-sentence evidence: of the 59 right-label misses, 27 miss one sentence never retrieved, 12 + 5 have it in the pool with slot 5
  free (57 / 62 / 65 territory), 12 miss 2-3 or no group fits; replacing a slot other than 5 could reach at most 3. Not run.

## 76: ablation submissions for the report (2026-11-25, CPU; not candidates) — `analysis/ablation76/ablation76.py`
- A `submission-76A-single`: Y-group Qwen3.5-0.8B alone (labels) + 66-49's final evidence. Dev strict 2299 (accuracy 0.7870) vs 2371;
  308 test labels differ from 66-49.
- B `submission-76B-firstpass`: 66-49's labels + first-pass evidence only (sub14 mean-rank top 5). Dev strict 2309 vs 2371; evidence
  differs on 3,739 test rows (template claims included).
- Public: **76A 0.887** (−0.014 vs 66-49, about 14 claims), **76B 0.896** (−0.005, about 5 claims). Added to both reports (Q2, Q3).
- Weights-mode CSV regenerated for upload (2026-11-25 10:31): `submission-66-49-weights` (68 min on GPU 1; 35 real labels and 39
  evidence lists differ from 66-49, identical counts to the 11-24 test run). **Public 0.901** (same as 66-49). Added to both reports.
- Manual read of the 35 label differences 66-49 vs 66-49-weights (`analysis/cpu_checks/judged66w.json`): 66-49 right 15 (+1 leaning),
  weights right 11 (+3 leaning), 5 unclear; 9 evidence-only differences neutral. Consistent with dev 2369 vs 2366; picks unchanged.

## 63b-49 notebook brought up to the final report (2026-11-25)
- User request after 63b-49 turned out better than 66-41c: `analysis/notebook_builders/build_nb_kaggle_63b_final.py` rebuilds
  `NLP_HW3_NTHU_115065538_kaggle_63b-49.ipynb` (moved back to the root) from the finished 66-49 notebook (weights fallback, full report)
  with the original 63b sibling cells (no de-duplication). Report: de-duplication text removed; section 10 now compares 63b-49 with
  66-49 (same labels, 34 test rows of evidence) and 66-41c (51 real label differences); weights-run line says it used the 66-49 version.
- Every dev Recall@N is identical with and without de-duplication (recall68's code: Document R@1/2/3/5 0.8585/0.9315/0.9520/0.9615,
  Evidence R@5 0.931, strict 2371), so the report numbers are unchanged.
- Layout test (cached mode, no GPU): 24 s, reproduces every row of submission-63b-49.csv; dev prints 303 swaps, strict 2363 -> 2369, test 260.
- Q4 of the 63b-49 report made self-contained (`clarify_63b_q4.py`): its glossary now explains the version names, encoder groups a / n,
  LLM groups L-Y (and T), OCNLI warm-up, synthetic NEI, the conditional second-pass reranker, and 41c with its final check;
  "本 notebook 新增" dropped from sections 8 and 9. Markdown only; code cells unchanged.
- Same Q4 clarification for the 66-49 report (`clarify_66_49_q4.py`; glossary also says what the de-duplication does). Markdown only.
- Same Q4 clarification for the 66-41c report (`clarify_66_41c_q4.py`; adapted: this submission uses encoder group a and 41c's final check). Markdown only.
