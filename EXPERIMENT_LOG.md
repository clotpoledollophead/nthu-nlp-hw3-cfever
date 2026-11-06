# Experiment log — NTHU NLP HW3 (CFEVER)

What was run, what changed between runs, and which changes helped or hurt.

Sources: the saved notebook outputs in git history, `bert_student_output/past_submissions/record`,
and the analysis in the notebook's report cells. "Dev CFEVER" is the notebook's strict score on
`dev.jsonl`; "LB" is the Kaggle public leaderboard score.

> **Caution:** dev CFEVER (~0.73) does not track LB (~0.88–0.89). Dev CFEVER is even below dev label
> accuracy (~0.77), while LB is above it. Either the Kaggle metric differs from
> `dev_cfever_score` or the test set is easier. Check the Kaggle metric before tuning anything on dev
> CFEVER. Settings tuned on dev CFEVER (class offsets) have hurt LB twice.

## Submission summary

| Sub | LB | Dev acc. | Dev CFEVER | Evidence R@5 | Classifier | Class balancing | Offsets (refutes, NEI) |
|---|---:|---:|---:|---:|---|---|---|
| 1 | 0.80000 | 0.6920* | 0.6450* | 0.8095* | `chinese-roberta-wwm-ext` (base)* | none* | none* |
| 2 | 0.88100 | 0.7700 | 0.7370 | 0.8855 (round 2) | RoBERTa-L + MacBERT-L + bge-m3 | synthetic augmentation | (+0.4, +0.2) |
| 3 | 0.87200 | 0.7690 | 0.7307 | 0.8800 (round 2) | RoBERTa-L + MacBERT-L + bge-m3, retrained | duplicate real examples only | (+0.7, +0.9) |
| **4** | **0.89000** | 0.7657 | 0.7317 | 0.8900 (round 1) | RoBERTa-L + MacBERT-L (sub-2 cached probs) | synthetic augmentation | none |
| 5 (next) | — | — | — | — | RoBERTa-L + MacBERT-L, retrained | synthetic augmentation | none |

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

### Submission 5 (prepared, not yet run)

- **Changed:** classifier caches are now named by a fingerprint of the training data, dev/test
  contexts and hyperparameters, so stale probabilities can't be loaded. Classifier weights are
  saved to `bert_student_output/cls_model_<model>_<fingerprint>/` so they can be re-used for
  prediction without retraining.
- **Effect:** the next full run retrains both classifiers on the evidence that is actually submitted.
- **Environment:** the old `hw3` conda env was gone; a new one was created at
  `/dataspace/S115065538/envs/hw3` (Jupyter kernel "Python 3.11 (hw3)").
- **Blocked on:** `train.jsonl`, `dev.jsonl`, `test.jsonl` and `wiki_pages.jsonl` are not on this
  machine. Neither are the page-embedding caches or the dense retriever weights.
- **Result:** _fill in after running (dev acc., dev CFEVER, Evidence R@5, LB)._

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

1. Retrain classifiers on current evidence (sub 5, prepared).
2. Train the final classifiers on train + dev.
3. Start from a Chinese NLI-fine-tuned encoder (e.g. `IDEA-CCNL/Erlangshen-Roberta-330M-NLI`;
   check it exists on Hugging Face first).
4. Use retrieved-only contexts for part of the training data, to match test-time conditions.
5. Feed the classifier the top 7–8 sentences while still submitting the top 5.
