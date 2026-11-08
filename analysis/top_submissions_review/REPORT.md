# Why submissions 4 and 8 worked — 2026-11-08

## Verified comparison

Public scores are user-reported; hidden per-example outcomes are unavailable. Both historical classifier-cache ensembles were verified to reproduce their archived test labels exactly. This establishes cache provenance for this comparison, not that the old caches match the submitted evidence.

| Metric / choice | Submission 4 | Submission 8 |
|---|---:|---:|
| Public LB | **0.89000** | **0.88800** |
| Dev accuracy | 0.7657 | 0.7700 |
| Dev strict CFEVER | 0.7317 | 0.7383 |
| Evidence R@5 | 0.8900 | 0.8875 |
| Multi-page correct | **146/244** | **147/244** |
| Supports recall | 0.810 | 0.823 |
| Refutes recall | 0.708 | 0.705 |
| NEI recall | 0.779 | 0.782 |
| Classifiers | RoBERTa + MacBERT | RoBERTa + MacBERT |
| Probability combination | Equal mean, no offsets | Equal mean, no offsets |
| Synthetic evidence-removal NEI | Full influence | Full influence |
| Original multi-page weight | 1.0 | 2.0 |
| Adopted reranker | Round 1 | Round 1 |
| Extra stage | Round 2/multi-hop rejected | Round 2 disabled; multi-hop rejected |

Submission 4 has a known cache/evidence mismatch: its classifier probabilities came from an earlier evidence run. Sub 8 uses context-aware cache fingerprints and newly trained classifiers. Their retrieval checkpoints and training conditions also differ. Therefore no individual setting is established as the cause of the public scores. A 0.002 public gap is not enough to establish broad superiority, especially without per-example outcomes.

## What the evidence supports

1. **The strong shared core is hybrid retrieval plus a sentence cross-encoder and two large Chinese classifiers.** The original full-pipeline upgrade took public score 0.800→0.881 and raised retrieval/classification metrics. Multiple components changed at once, so their separate contributions are not identified.
2. **The winning runs keep probability averaging simple.** Both use RoBERTa/MacBERT without class offsets. bge-m3 was a weaker classifier and earlier offsets did not demonstrate stable transfer. This supports retaining the simple baseline; it does not prove two classifiers always outperform three, because other runs changed retrieval/training too.
3. **Useful synthetic supervision is preserved.** Both keep evidence-removal NEI at full influence and synthetic refutes. Sub 7's reduced-NEI run lost genuine NEI recall and public score, but it retrained retrieval and used a different ensemble. Full influence is a reasonable reference, not a proven universal optimum.
4. **Round-1 ranking is the reliable adopted component.** Hard-negative round 2 degraded dev evidence recall in three of four recorded comparisons. Neither top submission used it in the final output. Unchanged failed round-2/multi-hop recipes are not the leading next experiment.
5. **The claim that 2× weighting explains sub 8's success is weak.** Against the actual strongest public reference, sub 8 solves only ONE more multi-page dev claim than sub 4, not ten. The ten-case improvement was relative to sub 6. A matched control is missing, so weighting remains unproven.

## What differs and could still improve

Sub 8 fixes 129 dev errors from sub 4 but breaks 116 correct predictions: net +13. Both are wrong on **574/3000** dev claims. On test, their labels differ on **295/6000 (4.92%)**, and their submitted evidence shares **3.58/5 sentences** on average when both predictions are verifiable. They are similar pipelines with some complementary decisions—not independent systems whose scores can simply be added.

Sub 8's specific evidence bottleneck remains severe: complete multi-page evidence reaches candidate pages in 150/244 cases but the final top five in only 95/244. Its frozen gold-assisted intervention materially improves individual models. Missing second pages and complementary sentence-set selection therefore have direct support as improvement directions. However, broader depth 40 in sub 9 recovered 15 candidate groups but only two final groups and scored 0.88200 publicly; more candidates alone is insufficient.

## A low-cost improvement candidate checked now

I tested the fixed equal-probability mean of the archived sub-4 and sub-8 ensembles on dev, with **sub-8 evidence held fixed** for strict scoring. No weights were searched or models trained.

| Dev metric | Sub 8 | Equal sub4/sub8 blend |
|---|---:|---:|
| Label accuracy | 77.00% | **77.53%** |
| Strict CFEVER, sub-8 evidence | 73.83% | **74.03%** |
| Multi-page accuracy | 147/244 | **148/244** |

The blend fixes 77 sub-8 dev errors but breaks 61: **+16 label-correct**, and only **+6 strict-correct**. Approximate paired example-bootstrap accuracy interval for blend minus sub 8 is −0.20 to +1.30 percentage points; related claims and repeated dev inspection limit the evidence further. It remains below sub 6's 74.50% strict dev score. No test/public improvement is established.

The old sub-4 probabilities may not align with sub-8 evidence. Do not splice labels/evidence and assume the strict improvement follows. This check explicitly evaluates the new combination with sub-8 dev evidence; hidden accepted evidence groups are unavailable. No blended submission CSV was generated.

## Priority order

1. **Consider the fixed 50/50 probability blend as the cheapest next candidate**, evaluated on a held-out/source-grouped partition before any ratio search. It has direct measured dev evidence of complementarity and avoids retraining or a changed reranker query format. Treat it as a candidate, not a guaranteed public gain.
2. **For a new retrieval experiment, focus on evidence sets.** Audit the sub-8 cases whose complete group is preselected but falls outside top five. A claim-plus-anchor second pass is one hypothesis, but its query format was not used to train the reranker and a bad anchor can amplify error. It has not been validated and should not be presented as more established than the blend result.
3. **Keep the successful baseline stable:** exact checkpoints, synthetic NEI full influence, no class offsets, fixed equal RoBERTa/MacBERT averaging unless the experiment explicitly tests it. Persist candidate/ranked evidence rather than regenerating set-order-dependent training fingerprints.
4. **Do not treat the public leaderboard as causal evidence.** Keep sub 4 and sub 8 as references and retain the previously established dev/private-selection caveats. Neither a new blended score nor a two-point public gap proves which pipeline will win on private data.

Machine-readable calculations: `comparison.json` and `blend_diagnostic.json`.
