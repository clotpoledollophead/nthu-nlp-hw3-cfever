# First diagnostic: refutes → NEI errors

Completed 2026-11-07. Inference only: no training, notebook changes, or submission changes.

## Design

Selected 50 archived submission-6 ensemble errors whose gold label is refutes and prediction is NEI. Prioritized all 41 multi-sentence cases in this error pool, then deterministically sampled 9 single-sentence cases (seed 2026). This deliberately difficult sample is not representative of overall dev performance.

Used the saved Erlangshen checkpoint, whose output head is already ordered supports/refutes/NEI. Rebuilt retrieval from the saved fine-tuned dense model, saved page embeddings, and saved round-1 reranker. No weights or embeddings were retrained. Multi-hop was excluded, matching submission 6.

Compared the SAME classifier on:

1. Original-pipeline reconstructed top-5 retrieved evidence.
2. One complete annotated gold group, filled to five sentences with retrieved distractors (gold-assisted).
3. The annotated group alone (gold-only).

For cases with several readable annotation groups, used the shortest complete group. Context construction, input order (context, claim), max length 512, and bfloat16 inference follow the notebook.

## Results

| Evidence condition | Correct refutes / 50 | Predicted NEI | Predicted supports | Complete gold group survives tokenization |
|---|---:|---:|---:|---:|
| Retrieved | 3 | 47 | 0 | 16 |
| Gold-assisted | 14 | 35 | 1 | 49 |
| Gold-only | 12 | 37 | 1 | 50 |

These were ensemble errors; Erlangshen alone already classified 3 correctly. All 50 reconstructed Erlangshen labels match its archived labels. Probabilities are not identical: the maximum absolute difference is 0.1504. Retrieval was reconstructed, not recovered from a saved exact context; batching/numerical differences and possible ranking changes cannot be excluded. Thus this is a faithful label-level baseline, not proof of bitwise context reproduction.

Gold-assisted fixes 11 of the 47 retrieved-baseline errors. Gold-only also fixes 11, but loses 2 of the baseline's 3 correct cases. **38/50 still fail with fully visible gold-only evidence**, including 37 NEI predictions. Missing evidence alone therefore cannot explain most errors in this selected sample.

One gold-assisted case (ID 16378) loses complete gold coverage to truncation; the gold-only arm preserves all gold evidence for every case.

## Where annotated evidence was lost

| Earliest loss of a complete annotated group | Cases |
|---|---:|
| Candidate document retrieval | 15 |
| Bigram sentence preselection | 1 |
| Reranking into top 5 | 18 |
| Complete gold group already visible | 16 |

Of the 16 with fully visible gold, 13 are still incorrectly classified by Erlangshen. Two retrieved contexts exceed 512 tokens, but neither causes the first loss of a complete gold group. Truncation is therefore not the dominant explanation in this sample.

These stages measure coverage of annotated evidence. They do not establish that other retrieved sentences cannot also justify the answer.

## Concrete examples

- **ID 23317: distractor sensitivity.** Claim says the 1990–91 UEFA Cup champion was Shakhtar Donetsk. The gold context explicitly names Inter Milan. Retrieved and gold-assisted contexts predict NEI; gold-only predicts refutes (probability 0.546). The required contradiction is present, but extra context changes the decision.
- **ID 4323: comparison reasoning.** Claim says comet sizes vary little. Gold describes sizes from hundreds of metres to tens of kilometres, alongside other comet-tail facts. Even with gold-only evidence, the model predicts NEI (0.962). This is a useful candidate for compound-claim and quantitative-comparison error review.
- **ID 3148: counting/exhaustiveness.** Claim says more than one Mercury transit occurred in 2006. The annotated evidence lists one 2006 event among events from several years. Gold-only predicts supports (0.654). This requires reasoning about counts and whether a list is exhaustive, rather than simply matching the year.
- **ID 18431: annotation sufficiency needs review.** Gold evidence says the lichen grows on trees in moist coastal forests; the claim includes canopy location, discoverer, and discovery year. That single annotated sentence does not explicitly resolve all those details. The model's NEI prediction cannot automatically be called a clean contradiction-reasoning failure. Audit such cases before using them as hard training targets.
- **ID 24190: occupation semantics.** The claim calls Zhang Xueliang an athlete; gold calls him a military leader and politician. The model predicts NEI with 0.990 probability. The dataset treats this as refutes, but occupation exclusivity is an implicit assumption, which may differ from strict NLI semantics.

These judgments use the supplied text, not external verification. Do not change dev labels on this basis.

## Decision for the next experiment

**Prioritize classifier supervision and contradiction semantics, rather than a new retriever or bigger ensemble.** Retrieval still loses annotated evidence in 34 cases, but complete gold input leaves most selected errors unresolved.

Before training, audit the 38 clean-gold failures for explicit contradiction versus implicit dataset assumptions or incomplete annotation. This matters because the NLI-pretrained model may reasonably choose neutral for some examples that CFEVER labels refutes.

The first controlled training ablation should keep the retriever, reranker, evidence lists, Erlangshen initialization, and training schedule fixed and **reduce the influence of synthetic evidence-removal NEI examples**, leaving numeric/antonym refutes augmentation unchanged. Their labels assume that removing annotated evidence makes the context neutral, an assumption not always true. For example, compare baseline synthetic-NEI weight 1.0 against 0.25. This is a testable hypothesis, not an established cause.

Evaluate on a locked validation partition, ideally grouping related source claims, and report refutes↔NEI transitions, per-class recall, overall accuracy, and strict CFEVER. A shift toward refutes alone is not success if genuine NEI errors rise equally. Do not select the change solely on these 50 already-selected errors or on the public leaderboard.

Artifacts:

- `cases.csv`: compact case-by-case outcomes and retrieval stages.
- `cases.json`: full retrieved/gold contexts, probabilities, coordinates, and token visibility.
- `summary.json`: aggregate machine-readable results.
- `reconstructed_retrieval.json`: reusable inference-only retrieval output.
- Reproduce: `nlp-hw3/bin/python analysis/reviews/diagnose_refutes.py`.
