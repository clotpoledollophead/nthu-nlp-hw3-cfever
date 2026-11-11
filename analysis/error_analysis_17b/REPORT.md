# Error analysis: submission 17b on dev

Done 2026-11-11 to choose what submission 18b should target. It ran on CPU from saved caches (`analyze.py`) and trained nothing.

The script rebuilds the dev probabilities of the 17b 8-model ensemble from the cached files. They reproduce the saved diagnostics exactly: accuracy 0.7873, strict 2277/3000.

**"Gold position"** below is where the highest-ranked complete gold evidence group sits in the final ranking:

- top 5 retrieved sentences;
- rank 6–10;
- rank 11 or lower;
- sentence never preselected;
- page never retrieved.

Files:

- `cases.csv`: one row per dev claim.
- `summary.json`: all counts.
- `examples.md`: 8 random cases per error type, with sentence text.

## Where the 723 lost strict points are

| Cause | Claims | Share |
|---|---:|---:|
| Wrong label, gold already in top 5 (supports/refutes) | 334 | 46% |
| Wrong label on gold-NEI claims | 195 | 27% |
| Wrong label, gold not in top 5 | 109 | 15% |
| Right label, gold not in top 5 (retrieval only) | 85 | 12% |

**73% of the loss is classification with retrieval not involved.** Retrieval accounts for at most 27%, and part of that also needs the label to be right.

## Classifier errors with gold in top 5 (334)

| Gold → predicted | Claims |
|---|---:|
| refutes → NEI | 140 |
| refutes → supports | 85 |
| supports → NEI | 56 |
| supports → refutes | 53 |

- **Refutes → NEI** (see `examples.md`): the evidence contradicts the claim only implicitly. Examples:
  - "taught at" vs "graduated from";
  - "touring" vs "maiden voyage";
  - "banned religion" vs "main religion";
  - "aired in the 1980s" vs a 2015 film.

  These need inference, not literal matching. The current refutes augmentation (number swaps 3,365, antonyms 607) does not produce this kind of example.
- **Supports → refutes:** several look like label noise or very loose annotation. For example, 12276 is labelled supports although the claim calls the works "famous plants". These are not worth chasing.
- **Same as the sub-6 diagnostic** (`analysis/refutes_diagnostic/`): most refutes → NEI failures persist even when the gold evidence is fully visible.

## Gold-NEI errors (195)

- Predicted refutes 127, predicted supports 68; 80 of them have confidence ≥ 0.8.
- Many are claims whose retrieved evidence does contradict or support them. For example, in 23420 the claim says Pearl Buck never visited China, and the retrieved evidence mentions her former residence in Zhenjiang.
- Their NEI labels reflect the annotators' process, not the text. Little can be gained here without overfitting.

## Retrieval (gold not in top 5: 194 verifiable claims)

| Gold position | Claims | Of which label already right (strict lost only to evidence) |
|---|---:|---:|
| rank 6–10 | 63 | 32 |
| rank 11 or lower | 52 | 23 |
| sentence not preselected | 24 | 13 |
| page not retrieved | 55 | 17 |

- **Upper bound for a better reranker:** about +32, if every rank 6–10 group moved into the top 5 without pushing anything else out. A realistic gain is a fraction of that.
- **Multi-page claims:** 85/244 strict. Of the 125 multi-page claims whose gold group is missing from the top 5, 49 lose a whole page at retrieval.

## Ensemble agreement

| All 8 members agree? | Claims | Label accuracy |
|---|---:|---:|
| Yes (8/8) | 2,146 | 0.873 |
| No | 854 | about 0.57 |

- When all eight agree, the errors are confident, systematic ones; another seed will not change them.
- The 854 disagreement claims are where averaging more seeds helps. That is sub 18's target.

## Conclusion for submissions 18 / 18b

- **18 (third seed run):** targets the 854 disagreement claims. Expected gain is small, +3 to +6.
- **18b:** should target the 334 classifier errors with gold in the top 5, especially implicit refutes, not retrieval. Retrieval tops out at about +32, and only by moving gold from rank 6–10 into the top 5.
