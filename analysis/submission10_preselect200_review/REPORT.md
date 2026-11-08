# Submission 10 preselection-200 results — 2026-11-08

The inference-only cap100→200 experiment improves overall dev accuracy and strict CFEVER slightly, but worsens evidence recall and multi-page strict scoring. Public LB **0.88600**, user-reported on 2026-11-08: −0.00200 vs sub8, +0.00400 vs sub9, and −0.00400 vs sub4. This is distinct from the previous sub10 training and sub10b fallback runs.

| Metric | Sub8 / cap100 | Cap200 |
|---|---:|---:|
| Accuracy | 77.00% | **77.50%** |
| Strict CFEVER | 73.83% | **74.17%** |
| Evidence R@5 | 88.75% | **88.65%** |
| Supports recall | 82.3% | 82.4% |
| Refutes recall | 70.5% | 70.5% |
| NEI recall | 78.2% | **79.6%** |
| Multi-page preselection coverage | 140/244 | 147/244 |
| Multi-page top5 coverage | 95/244 | **92/244** |
| Multi-page label correct | 147/244 | 148/244 |
| Multi-page strict correct | 79/244 | **76/244** |

The cap expansion recovers seven complete gold groups into preselection, but top5 gains two and loses five. The frozen reranker does not translate the larger pool into better complete evidence sets. Overall gains are mostly genuine NEI: 14 additional NEI-correct, one additional supports-correct, unchanged total refutes-correct. Strict gains decompose as supports +2, refutes −6, NEI +14 = net +10/3000. Overall label fixes/breaks:39/24 = net +15. The improvement does not demonstrate improved contradiction or multi-page evidence reasoning.

This is a modest measured dev candidate, not proof of public/private improvement; sub6 still has higher historical strict dev CFEVER (74.50%). No cap100 reproduction artifacts were supplied, so tiny reconstruction/batching differences remain possible despite pinned weights. The CSV passed 6000 unique IDs in test order, valid labels, evidence JSON and nonempty evidence for verifiable predictions.

Do not raise the cap again solely on these results. Next test should target the five lost complete top5 groups and complementary set selection under fixed models, or a bounded selection rule that protects useful original candidates. Avoid selecting such a rule by looking at hidden test judgments. If uploaded, use `submission-10-preselect200.csv`, never the older `submission-10.csv` training output.

Public result: the modest dev gain did not improve on sub8’s0.88800 public score. Keep sub4 and sub8 as the strongest public references; the result does not isolate why dev/public differ.
