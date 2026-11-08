# Submission 10 training results — 2026-11-08

The active hard-refutes training experiment completed, but **did not improve dev performance**. The old blend notebook/results are separate and do not describe this training run. Public score is not supplied.

| Metric | Sub 8 | Trained sub 10 |
|---|---:|---:|
| Label accuracy | 77.00% | **76.60%** |
| Strict CFEVER | 73.83% | **73.80%** |
| Supports recall | 82.3% | 81.4% |
| Refutes recall | 70.5% | **69.4%** |
| NEI recall | 78.2% | 79.0% |
| Multi-page label correct | 147/244 | **135/244** |
| Multi-page refutes correct | 47/89 | **44/89** |

Sub 10 fixes 44 sub-8 dev label errors but breaks 56: net −12. Multi-page fixes/breaks are 2/14: net −12. Refutes→NEI errors increase **196→213**, opposite to the intended direction. The strict difference is only one dev claim; it is not a meaningful demonstrated gain or a decisive statistical regression. The approximate paired accuracy-difference interval includes zero.

Mining identified **321/7113 original training refutes** predicted NEI by frozen sub-8 classifiers despite complete gold evidence visible to both tokenizers. The class-normalization check passed: effective totals stayed supports 12582, refutes 11618, NEI 11085. Class-mass preservation therefore worked, but it did not ensure improved generalization.

Retrieval aggregate metrics are unchanged: document R@5 0.9390, evidence R@5 0.8875, multi-page candidate/preselection/top-five coverage 150/140/95. Exact dev evidence matches **2997/3000 rows**; one differing row only changes sentence order, two change a selected sentence. The run is nearly, not perfectly, evidence-fixed. No matched continued-training weight-1.0 control exists, so extra training versus hard weighting cannot be separated.

Gold-assisted accuracies also fall: RoBERTa 71.78→69.71%, MacBERT 70.12→68.46% on the 241 eligible cases. This is consistent with weaker classifier generalization, but does not identify the cause. Overfitting the small mined subset, repeated exposure to imperfect synthetic labels, and annotation sufficiency issues are hypotheses—not established diagnoses.

CSV validation passed: 6000 IDs in test order, valid labels/evidence encoding and evidence for each predicted verifiable claim. Prediction counts: supports 1986 / refutes 1880 / NEI 2134.

## Improvement direction

Do not simply increase hard-example weight or add more epochs. The current notebook unconditionally returns the final epoch, discarding the potentially better starting checkpoint. A guarded follow-up should evaluate intermediate checkpoints on a fixed source-grouped selection partition, retain the starting checkpoint as a candidate, and audit the chosen result on a separate partition. Final ensemble selection must also be compared with the baseline. This protects against selecting the known worse final epoch on the selection data, **not against hidden-test regressions**. The old dev set has already been repeatedly inspected; the audit partition is protected within the new run, not historically untouched.

Keep retrieval/canonical dev evidence fixed. Compare the same continuation with hard factor 1.0 versus 2.0 before claiming a hard-mining effect. The immediate goal is a measured gain, not a promise of 80% strict CFEVER.

Detailed numbers and evidence differences: `summary.json`.
