# Sub12 sub6/sub8 blend review — 2026-11-09

The fixed 50:50 ensemble blend did not beat sub6 on strict dev. Control reproduction passed: 2235/3000 strict hits and zero historical test label/evidence differences. All notebook cells completed without saved errors; 6000-row blend CSV IDs/evidence validated. All checkpoints share exactly the same sub6 evidence and simplified titles.

| Arm | Label accuracy | Strict CFEVER | Strict hits | Multi-page strict |
|---|---:|---:|---:|---:|
| Sub6 control | 77.6667% | 74.5000% | 2235 | 73/244 |
| Sub8 classifiers on sub6 contexts | 76.8333% | 73.5667% | 2207 | 77/244 |
| Fixed 50:50 blend | 77.2000% | 74.0667% | 2222 | 77/244 |

The blend changes 116 dev labels: 35 strict fixes, 48 strict breaks, net -13 (−0.4333 percentage points). Class strict changes: supports +2 (13 fixes/11 breaks), refutes −13 (9/22), NEI −2 (13/15). Multi-page: four strict fixes, zero strict breaks; label accuracy unchanged at 137/244, so correct labels moved toward cases with complete evidence. Outside that slice, net strict change is −17. This is classifier integration on fixed evidence, not improved retrieval.

Among the 48 strict breaks, 16 gold refutes switch to NEI, six gold refutes switch to supports; ten genuine NEI switch to refutes, five to supports; six supports switch to NEI and five to refutes. The main observed regression is lost refutation recognition rather than a simple uniform class shift. Claim-type causality has not been independently established from these transitions.

Test labels change on 105/6000 rows; their correctness is unknown. Transitions: NEI→refutes31, refutes→NEI27, refutes→supports14, supports→NEI12, supports→refutes11, NEI→supports10. Exported evidence matches the fixed artifact, with empty evidence for predicted NEI.

Recommendation: retain sub6 as the strict-dev reference; do not spend a scarce upload solely on this blend's current validation evidence. Four gains in the 244-case multi-page slice are exploratory and do not justify routing using gold evidence-derived multi-page membership. Any inference-time routing or new blend weights would be a new experiment requiring separate validation. Public score for this variant has not been reported.

Detailed metrics: `bert_student_output/submission-12-blend-sub6-sub8-dev-diagnostics.json`. Changed dev cases: `bert_student_output/submission-12-blend-sub6-sub8-changed-dev.csv`. This is the encoder blend experiment, separate from ongoing LoRA training.
