# Submission12 versus submission11b — paired comparison (2026-11-09)

## This isolates evidence selection

Verified identical initial top5 evidence, extracted bridge entity plans and added bridge pages for all3000 dev and6000 test claims. The changed component is unrestricted score-based selection (11b) versus protected-anchor/at-most-one bridge replacement/margin0.5 (12). Models and retrieval proposals are fixed. This supports attributing these paired prediction differences to the changed selection/context within these runs, not claiming universal superiority.

| Dev outcome | Count |
|---|---:|
| Changed evidence sets | 581/3000 |
| Changed labels | 15/3000 |
| Incorrect label fixed by12 | 4 |
| Correct label broken by12 | 9 |
| Wrong label changed to another wrong label | 2 |
| Strict CFEVER failures fixed | 5 |
| Strict-correct cases broken | 9 |

Strict-correct totals:11b2222/3000 (74.07%);122218/3000 (73.93%). Net−4. Evidence recall improves88.55→88.70%, so better annotated coverage alone did not improve final classification/strict score. Multi-page strict-correct improves82→83, despite overall regression.

## Gold-class breakdown

| Gold class | Label fixes | Label breaks | Strict fixes | Strict breaks | Net strict |
|---|---:|---:|---:|---:|---:|
| supports |1|1|2|1|+1|
| refutes |2|3|2|3|−1|
| NEI |1|5|1|5|**−4**|

The main loss is genuine NEI becoming supports/refutes. Restricting evidence replacement does not reliably preserve useful uncertainty. Conversely unrestricted11b can lose directly decisive facts, so there are genuine12 wins too.

## Concrete changed DEV cases (gold labels are known)

### ID15874 — 12 loses a useful geographic bridge

Claim: 位於法國的卡魯斯出版社創立於1972年，迄2016年1月已有超過兩萬六千部作品出版。

Gold **refutes**. 11b refutes→12 NEI: correct becomes wrong. The11b-only sentence locates Stuttgart in Germany;12 retains a generic definition of a publisher instead. The geographic bridge is useful for resolving the location claim, whereas a high-ranked topic definition is not a substitute. Full evidence and shared sentences are in the JSON.

### ID24185 — 12 restores directly decisive evidence

Claim: 張學良是湖北省人，爲中國軍事將領。

Gold **refutes**. 11b NEI→12 refutes: fixed.12 retains the sentence giving his birthplace as Haicheng, now in Liaoning, and ancestral origin Hebei.11b instead has a generic Republic of China Army sentence in the differing slot. This is a clean example where limiting bridge displacement helps.

### ID28678 — 12 keeps similarly named but wrong schools

Claim: 2017年創校百年的臺南市私立南英高級商工職業學校位於臺南市中西區永福路。

Gold **NEI**.11b NEI→12 refutes: broken.12-only sentences discuss **國立臺南高級商業職業學校**, founded1921, and **臺南市私立南光高級中學**, rather than the claimed南英 school. This is consistent with entity confusion: facts about similarly named institutions can trigger an unjustified contradiction. It is a plausible explanation of the context effect, not a direct explanation of the neural model's internal reasoning.

### ID31444 — 12 avoids an unsupported inference

Claim: 香港男子組合成員盧瀚霆曾參與過選舉活動。

Gold **NEI**.11b supports→12 NEI: fixed. The11b-only passage describes a televised **選秀** competition; that does not establish participation in an **選舉**.12 removes that passage from the differing evidence slot. This aligns with avoiding a misleading lexical association.

### ID25547 — evidence score improves without changing the label

Claim: 田能村竹田是一位藝術家，曾經通過書信得到谷文晁的指導。

Both predict **supports**, but12 changes strict correctness from false to true by restoring a required annotated evidence coordinate. The differing12-only sentence is an alias/disambiguation entry `竹田[23]: 田能村竹田。`. This illustrates strict annotation coverage, not necessarily an improvement in semantic reasoning. Inspect gold-group coordinates before interpreting a strict gain as a better explanation.

## Test differences

All6000 IDs align. Full retrieved top5 differs on **1803/6000** test claims, but only **17 labels** differ. Transitions:

- NOT ENOUGH INFO -> refutes: 6
- supports -> refutes: 1
- refutes -> NOT ENOUGH INFO: 6
- NOT ENOUGH INFO -> supports: 3
- refutes -> supports: 1

CSV evidence differs in771 rows; NEI rows hide retrieved evidence as[], explaining why this is smaller than full-trace differences. Hidden test correctness is unknown. None of these17 changes is a confirmed fix or break without test labels.

## Interpretation and next step

The restriction trades away some helpful bridge context and keeps some irrelevant original evidence, while protecting decisive original facts in other cases. Neither original membership nor a single-sentence score margin reliably identifies the more useful evidence set. The measured main harm is NEI false certainty, not a simple collapse in recall.

Keep11b ahead on current full/audit strict scores. Do not change the0.5 margin merely to recover the inspected cases. If continuing, focus on entity-consistent relation coverage and sufficient evidence, with training-only supervision and a fixed selection protocol. A learned set selector is a longer-term hypothesis; these16 cases alone cannot establish its value.

Artifacts:

- `dev_changed_decisions.csv`:15 label changes plus the unchanged-label strict improvement.
- `changed_dev_cases_with_text.json`: shared/differing evidence coordinates, differing source text and gold annotations.
- `dev_all.csv`: paired outcomes for all3000 claims.
- `changed_test_cases.json`:17 label changes, explicitly correctness-unknown.
- `summary.json`: counts and trace identity checks.

Reproduce with `nlp-hw3/bin/python analysis/reviews/compare_sub12_vs_11b.py`. No notebook, model or submission was modified by the comparison.
