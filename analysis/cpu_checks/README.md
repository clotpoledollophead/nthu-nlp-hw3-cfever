# CPU checks (44a/44b/44c, error distribution, evidence misses, 45 slot-filler)

Run from the repository root, e.g. `nlp-hw3/bin/python analysis/cpu_checks/kg45.py`. Each script loads `cell1.py`
(29e's dev labels and the 28o probabilities from the cached `cls_probs`) and writes its caches next to itself.

| Script | What it checks | Result (see EXPERIMENT_LOG.md) |
|---|---|---|
| `kg44.py` | 44a claim/evidence triples (CKIP + Stanza), 44b quantity/scope flag, on REFUTES/NEI confusions | dev 2340 / 2347 (29e 2350) |
| `kg45.py` | 44c triples as a SUPPORTS/REFUTES verifier, on 29e and on 41c (5 CV seeds rebuilt) | 2349 / 2349.8 |
| `errdist.py` | dev error distribution of 29e | 650 errors; R<->N 278 |
| `hopcheck.py` | where missing gold evidence sentences are; naive slot-5 swaps | 71 claims need a same-page line; swaps 2344-2350 |
| `slot45.py`, `slot45_eval.py` | 45: context-aware evidence slot-filler (macbert-large, GPU) and its evaluation | dev 2351 |

`judged110.json` holds the manual reading of 110 test claims used for the "new right / old right" counts; it is a
manual check, not training data. `kg44.py` needs Stanza (`zh-hant` model in `bert_student_output/data/stanza`).
