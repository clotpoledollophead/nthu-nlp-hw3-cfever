# Dev Recall@N (68; `analysis/recall68/recall68.py`)

verifiable dev claims 2000 (multi-sentence 727); candidates per claim 99.3

| Ranking | R@1 | R@2 | R@3 | R@5 | R@10 | R@20 | R@50 | R@100 |
|---|---|---|---|---|---|---|---|---|
| Evidence, sub14 DeBERTa | 0.5030 | 0.7530 | 0.8335 | 0.8920 | 0.9210 | 0.9305 | 0.9375 | 0.9380 |
| Evidence, sub14 RoBERTa | 0.4875 | 0.7385 | 0.8260 | 0.8850 | 0.9170 | 0.9285 | 0.9375 | 0.9380 |
| Evidence, sub14 mean rank | 0.5040 | 0.7545 | 0.8365 | 0.8950 | 0.9210 | 0.9315 | 0.9375 | 0.9380 |
| Document (pages), sub14 mean rank | 0.8605 | 0.9240 | 0.9355 | 0.9395 | 0.9445 | 0.9485 | 0.9485 | 0.9485 |
| Gold sentences found, mean rank | 0.5510 | 0.7869 | 0.8605 | 0.9072 | 0.9271 | 0.9376 | 0.9422 | 0.9425 |

| Final top 5 | Evidence R@5 | single-sentence | multi-sentence | Gold sentences @5 | Dev strict (49 labels) |
|---|---|---|---|---|---|
| sub14 mean rank (first pass) | 0.8950 | 0.9780 | 0.7497 | 0.9072 | – |
| 20c conditional reranker | 0.9225 | 0.9811 | 0.8198 | 0.9294 | 2355 |
| 57 LLM completion | 0.9275 | 0.9827 | 0.8308 | 0.9330 | 2365 |
| 63 sibling swap (>= 2 votes) | 0.9300 | 0.9851 | 0.8336 | 0.9350 | 2369 |
| 63b sibling swap (>= 3 votes) | 0.9310 | 0.9851 | 0.8363 | 0.9353 | 2371 |
| 66 de-duplicated (final) | 0.9310 | 0.9851 | 0.8363 | 0.9353 | 2371 |
