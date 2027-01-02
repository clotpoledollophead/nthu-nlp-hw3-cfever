# Submission11b design

Initial full-claim retrieval → top3 evidence anchors → new title mentions → direct
page lookup, or bounded bge-m3 entity+clause fallback → at most2 new pages → at most
20 added sentence candidates → unchanged full-claim RoBERTa reranker → top5 → frozen
RoBERTa/MacBERT classification. Preserve original100 candidates.

No training or gold-based routing. Exact sub8 models, dense20/title30, reranker128,
classifier512. Compare bridges on/off with distinct output names. Check complete
evidence coverage and strict CFEVER, not only extra page counts. Full bridge traces
and gained/lost annotated groups are saved for interpretation.

The entity detector is an indexed-title matching heuristic, not an NER model.
Unresolved-clause selection is lexical, not semantic. Limited title ambiguity and
generic-title filtering reduce but do not eliminate irrelevant bridges. Candidate
preservation does not guarantee final top5 preservation. No outcome promised.

Run fast validation with `nlp-hw3/bin/python analysis/bridge/validate_bridge_retrieval.py`.
Full experiment is in the root submission11b notebook and has not been run.
