# Archived artifacts

Model checkpoints and prediction caches from submissions 1–12 that no active notebook
(submission 12_blend–16) reads. Moved here on 2026-11-10 to declutter `bert_student_output/`.
Nothing was deleted. Old notebooks look these up in `bert_student_output/` directly, so move a
file back before re-running an old notebook, or it will retrain/recompute.

- `models/`: superseded classifier and reranker checkpoints, the early `finetuned_bert`,
  and the pre-fine-tuning bge-m3 page embeddings (`page_embeddings_bge_m3.pt`, 2.3 GB).
- `cls_probs/`: classifier probability caches from subs 1–12 (non-blend).

Total about 11 GB; safe to delete if disk space is needed.
