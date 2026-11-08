# Annotation-backed training pairs

`train_pairs.json` contains2543 similar original supports/refutes pairs sharing an
identical annotated evidence group in train.jsonl. `prepare_pairs.py` regenerates it
from the training file and supplied wiki. No dev/test claims or inferred labels.

`audit_100.csv` is a deterministic sample for independent semantic inspection; it is
not marked human-verified. Same annotation membership does not guarantee that the
corpus annotations are flawless. Sub11 additionally filters unreadable/truncated
groups before using the objective. Keep unreviewed semantic uncertainty explicit.
