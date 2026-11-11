# Notebook builders

Scripts that generated the submission 13–19 notebooks from earlier notebooks (cell copies plus
targeted edits, each checked with an `assert`). They record exactly what changed between versions.

They are kept as a record, not as runnable tools: each reads its source notebooks from the paths
they had at build time (several have since moved to `past_notebooks/`) and refuses to overwrite an
existing notebook.

| Script | Notebook | Built from |
|---|---|---|
| `build_nb13.py` | submission 13 | written from scratch (sub-6 artifacts) |
| `build_nb14.py` | submission 14 | submissions 6, 12 |
| `build_nb15.py` | submission 15 | submissions 4, 6, 12, 14 |
| `build_nb16.py` | submission 16 | submissions 4, 6, 12, 14 (sub-15 builder plus mDeBERTa) |
| `build_nb16b.py` | submission 16b | submission 15 |
| `build_nb17.py` | submission 17 | submissions 15, 16b |
| `build_nb17b.py` | submission 17b | submission 16b |
| `build_nb18.py` | submissions 18 and 18b | submission 17 (already relayouted; no `relayout_outputs.py` needed) |
| `build_nb19.py` | submission 19 | submission 18b (cell sources; outputs not copied) |

After building, `relayout_outputs.py` was applied to the 15, 16b, 17 and 17b notebooks to point them
at the organised `bert_student_output/` layout (`models/…`, `cache/…`); rebuild 17/17b with
`build_nb17*.py` and then run `relayout_outputs.py` on the result.
