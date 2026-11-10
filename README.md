# NTHU NLP Homework 3 — CFEVER

Chinese fact verification with document retrieval, sentence evidence ranking, and claim classification.

## Notebooks

Active notebooks are in the project root; finished ones are in `past_notebooks/`. Run every notebook
from the project root (they read `train.jsonl`, `wiki_pages.jsonl` and `bert_student_output/` by relative path).

| File | Status |
|---|---|
| `NLP_HW3_NTHU_115065538_submission16.ipynb` | Ready, not run. Sub 15 + `microsoft/mdeberta-v3-base` (NFKC input) as a fifth classifier. Needs `pip install protobuf`. |
| `NLP_HW3_NTHU_115065538_submission15.ipynb` | Completed. Classifiers retrained on sub-14 reranker contexts. Strict dev 0.7530 (best). |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission14.ipynb` | Completed. DeBERTa-710M reranker averaged with RoBERTa. Strict dev 0.7490; public LB 0.88700. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission13.ipynb` | Completed. Adds Erlangshen-DeBERTa-v2-710M classifier (t2s input). Strict dev 0.7450; public LB 0.88700. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission12_blend.ipynb` | Completed. Fixed sub6/sub8 blend; strict dev 0.7407. |
| `past_notebooks/llm_diagnostics/` | LLM baseline / LoRA notebooks. Diagnostic only; not submittable. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission12.ipynb` | Completed. Strict dev CFEVER0.7393; slightly below11b, improved evidence coverage. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission11b.ipynb` | Completed. Public LB0.88100; strict dev CFEVER0.7407. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission11.ipynb` | Completed. Contrastive continuation found no selection gain; exported CSV duplicates sub8. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission10b.ipynb` | Completed. Both models selected step0; fallback CSV is identical to sub8. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission10.ipynb` | Completed preselection200 experiment. Dev strict CFEVER0.7417; public LB0.88600. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission9.ipynb` | Run. Public LB 0.88200; frozen sub-8 checkpoints, dense depth 40. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission8.ipynb` | Run. Dev accuracy 0.7700, strict CFEVER 0.7383; public LB 0.88800. Multi-page weight 2×. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission7.ipynb` | Run. Public LB 0.87400. Synthetic evidence-removal NEI loss weight 0.25. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission6.ipynb` | Run. Public LB 0.88300. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission5.ipynb` | Run. Best dev result so far; its report cell describes this run. Public LB 0.88100. |
| `past_notebooks/NLP_HW3_NTHU_115065538_submission4.ipynb` | Earlier snapshot. Public LB 0.89000. |

`EXPERIMENT_LOG.md` records what changed in each submission, the scores, and which changes helped.
Public leaderboard scores are also listed in `bert_student_output/past_submissions/record`.

## Pipeline

1. **Document retrieval:** match Wikipedia titles in the claim, and retrieve pages with a fine-tuned
   `BAAI/bge-m3` dense retriever. Merge both lists, then re-rank pages by their best sentence score.
2. **Evidence retrieval:** preselect 100 sentences with character bigrams, then rank them with a
   fine-tuned `hfl/chinese-roberta-wwm-ext-large` cross-encoder. Multi-hop query expansion is used
   only if it raises dev Evidence Recall@5 by at least 0.005.
3. **Classification:** average the probabilities of fine-tuned `hfl/chinese-roberta-wwm-ext-large`
   and `hfl/chinese-macbert-large`, trained on class-balanced data with synthetic NEI/refutes
   examples. No class offsets.

Submission 6 changes, relative to submission 5:

- The round-2 (hard-negative) re-ranker is skipped.
- Re-ranker weights are saved and reused.
- Multi-hop needs a 0.005 margin on dev.
- `IDEA-CCNL/Erlangshen-Roberta-330M-NLI` is tried as an optional third classifier. It is kept only
  if it raises dev ensemble accuracy.

## Run

Use Python 3.11 and a CUDA GPU; the runs so far used an RTX 3090 with 24 GB VRAM.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt ipykernel
python -m jupyter notebook past_notebooks/NLP_HW3_NTHU_115065538_submission6.ipynb
```

### Local workspace environment

The environment for this checkout is `nlp-hw3` (Python 3.11):

```bash
cd /workspace/S115065538/nthu-nlp-hw3-cfever
source nlp-hw3/bin/activate
python -m jupyter notebook past_notebooks/NLP_HW3_NTHU_115065538_submission6.ipynb
```

In VS Code, choose **Python 3.11 (nlp-hw3)** as the notebook kernel, or select
`nlp-hw3/bin/python` as the interpreter. This environment uses PyTorch 2.11.0
with CUDA 13.0 for the local NVIDIA GPU.
Hugging Face downloads use the writable cache
`/workspace/S115065538/cache/huggingface`, configured at interpreter startup.

Pick the PyTorch wheel that matches your CUDA driver. On the course machine, the environment is at
`/dataspace/S115065538/envs/hw3` and is registered as the Jupyter kernel **Python 3.11 (hw3)**.
The `jupyter` package in `requirements.txt` also installs `ipywidgets`. If you run the notebook in
VS Code and progress bars show "Error rendering output item using 'jupyter-ipywidget-renderer'",
run `python -m pip uninstall ipywidgets` and restart the kernel.

Put the course-provided `train.jsonl`, `dev.jsonl`, `test.jsonl` and `wiki_pages.jsonl` next to the
notebook, then run the cells from top to bottom with this directory as the working directory. On
Kaggle, the notebook searches `/kaggle/input` and writes to `/kaggle/working`.

Pretrained models are downloaded from Hugging Face on first use. Outputs go to `bert_student_output/`:

- `submission.csv`
- page embeddings and the fine-tuned dense retriever
- re-ranker and classifier weights, plus classifier prediction caches

Caches are named by a fingerprint of their inputs and settings, so a changed run never reuses stale
results. A first full run takes several hours; later runs reuse the saved retriever, re-ranker and
classifiers where nothing changed. Datasets, weights, CSVs and caches are excluded from Git.

## Results

| Submission | Dev accuracy | Dev strict CFEVER | Evidence R@5 | Public LB |
|---|---:|---:|---:|---:|
| 4 | 0.7657 | 0.7317 | 0.8900 | 0.89000 |
| 5 | **0.7777** | **0.7427** | 0.8860 | 0.88100 |
| 6 | 0.7767 | 0.7450 | 0.8850 | 0.88300 |
| 7 | 0.7750 | 0.7430 | 0.8870 | 0.87400 |
| 8 | 0.7700 | 0.7383 | 0.8875 | 0.88800 |
| 9 | 0.7707 | 0.7393 | 0.8875 | 0.88200 |
| 10 (training) | 0.7660 | 0.7380 | 0.8875 | pending |
| 10 (preselect200) | 0.7750 | 0.7417 | 0.8865 | 0.88600 |

The public leaderboard uses only about 17% of the test set (about 1,000 claims), so differences of
about ±0.01 are within noise. Final submissions are chosen by dev score.

## AI assistance

Claude (Anthropic, via Claude Code) helped write and revise the pipeline code, analyse the
submissions, set up the environment, and write the reports and `EXPERIMENT_LOG.md`. Codex (OpenAI)
helped review the code and prepare the submission 4 report. Code cells written or changed with AI
help are marked at the top. See each notebook's Generative AI Usage Statement.

## Submission 7 ablation

Open `past_notebooks/NLP_HW3_NTHU_115065538_submission7.ipynb` with the **Python 3.11 (nlp-hw3)**
kernel and run from top to bottom. Only synthetic evidence-removal NEI examples
have loss weight 0.25; all other examples retain weight 1.0. Classifiers retrain
with separate fingerprints while retrieval checkpoints remain reusable. Output:
`bert_student_output/submission-7.csv`. Submission 7 public LB: **0.87400** (reported 2026-11-08); dev accuracy 0.7750, strict CFEVER 0.7430, evidence R@5 0.8870. Retrieval also changed, so this was not an isolated weighting comparison.

## Submission 8: revised from submission 4

`past_notebooks/NLP_HW3_NTHU_115065538_submission8.ipynb` restores the RoBERTa + MacBERT ensemble,
no class offsets, and synthetic NEI weight 1.0. The proposed improvement is 2× loss
weight for original multi-page examples. Corrected cache handling and all dev
evidence-coverage/gold-assisted diagnostics remain in place. The 2× run is complete; the matched weight-1.0 control has not run.

For a controlled comparison, run with `MULTIPAGE_ORIGINAL_WEIGHT = 1.0` first
(`submission-8-control*` outputs), then 2.0 (`submission-8*`). Compare dev evidence
fingerprints. Historical sub 4 scored 0.89000 but had stale classifier probabilities;
this corrected pipeline does not recreate that mismatch or guarantee that score.
The previous sub-7-based design is preserved under `backup/`.

Submission 8 diagnostics: [measured findings and next experiments](analysis/submission8_review/REPORT.md).

## Submission 9: deeper dense candidates, frozen models

Run `past_notebooks/NLP_HW3_NTHU_115065538_submission9.ipynb` with **nlp-hw3**. The only intended
inference change is `DENSE_PAGES = 40` (sub 8: 20). Title depth 30, preselection 100,
evidence count 5, and context length 512 are fixed. It pins the saved sub-8 dense
retriever/embeddings, reranker, and both classifiers. Missing files raise an error;
there is no training fallback. No full-corpus re-encoding is performed.

Outputs: `bert_student_output/submission-9.csv`, dev diagnostics/predictions,
gold-assisted diagnostics, and `submission-9-vs-sub8.json`. An optional depth-20
reproduction run writes `submission-9-depth20*` artifacts. Model artifacts must be
provided separately if running outside this checkout. Sub 9 completed: dev accuracy 0.7707, strict CFEVER 0.7393, public LB 0.88200.

## Submission 10: hard-contradiction training (revised)

The active `past_notebooks/NLP_HW3_NTHU_115065538_submission10.ipynb` now continues the saved
sub-8 RoBERTa/MacBERT classifiers for one epoch at 5e-6, emphasizing original train
refutes misclassified as NEI despite token-visible gold evidence. Relative weight 2×
is normalized within class to preserve total class loss mass. Retrieval stays pinned
to sub8 at dense depth 20. Factor 1.0 produces a matched continued-training control.

The hard-refutes training run completed at accuracy 0.7660 / strict CFEVER 0.7380; it did not improve on sub8. No 80% or hidden-test gain is guaranteed. The earlier
blend notebook is preserved in `backup/NLP_HW3_NTHU_115065538_submission10_blend.ipynb`;
its evaluated metrics use `submission-10-blend-*` filenames and do not describe the
new training experiment. Output of the new experiment is `submission-10.csv`.

## Submission 10b: guarded checkpoint follow-up

Preserves the completed sub10 notebook/results. Evaluates the starting checkpoint
and four training checkpoints using strict CFEVER on a fixed source-grouped
selection partition; reports an audit partition separately. The final ensemble
falls back to original sub8 probabilities and submitted evidence if no selection
gain is found. Canonical sub8 dev evidence is loaded exactly. Outputs use
`submission-10b*` (or `submission-10b-control*` for hard factor1). No real-model
training has run. Selection protection does not guarantee hidden-test improvement.

## Active submission 10: sentence preselection 200

The active `past_notebooks/NLP_HW3_NTHU_115065538_submission10.ipynb` is now an inference-only
hyperparameter experiment: `SENT_PRESELECT=200`, with sub8 dense depth20 and exact
saved models. All prior results remain intact. The completed hard-refutes notebook
is backed up at `backup/NLP_HW3_NTHU_115065538_submission10_hard_refutes_completed.ipynb`.
Submission10b is unchanged.

Run with **nlp-hw3**. New output is
`bert_student_output/submission-10-preselect200.csv`, not the old training
`submission-10.csv`. Setting the cap to100 writes `submission-10-preselect100*` as
a separate reproduction control. Completed preselection200 run: accuracy0.7750, strict CFEVER0.7417, public LB0.88600.

## Submission 11: annotation-backed contrastive training

The active notebook stays at project root. Older top-level notebooks are in
`past_notebooks/`; notebook backups are in `past_notebooks/backup/`. Run historical
notebooks with the PROJECT ROOT as the working directory so relative data/model
paths resolve. Existing CSVs, model weights and prediction caches were not moved.

Sub11 adds a same-evidence supports/refutes pair objective to sub8 replay training.
The prepared training-only dataset contains2543 pairs;100 pairs are exported to
`analysis/contrastive_training/audit_100.csv`. Official labels and identical readable
evidence are checked; this is not independent semantic verification. The notebook
also requires token-visible evidence for both claims/models. Pair-loss weight0.25
versus0.0 control; same source-grouped selection/audit split, intermediate checkpoints
and baseline fallback. No full training run or new score yet.

## Submission 11b: bridge retrieval

Separate inference-only experiment using frozen sub8 models. Extract indexed new
entity mentions from the top3 evidence sentences, resolve titles directly, and
use bge-m3 entity-plus-clause queries only as bounded fallback. Add at most2 new
pages and20 candidate sentences while preserving the original100. The unchanged
RoBERTa reranker scores against the full claim; frozen RoBERTa/MacBERT classifiers
predict the label. No training, gold-based routing or use of sub11 trained weights.

Run `NLP_HW3_NTHU_115065538_submission11b.ipynb` from project root with **nlp-hw3**.
Outputs use `submission-11b*`; `ENABLE_BRIDGE_RETRIEVAL=False` writes separate
`submission-11b-control*` artifacts. Bridge trace records anchors/entities/queries/
new pages, and diagnostics compare coverage gains/losses against sub8. Tests passed;
full inference has not run. This heuristic may add irrelevant pages; no gain promised.

Completed submission11 is archived under `past_notebooks/`; its CSV/JSON outputs are in `bert_student_output/past_submissions/`. The separate submission11b notebook remains at project root.

## Submission 12: bounded bridge evidence replacement

Keeps sub11b bridge discovery and exact frozen sub8 checkpoints, but protects the
original top1 sentence and admits at most one new bridge sentence into the final5.
The bridge must exceed the lowest-scored non-anchor original by more than0.5 in
reranker logit-difference units. Margin is predeclared, not tuned on audit.

Run root `NLP_HW3_NTHU_115065538_submission12.ipynb` with **nlp-hw3**. Output:
`bert_student_output/submission-12.csv`, plus trace/replacement reasons and comparisons
against sub8 and sub11b. Bridge-disabled control uses `submission-12-control*`.
Validation passed; full inference has not run. Prior notebooks/results are unchanged.
