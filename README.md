# NTHU NLP Homework 3 — CFEVER

Chinese fact verification with document retrieval, sentence evidence ranking, and claim classification.

The implementation is in `NLP_HW3_NTHU_115065538.ipynb`.

## Pipeline

1. Match Wikipedia titles and retrieve pages with a fine-tuned BGE-M3 dense retriever.
2. Preselect sentences with character bigrams, then rank evidence with a fine-tuned Chinese RoBERTa cross-encoder and hard-negative mining.
3. Classify claims using Chinese RoBERTa, MacBERT, and BGE-M3, with ensemble probabilities and development-set class offsets.

The latest change replaces synthetic NEI/refutes augmentation with deterministic resampling of genuine labeled examples. The classifier probability cache is disabled for retraining, and the new cache filenames preserve earlier predictions.

## Run

Use Python 3.11 and a CUDA GPU; the original environment used an RTX 3090 with 24 GB VRAM.

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook NLP_HW3_NTHU_115065538.ipynb
```

Install a PyTorch build compatible with your CUDA environment if the default package does not fit your machine. The pinned libraries record the existing environment; a fresh installation has not been tested.

Place the course-provided `train.jsonl`, `dev.jsonl`, `test.jsonl`, and `wiki_pages.jsonl` beside the notebook, then run its cells from top to bottom with this directory as the working directory. On Kaggle, the notebook searches `/kaggle/input` and writes to `/kaggle/working`.

The notebook downloads pretrained models from Hugging Face on first use. Local outputs are written to `bert_student_output/`, including `submission.csv`. Datasets, model weights, generated outputs, and notebook backups are excluded from Git.

## Evaluation status

Before the resampling change, the notebook recorded development accuracy **0.7700** and strict CFEVER score **0.7370**. The local submission history records a public leaderboard score of **0.88100** for submission 2.

These are historical results. The resampling change has passed syntax and data-balancing checks but has **not** been trained or evaluated. Update the notebook report after rerunning; no score improvement is claimed.

## AI assistance

The notebook records earlier assistance from Claude (Anthropic). Codex (OpenAI) assisted with review, the genuine-example resampling change, cache separation, and repository preparation. Review the notebook's usage statement when preparing the final course submission.
