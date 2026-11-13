# NTHU NLP Homework 3 — CFEVER

The task: for each Chinese claim, decide whether Wikipedia **supports** it, **refutes** it, or gives
**not enough info** (NEI), and list the Wikipedia sentences that prove the answer.

A claim only counts as correct ("strict" score) when the label is right **and** the listed sentences
include all the proof needed. NEI claims need no sentences.

## Current best: submission 22

| | Score |
|---|---|
| Public leaderboard | **0.90100** |
| Dev, strict | **0.7790** (2337 of 3000 claims) |
| Dev, label accuracy | 0.8037 |

Notebook: `past_notebooks/submission22/NLP_HW3_NTHU_115065538_submission22.ipynb`
Submission file: `bert_student_output/past_submissions/submission-22/submission-22.csv`

Why the public score is higher than dev: about half the test claims (ids ≥ 32000) are made from
templates and are easy, so public ≈ 0.5 + 0.5 × (score on the real claims).

## How it works, in three steps

Think of it as a student answering an open-book question: first find the right pages, then find
the right lines, then decide.

### Step 1 — Find the pages

- **Title match:** if a Wikipedia page title appears in the claim, take that page (up to 30 pages).
- **Meaning match:** a search model (`BAAI/bge-m3`, fine-tuned on the training claims) turns the
  claim and every page into vectors and takes the 20 closest pages, even when no title word appears.

### Step 2 — Find the sentences (the evidence)

1. **Quick filter:** keep the 100 sentences that share the most character pairs with the claim.
2. **First pass — three judges score every sentence:** two Chinese BERT-style models
   (`hfl/chinese-roberta-wwm-ext-large`, `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese`) and one small LLM
   reranker (`Qwen/Qwen3-Reranker-0.6B`, LoRA-tuned). Their scores are added together.
   Pages linked from the best sentences are also searched (the "hyperlink hop").
3. **Second pass — "given what we found, what else is needed?":** the best sentence from the first
   pass is shown to the LLM reranker together with the claim, and it picks the sentences that
   complete the proof (helps claims that need two sentences, often from two pages).
4. **Final evidence = top 3 from the first pass + 2 from the second pass.**

On dev, the full proof is in these 5 sentences for 92.25% of the claims that need proof.

### Step 3 — Decide the label (a team vote)

Twelve models each read the claim plus the 5 sentences and give a probability for
supports / refutes / NEI. The final answer is the **average** of the twelve. Averaging works because
the models make different mistakes, so the mistakes partly cancel.

| Team | Models | What makes it different |
|---|---|---|
| a | 4 BERT-style classifiers: RoBERTa-large, MacBERT-large, Erlangshen-RoBERTa-330M-NLI, Erlangshen-DeBERTa-710M | Trained on contexts from the final evidence pipeline |
| L | 2 small LLMs: `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3-0.6B` | Answers "A / B / C" to a multiple-choice question |
| M | The same 2 LLMs, new training run | Extra fake "refutes" examples made by swapping an entity |
| H | The same 2 LLMs, new training run | A small trainable 3-way output layer instead of reading the letters |
| P | The same 2 LLMs, like H | Only the random seed differs (a cheap way to get another independent voter) |

The LLMs are fine-tuned with **LoRA**: the original model is frozen and only small add-on matrices
are trained. Every model has fewer than 1B parameters (course rule).

**Training data.** The training set has more "supports" claims than the other two labels, so fake
examples fill the gaps until all three labels have 11,085 examples each:

- **Fake NEI:** take a real claim and hide its proof sentences (for H and P: sometimes hide only one
  of the two pages it needs, so the model learns that half a proof is not enough).
- **Fake refutes:** take a "supports" claim and change a number in it (e.g. 1989 → 1995) or flip a
  word to its opposite (e.g. 增加 → 減少).

## Run

Python 3.11 with a CUDA GPU (24 GB was used). From the project root:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt ipykernel
python -m jupyter notebook past_notebooks/submission22/NLP_HW3_NTHU_115065538_submission22.ipynb
```

Run the notebook with the **project root as the working directory**. Put the course files
(`train.jsonl`, `dev.jsonl`, `test.jsonl`, `wiki_pages.jsonl`, `sample_submission.csv`) in the root.

The notebook re-uses saved results from earlier steps in `bert_student_output/`
(evidence lists, model predictions, LoRA adapters). Each saved file is named after a fingerprint of
everything that produced it, so a changed setting never re-uses a stale file. The notebook checks
that it reproduces the earlier results exactly, then writes `submission-22.csv`.
The notebooks that built each piece are in `past_notebooks/` (see `EXPERIMENT_LOG.md`).

## Files

```text
train.jsonl dev.jsonl test.jsonl wiki_pages.jsonl   course data (not in git)
README.md                  this file: the current best method only
EXPERIMENT_LOG.md          every experiment, what changed, scores, what helped and what did not
past_notebooks/            all finished notebooks, grouped by submission number
analysis/notebook_builders/  scripts that generate the notebooks
bert_student_output/
  models/                  retriever, rerankers, classifiers, LoRA adapters
  cache/                   saved scores and predictions
  past_submissions/        one folder per submission; record = all public scores
  current_best.json        the run new experiments must beat (dev strict + 15 to upload)
```

## AI assistance

Claude (Anthropic, via Claude Code) helped write and revise the pipeline code, analyse the
submissions, set up the environment, and write the reports and `EXPERIMENT_LOG.md`. Codex (OpenAI)
helped review the code and prepare the submission 4 report. Code cells written or changed with AI
help are marked at the top. See each notebook's Generative AI Usage Statement.
