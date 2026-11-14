# NTHU NLP Homework 3 — CFEVER

## The task in one paragraph

Each example is a Chinese sentence (a **claim**), for example 「日本海次要的海盆爲日本海盆。」.
The system must answer one of three labels:

| Label | Meaning |
|---|---|
| **supports** | Wikipedia shows the claim is true |
| **refutes** | Wikipedia shows the claim is false |
| **NOT ENOUGH INFO** (NEI) | Wikipedia does not say either way |

For supports and refutes it must also list **up to 5 Wikipedia sentences** as proof (the *evidence*).

**How it is scored ("strict" score).** A claim counts as correct only if

1. the label is right, **and**
2. for supports/refutes, the 5 listed sentences contain **all** the sentences needed to prove it
   (some claims need two or more sentences, sometimes from different pages).

NEI claims only need the right label.

## Current best: submission 24e

| Measure | Score |
|---|---|
| Public leaderboard (Kaggle) | **0.90200** |
| Dev, strict score | **0.7803** (2341 of 3000 claims fully correct) |
| Dev, label only | 0.8053 |
| Dev, evidence complete (claims that need proof) | 0.9225 |

- Notebook: `past_notebooks/submission24/NLP_HW3_NTHU_115065538_submission24e.ipynb`
- Submitted file: `bert_student_output/past_submissions/submission-24e/submission-24e.csv`

**Why the public score is higher than dev.** About half of the test claims (ids ≥ 32000) are made
from templates and are almost always answered correctly. So public ≈ 0.5 + 0.5 × (score on the real
claims). The dev set has only real claims.

---

## The whole system at a glance

```text
 claim
   │
   ▼
 Step 1  FIND PAGES        title match (≤30 pages) + meaning search (20 pages)
   │
   ▼
 Step 2  FIND SENTENCES    quick filter (100 sentences)
   │                       → first pass: 3 scoring models + hyperlink hop → keep top 3
   │                       → second pass: "what else is needed?" → add 2 more
   ▼                       = 5 evidence sentences
 Step 3  DECIDE LABEL      14 models read claim + 5 sentences → average their votes
   │
   ▼
 label + 5 sentences  (NEI → no sentences)
```

Think of it as a student answering an open-book question: first find the right pages,
then the right lines, then decide. Each step is explained below.

---

## Step 1 — Find the pages

Chinese Wikipedia has about 1.19 million pages. We keep a short list of candidates:

1. **Title match.** If the name of a Wikipedia page appears in the claim (e.g. 「日本海」), that page is
   a candidate. Up to 30 pages.
2. **Meaning search.** A search model (`BAAI/bge-m3`) turns the claim and every page into a list of
   numbers (a *vector*) so that texts with similar meaning get similar vectors. We take the 20 pages
   closest to the claim. This finds pages even when no title word appears in the claim.
   The model was fine-tuned on the training claims: it learned to put each claim close to its correct
   pages and away from similar-looking wrong pages ("hard negatives").

## Step 2 — Find the sentences (the evidence)

1. **Quick filter.** From the candidate pages, keep the 100 sentences that share the most
   two-character pieces with the claim. This is fast and removes obviously unrelated sentences.

2. **First pass — three models score each sentence.** Each model reads (claim, sentence) together and
   outputs a score for "is this sentence useful proof?":

   | Model | Type |
   |---|---|
   | `hfl/chinese-roberta-wwm-ext-large` | BERT-style, fine-tuned for this |
   | `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese` | BERT-style, fine-tuned (reads simplified Chinese) |
   | `Qwen/Qwen3-Reranker-0.6B` + LoRA | small LLM made for ranking, fine-tuned |

   Each model's scores are put on the same scale (subtract the average, divide by the spread), then
   added. **Hyperlink hop:** pages linked from the best sentences are searched too, because the second
   half of a proof is often on a linked page.

3. **Second pass — "given what we found, what else is needed?"** The best first-pass sentence is
   shown to the LLM reranker together with the claim, and it re-scores the remaining candidates.
   This finds sentences that are only useful *together with* the first one (for example, the claim
   mentions a person and a city, and each fact is on a different page).

4. **Final 5 sentences** = the top 3 from the first pass + 2 more chosen by
   (first-pass score ÷ 3 + second-pass score).

**What the second pass bought:** evidence complete 0.9030 → **0.9225**; claims needing several pages
119 → 142 of 244 complete; +18 strict claims on dev.

## Step 3 — Decide the label (a team vote of 14 models)

Each model reads the claim and the 5 sentences and outputs three probabilities
(supports / refutes / NEI). The final answer is the **simple average of the 14 models**; the label with
the highest average wins. Averaging helps because different models make different mistakes, so the
mistakes partly cancel out.

### The 14 voters, in 6 teams

| Team | Models | Seed | What makes this team different |
|---|---|---|---|
| **a** | 4 BERT-style classifiers: `hfl/chinese-roberta-wwm-ext-large`, `hfl/chinese-macbert-large`, `IDEA-CCNL/Erlangshen-Roberta-330M-NLI`, `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese` | 2026 | Read the claim and evidence directly and output 3 classes; retrained in submission 20f and run on the final Step 2 evidence |
| **L** | 2 small LLMs: `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3-0.6B` | 2030 | Answer a multiple-choice question with one letter (A / B / C) |
| **M** | The same 2 LLMs, trained again | 2033 | Extra fake refutes made by swapping an entity for a linked one of the same kind |
| **H** | The same 2 LLMs, trained again | 2030 | A small trainable 3-way output layer instead of reading the letters; extra fake NEI with half of the proof removed |
| **P** | The same 2 LLMs, trained like H | 2034 | Only the random seed differs: a cheap way to get one more independent voter |
| **W** | The same 2 LLMs, trained like H | 2030 | First a **reading warm-up** on Chinese NLI (see below), then the usual training |

### How the LLMs are asked

Each LLM sees this prompt (Qwen chat format, "thinking" turned off):

```text
請根據證據判斷敘述。
證據：<page title>：<sentence> <sentence> … <page title>：<sentence> …
敘述：<claim>
選項：A 證據支持敘述　B 證據反駁敘述　C 證據不足以判斷
只回答一個字母。
```

- Teams L and M read the model's scores for the letters **A**, **B**, **C** at the answer position.
- Teams H, P and W add a small new output layer with 3 outputs, started from the A/B/C letter weights
  and trained together with the rest.

### Team W's reading warm-up (NLI)

**NLI** (natural language inference) asks: does sentence A **entail** sentence B, **contradict** it, or neither?
That is the core skill of reading evidence. Before its usual CFEVER training, team W first trains for one pass
on **OCNLI** (Hu et al., 2020), a set of hand-written Chinese NLI pairs downloaded in the notebook code,
using the same prompt: sentence A as 證據, sentence B as 敘述, entailment → A, contradiction → B.

Only the **entailment and contradiction** pairs are used. With the "neutral" pairs included too (sub 24),
the models started calling more false claims "not enough info"; without them (sub 24e), team W became the
first new team to beat team H on its own (2305 vs 2302 dev strict).

### LoRA: training a big model cheaply

Instead of changing all ~0.8B numbers inside the LLM, **LoRA** freezes the original model and trains
small add-on matrices next to each layer (about 1–2% of the size). It is faster, uses less memory, and
lets us keep many trained versions (one small file each). Every model in the system has
**fewer than 1B parameters** (course rule).

---

## Training data

The training set has 24,012 claims. Before training, each claim is paired with a context:

- **supports / refutes:** the gold proof sentences first, then the best other sentences from Step 2
  (5 sentences in total).
- **NEI:** the top 5 sentences from Step 2 (there is no gold proof).

**Balancing with fake examples.** The real training data is unbalanced (11,085 supports,
7,113 refutes, 5,814 NEI usable examples). Fake examples are added until every label has
**11,085** examples:

| Fake example | How it is made | Example | Count |
|---|---|---|---|
| NEI | Take a real claim and **hide its proof**: use only non-proof sentences | — | 5,271 (teams a, L, M) |
| NEI, half proof (H, P) | For a claim that needs two pages, **drop one page** of the proof | — | 1,523 + 3,748 hidden-proof |
| refutes | Take a supports claim and **change a number** | 1989年 → 1995年 | 3,365 |
| refutes | Flip a word to its **opposite** | 增加 → 減少 | 607 |

Team M also adds refutes made by replacing an entity with a different linked entity of the same kind.

## Settings

| | BERT-style classifiers (team a) | LLMs with LoRA (teams L, M, H, P, W) |
|---|---|---|
| Epochs | 2 | 2 |
| Batch size | 4 × 4 accumulation = 16 | 4 × 4 accumulation = 16 |
| Learning rate | 2e-5 (DeBERTa 1e-5) | 2e-4 |
| Input length | 512 tokens | evidence ≤ 512 tokens, claim ≤ 128 tokens |
| LoRA | — | rank 16, alpha 32, dropout 0.05, all linear layers |
| Warm-up | — | team W only: 1 pass over OCNLI entailment/contradiction pairs |

---

## A worked example (dev claim #14)

**Claim:** 日本海次要的海盆爲日本海盆。 ("The *secondary* basin of the Sea of Japan is the Japan Basin.")
**Correct answer:** refutes, proof = 日本海 sentence 1.

**Steps 1–2** find these 5 sentences (the proof is first):

1. 日本海 (1): 位於日本海的北部和西北部有日本海盆，是**最主要的海盆**…
2. 海盆 (1): 以下所稱的海盆，皆指地質學上的海盆。
3. 日本海 (0): 日本海，古稱鯨海…是西北太平洋最大的邊緣海…
4. 海盆 (0): 海盆在海洋學上可以指被海水覆蓋的所有地方…
5. 日本海 (9): 而自從東亞經濟發展起飛，日本海的重要性就日益顯著。

The models read these grouped by page, in Wikipedia order inside each page:
「日本海：(0) (1) (9) 海盆：(0) (1)」.

**Step 3** — each team's average probability:

| Team | supports | refutes | NEI |
|---|---|---|---|
| a | 0.007 | **0.989** | 0.004 |
| L | 0.013 | **0.977** | 0.009 |
| M | 0.234 | **0.733** | 0.033 |
| H | 0.018 | **0.976** | 0.006 |
| P | 0.020 | **0.968** | 0.013 |
| W | 0.010 | **0.983** | 0.007 |
| **Average of all 14** | 0.044 | **0.945** | 0.011 |

The evidence says the Japan Basin is the **main** basin, so the claim ("secondary") is refuted.
Team M is less sure (0.73), but the vote is clear. Output: `refutes` with the 5 sentences →
strict-correct, because the proof sentence is among them.

---

## How we got here (dev strict, out of 3000)

| Version | Change | Dev strict | Public |
|---|---|---|---|
| 17b | 8 BERT-style classifiers, first evidence pipeline | 2277 | 0.888 |
| 20 | + 2 small LLMs (team L) | 2296 | 0.891 |
| 20c | + second-pass evidence search ("what else is needed?") | 2314 | 0.891 |
| 20e | + LLM teams on the new evidence, half-proof NEI examples | 2330 | 0.895 |
| 22 | BERT-style team retrained on the new evidence, trainable output layer (H), extra seed (P) | 2337 | 0.901 |
| **24e** | + team W with the NLI reading warm-up | **2341** | **0.902** |

The full history, including the many ideas that did **not** help, is in `EXPERIMENT_LOG.md`.
All public scores are in `bert_student_output/past_submissions/record`.

**How we decide what to submit.** Before seeing a new run's result, we fix its rule: it is uploaded
only if its dev strict score beats the current best by at least 15 claims
(`bert_student_output/current_best.json`). This avoids picking a version that only looks better by luck.
A run below that bar can still be uploaded as a probe; it becomes the final pick only if **both** dev and
public agree it is better (as 22 over 20e, and 24e over 22).

---

## Run

Python 3.11 with a CUDA GPU (an RTX 3090, 24 GB, was used). From the project root:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt ipykernel
python -m jupyter notebook past_notebooks/submission24/NLP_HW3_NTHU_115065538_submission24e.ipynb
```

- Run the notebook with the **project root as the working directory**.
- Put the course files (`train.jsonl`, `dev.jsonl`, `test.jsonl`, `wiki_pages.jsonl`,
  `sample_submission.csv`) in the project root.
- Models are downloaded from Hugging Face on first use.

The notebook re-uses saved results from earlier steps in `bert_student_output/` (evidence lists,
model predictions, LoRA adapters). Each saved file is named after a **fingerprint** of everything that
produced it (data, settings, model), so a changed setting never re-uses an old file. The notebook
checks that it reproduces the earlier results exactly, then writes `submission-24e.csv`.
The notebooks that built each piece are in `past_notebooks/`.

## Files

```text
train.jsonl dev.jsonl test.jsonl wiki_pages.jsonl   course data (not in git)
README.md                    this file: the current best method
EXPERIMENT_LOG.md            every experiment: what changed, scores, what helped and what did not
past_notebooks/              all finished notebooks, grouped by submission number
analysis/notebook_builders/  scripts that generate the notebooks
bert_student_output/
  models/                    search model, rerankers, classifiers, LoRA adapters
  cache/                     saved scores and predictions
  past_submissions/          one folder per submission; record = all public scores
  current_best.json          the run new experiments must beat
```

## AI assistance

Claude (Anthropic, via Claude Code) helped write and revise the pipeline code, analyse the
submissions, set up the environment, and write the reports and `EXPERIMENT_LOG.md`. Codex (OpenAI)
helped review the code and prepare the submission 4 report. Code cells written or changed with AI
help are marked at the top. See each notebook's Generative AI Usage Statement.
