# NTHU NLP Homework 3 — CFEVER

Chinese fact verification with document retrieval, sentence evidence ranking, and claim classification.

## Repository layout

```text
train.jsonl dev.jsonl test.jsonl           course data (not in git)
wiki_pages.jsonl sample_submission.csv
README.md EXPERIMENT_LOG.md requirements.txt
NLP_HW3_NTHU_115065538_submission2*.ipynb  current notebooks: 20f, 21 (running), 21b (queued; 21c built by the queue)
docs/                                      course handout (PDF)
past_notebooks/                            finished notebooks, grouped by phase
  submission04-09/ submission10-12/        subs 4–9; subs 10, 10b, 11, 11b, 12, 12_blend
  submission13-14/ submission15-16/        subs 13–14; subs 15, 16, 16b
  submission17/                            subs 17 (not uploaded), 17b (final pick before sub 20)
  submission18/                            subs 18 (not uploaded), 18b
  submission19/                            subs 19, 19b, 19c (not uploaded), 19d
  submission20_crossfit/                   first sub-20 design (train + dev cross-fitting), stopped
  backup/ llm_diagnostics/                 drafts (incl. sub 2); LLM diagnostic notebooks
analysis/                                  review scripts and reports; notebook_builders/ generated subs 13–20e
bert_student_output/                       models/, cache/ and past_submissions/ (see "Run" below)
  past_submissions/submission-N/           one folder per submission 1–19d (10b, 11b, 16b, 17b, 18, 18b, 19b–19d separate);
                                           record = public scores
bert-base-chinese/                         tokenizer files used by the earliest notebooks
nlp-hw3/                                   local Python environment (not in git)
```

## Notebooks

The submission 20 notebooks are in the project root; finished earlier notebooks are in `past_notebooks/`. Run every notebook
with the project root as the working directory, wherever the file is (they read `train.jsonl`, `wiki_pages.jsonl` and `bert_student_output/` by relative path).

| File | Status |
|---|---|
| `past_notebooks/submission20/NLP_HW3_NTHU_115065538_submission20.ipynb` | Completed. 17b's eight encoders + two LoRA mini LLM classifiers under 1B (`Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3-0.6B`; A/B/C answer-letter logits), ten members averaged. Strict dev 0.7653 (2296), +19 over 17b; passed its rule (≥ 2292) → uploaded. Public LB 0.89100. |
| `past_notebooks/submission20/NLP_HW3_NTHU_115065538_submission20b.ipynb` | Completed. LoRA-tuned `Qwen/Qwen3-Reranker-0.6B` added as a third evidence reranker. Evidence Recall@5 0.9030 → 0.9075 (+0.0045, gate +0.005); strict dev 2284 with 17b labels. Failed its rules → fell back to 16b evidence; CSV identical to 17b; not uploaded. |
| `past_notebooks/submission20/NLP_HW3_NTHU_115065538_submission20c.ipynb` | Run; adopted, dev strict 2314; public 0.89100. Second-pass conditional reranker (claim + first-pass top sentence → slots 4–5), new LoRA adapter on Qwen3-Reranker-0.6B (saved); labels from sub 20. Must beat the same slot layout without the second pass; upload if strict ≥ 2311. |
| `past_notebooks/submission20/NLP_HW3_NTHU_115065538_submission20d.ipynb` | Run, not uploaded (strict 2300 < 2311). New "entity swap" refutes augmentation (hyperlinked entity of the same kind) + two more LoRA mini LLMs (new seed); sub 20's ten members + two = twelve. Resumable checkpoints. Upload if strict ≥ 2311. |
| `past_notebooks/submission20/NLP_HW3_NTHU_115065538_submission20e.ipynb` | Completed. **Current final pick.** 20d's M adapters re-run on 20c's evidence + new group N (partial-evidence NEI); A+B+L+M+N, fourteen members, 20c's evidence. Strict dev 0.7767 (2330); public LB **0.89500** (best). |
| `NLP_HW3_NTHU_115065538_submission20f.ipynb` | Running. Four encoders retrained so they read 20c's evidence; new A + L + M + N. |
| `NLP_HW3_NTHU_115065538_submission21.ipynb` | Running. Pairwise (RankNet) first-pass LLM reranker; 20e's labels. |
| `NLP_HW3_NTHU_115065538_submission21b.ipynb` | Queued. N + R-Drop. (21c, N + trainable head, is built and smoke-tested by the queue.) |
| `past_notebooks/submission20_crossfit/NLP_HW3_NTHU_115065538_submission20_crossfit.ipynb` | Stopped, not finished. First sub-20 design: train + dev 5-fold cross-fitting of the encoders; replaced by the LLM classifiers. |
| `past_notebooks/submission19/NLP_HW3_NTHU_115065538_submission19d.ipynb` | Completed (formerly sub 20; executed by Claude at the user's request). BEVERS-style aggregation (DeHaven & Scott 2023): XGBoost on dev over 39 features (six groups' concatenated-input probabilities, 17b's 8 models on each evidence sentence alone, retrieval scores, page count); strict-aligned weights; dev scored out-of-fold. Out-of-fold strict dev 0.7617 (2285), 69 fixed / 61 broken vs 17b; failed its rule (≥ 2292) but was uploaded for reference: public LB 0.88200. |
| `past_notebooks/submission19/NLP_HW3_NTHU_115065538_submission19b.ipynb` | Completed (executed by Claude at the user's request). Sub 16b candidates re-ordered by a conditional re-ranker (claim + top sentence → next sentence; mu = 1 chosen on 2,000 held-out training claims). Evidence Recall@5 0.9030 → 0.9075; strict dev 0.7603 (2281), all from evidence. Fails its rule (≥ 2292) → not uploaded. |
| `past_notebooks/submission19/NLP_HW3_NTHU_115065538_submission19c.ipynb` | Completed (executed by Claude at the user's request). A new classifier group (O) like sub 18's C but with 3,000 on-topic omission NEI examples, after Atanasova et al. (TACL 2022); A + B + O. Strict dev 0.7583 (2275); O alone 2272. Fails its rule (≥ 2292) → not uploaded. |
| `past_notebooks/submission19/NLP_HW3_NTHU_115065538_submission19.ipynb` | Completed. A new classifier group (G, seed 2028) whose synthetic refutes are implicit contradictions written by `Qwen/Qwen2.5-7B-Instruct` (training data only). Strict dev 0.7583 (2275), 34 fixed / 36 broken vs 17b; refutes recall up, NEI recall down. Fails its rule (≥ 2292) → not uploaded. |
| `past_notebooks/submission17/NLP_HW3_NTHU_115065538_submission17.ipynb` | Completed. Sub 16b evidence; four classifiers retrained on hop contexts (deterministic gold order). Strict dev 0.7503 (2251), below 16b and 17b; fails its rule (≥ 0.7640, 2292) → not uploaded. |
| `past_notebooks/submission17/NLP_HW3_NTHU_115065538_submission17b.ipynb` | Completed. Sub 16b evidence; 8-model seed ensemble (sub-15 classifiers + the `sub15r` copies). Strict dev 0.7590 (best); passed its rule (≥ 2276) → uploaded. Public LB 0.88800 (same as 16b). Final pick until sub 20. |
| `past_notebooks/submission18/NLP_HW3_NTHU_115065538_submission18.ipynb` | Completed. 17b + a third group trained with the sub-15 recipe and only a new seed (2027). Strict dev 0.7590 (2277), identical to 17b (22 fixed / 22 broken); fails its rule (≥ 2292) → not uploaded. |
| `past_notebooks/submission18/NLP_HW3_NTHU_115065538_submission18b.ipynb` | Completed. 17b + a third group whose RoBERTa-L, MacBERT-L and DeBERTa-710M were first warmed up on OCNLI (downloaded in code from github.com/CLUEbenchmark/OCNLI). Strict dev 0.7610 (2283), +6 over 17b; failed its rule (≥ 2292) but was uploaded for reference: public LB 0.88200. |
| `past_notebooks/submission15-16/NLP_HW3_NTHU_115065538_submission16b.ipynb` | Completed. Sub 15 + hyperlink second hop for evidence slot 5. Strict dev 0.7557; public LB 0.88800. |
| `past_notebooks/submission15-16/NLP_HW3_NTHU_115065538_submission15.ipynb` | Completed. Classifiers retrained on sub-14 reranker contexts. Strict dev 0.7530; public LB 0.89000 (ties best). |
| `past_notebooks/submission15-16/NLP_HW3_NTHU_115065538_submission16.ipynb` | Completed, not uploaded. Sub 15 + `microsoft/mdeberta-v3-base`. Strict dev 0.7527, below its 0.7580 rule. |
| `past_notebooks/submission13-14/NLP_HW3_NTHU_115065538_submission14.ipynb` | Completed. DeBERTa-710M reranker averaged with RoBERTa. Strict dev 0.7490; public LB 0.88700. |
| `past_notebooks/submission13-14/NLP_HW3_NTHU_115065538_submission13.ipynb` | Completed. Adds Erlangshen-DeBERTa-v2-710M classifier (t2s input). Strict dev 0.7450; public LB 0.88700. |
| `past_notebooks/submission10-12/NLP_HW3_NTHU_115065538_submission12_blend.ipynb` | Completed. Fixed sub6/sub8 blend; strict dev 0.7407. |
| `past_notebooks/llm_diagnostics/` | LLM baseline / LoRA notebooks. Diagnostic only; not submittable. |
| `past_notebooks/submission10-12/NLP_HW3_NTHU_115065538_submission12.ipynb` | Completed. Strict dev CFEVER 0.7393; slightly below 11b, improved evidence coverage. |
| `past_notebooks/submission10-12/NLP_HW3_NTHU_115065538_submission11b.ipynb` | Completed. Public LB 0.88100; strict dev CFEVER 0.7407. |
| `past_notebooks/submission10-12/NLP_HW3_NTHU_115065538_submission11.ipynb` | Completed. Contrastive continuation found no selection gain; exported CSV duplicates sub8. |
| `past_notebooks/submission10-12/NLP_HW3_NTHU_115065538_submission10b.ipynb` | Completed. Both models selected step0; fallback CSV is identical to sub8. |
| `past_notebooks/submission10-12/NLP_HW3_NTHU_115065538_submission10.ipynb` | Completed preselection200 experiment. Dev strict CFEVER 0.7417; public LB 0.88600. |
| `past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission9.ipynb` | Run. Public LB 0.88200; frozen sub-8 checkpoints, dense depth 40. |
| `past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission8.ipynb` | Run. Dev accuracy 0.7700, strict CFEVER 0.7383; public LB 0.88800. Multi-page weight 2×. |
| `past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission7.ipynb` | Run. Public LB 0.87400. Synthetic evidence-removal NEI loss weight 0.25. |
| `past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission6.ipynb` | Run. Public LB 0.88300. |
| `past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission5.ipynb` | Run. Best dev result so far; its report cell describes this run. Public LB 0.88100. |
| `past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission4.ipynb` | Earlier snapshot. Public LB 0.89000. |

`EXPERIMENT_LOG.md` records what changed in each submission, the scores, and which changes helped.
Public leaderboard scores are also listed in `bert_student_output/past_submissions/record`.

## Pipeline (current best: submission 20)

1. **Document retrieval:** match Wikipedia titles in the claim (30 pages) and retrieve pages with a
   fine-tuned `BAAI/bge-m3` dense retriever (20 pages). Merge both lists, then re-rank pages by their
   best sentence score.
2. **Evidence retrieval:** preselect 100 sentences with character bigrams, then score them with two
   cross-encoders and add their scores (each standardised with dev mean/std): fine-tuned
   `hfl/chinese-roberta-wwm-ext-large` and `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese`
   (input converted to simplified Chinese with OpenCC). Top 5 sentences are the evidence.
   Hyperlink second hop (sub 16b): pages linked from the top-3 sentences are searched, and their best
   sentence replaces slot 5 if it scores higher.
3. **Classification:** equal average of ten members. Eight are encoders: four classifier types, each trained twice with different seeds (sub 17b): `hfl/chinese-roberta-wwm-ext-large`,
   `hfl/chinese-macbert-large`, `IDEA-CCNL/Erlangshen-Roberta-330M-NLI` (NLI head reused, evidence-first
   input) and `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese` (simplified input, loaded in fp32).
   Training data: gold-evidence-first contexts plus synthetic NEI (evidence removed) and refutes
   (number/antonym/negation edits), three classes balanced at 11,085 each; contexts come from the same
   averaged reranker used at test time (sub 15 weights; sub 16b re-runs them only on claims whose
   evidence the hop changed). No class offsets. The second copy of each (`sub15r`) uses the same recipe;
   only the training randomness differs.
   The other two (sub 20) are decoder LLMs under 1B, `Qwen/Qwen3.5-0.8B` (752M text model) and `Qwen/Qwen3-0.6B`,
   fine-tuned with LoRA (rank 16, all linear layers) on the same training data. The prompt (Qwen chat format, thinking off)
   gives the evidence and claim and asks for one letter; the logits of `A`/`B`/`C` at the answer position are the class scores.

Every model is under 1B parameters. The course rule (set 2026-11-12) allows LLMs only under 1B, and PEFT methods are allowed.

## Run

Use Python 3.11 and a CUDA GPU; the runs so far used an RTX 3090 with 24 GB VRAM.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt ipykernel
python -m jupyter notebook NLP_HW3_NTHU_115065538_submission20.ipynb
```

`requirements.txt` includes `peft` (LoRA, sub 20+) and `flash-linear-attention` (Qwen3.5 kernels; `causal_conv1d` is optional and needs `nvcc`), plus `opencc` (DeBERTa models, sub 13+) and `protobuf` (mDeBERTa tokenizer, sub 16).

### Local workspace environment

The environment for this checkout is `nlp-hw3` (Python 3.11):

```bash
cd /workspace/S115065538/nthu-nlp-hw3-cfever
source nlp-hw3/bin/activate
python -m jupyter notebook NLP_HW3_NTHU_115065538_submission20.ipynb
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
classifiers where nothing changed. Datasets (`*.jsonl`), `*.safetensors` weights and page embeddings are
excluded from Git; submission CSVs, diagnostics and prediction caches are tracked.

Layout of `bert_student_output/` (submissions 15–20e):

```text
models/retriever/      dense_finetuned/, page_embeddings_bge_m3_finetuned.pt
models/rerankers/      rerank_round1_* (RoBERTa a57270abb0a7 from sub 6, DeBERTa 23dd55c67189 from sub 14)
models/classifiers/    cls_model_sub15_* = uploaded sub-15 classifiers;
                       cls_model_sub15r_* = the copies the sub-16 run retrained (used by 17b);
                       cls_model_sub17_* = sub 17 (hop-context training, not uploaded; read by nothing);
                       cls_model_sub18_* / sub18b_* / sub19_* = sub 18 / 18b / 19; nli_warm_* = 18b OCNLI warm-up;
                       sub20d_*_lora_* / sub20e_*_lora_* = sub 20d / 20e LoRA adapters (*_ckpt_* = resumable checkpoints while training)
models/sub20c_conditional_lora_*   sub 20c second-pass reranker LoRA adapter
cache/rerank_scores/   reranker score caches (sub 14 dev/test, sub 15 train, sub 16b hop, sub 17 train hop, sub 20b LLM reranker, sub 20c second pass)
cache/cls_probs/       classifier probability caches (sub20llm_* = sub 20's LLMs, sub20d_* / sub20e_* = sub 20d's / 20e's)
data/                  external data and generated data (OCNLI from sub 18b; llm_refutes_*.jsonl from sub 19)
past_submissions/      submission-N/ per submission (CSV, variants, evidence, diagnostics); record = public scores
submission-*.csv …     a new run writes its CSV, evidence and diagnostics here; move them to past_submissions/
```

Cache keys still hash the reranker/classifier paths as they were before this layout, so caches made
earlier are reused (`analysis/notebook_builders/relayout_outputs.py` applied the change).
Checkpoints and caches of submissions 1–14 and 16, and the LLM diagnostic outputs, were deleted on
2026-11-10; the notebooks in `past_notebooks/` before sub 15 use the old flat layout and would retrain if rerun.

## Results

| Submission | Dev accuracy | Dev strict CFEVER | Evidence R@5 | Public LB |
|---|---:|---:|---:|---:|
| 4 | 0.7657 | 0.7317 | 0.8900 | 0.89000 |
| 5 | 0.7777 | 0.7427 | 0.8860 | 0.88100 |
| 6 | 0.7767 | 0.7450 | 0.8850 | 0.88300 |
| 7 | 0.7750 | 0.7430 | 0.8870 | 0.87400 |
| 8 | 0.7700 | 0.7383 | 0.8875 | 0.88800 |
| 9 | 0.7707 | 0.7393 | 0.8875 | 0.88200 |
| 10 (training) | 0.7660 | 0.7380 | 0.8875 | pending |
| 10 (preselect200) | 0.7750 | 0.7417 | 0.8865 | 0.88600 |
| 12 (qualified titles) | — | 0.7450 | 0.8850 | 0.88200 |
| 13 (+ DeBERTa classifier) | 0.7760 | 0.7450 | 0.8850 | 0.88700 |
| 14 (+ DeBERTa reranker) | 0.7807 | 0.7490 | 0.8955 | 0.88700 |
| 15 (retrained on sub-14 contexts) | 0.7850 | 0.7530 | 0.8955 | 0.89000 |
| 16 (+ mDeBERTa, not uploaded) | 0.7863 | 0.7527 | 0.8955 | — |
| 16b (+ hyperlink hop) | 0.7850 | 0.7557 | 0.9030 | 0.88800 |
| 17 (retrained on hop contexts, not uploaded) | 0.7803 | 0.7503 | 0.9030 | — |
| 17b (8-model seed ensemble) | 0.7873 | 0.7590 | 0.9030 | 0.88800 |
| 18 (+ third seed group, 12 models, not uploaded) | 0.7870 | 0.7590 | 0.9030 | — |
| 18b (+ OCNLI-warmed group, 12 models, below its rule) | 0.7883 | 0.7610 | 0.9030 | 0.88200 |
| 19 (+ LLM-refutes group, 12 models, not uploaded) | 0.7877 | 0.7583 | 0.9030 | — |
| 19b (conditional encoder reranker, not uploaded) | — | 0.7603 | 0.9075 | — |
| 19c (+ omission-NEI group, not uploaded) | — | 0.7583 | 0.9030 | — |
| 19d (XGBoost aggregation, out-of-fold dev) | — | 0.7617 | 0.9030 | 0.88200 |
| 20 (+ two LoRA mini LLMs, 10 members) | 0.7933 | 0.7653 | 0.9030 | 0.89100 |
| 20b (+ LLM evidence reranker, not adopted; 17b labels) | 0.7873 | 0.7613 | 0.9075 | — |
| 20c (conditional LLM reranker, sub 20 labels) | 0.7933 | 0.7713 | **0.9225** | 0.89100 |
| 20d (+ entity-swap group, 12 members, not uploaded) | 0.7967 | 0.7667 | 0.9030 | — |
| **20e (+ M on 20c evidence + partial-evidence-NEI group, 14 members; final pick)** | **0.8000** | **0.7767** | **0.9225** | **0.89500** |
| 20f (4 encoders retrained on 20c evidence) | | | | running |
| 21 (pairwise first-pass reranker, 20e labels) | | | | running |
| 21b (N + R-Drop) | | | | queued |
| 21c (N + trainable head) | | | | queued |

The public leaderboard uses only about 17% of the test set (about 1,000 claims), so differences of
about ±0.01 are within noise. Final submissions are chosen by dev score.
About half the test set (ids ≥ 32000) is template-generated and solved almost perfectly, so public ≈ 0.5 + 0.5 × strict on the
real claims; that is why public (~0.89) is far above dev strict (~0.76). See `EXPERIMENT_LOG.md`, "Test-set structure".

## AI assistance

Claude (Anthropic, via Claude Code) helped write and revise the pipeline code, analyse the
submissions, set up the environment, and write the reports and `EXPERIMENT_LOG.md`. Codex (OpenAI)
helped review the code and prepare the submission 4 report. Code cells written or changed with AI
help are marked at the top. See each notebook's Generative AI Usage Statement.

## Submission 7 ablation

Open `past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission7.ipynb` with the **Python 3.11 (nlp-hw3)**
kernel and run from top to bottom. Only synthetic evidence-removal NEI examples
have loss weight 0.25; all other examples retain weight 1.0. Classifiers retrain
with separate fingerprints while retrieval checkpoints remain reusable. Output:
`bert_student_output/submission-7.csv`. Submission 7 public LB: **0.87400** (reported 2026-11-08); dev accuracy 0.7750, strict CFEVER 0.7430, evidence R@5 0.8870. Retrieval also changed, so this was not an isolated weighting comparison.

## Submission 8: revised from submission 4

`past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission8.ipynb` restores the RoBERTa + MacBERT ensemble,
no class offsets, and synthetic NEI weight 1.0. The proposed improvement is 2× loss
weight for original multi-page examples. Corrected cache handling and all dev
evidence-coverage/gold-assisted diagnostics remain in place. The 2× run is complete; the matched weight-1.0 control has not run.

For a controlled comparison, run with `MULTIPAGE_ORIGINAL_WEIGHT = 1.0` first
(`submission-8-control*` outputs), then 2.0 (`submission-8*`). Compare dev evidence
fingerprints. Historical sub 4 scored 0.89000 but had stale classifier probabilities;
this corrected pipeline does not recreate that mismatch or guarantee that score.
The previous sub-7-based design is preserved under `past_notebooks/backup/`.

Submission 8 diagnostics: [measured findings and next experiments](analysis/submission8_review/REPORT.md).

## Submission 9: deeper dense candidates, frozen models

Run `past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission9.ipynb` with **nlp-hw3**. The only intended
inference change is `DENSE_PAGES = 40` (sub 8: 20). Title depth 30, preselection 100,
evidence count 5, and context length 512 are fixed. It pins the saved sub-8 dense
retriever/embeddings, reranker, and both classifiers. Missing files raise an error;
there is no training fallback. No full-corpus re-encoding is performed.

Outputs: `bert_student_output/submission-9.csv`, dev diagnostics/predictions,
gold-assisted diagnostics, and `submission-9-vs-sub8.json`. An optional depth-20
reproduction run writes `submission-9-depth20*` artifacts. Model artifacts must be
provided separately if running outside this checkout. Sub 9 completed: dev accuracy 0.7707, strict CFEVER 0.7393, public LB 0.88200.

## Submission 10: hard-contradiction training (revised)

The active `past_notebooks/submission10-12/NLP_HW3_NTHU_115065538_submission10.ipynb` now continues the saved
sub-8 RoBERTa/MacBERT classifiers for one epoch at 5e-6, emphasizing original train
refutes misclassified as NEI despite token-visible gold evidence. Relative weight 2×
is normalized within class to preserve total class loss mass. Retrieval stays pinned
to sub8 at dense depth 20. Factor 1.0 produces a matched continued-training control.

The hard-refutes training run completed at accuracy 0.7660 / strict CFEVER 0.7380; it did not improve on sub8. No 80% or hidden-test gain is guaranteed. The earlier
blend notebook is preserved in `past_notebooks/backup/NLP_HW3_NTHU_115065538_submission10_blend.ipynb`;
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

The active `past_notebooks/submission10-12/NLP_HW3_NTHU_115065538_submission10.ipynb` is now an inference-only
hyperparameter experiment: `SENT_PRESELECT=200`, with sub8 dense depth20 and exact
saved models. All prior results remain intact. The completed hard-refutes notebook
is backed up at `past_notebooks/backup/NLP_HW3_NTHU_115065538_submission10_hard_refutes_completed.ipynb`.
Submission10b is unchanged.

Run with **nlp-hw3**. New output is
`bert_student_output/submission-10-preselect200.csv`, not the old training
`submission-10.csv`. Setting the cap to100 writes `submission-10-preselect100*` as
a separate reproduction control. Completed preselection200 run: accuracy 0.7750, strict CFEVER 0.7417, public LB 0.88600.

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

## Submissions 13–16b: DeBERTa models, retrained ensemble, hyperlink hop

Details and full tables are in `EXPERIMENT_LOG.md`.

- **13:** adds `Erlangshen-DeBERTa-v2-710M-Chinese` as a fourth classifier. Its vocabulary is mostly
  simplified Chinese (20.6% `[UNK]` on CFEVER text); OpenCC `t2s` brings that to 0.2%. The fp16
  checkpoint must be loaded as fp32, or AdamW writes NaN. Ties sub 6 on strict dev; public 0.88700.
- **14:** trains the same DeBERTa as a sentence reranker on the sub-6 pairs and averages it with the
  RoBERTa reranker (chosen by a pre-set rule: ≥ +0.005 dev Evidence R@5). R@5 0.8850 → 0.8955;
  strict 0.7490; public 0.88700. Reranker training pairs are now built from sorted gold sentences;
  Python set ordering had made earlier pair orders irreproducible.
- **15:** retrains all four classifiers on contexts from the sub-14 reranker, so training and test
  contexts come from the same reranker. Dev/test evidence verified identical to sub 14. Strict 0.7530;
  public **0.89000** (best public score).
- **16 (not uploaded):** sub 15 + `microsoft/mdeberta-v3-base`. Its tokenizer maps full-width punctuation
  to `[UNK]` (6.6%); NFKC normalisation brings it to 0.1%. Strict 0.7527, below the pre-set 0.7580 rule.
  Python set ordering in `gold_first_evidence` changed one training context, so the four sub-15
  members were retrained too.
- **16b:** sub 15 plus a hyperlink second hop. Pages linked from the top-3 evidence sentences are
  searched, and the best of their sentences replaces evidence slot 5 if it scores higher. Sub 15's
  classifiers are reused and only changed claims are re-classified. R@5 0.8955 → 0.9030; multi-page
  strict 70 → 86/244; strict 0.7557, the best dev score. Public 0.88800 (−0.002 vs sub 15, within noise).
