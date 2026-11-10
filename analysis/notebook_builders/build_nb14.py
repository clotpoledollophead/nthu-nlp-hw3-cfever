"""Generate NLP_HW3_NTHU_115065538_submission14.ipynb: DeBERTa-v2-710M sentence reranker test."""
import json, nbformat as nbf
from pathlib import Path
ROOT = Path('/workspace/S115065538/nthu-nlp-hw3-cfever')
src = json.loads((ROOT / 'past_notebooks/submission10-12/NLP_HW3_NTHU_115065538_submission12.ipynb').read_text())
def cell(i): return ''.join(src['cells'][i]['source'])
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Submission 14 — DeBERTa-v2-710M sentence reranker

**One change vs submission 13:** the evidence sentence reranker. Sub 6/13 use a fine-tuned `hfl/chinese-roberta-wwm-ext-large`
reranker (`a57270abb0a7`). Here `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese` is trained on **exactly the same training pairs**
(verified: the pairs reproduce the sub-6 reranker fingerprint), with claims and sentences converted traditional→simplified (OpenCC `t2s`),
as in sub 13. Same max length 128, batch 16, 2 epochs, warmup 10%; learning rate 1e-5 (sub 6: 2e-5, too high for large DeBERTa).
Weights are loaded as fp32 (the checkpoint is fp16; AdamW on fp16 weights writes NaN).

Everything else is frozen from sub 6: title matching (30 pages), fine-tuned bge-m3 dense retrieval (20 pages), bigram preselection
(100 sentences), top-5 evidence, simplified classifier titles. Classification uses the **sub-13 ensemble** (RoBERTa-L, MacBERT-L,
Erlangshen-NLI, DeBERTa-710M classifier; equal average, no offsets), re-run on the new evidence.

**Predeclared decision rule** (same threshold as multi-hop): three reranking arms are scored on dev Evidence Recall@5 —
`roberta` (frozen sub 6), `deberta`, and `average` (sum of the two models' scores, each standardised with dev mean/std).
A new arm replaces `roberta` only if it raises dev Evidence R@5 by at least `RERANK_MIN_GAIN = 0.005` (10 of 2,000 claims).

Reference: sub 13, dev Evidence R@5 0.8850, strict CFEVER 0.7450, public LB 0.88700. Output: `submission-14.csv`.
Run from the project root with the **nlp-hw3** kernel (needs `opencc`). Expect about 2.5 h on an A6000; saved weights and scores are reused."""))

cells.append(md("## 1. Setup and parameters"))
cells.append(code(cell(2)))
params = cell(3)
start = params.index('# Submission 12 is inference-only')
params = params[:start].replace('EXPERIMENT_TAG = "submission-12-qualified-titles"', 'EXPERIMENT_TAG = "submission-14"')
params += '''# Written with help from Claude (Anthropic), a generative AI assistant.
# Submission 14: frozen sub-6 retrieval and classifiers + the sub-13 DeBERTa classifier; only the reranker is new.
import opencc
REUSE_RERANKER = True
PINNED_DENSE_DIR = OUTPUT_DIR / "dense_finetuned"
PINNED_EMBEDDINGS = OUTPUT_DIR / "page_embeddings_bge_m3_finetuned.pt"
PINNED_RERANK_DIR = OUTPUT_DIR / "rerank_round1_chinese-roberta-wwm-ext-large_a57270abb0a7"
SUB6_RERANK_FINGERPRINT = "a57270abb0a7"   # the new reranker must train on the pairs that produced this checkpoint
DEBERTA_NAME = "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese"
DEBERTA_RERANK_LR = 1e-5
RERANK_MIN_GAIN = 0.005
DEBERTA_CLASSIFIER_DIR = OUTPUT_DIR / "cls_model_sub13_Erlangshen-DeBERTa-v2-710M-Chinese-t2s-lr1e-05"
PINNED_CLASSIFIERS = {
    "hfl/chinese-roberta-wwm-ext-large": OUTPUT_DIR / "cls_model_chinese-roberta-wwm-ext-large_7d41bb9ec79b",
    "hfl/chinese-macbert-large": OUTPUT_DIR / "cls_model_chinese-macbert-large_87be5b9b6e28",
    "IDEA-CCNL/Erlangshen-Roberta-330M-NLI": OUTPUT_DIR / "cls_model_Erlangshen-Roberta-330M-NLI_5302a67f6d90",
    DEBERTA_NAME: DEBERTA_CLASSIFIER_DIR,
}
T2S = {DEBERTA_NAME}            # members whose input is converted traditional -> simplified
to_simplified = opencc.OpenCC("t2s").convert
for checkpoint_dir in [PINNED_DENSE_DIR, PINNED_RERANK_DIR, *PINNED_CLASSIFIERS.values()]:
    if not (checkpoint_dir / "config.json").is_file() or not list(checkpoint_dir.glob("*.safetensors")):
        raise FileNotFoundError(f"Required frozen checkpoint missing: {checkpoint_dir}")
if not PINNED_EMBEDDINGS.is_file():
    raise FileNotFoundError(f"Required saved page embeddings missing: {PINNED_EMBEDDINGS}")
assert CANDIDATE_PAGES == 30 and DENSE_PAGES == 20 and SENT_PRESELECT == 100 and EVIDENCE_TOP_K == 5
assert RERANK_MAX_LENGTH == 128 and RERANK_BATCH_SIZE == 16 and RERANK_EPOCHS == 2 and RERANK_NEGATIVES == 8
assert MAX_LENGTH == 512 and not USE_RERANK_ROUND2 and not USE_CLASS_OFFSETS
'''
cells.append(code(params))

cells.append(md("### 讀取資料\nAll training claims are used: the reranker needs its training pairs."))
data = cell(5)
data = data[:data.index('# Inference-only experiment')].rstrip() + '\n'
cells.append(code(data))

cells.append(md("## 2. Document retrieval (frozen sub 6)"))
for i in (7, 9, 11, 13, 15):
    cells.append(code(cell(i)))
cells.append(code('''# Modified with help from Claude (Anthropic): frozen sub-6 dense retriever, now also for training claims.
dense_model = AutoModel.from_pretrained(PINNED_DENSE_DIR, dtype=ENCODE_DTYPE, local_files_only=True).to(device).eval()
finetuned_page_embeddings = torch.load(PINNED_EMBEDDINGS, map_location="cpu", weights_only=True)
assert len(finetuned_page_embeddings) == len(lead_ids), "Saved embedding/wiki row counts differ."
page_vectors = to_device_vectors(finetuned_page_embeddings)
train_dense_documents = dense_search(dense_model, page_vectors, train_df["claim"], DENSE_PAGES)
dev_dense_documents = dense_search(dense_model, page_vectors, dev_df["claim"], DENSE_PAGES)
test_dense_documents = dense_search(dense_model, page_vectors, test_df["claim"], DENSE_PAGES)
def merge_documents(title_pages, dense_pages):
    return list(dict.fromkeys(title_pages + dense_pages))
train_documents = [merge_documents(a, b) for a, b in zip(train_title_documents, train_dense_documents)]
dev_documents = [merge_documents(a, b) for a, b in zip(dev_title_documents, dev_dense_documents)]
test_documents = [merge_documents(a, b) for a, b in zip(test_title_documents, test_dense_documents)]
del dense_model, page_vectors, finetuned_page_embeddings
if device.type == "cuda":
    torch.cuda.empty_cache()
print("dev mean candidate pages:", sum(map(len, dev_documents)) / len(dev_documents))'''))
cells.append(code(cell(19)))

cells.append(md("## 3. Evidence retrieval\n### Sentence preselection (frozen sub 6)"))
pre = cell(21).replace(
    'train_candidates = [preselect_sentences(c, p, SENT_PRESELECT) for c, p in zip(train_df["claim"], train_documents)]\n', '')
cells.append(code(pre))

cells.append(md("""### Reranker training pairs (sub-6 recipe) and fingerprint check
Gold sentences are positives; 8 bigram-preselected non-gold sentences per claim are negatives. Hashing the pairs with the sub-6
RoBERTa settings must give `a57270abb0a7`, the saved sub-6 reranker: this proves both rerankers train on identical data."""))
helpers = cell(22)
helpers = helpers[:helpers.index('rerank_dir = PINNED_RERANK_DIR')]
train_fn = json.loads((ROOT / 'past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission6.ipynb').read_text())
train_fn = ''.join(train_fn['cells'][22]['source'])
train_fn = train_fn[train_fn.index('def train_pair_model'):train_fn.index('def pair_logits')]
helpers = helpers.replace('def pair_logits', train_fn + 'def pair_logits', 1)
helpers = helpers.replace(
    'def rerank_scored(claims, candidates, batch_size=RERANK_BATCH_SIZE * 8):',
    'def rerank_scored(claims, candidates, batch_size=RERANK_BATCH_SIZE * 8, model=None, tok=None, simplified=False):')
helpers = helpers.replace(
    "            firsts.append(claim)\n            seconds.append(sentence_text(page, sid))",
    "            firsts.append(to_simplified(claim) if simplified else claim)\n"
    "            seconds.append(to_simplified(sentence_text(page, sid)) if simplified else sentence_text(page, sid))")
helpers = helpers.replace(
    'logits = pair_logits(rerank_model, tokenizer, firsts, seconds, RERANK_MAX_LENGTH, batch_size)',
    'logits = pair_logits(model, tok, firsts, seconds, RERANK_MAX_LENGTH, batch_size)')
assert 'model=None, tok=None' in helpers and 'pair_logits(model, tok' in helpers and 'to_simplified(claim)' in helpers
helpers = helpers.replace('# Modified with help from Codex (OpenAI): frozen reranker, inference only.',
                          '# Modified with help from Claude (Anthropic): rerank_scored takes the model, tokenizer and t2s flag.')
cells.append(code(helpers))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
# Sub-6 round-1 reranker training pairs: identical construction and random state.
rng = random.Random(SEED)
verifiable_rows = [i for i, label in enumerate(train_df["label"].str.upper()) if label != "NOT ENOUGH INFO"]
rng.shuffle(verifiable_rows)
pair_claims, pair_sentences, pair_targets = [], [], []
for i in verifiable_rows[:RERANK_TRAIN_CLAIMS]:
    claim = train_df.at[i, "claim"]
    gold = {(item[2], item[3]) for group in train_df.at[i, "evidence"] for item in group
            if item[3] in page_sentences.get(item[2], {})}
    if not gold:
        continue
    pages = list(dict.fromkeys(train_documents[i] + [page for page, _ in gold]))
    pool = [c for c in preselect_sentences(claim, pages, SENT_PRESELECT) if c not in gold]
    negatives = rng.sample(pool, min(RERANK_NEGATIVES, len(pool)))
    for (page, sid), target in [(g, 1) for g in gold] + [(n, 0) for n in negatives]:
        pair_claims.append(claim)
        pair_sentences.append(sentence_text(page, sid))
        pair_targets.append(target)
print("Re-ranker training pairs:", len(pair_claims), "positives:", sum(pair_targets))
sub6_fp = fingerprint(RERANK_MODEL_NAME, RERANK_MAX_LENGTH, RERANK_BATCH_SIZE, RERANK_EPOCHS,
                      RERANK_LEARNING_RATE, SEED, pair_claims, pair_sentences, pair_targets)
print("Pair fingerprint with sub-6 settings:", sub6_fp)
assert sub6_fp == SUB6_RERANK_FINGERPRINT, "Training pairs differ from sub 6; the comparison would not be one-variable."'''))

cells.append(md("### Frozen sub-6 RoBERTa reranker (control)"))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
def scored_cache(name, model_dir, split, claims, candidates, model, tok, simplified):
    """Score candidates with one reranker; cache keyed by the checkpoint and the exact inputs."""
    key = fingerprint("sub14_rerank_scores_v1", str(Path(model_dir).resolve()), simplified, RERANK_MAX_LENGTH, claims, candidates)
    path = OUTPUT_DIR / f"rerank_scores_sub14_{name}_{split}_{key}.json"
    if path.exists():
        return [[tuple(x) for x in items] for items in json.loads(path.read_text())]
    scored = rerank_scored(claims, candidates, model=model, tok=tok, simplified=simplified)
    path.write_text(json.dumps(scored, ensure_ascii=False))
    return scored

roberta_tok = AutoTokenizer.from_pretrained(PINNED_RERANK_DIR, local_files_only=True)
roberta_model = AutoModelForSequenceClassification.from_pretrained(PINNED_RERANK_DIR, local_files_only=True).to(device).eval()
scored = {"roberta": {"dev": scored_cache("roberta", PINNED_RERANK_DIR, "dev", list(dev_df["claim"]), dev_candidates,
                                          roberta_model, roberta_tok, False)}}
print("Frozen RoBERTa reranker dev Evidence Recall@5:", round(evidence_recall(to_ranked(scored["roberta"]["dev"]), dev_df, 5), 4))
roberta_model = roberta_model.cpu()
if device.type == "cuda":
    torch.cuda.empty_cache()'''))

cells.append(md("### DeBERTa-v2-710M reranker (new)"))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
deberta_fp = fingerprint(DEBERTA_NAME, "t2s", RERANK_MAX_LENGTH, RERANK_BATCH_SIZE, RERANK_EPOCHS,
                         DEBERTA_RERANK_LR, SEED, pair_claims, pair_sentences, pair_targets)
deberta_rerank_dir = OUTPUT_DIR / f"rerank_round1_Erlangshen-DeBERTa-v2-710M-Chinese-t2s_{deberta_fp}"
if REUSE_RERANKER and (deberta_rerank_dir / "config.json").exists():
    print("Loading saved DeBERTa reranker:", deberta_rerank_dir)
    deberta_tok = AutoTokenizer.from_pretrained(deberta_rerank_dir)
    deberta_model = AutoModelForSequenceClassification.from_pretrained(deberta_rerank_dir, dtype=torch.float32).to(device)
else:
    torch.manual_seed(SEED)
    deberta_tok = AutoTokenizer.from_pretrained(DEBERTA_NAME)
    # fp32 master weights: the checkpoint is fp16, and AdamW on fp16 weights underflows eps and writes NaN.
    deberta_model = AutoModelForSequenceClassification.from_pretrained(DEBERTA_NAME, dtype=torch.float32, num_labels=2).to(device)
    deberta_model = train_pair_model(deberta_model, deberta_tok,
                                     [to_simplified(x) for x in pair_claims], [to_simplified(x) for x in pair_sentences],
                                     pair_targets, RERANK_MAX_LENGTH, RERANK_BATCH_SIZE, RERANK_EPOCHS, DEBERTA_RERANK_LR)
    deberta_model.save_pretrained(deberta_rerank_dir)
    deberta_tok.save_pretrained(deberta_rerank_dir)
    print("Saved DeBERTa reranker:", deberta_rerank_dir)
deberta_model.eval()
scored["deberta"] = {"dev": scored_cache("deberta", deberta_rerank_dir, "dev", list(dev_df["claim"]), dev_candidates,
                                         deberta_model, deberta_tok, True)}
print("DeBERTa reranker dev Evidence Recall@5:", round(evidence_recall(to_ranked(scored["deberta"]["dev"]), dev_df, 5), 4))'''))

cells.append(md("""### Choose the reranking arm (predeclared rule)
`average` standardises each model's scores with its dev mean/std, then adds them. The same constants are used on test."""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
def score_stats(items_list):
    values = np.array([s for items in items_list for s, _, _ in items])
    return float(values.mean()), float(values.std())
stats = {name: score_stats(scored[name]["dev"]) for name in ("roberta", "deberta")}

def averaged(roberta_items, deberta_items):
    """Sum of standardised scores per (page, sentence); both lists hold the same candidates."""
    (mr, sr), (md_, sd) = stats["roberta"], stats["deberta"]
    other = {(p, s): (v - md_) / sd for v, p, s in deberta_items}
    merged = [((v - mr) / sr + other[(p, s)], p, s) for v, p, s in roberta_items]
    return sorted(merged, key=lambda x: -x[0])
scored["average"] = {"dev": [averaged(a, b) for a, b in zip(scored["roberta"]["dev"], scored["deberta"]["dev"])]}

multi_page = [row.label.upper() != "NOT ENOUGH INFO" and bool(row.evidence)
              and all(len({x[2] for x in g}) > 1 for g in row.evidence) for row in dev_df.itertuples()]
multi_df = dev_df[multi_page].reset_index(drop=True)
recall = {}
for name in ("roberta", "deberta", "average"):
    ranked = to_ranked(scored[name]["dev"])
    multi_ranked = [r for r, m in zip(ranked, multi_page) if m]
    recall[name] = {f"R@{k}": evidence_recall(ranked, dev_df, k) for k in (1, 5, 10)}
    recall[name]["multi_page_R@5"] = evidence_recall(multi_ranked, multi_df, 5)
    print(f"{name:8s}", "  ".join(f"{k} {v:.4f}" for k, v in recall[name].items()))
gains = {name: recall[name]["R@5"] - recall["roberta"]["R@5"] for name in ("deberta", "average")}
best = max(gains, key=gains.get)
RERANK_ARM = best if gains[best] >= RERANK_MIN_GAIN - 1e-9 else "roberta"
print(f"Gains over RoBERTa: {gains}; threshold +{RERANK_MIN_GAIN} -> using '{RERANK_ARM}'")'''))

cells.append(md("### Score test claims with the chosen arm"))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
test_claims = list(test_df["claim"])
if RERANK_ARM in ("roberta", "average"):
    roberta_model = roberta_model.to(device)
    scored["roberta"]["test"] = scored_cache("roberta", PINNED_RERANK_DIR, "test", test_claims, test_candidates,
                                             roberta_model, roberta_tok, False)
if RERANK_ARM in ("deberta", "average"):
    scored["deberta"]["test"] = scored_cache("deberta", deberta_rerank_dir, "test", test_claims, test_candidates,
                                             deberta_model, deberta_tok, True)
if RERANK_ARM == "average":
    scored["average"]["test"] = [averaged(a, b) for a, b in zip(scored["roberta"]["test"], scored["deberta"]["test"])]
dev_scored, test_scored = scored[RERANK_ARM]["dev"], scored[RERANK_ARM]["test"]
del roberta_model, deberta_model
if device.type == "cuda":
    torch.cuda.empty_cache()'''))

cells.append(md("### Evidence and classifier contexts (simplified titles, as in sub 6/13)"))
cells.append(code('''# Modified with help from Claude (Anthropic): sub-6 evidence/context construction; evidence saved before classification.
def rank_pages(ranked, pages):
    return list(dict.fromkeys([page for page, _ in ranked] + list(pages)))
def build_context(evidence):
    parts = []
    for page in dict.fromkeys(page for page, _ in evidence):
        sentence_ids = sorted(sid for p, sid in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(page_sentences[page][sid] for sid in sentence_ids))
    return " ".join(parts)
dev_ranked, test_ranked = to_ranked(dev_scored), to_ranked(test_scored)
dev_page_ranking = [rank_pages(r, p) for r, p in zip(dev_ranked, dev_documents)]
dev_evidence = [ranked[:EVIDENCE_TOP_K] for ranked in dev_ranked]
test_evidence = [ranked[:EVIDENCE_TOP_K] for ranked in test_ranked]
dev_contexts = [build_context(e) for e in dev_evidence]
test_contexts = [build_context(e) for e in test_evidence]
evidence_artifact = {"source": f"sub6 frozen retrieval; reranker arm {RERANK_ARM}", "rerank_arm": RERANK_ARM,
                     "deberta_reranker": str(deberta_rerank_dir), "dense_depth": DENSE_PAGES,
                     "dev_ids": list(dev_df["id"]), "test_ids": list(test_df["id"]),
                     "dev_evidence": dev_evidence, "test_evidence": test_evidence,
                     "fingerprint": fingerprint(dev_evidence, test_evidence)}
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-evidence.json").write_text(json.dumps(evidence_artifact, ensure_ascii=False), encoding="utf-8")
sub13_evidence = json.loads((OUTPUT_DIR / "past_submissions/submission-12/submission-12-qualified-titles-evidence.json").read_text())
print("Dev claims whose top-5 evidence changed vs sub 13:", sum(a != b for a, b in zip(dev_evidence, sub13_evidence["dev_evidence"])))
for k in (1, 5, 10):
    print(f"Document Recall@{k}: {document_recall(dev_page_ranking, dev_df, k):.4f}   Evidence Recall@{k}: {evidence_recall(dev_ranked, dev_df, k):.4f}")'''))

cells.append(md("## 4. Classification: sub-13 four-model ensemble on the new evidence"))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
labels = ["supports", "refutes", "NOT ENOUGH INFO"]
label_to_id = {label.upper(): i for i, label in enumerate(labels)}
def member_inputs(model_name, claims, contexts):
    claims, contexts = list(claims), list(contexts)
    if model_name in T2S:
        claims, contexts = [to_simplified(x) for x in claims], [to_simplified(x) for x in contexts]
    return (contexts, claims) if model_name in EVIDENCE_FIRST else (claims, contexts)
probabilities = {"dev": {}, "test": {}}
for model_name, model_dir in PINNED_CLASSIFIERS.items():
    cache_key = fingerprint("sub14_classifier_v1", str(model_dir.resolve()), model_name in EVIDENCE_FIRST, model_name in T2S,
                            MAX_LENGTH, list(dev_df["claim"]), dev_contexts, list(test_df["claim"]), test_contexts)
    cache_path = OUTPUT_DIR / f"cls_probs_sub14_{model_name.split('/')[-1]}_{cache_key}.pt"
    if REUSE_CACHED_PROBS and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
    else:
        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        member = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True).to(device).eval()
        cached = {split: pair_logits(member, tok, *member_inputs(model_name, data["claim"], ctx), MAX_LENGTH, BATCH_SIZE * 8).softmax(1)
                  for split, data, ctx in [("dev", dev_df, dev_contexts), ("test", test_df, test_contexts)]}
        torch.save(cached, cache_path)
        del member
        if device.type == "cuda":
            torch.cuda.empty_cache()
    for split in ("dev", "test"):
        probabilities[split][model_name] = cached[split]
    accuracy = (cached["dev"].argmax(1) == torch.tensor([label_to_id[x.upper()] for x in dev_df["label"]])).float().mean()
    print(f"{model_name}: dev accuracy {accuracy:.4f}")
# Fixed equal average of the four classifiers, as in sub 13; no offsets or weight search.
dev_probs = torch.stack(list(probabilities["dev"].values())).mean(0)
test_probs = torch.stack(list(probabilities["test"].values())).mean(0)
dev_predictions = [labels[i] for i in dev_probs.argmax(1).tolist()]
test_predictions = [labels[i] for i in test_probs.argmax(1).tolist()]'''))

cells.append(md("## 5. Validation: strict CFEVER against sub 13\nSub 13 = the same four classifiers on the sub-6 (RoBERTa-reranked) evidence, from its saved probabilities."))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
import glob
gold_ids = torch.tensor([label_to_id[x.upper()] for x in dev_df["label"]])
def complete(evidence):
    return torch.tensor([row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, evidence[i])) for group in row.evidence)
        for i, row in enumerate(dev_df.itertuples())])
found_new, found_old = complete(dev_evidence), complete(sub13_evidence["dev_evidence"])
sub13_members = [torch.load(f, map_location="cpu", weights_only=True)["dev"] for f in sorted(glob.glob(str(OUTPUT_DIR / "cls_probs_sub12_blend_sub6_*.pt")))]
sub13_members.append(torch.load(OUTPUT_DIR / "cls_probs_sub13_Erlangshen-DeBERTa-v2-710M-Chinese-t2s-lr1e-05.pt", map_location="cpu", weights_only=True)["dev"])
assert len(sub13_members) == 4
sub13_pred = torch.stack(sub13_members).mean(0).argmax(1)
new_pred = dev_probs.argmax(1)
multi = torch.tensor(multi_page)
old_hit, new_hit = (sub13_pred == gold_ids) & found_old, (new_pred == gold_ids) & found_new
metrics = {"rerank_arm": RERANK_ARM, "evidence_recall": recall,
           "sub13": {"accuracy": (sub13_pred == gold_ids).float().mean().item(), "strict_hits": int(old_hit.sum()),
                     "cfever": old_hit.float().mean().item(), "multi_page_strict": int(old_hit[multi].sum())},
           "sub14": {"accuracy": (new_pred == gold_ids).float().mean().item(), "strict_hits": int(new_hit.sum()),
                     "cfever": new_hit.float().mean().item(), "multi_page_strict": int(new_hit[multi].sum())},
           "strict_fixed": int((new_hit & ~old_hit).sum()), "strict_broken": int((old_hit & ~new_hit).sum()),
           "multi_page_claims": int(multi.sum()),
           "recall_by_class": {l: ((new_pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                               for i, l in enumerate(labels)}}
print(json.dumps(metrics, ensure_ascii=False, indent=2))
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")'''))

cells.append(md("## 6. 產生 submission.csv"))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
submission = pd.DataFrame({"id": test_df["id"], "predicted_label": test_predictions,
                           "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                                                  for label, evidence in zip(test_predictions, test_evidence)]})
sample_submission = pd.read_csv(find_data_file("sample_submission.csv"))
assert list(submission.columns) == list(sample_submission.columns) and submission["id"].tolist() == sample_submission["id"].tolist()
output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"
submission.to_csv(output, index=False, encoding="utf-8")
sub13 = pd.read_csv(OUTPUT_DIR / "past_submissions/submission-13/submission-13-deberta-plus-sub6.csv")
print(output, submission["predicted_label"].value_counts().to_dict())
print("Test labels differing from sub 13:", int((sub13["predicted_label"] != submission["predicted_label"]).sum()))'''))

cells.append(md("""## Report — Submission 14
Fill in after running: rerank arm chosen, dev Evidence R@5 (all / multi-page) for the three arms, strict CFEVER vs sub 13
(fixed / broken), and the public LB score. If the rule keeps `roberta`, the evidence equals sub 13's and this submission
should be identical to sub 13; do not upload it as a new result."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'nlp-hw3 (3.11.15)', 'language': 'python', 'name': 'python3'},
                                                'language_info': {'name': 'python', 'version': '3.11.15'}})
out = ROOT / 'NLP_HW3_NTHU_115065538_submission14.ipynb'
assert not out.exists()
nbf.write(nb, out)
for c in nb.cells:
    if c.cell_type == 'code': compile(c.source, 'cell', 'exec')
print('wrote', out, len(nb.cells), 'cells; all code compiles')
