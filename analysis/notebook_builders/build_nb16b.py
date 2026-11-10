"""Generate NLP_HW3_NTHU_115065538_submission16b.ipynb (sub-4 layout): sub 15 + Wikipedia-hyperlink second hop."""
import json, nbformat as nbf
from pathlib import Path
ROOT = Path('/workspace/S115065538/nthu-nlp-hw3-cfever')
s15 = json.loads((ROOT / 'NLP_HW3_NTHU_115065538_submission15.ipynb').read_text())
def c(i): return ''.join(s15['cells'][i]['source'])
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
def R(text, old, new):
    assert old in text, old[:80]
    return text.replace(old, new, 1)
cells = []

cells.append(md("""# CFEVER：三階段事實查核作業

本作業的三個階段：

1. **Document Retrieval**：混合檢索。標題比對取前 30 頁，加上 fine-tune 過的 `BAAI/bge-m3` dense retriever 取前 20 頁，兩份清單合併（與 submission 6／14／15 相同）。
2. **Evidence Retrieval**：字元 bigram 快速篩選 100 句後，用兩個 cross-encoder re-ranker（RoBERTa-large、Erlangshen-DeBERTa-v2-710M）打分並平均，取前 5 句（與 submission 14／15 相同）。
   **新增：Wikipedia 超連結第二跳（hyperlink second hop）**。
3. **Classification**：submission 15 的四個分類器（RoBERTa-large、MacBERT-large、Erlangshen-NLI、Erlangshen-DeBERTa-710M），平均機率，不加類別偏移量。直接讀取 submission 15 存下的權重，不重新訓練。

**本次唯一的改變（相對 submission 15）：用 Wikipedia 超連結補上第二個頁面的證據。**
dev 上約 12% 的可驗證 claim 需要兩個以上頁面的證據，這些 claim 的 strict 分數只有 0.29。claim 本身通常只指向第一個頁面；
第二個頁面要讀到第一句證據才知道要找什麼。`wiki_pages.jsonl` 每個句子後面都附有該句的超連結（連結文字、目標頁面），先前的流程都沒有使用。
錯誤分析顯示：在 128 個「標準證據頁面完全沒進前 5 句」的 dev claim 中，有 57 個缺少的頁面就連結自該 claim 自己的前 3 句證據，平均每個 claim 只連到約 6 個頁面。

**事先決定的規則**（執行前固定，不依 dev 結果調整）：

1. 取每個 claim 平均 re-ranker 排序的前 `HOP_FROM_TOP`（3）句，收集這些句子連結到、且不在目前前 5 句頁面中的頁面。
2. 這些頁面的句子以 claim 做字元 bigram 快速篩選，保留 `HOP_SENTENCES`（20）句，交給兩個 re-ranker 打分，用與原本相同的 dev 標準化常數相加。
3. 分數最高的第二跳句子**只取代第 5 句**，而且只有在它的分數高於目前第 5 句時才取代；前 4 句永遠不變。
4. 只有在 dev Evidence Recall@5 至少提升 `HOP_MIN_GAIN`（0.005，即 2,000 題中的 10 題）時才採用；否則證據與 submission 15 完全相同，不需上傳。

分類器沿用 submission 15 的權重，**只對證據改變的 claim 重新推論**，其他 claim 直接沿用 submission 15 的機率，因此 dev 分數的變化只來自證據。
提交規則：採用第二跳且 strict dev 不低於 submission 15（0.7530）才上傳。

請由上而下執行（使用 **nlp-hw3** kernel）。所有模型皆為參數少於 1B 的 encoder，不使用 LLM。不需要訓練；預估約 30 分鐘（讀取 Wikipedia 三次、第二跳句子打分、四個分類器推論）。
本 notebook 在 Claude（Anthropic 的生成式 AI）協助下完成，修改過的程式格開頭皆有註明。

此檔為 **submission16b** 版本。"""))

# ---------------------------------------------------------------- 1
cells.append(md(c(1)))
cells.append(code(c(2)))
params = c(3)
params = R(params, '# Modified with help from Claude (Anthropic): submission 15 parameters (four-member ensemble retrained).',
           '# Modified with help from Claude (Anthropic): submission 16b parameters (sub-15 models frozen + hyperlink second hop).')
params = R(params, 'EXPERIMENT_TAG = "submission-15"', 'EXPERIMENT_TAG = "submission-16b"')
params = R(params, '# Submission 15：檢索與 re-ranker 全部沿用 submission 14 的權重；只重新訓練分類器。',
           '# Submission 16b：檢索、re-ranker、分類器全部沿用 submission 15；只新增超連結第二跳。')
params = R(params, 'SUB14_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-14/submission-14.csv"',
           '''SUB14_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-14/submission-14.csv"
SUB15_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-15/submission-15.csv"
# submission 15 實際上傳版本所用的分類器權重與預測機率（直接指定路徑，不依 fingerprint 搜尋）
SUB15_CLASSIFIERS = {
    "hfl/chinese-roberta-wwm-ext-large": ("cls_model_sub15_chinese-roberta-wwm-ext-large_886c9f757288",
                                          "cls_probs_sub15_chinese-roberta-wwm-ext-large_d8116d74bdac.pt"),
    "hfl/chinese-macbert-large": ("cls_model_sub15_chinese-macbert-large_b7019933ef75",
                                  "cls_probs_sub15_chinese-macbert-large_aa11d520c093.pt"),
    "IDEA-CCNL/Erlangshen-Roberta-330M-NLI": ("cls_model_sub15_Erlangshen-Roberta-330M-NLI_b363be3f7548",
                                              "cls_probs_sub15_Erlangshen-Roberta-330M-NLI_1f29d5e87bcc.pt"),
    "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": ("cls_model_sub15_Erlangshen-DeBERTa-v2-710M-Chinese_ec0f97945336",
                                                     "cls_probs_sub15_Erlangshen-DeBERTa-v2-710M-Chinese_ed39024d5b9d.pt"),
}
# 超連結第二跳（事先固定）
HOP_FROM_TOP = 3        # 從前幾句證據收集超連結
HOP_SENTENCES = 20      # 每個 claim 從連結頁面保留幾句交給 re-ranker
HOP_MIN_GAIN = 0.005    # dev Evidence Recall@5 至少提升這麼多才採用''')
params = R(params, 'for path in [PINNED_EMBEDDINGS, SUB14_EVIDENCE, SUB14_SUBMISSION]:',
           '''for model_dir, probs_file in SUB15_CLASSIFIERS.values():
    if not (OUTPUT_DIR / model_dir / "config.json").is_file() or not (OUTPUT_DIR / probs_file).is_file():
        raise FileNotFoundError(f"Required submission-15 classifier missing: {model_dir} / {probs_file}")
for path in [PINNED_EMBEDDINGS, SUB14_EVIDENCE, SUB14_SUBMISSION, SUB15_SUBMISSION]:''')
cells.append(code(params))
cells.append(md(c(4)))
cells.append(code(c(5)))

# ---------------------------------------------------------------- 2
for i in range(6, 13):
    cells.append((md if s15['cells'][i]['cell_type'] == 'markdown' else code)(c(i)))
cells.append(code(R(c(13), 'train_title_documents = [retrieve_documents(claim, CANDIDATE_PAGES) for claim in train_df["claim"]]\n', '')))
cells.append(md(R(c(14), '訓練集 claim 也需要候選頁面，因為分類器的訓練 context 來自 re-ranker 對訓練 claim 的排序。',
                  '本次不訓練，只需要 dev／test 的候選頁面。')))
cells.append(code(c(15)))
dense = c(16)
dense = R(dense, '# Modified with help from Claude (Anthropic): frozen sub-6 dense retriever, now also for training claims.',
          '# Modified with help from Claude (Anthropic): frozen sub-6 dense retriever (dev/test only).')
dense = R(dense, 'train_dense_documents = dense_search(dense_model, page_vectors, train_df["claim"], DENSE_PAGES)\n', '')
dense = R(dense, 'train_documents = [merge_documents(a, b) for a, b in zip(train_title_documents, train_dense_documents)]\n', '')
cells.append(code(dense))
cells.append(md(c(17)))
cells.append(code(c(18)))

# ---------------------------------------------------------------- 3
cells.append(md("""## 3. Evidence Retrieval：從頁面挑選句子

第一階段回答「看哪些頁面」，第二階段回答「使用哪些句子」。讀取候選頁面的所有句子，並保留 Wikipedia 的原始句子編號。

1. **快速篩選**：用 claim 與「標題＋句子」共有的字元 bigram 數量打分，保留前 `SENT_PRESELECT`（100）句。
2. **Re-ranker**：兩個 cross-encoder 為每個候選句打分，標準化後相加，取前 5 句（與 submission 14／15 相同）。
3. **超連結第二跳（新）**：見 3.3 節。"""))
pre = c(20)
pre = R(pre, 'for documents in (train_documents, dev_documents, test_documents):', 'for documents in (dev_documents, test_documents):')
pre = R(pre, '''for row in train_df.itertuples():
    if row.label.upper() != "NOT ENOUGH INFO":
        for group in row.evidence:
            for item in group:
                needed_pages.add(item[2])
''', '')
pre = R(pre, 'train_candidates = [preselect_sentences(c, p, SENT_PRESELECT) for c, p in zip(train_df["claim"], train_documents)]\n', '')
pre = R(pre, '# 需要讀取句子的頁面：所有檢索結果，以及訓練集的標準證據頁面。', '# 需要讀取句子的頁面：dev／test 的檢索結果（本次不訓練）。')
cells.append(code(pre))
cells.append(md("""### Re-ranker 的共用函式

`pair_logits` 批次推論文字配對；`rerank_scored` 為候選句打分並排序，可指定模型、tokenizer 與是否轉簡體。"""))
cells.append(code(c(22)))

cells.append(md("""### 3.1 兩個 re-ranker 打分（沿用 submission 14／15 的權重與快取）

分數依「checkpoint＋輸入」的 fingerprint 快取，dev／test 直接讀取 submission 14 存下的分數。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
def scored_cache(name, model_dir, split, claims, candidates, model, tok, simplified, prefix="sub14"):
    """用一個 re-ranker 打分；快取以 checkpoint 與完整輸入為 key（prefix="sub14" 時與 submission 14 共用 dev/test 快取）。"""
    key = fingerprint("sub14_rerank_scores_v1", str(Path(model_dir).resolve()), simplified, RERANK_MAX_LENGTH, claims, candidates)
    path = OUTPUT_DIR / f"rerank_scores_{prefix}_{name}_{split}_{key}.json"
    if path.exists():
        return [[tuple(x) for x in items] for items in json.loads(path.read_text())]
    scored = rerank_scored(claims, candidates, model=model, tok=tok, simplified=simplified)
    path.write_text(json.dumps(scored, ensure_ascii=False))
    return scored

RERANKERS = [("roberta", PINNED_RERANK_DIR, False), ("deberta", DEBERTA_RERANK_DIR, True)]
def load_reranker(model_dir):
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True).to(device).eval()
    return model, tok

scored = {}
for name, model_dir, simplified in RERANKERS:
    model, tok = load_reranker(model_dir)
    scored[name] = {
        "dev": scored_cache(name, model_dir, "dev", list(dev_df["claim"]), dev_candidates, model, tok, simplified),
        "test": scored_cache(name, model_dir, "test", list(test_df["claim"]), test_candidates, model, tok, simplified),
    }
    print(f"{name} re-ranker dev Evidence Recall@5: {evidence_recall(to_ranked(scored[name]['dev']), dev_df, 5):.4f}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()'''))

cells.append(md("""### 3.2 平均兩個 re-ranker 的分數（submission 15 的證據）

每個 re-ranker 的分數先用它在 dev 上的平均數／標準差標準化再相加。程式會檢查 dev／test 的前 5 句與 submission 14／15 的證據逐筆相同。"""))
avg = c(26)
avg = R(avg, '''dev_ranked, test_ranked = (
    to_ranked([averaged(a, b) for a, b in zip(scored["roberta"][split], scored["deberta"][split])])
    for split in ("dev", "test"))''', '''base_scored = {split: [averaged(a, b) for a, b in zip(scored["roberta"][split], scored["deberta"][split])]
               for split in ("dev", "test")}
dev_ranked, test_ranked = to_ranked(base_scored["dev"]), to_ranked(base_scored["test"])''')
avg = R(avg, 'dev_page_ranking = [rank_pages(r, p) for r, p in zip(dev_ranked, dev_documents)]\n', '')
avg = R(avg, '''dev_contexts = [build_context(e) for e in dev_evidence]
test_contexts = [build_context(e) for e in test_evidence]''', '''base_dev_evidence, base_test_evidence = dev_evidence, test_evidence   # submission 15 的證據
print("dev／test 證據與 submission 15 相同（submission 15 沿用 submission 14 的證據）。")''')
cells.append(code(avg))

cells.append(md("""### 3.3 超連結第二跳（新）

`wiki_pages.jsonl` 每一行句子的格式為 `句子編號 \\t 句子 \\t 連結文字 \\t 目標頁面 \\t 連結文字 \\t 目標頁面 …`。
規則（事先固定）：

1. 讀取每個 claim 前 `HOP_FROM_TOP`（3）句證據的超連結，保留存在於 Wikipedia 中、且不在目前前 5 句頁面裡的目標頁面。
2. 以 claim 對這些頁面做 bigram 快速篩選，保留 `HOP_SENTENCES`（20）句，用兩個 re-ranker 打分，套用與 3.2 節相同的標準化常數。
3. 最高分的第二跳句子若高於目前第 5 句，就取代第 5 句；前 4 句不變。

先印出「上限」：可驗證 claim 中，完整標準證據組落在「前 5 句 ∪ 第二跳候選句」的比例，也就是這個方法最多能補到的範圍。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
valid_pages = set(lead_ids)

def load_sentence_links(page_ids):
    """回傳 {(頁面, 句子編號): [目標頁面, ...]}，只保留存在的頁面。"""
    page_ids = set(page_ids)
    links = {}
    with WIKI_PATH.open(encoding="utf-8") as file:
        for line in file:
            page = json.loads(line)
            if page["id"] not in page_ids:
                continue
            for raw in page["lines"].split("\\n"):
                parts = raw.split("\\t")
                if len(parts) >= 2 and parts[0].isdigit():
                    targets = [t.strip().replace(" ", "_") for t in parts[3::2] if t.strip()]
                    links[(page["id"], int(parts[0]))] = [t for t in dict.fromkeys(targets) if t in valid_pages]
    return links

anchors = {(p, s) for ranked in dev_ranked + test_ranked for p, s in ranked[:HOP_FROM_TOP]}
sentence_links = load_sentence_links({p for p, _ in anchors})

def hop_pages(ranked):
    own_pages = {p for p, _ in ranked[:EVIDENCE_TOP_K]}
    targets = [t for p, s in ranked[:HOP_FROM_TOP] for t in sentence_links.get((p, s), [])]
    return [t for t in dict.fromkeys(targets) if t not in own_pages]

dev_hop_pages = [hop_pages(r) for r in dev_ranked]
test_hop_pages = [hop_pages(r) for r in test_ranked]
load_page_sentences({p for pages in dev_hop_pages + test_hop_pages for p in pages})
dev_hop_candidates = [preselect_sentences(c, pages, HOP_SENTENCES) for c, pages in zip(dev_df["claim"], dev_hop_pages)]
test_hop_candidates = [preselect_sentences(c, pages, HOP_SENTENCES) for c, pages in zip(test_df["claim"], test_hop_pages)]
print(f"每個 claim 的第二跳頁面數：dev 平均 {np.mean(list(map(len, dev_hop_pages))):.1f}，test 平均 {np.mean(list(map(len, test_hop_pages))):.1f}")
print(f"有第二跳候選句的 claim：dev {sum(map(bool, dev_hop_candidates))}/{len(dev_df)}，test {sum(map(bool, test_hop_candidates))}/{len(test_df)}")
union = [[list(x) for x in e] + [list(x) for x in h] for e, h in zip(dev_evidence, dev_hop_candidates)]
print(f"上限：Evidence Recall（前 5 句 ∪ 第二跳候選句）{evidence_recall(union, dev_df, 10**6):.4f}（目前 Recall@5 {evidence_recall(dev_evidence, dev_df, 5):.4f}）")

hop_scored = {"dev": {}, "test": {}}
for name, model_dir, simplified in RERANKERS:
    model, tok = load_reranker(model_dir)
    hop_scored["dev"][name] = scored_cache(name, model_dir, "devhop", list(dev_df["claim"]), dev_hop_candidates, model, tok, simplified, prefix="sub16b")
    hop_scored["test"][name] = scored_cache(name, model_dir, "testhop", list(test_df["claim"]), test_hop_candidates, model, tok, simplified, prefix="sub16b")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

def apply_hop(own, hop):
    """own、hop 為 [(標準化分數和, 頁面, 句子編號)]，由高到低排序。最高分的第二跳句子高於第 5 句時取代第 5 句。"""
    top = list(own[:EVIDENCE_TOP_K])
    if hop and (len(top) < EVIDENCE_TOP_K or hop[0][0] > top[-1][0]):
        top = top[:EVIDENCE_TOP_K - 1] + [hop[0]] if len(top) == EVIDENCE_TOP_K else top + [hop[0]]
    return [[p, s] for _, p, s in top]

hop_evidence = {}
for split in ("dev", "test"):
    hop_avg = [averaged(a, b) for a, b in zip(hop_scored[split]["roberta"], hop_scored[split]["deberta"])]
    hop_evidence[split] = [apply_hop(own, hop) for own, hop in zip(base_scored[split], hop_avg)]

multi_page = [row.label.upper() != "NOT ENOUGH INFO" and bool(row.evidence)
              and all(len({x[2] for x in g} ) > 1 for g in row.evidence) for row in dev_df.itertuples()]
multi_df = dev_df[multi_page].reset_index(drop=True)
def multi_recall(evidence):
    return evidence_recall([e for e, m in zip(evidence, multi_page) if m], multi_df, 5)
base_r5, hop_r5 = evidence_recall(base_dev_evidence, dev_df, 5), evidence_recall(hop_evidence["dev"], dev_df, 5)
changed_dev = [a != b for a, b in zip(base_dev_evidence, hop_evidence["dev"])]
changed_test = [a != b for a, b in zip(base_test_evidence, hop_evidence["test"])]
print(f"第 5 句被取代：dev {sum(changed_dev)}/{len(dev_df)}，test {sum(changed_test)}/{len(test_df)}")
print(f"dev Evidence Recall@5：{base_r5:.4f} → {hop_r5:.4f}（{hop_r5 - base_r5:+.4f}）")
print(f"多頁 claim（{len(multi_df)} 題）Evidence Recall@5：{multi_recall(base_dev_evidence):.4f} → {multi_recall(hop_evidence['dev']):.4f}")
def covered(evidence):
    return [row.label.upper() != "NOT ENOUGH INFO" and any({(x[2], x[3]) for x in g} <= set(map(tuple, evidence[i])) for g in row.evidence)
            for i, row in enumerate(dev_df.itertuples())]
cb, ch = covered(base_dev_evidence), covered(hop_evidence["dev"])
print(f"完整證據：新增 {sum(h and not b for b, h in zip(cb, ch))} 題、失去 {sum(b and not h for b, h in zip(cb, ch))} 題")
USE_HOP = hop_r5 - base_r5 >= HOP_MIN_GAIN - 1e-9
print(f"規則：提升 {hop_r5 - base_r5:+.4f}，門檻 +{HOP_MIN_GAIN} → {'採用第二跳' if USE_HOP else '不採用（證據與 submission 15 相同，不需上傳）'}")'''))

cells.append(md("""### 最終證據與 Recall

依上一格的規則決定最終證據。Recall@1、@10 使用「最終前 5 句＋其餘原始排序」；頁面依其最佳句子的順序重新排列。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
dev_evidence = hop_evidence["dev"] if USE_HOP else base_dev_evidence
test_evidence = hop_evidence["test"] if USE_HOP else base_test_evidence
def final_ranking(top5, ranked):
    return top5 + [x for x in ranked if x not in top5]
dev_final_ranked = [final_ranking(e, r) for e, r in zip(dev_evidence, dev_ranked)]
dev_page_ranking = [rank_pages(r, p) for r, p in zip(dev_final_ranked, dev_documents)]
for k in (1, 5, 10):
    print(f"Document Recall@{k}: {document_recall(dev_page_ranking, dev_df, k):.4f}   "
          f"Evidence Recall@{k}: {evidence_recall(dev_final_ranked, dev_df, k):.4f}")
document_recall_at5 = document_recall(dev_page_ranking, dev_df, 5)
evidence_recall_at5 = evidence_recall(dev_final_ranked, dev_df, 5)
print(f"多頁 claim（{len(multi_df)} 題）Evidence Recall@5：{multi_recall(dev_evidence):.4f}")
dev_contexts = [build_context(e) for e in dev_evidence]
test_contexts = [build_context(e) for e in test_evidence]
evidence_artifact = {"source": "sub15 evidence + hyperlink second hop" if USE_HOP else "sub15 evidence (hop not adopted)",
                     "use_hop": USE_HOP, "hop_from_top": HOP_FROM_TOP, "hop_sentences": HOP_SENTENCES,
                     "dev_ids": list(dev_df["id"]), "test_ids": list(test_df["id"]),
                     "dev_evidence": dev_evidence, "test_evidence": test_evidence,
                     "fingerprint": fingerprint(dev_evidence, test_evidence)}
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-evidence.json").write_text(json.dumps(evidence_artifact, ensure_ascii=False), encoding="utf-8")'''))

# ---------------------------------------------------------------- 4
cells.append(md("""## 4. Classification：submission 15 的四個分類器（不重新訓練）

將 claim 與證據作為一組文字配對：`[CLS] claim [SEP] context [SEP]`（Erlangshen-NLI 為 context 在前；DeBERTa 先轉簡體）。
context 由前 5 個證據句組成：同一頁的句子放在一起、依原始句子順序排列，前面加上頁面標題。

直接讀取 submission 15 上傳版本的四個分類器權重與預測機率（以路徑指定）。先確認這些機率能重現 `submission-15.csv` 的標籤，
再**只對證據改變的 claim 重新推論**；證據沒變的 claim 沿用 submission 15 的機率，避免批次組成改變造成的數值差異。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
labels = ["supports", "refutes", "NOT ENOUGH INFO"]
label_to_id = {label.upper(): i for i, label in enumerate(labels)}

def label_accuracy(probabilities, data):
    predicted = probabilities.argmax(dim=1).tolist()
    return sum(labels[p].upper() == g.upper() for p, g in zip(predicted, data["label"])) / len(data)

def member_inputs(model_name, claims, contexts):
    """T2S 中的模型先轉簡體；EVIDENCE_FIRST 中的模型用 (context, claim)。"""
    claims, contexts = list(claims), list(contexts)
    if model_name in T2S:
        claims, contexts = [to_simplified(x) for x in claims], [to_simplified(x) for x in contexts]
    return (contexts, claims) if model_name in EVIDENCE_FIRST else (claims, contexts)

sub15_probs = {m: torch.load(OUTPUT_DIR / f, map_location="cpu", weights_only=True) for m, (_, f) in SUB15_CLASSIFIERS.items()}
sub15_csv = pd.read_csv(SUB15_SUBMISSION)
sub15_test_pred = [labels[i] for i in torch.stack([p["test"] for p in sub15_probs.values()]).mean(0).argmax(1).tolist()]
assert sub15_test_pred == sub15_csv["predicted_label"].tolist(), "submission 15 的機率無法重現 submission-15.csv"
print("submission 15 的機率重現 submission-15.csv 的全部 6,000 個標籤。")

changed = {"dev": [i for i, x in enumerate(changed_dev) if x] if USE_HOP else [],
           "test": [i for i, x in enumerate(changed_test) if x] if USE_HOP else []}
contexts = {"dev": dev_contexts, "test": test_contexts}
claims = {"dev": list(dev_df["claim"]), "test": list(test_df["claim"])}
dev_probabilities, test_probabilities, member_accuracy = {}, {}, {}
for model_name, (model_dir, _) in SUB15_CLASSIFIERS.items():
    probs = {split: sub15_probs[model_name][split].clone() for split in ("dev", "test")}
    if changed["dev"] or changed["test"]:
        cache_key = fingerprint("sub16b_classifier_v1", model_dir, {s: [(i, contexts[s][i]) for i in changed[s]] for s in changed})
        cache_path = OUTPUT_DIR / f"cls_probs_sub16b_{model_name.split('/')[-1]}_{cache_key}.pt"
        if REUSE_CACHED_PROBS and cache_path.exists():
            updates = torch.load(cache_path, map_location="cpu", weights_only=True)
        else:
            tok = AutoTokenizer.from_pretrained(OUTPUT_DIR / model_dir, local_files_only=True)
            member = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR / model_dir, dtype=torch.float32, local_files_only=True).to(device).eval()
            updates = {}
            for split in ("dev", "test"):
                ids = changed[split]
                updates[split] = (pair_logits(member, tok, *member_inputs(model_name, [claims[split][i] for i in ids],
                                                                         [contexts[split][i] for i in ids]),
                                              MAX_LENGTH, BATCH_SIZE * 8).softmax(1) if ids else torch.empty(0, 3))
            torch.save(updates, cache_path)
            del member
            if device.type == "cuda":
                torch.cuda.empty_cache()
        for split in ("dev", "test"):
            if changed[split]:
                probs[split][changed[split]] = updates[split]
    dev_probabilities[model_name], test_probabilities[model_name] = probs["dev"], probs["test"]
    member_accuracy[model_name] = label_accuracy(probs["dev"], dev_df)
    print(f"{model_name}: dev Accuracy {label_accuracy(sub15_probs[model_name]['dev'], dev_df):.4f} → {member_accuracy[model_name]:.4f}")
print(f"重新推論的 claim：dev {len(changed['dev'])}，test {len(changed['test'])}")'''))
cells.append(md("""### Ensemble Prediction

平均四個模型的機率，直接選機率最大的類別；四個成員固定全部採用，不加類別偏移量（與 submission 15 相同）。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
dev_probs = torch.stack(list(dev_probabilities.values())).mean(0)
test_probs = torch.stack(list(test_probabilities.values())).mean(0)
dev_predictions = [labels[i] for i in dev_probs.argmax(1).tolist()]
test_predictions = [labels[i] for i in test_probs.argmax(1).tolist()]
print("前 5 筆測試預測：", test_predictions[:5])'''))
cells.append(md(c(38)))
cells.append(code(c(39)))

# ---------------------------------------------------------------- 5
cells.append(md("""## 5. Validation：與 submission 15 比較

兩者使用相同的分類器；證據沒變的 claim 機率完全相同，因此差異只來自第二跳改變的證據。
另外列出多頁 claim 的 strict 分數，以及因證據改變而修正／變錯的題數。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
def complete(evidence):
    return torch.tensor([row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, evidence[i][:5])) for group in row.evidence)
        for i, row in enumerate(dev_df.itertuples())])
multi = torch.tensor(multi_page)
sub15_dev = torch.stack([p["dev"] for p in sub15_probs.values()]).mean(0)
arms = {"submission 15": (sub15_dev, base_dev_evidence), "submission 16b（本次）": (dev_probs, dev_evidence)}
metrics, hits = {"use_hop": bool(USE_HOP), "evidence_recall_at5": {"submission 15": base_r5, "hop": hop_r5},
                 "multi_page_recall_at5": {"submission 15": multi_recall(base_dev_evidence), "hop": multi_recall(hop_evidence["dev"])},
                 "slot5_replaced": {"dev": sum(changed_dev), "test": sum(changed_test)}}, {}
for name, (p, ev) in arms.items():
    pred = p.argmax(1)
    hits[name] = (pred == gold_ids) & complete(ev)
    metrics[name] = {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hits[name].sum()),
                     "cfever": hits[name].float().mean().item(), "multi_page_strict": int(hits[name][multi].sum()),
                     "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                         for i, l in enumerate(labels)}}
    r = metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {metrics[name]['accuracy']:.4f}  CFEVER {metrics[name]['cfever']:.4f} ({metrics[name]['strict_hits']}/3000)  "
          f"多頁 strict {metrics[name]['multi_page_strict']}/{int(multi.sum())}  recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}")
base, new = hits["submission 15"], hits["submission 16b（本次）"]
metrics["strict_fixed"], metrics["strict_broken"] = int((new & ~base).sum()), int((base & ~new).sum())
print("相對 submission 15：strict 修正", metrics["strict_fixed"], "題、變錯", metrics["strict_broken"], "題")
upload = USE_HOP and metrics["submission 16b（本次）"]["strict_hits"] >= metrics["submission 15"]["strict_hits"]
metrics["upload"] = bool(upload)
print("提交規則（採用第二跳且 strict 不低於 submission 15）：", "上傳 submission-16b.csv" if upload else "不上傳，保留 submission 15")
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")'''))
cells.append(md(c(42)))
cells.append(code(c(43)))

# ---------------------------------------------------------------- 6
cells.append(md("""## 6. 產生 submission.csv

提交檔需要 `id`、`predicted_label`、`predicted_evidence` 三欄。證據使用 `json.dumps()` 轉成合法 JSON 字串，NEI 的證據填 `[]`。
保持測試資料的 ID 與順序，輸出 `submission-16b.csv`，並列出與 submission 15 不同的標籤與證據數。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv(find_data_file("sample_submission.csv"))
submission = pd.DataFrame({
    "id": test_df["id"],
    "predicted_label": test_predictions,
    "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                           for label, evidence in zip(test_predictions, test_evidence)],
})
assert list(submission.columns) == list(sample_submission.columns)
assert submission["id"].tolist() == sample_submission["id"].tolist() == sub15_csv["id"].tolist()
output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"
submission.to_csv(output, index=False, encoding="utf-8")
print(output, submission["predicted_label"].value_counts().to_dict())
print("與 submission 15 不同：標籤", int((submission["predicted_label"] != sub15_csv["predicted_label"]).sum()),
      "題，證據欄位", int((submission["predicted_evidence"] != sub15_csv["predicted_evidence"]).sum()), "題")'''))

cells.append(md("""# Report — Submission 16b

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

Your private leaderboard score: **待公布後填入**

本報告對應 `NLP_HW3_NTHU_115065538_submission16b.ipynb` 與 `bert_student_output/submission-16b.csv`。執行完成後，依第 3～5 節的輸出填入標示「待填」的數字。

**評估範圍：** dev 共 3,000 題，supports、refutes、NOT ENOUGH INFO 各 1,000 題。Document／Evidence Recall 只計算 2,000 題可驗證 claim；
strict CFEVER 對 supports／refutes 同時要求標籤正確與前 5 句包含一組完整證據，NEI 只要求標籤正確。

---

## 1. Describe your method for retrieving Wikipedia documents and report Recall@N

**方法：標題比對（30 頁）與 fine-tuned BGE-M3（20 頁）混合檢索，再以句子分數重排頁面；第二跳以超連結補上第二個頁面。**

| 方法 | Recall@1 | Recall@5 | Recall@10 | 其他範圍 |
|---|---:|---:|---:|---:|
| 標題比對 | 0.4875 | 0.8160 | 0.8540 | @30：0.8635 |
| Dense（fine-tuned） | 0.7870 | 0.9025 | 0.9185 | @20：0.9325 |
| 混合候選全部頁面 | — | — | — | 0.9500 |
| 句子分數重排後（submission 15） | 0.8585 | 0.9395 | 0.9440 | — |
| **加上超連結第二跳** | 待填 | 待填 | 待填 | — |

## 2. Describe your method for retrieving evidence and report Recall@N

**方法：字元 bigram 預篩 100 句，兩個 cross-encoder（RoBERTa-large、Erlangshen-DeBERTa-v2-710M）打分並平均；再以超連結第二跳取代第 5 句。**

| 證據 | Recall@1 | Recall@5 | Recall@10 | 多頁 claim R@5 |
|---|---:|---:|---:|---:|
| 平均 re-ranker（submission 15） | 0.5015 | 0.8955 | 0.9215 | 0.406 |
| **＋超連結第二跳** | 待填 | 待填 | 待填 | 待填 |

- 第二跳候選上限（前 5 句 ∪ 第二跳候選句）：待填。第 5 句被取代：dev 待填、test 待填。

## 3. Describe your classification method and report Accuracy

**方法：submission 15 的四模型 ensemble**（RoBERTa-large、MacBERT-large、Erlangshen-NLI、Erlangshen-DeBERTa-710M），平均機率，不加類別偏移量；
訓練資料為標準證據優先的 context 加上 data augmentation（共 33,255 筆、三類平衡），context 由平均 re-ranker 產生。本次不重新訓練，只對證據改變的 claim 重新推論。

| | submission 15 | submission 16b |
|---|---:|---:|
| Classification Accuracy | 0.7850 | 待填 |

## 4. Additional analysis

| dev | submission 15 | submission 16b |
|---|---:|---:|
| Strict CFEVER | 0.7530 | 待填 |
| 多頁 claim strict | 70/244 | 待填 |
| strict 修正／變錯 | — | 待填 |

- 為什麼用超連結：在 128 個標準證據頁面完全沒進前 5 句的 dev claim 中，57 個缺少的頁面就連結自自己的前 3 句證據；每個 claim 平均只連到約 6 個頁面，比以標題比對找實體（submission 11b／12）精確得多。
- 限制：第二跳句子仍以「claim 與句子」的相關性打分，第二個頁面的證據句常常與 claim 字面上不相近，因此上限中只有一部分能真正排進前 5 句。

## 5. Generative AI Usage Statement

本 notebook 使用 Claude（Anthropic，透過 Claude Code）協助撰寫與修改程式及說明，修改過的程式格開頭皆有註明。所有模型皆為參數少於 1B 的 encoder，未使用 LLM 產生預測。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024. [官方專案](https://github.com/IKMLab/CFEVER)
- [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)
- [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)
- [hfl/chinese-macbert-large](https://huggingface.co/hfl/chinese-macbert-large)
- [IDEA-CCNL/Erlangshen-Roberta-330M-NLI](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-NLI)
- [IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese](https://huggingface.co/IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese)
- [OpenCC](https://github.com/BYVoid/OpenCC)"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'nlp-hw3 (3.11.15)', 'language': 'python', 'name': 'python3'},
                                                'language_info': {'name': 'python', 'version': '3.11.15'}})
out = ROOT / 'NLP_HW3_NTHU_115065538_submission16b.ipynb'
assert not out.exists()
for cc in nb.cells:
    if cc.cell_type == 'code': compile(cc.source, 'cell', 'exec')
nbf.write(nb, out)
print('wrote', out, len(nb.cells), 'cells; all code compiles')
