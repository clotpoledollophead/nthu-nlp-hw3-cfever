"""Generate NLP_HW3_NTHU_115065538_submission17.ipynb (sub-4 layout): sub 16b evidence + classifiers retrained on hop contexts."""
import json, nbformat as nbf
from pathlib import Path
ROOT = Path('/workspace/S115065538/nthu-nlp-hw3-cfever')
s15 = json.loads((ROOT / 'past_notebooks/submission15-16/NLP_HW3_NTHU_115065538_submission15.ipynb').read_text())
s16b = json.loads((ROOT / 'past_notebooks/submission15-16/NLP_HW3_NTHU_115065538_submission16b.ipynb').read_text())
def c15(i): return ''.join(s15['cells'][i]['source'])
def cb(i): return ''.join(s16b['cells'][i]['source'])
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
def R(text, old, new):
    assert old in text, old[:80]
    return text.replace(old, new, 1)
cells = []

cells.append(md("""# CFEVER：三階段事實查核作業

本作業的三個階段：

1. **Document Retrieval**：混合檢索。標題比對取前 30 頁，加上 fine-tune 過的 `BAAI/bge-m3` dense retriever 取前 20 頁，兩份清單合併（與 submission 6／14／15／16b 相同）。
2. **Evidence Retrieval**：字元 bigram 快速篩選 100 句後，用兩個 cross-encoder re-ranker（RoBERTa-large、Erlangshen-DeBERTa-v2-710M）打分並平均，取前 5 句；
   再以 Wikipedia 超連結第二跳取代第 5 句（與 submission 16b 相同，程式會檢查 dev／test 證據逐筆相同）。
3. **Classification**：四個模型的 ensemble（RoBERTa-large、MacBERT-large、Erlangshen-NLI、Erlangshen-DeBERTa-710M），平均機率，不加類別偏移量。

**本次唯一的改變（相對 submission 16b）：以「含第二跳」的 context 重新訓練四個分類器。**
submission 16b 的分類器（submission 15 的權重）是用沒有第二跳的 context 訓練的，但 dev／test 的第 5 句有約三分之一被第二跳句子取代，訓練與推論的 context 來源不一致。
submission 15 曾以同樣的方式（讓訓練 context 與推論 context 來自同一個 re-ranker）在 dev strict 上 +12 題。
這裡對 24,012 筆訓練 claim 也做相同的第二跳，再以 submission 6 的流程（標準證據優先、data augmentation 補齊三類）建立訓練資料。

另外修正 `gold_first_evidence` 的排序：沒有被 re-ranker 排到的標準證據句原本依 Python set 的順序排列，每次執行可能不同（submission 16 因此重新訓練了 submission 15 的分類器）；
現在以（名次, 頁面, 句子編號）排序，結果可重現。

**事先決定的規則**：strict dev 至少比 submission 16b（0.7557，2267 題）高 0.003（9 題，即 ≥ 2276 題）才上傳 `submission-17.csv`；否則保留 submission 16b。
「submission 16b＋17 八模型平均」只作為參考另存 CSV，不是本次預先決定的提交版本。

請由上而下執行（使用 **nlp-hw3** kernel）。所有模型皆為參數少於 1B 的 encoder，不使用 LLM。
預估時間（A6000）：訓練集第二跳打分約 20～30 分鐘（submission 15 的訓練集分數會自動重用）、四個分類器約 4～5 小時；已存的分數、權重與機率會自動重用，中斷後可重跑。
本 notebook 在 Claude（Anthropic 的生成式 AI）協助下完成，修改過的程式格開頭皆有註明。

此檔為 **submission17** 版本。"""))

# ---------------------------------------------------------------- 1
cells.append(md(cb(1)))
cells.append(code(cb(2)))
params = cb(3)
params = R(params, '# Modified with help from Claude (Anthropic): submission 16b parameters (sub-15 models frozen + hyperlink second hop).',
           '# Modified with help from Claude (Anthropic): submission 17 parameters (sub-16b evidence + classifiers retrained on hop contexts).')
params = R(params, 'EXPERIMENT_TAG = "submission-16b"', 'EXPERIMENT_TAG = "submission-17"')
params = R(params, '# Submission 16b：檢索、re-ranker、分類器全部沿用 submission 15；只新增超連結第二跳。',
           '# Submission 17：檢索、re-ranker、第二跳全部沿用 submission 16b；以含第二跳的 context 重新訓練四個分類器。')
params = R(params, '# submission 15 實際上傳版本所用的分類器權重與預測機率（直接指定路徑，不依 fingerprint 搜尋）',
           '# submission 15 上傳版本的分類器（submission 16b 沿用），用來重建 submission 16b 的機率作為對照組')
params = R(params, 'HOP_MIN_GAIN = 0.005    # dev Evidence Recall@5 至少提升這麼多才採用',
           '''HOP_MIN_GAIN = 0.005    # dev Evidence Recall@5 至少提升這麼多才採用（submission 16b 已採用）
SUB16B_EVIDENCE = OUTPUT_DIR / "past_submissions/submission-16b/submission-16b-evidence.json"
SUB16B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-16b/submission-16b.csv"
UPLOAD_MIN_GAIN = 9     # strict dev 至少比 submission 16b 多 9 題（0.003）才上傳''')
params = R(params, 'for path in [PINNED_EMBEDDINGS, SUB14_EVIDENCE, SUB14_SUBMISSION, SUB15_SUBMISSION]:',
           'for path in [PINNED_EMBEDDINGS, SUB14_EVIDENCE, SUB14_SUBMISSION, SUB15_SUBMISSION, SUB16B_EVIDENCE, SUB16B_SUBMISSION]:')
cells.append(code(params))
cells.append(md(c15(4)))
cells.append(code(cb(5)))

# ---------------------------------------------------------------- 2 (train claims too, as in sub 15)
for i in range(6, 13):
    cells.append((md if s15['cells'][i]['cell_type'] == 'markdown' else code)(c15(i)))
cells.append(code(c15(13)))
cells.append(md(R(c15(14), '訓練集 claim 也需要候選頁面，因為分類器的訓練 context 來自 re-ranker 對訓練 claim 的排序。',
                  '訓練集 claim 也需要候選頁面，因為分類器的訓練 context 來自 re-ranker（含第二跳）對訓練 claim 的排序。')))
cells.append(code(c15(15)))
cells.append(code(c15(16)))
cells.append(md(c15(17)))
cells.append(code(c15(18)))

# ---------------------------------------------------------------- 3
cells.append(md("""## 3. Evidence Retrieval：從頁面挑選句子

第一階段回答「看哪些頁面」，第二階段回答「使用哪些句子」。讀取候選頁面的所有句子，並保留 Wikipedia 的原始句子編號。

1. **快速篩選**：用 claim 與「標題＋句子」共有的字元 bigram 數量打分，保留前 `SENT_PRESELECT`（100）句。
2. **Re-ranker**：兩個 cross-encoder 為每個候選句打分，標準化後相加，取前 5 句（與 submission 14／15 相同）。
3. **超連結第二跳**：與 submission 16b 相同（3.3 節）。
4. **訓練集也做相同的排序與第二跳**（3.4 節，新）：分類器的訓練 context 由此產生。"""))
cells.append(code(c15(20)))
cells.append(md(c15(21)))
cells.append(code(cb(22)))

cells.append(md("""### 3.1 兩個 re-ranker 打分（沿用 submission 14／15 的權重與快取）

分數依「checkpoint＋輸入」的 fingerprint 快取，dev／test 直接讀取 submission 14 存下的分數；訓練集在 3.4 節打分（讀取 submission 15 存下的分段快取）。"""))
score = cb(24)
score = R(score, '''RERANKERS = [''', '''def scored_train(name, model_dir, model, tok, simplified, candidates, split="train", prefix="sub15", chunk=2000):
    """訓練集分段打分，每段各自快取（prefix="sub15" 時讀取 submission 15 的快取）。"""
    claims = list(train_df["claim"])
    out = []
    for start in range(0, len(claims), chunk):
        out += scored_cache(name, model_dir, f"{split}{start:05d}", claims[start:start + chunk],
                            candidates[start:start + chunk], model, tok, simplified, prefix=prefix)
    print(f"{name}: {split} scored {len(out)}/{len(claims)}")
    return out

RERANKERS = [''')
cells.append(code(score))

cells.append(md(cb(25)))
cells.append(code(cb(26)))

cells.append(md(cb(27).replace('### 3.3 超連結第二跳（新）', '### 3.3 超連結第二跳（與 submission 16b 相同）')))
hop = cb(28)
hop = R(hop, 'anchors = {(p, s) for ranked in dev_ranked + test_ranked for p, s in ranked[:HOP_FROM_TOP]}\nsentence_links = load_sentence_links({p for p, _ in anchors})',
        'anchors = {(p, s) for ranked in dev_ranked + test_ranked for p, s in ranked[:HOP_FROM_TOP]}\nsentence_links = load_sentence_links({p for p, _ in anchors})   # 3.4 節再加入訓練集的連結')
hop = R(hop, "print(f\"規則：提升 {hop_r5 - base_r5:+.4f}，門檻 +{HOP_MIN_GAIN} → {'採用第二跳' if USE_HOP else '不採用（證據與 submission 15 相同，不需上傳）'}\")",
        '''print(f"規則：提升 {hop_r5 - base_r5:+.4f}，門檻 +{HOP_MIN_GAIN} → {'採用第二跳' if USE_HOP else '不採用'}")
sub16b_evidence = json.loads(SUB16B_EVIDENCE.read_text(encoding="utf-8"))
assert USE_HOP and sub16b_evidence["use_hop"], "submission 16b 採用了第二跳，這裡也應採用"
assert hop_evidence["dev"] == sub16b_evidence["dev_evidence"], "dev 證據與 submission 16b 不同"
assert hop_evidence["test"] == sub16b_evidence["test_evidence"], "test 證據與 submission 16b 不同"
print("dev／test 第二跳證據與 submission 16b 逐筆相同。")''')
hop = '# Modified with help from Claude (Anthropic): submission-16b hop cell, now checked against the sub-16b evidence.\n' + hop
# final_ranking is needed by 3.4, which runs before the final-evidence cell: define it here.
hop += '''

def final_ranking(top5, ranked):
    """最終前 5 句＋其餘原始排序。"""
    return top5 + [x for x in ranked if x not in top5]'''
cells.append(code(hop))

cells.append(md("""### 3.4 訓練集的排序與第二跳（新）

1. 兩個 re-ranker 為 24,012 筆訓練 claim 的 100 個候選句打分（讀取 submission 15 的分段快取），以 dev 標準化常數平均。
2. 用與 dev／test **完全相同的規則**做第二跳：前 3 句的超連結 → 連結頁面 → bigram 篩選 20 句 → 兩個 re-ranker 打分 → 最高分高於第 5 句時取代第 5 句。
   第二跳句子的分數另存為 `rerank_scores_sub17_*_trainhop*`（每 2,000 筆一段）。
3. 每個訓練 claim 的排序改為「第二跳後的前 5 句＋其餘原始排序」，第 4 節由此建立訓練 context。

re-ranker 是用訓練 claim 訓練的，所以訓練集的排序比 dev 準；submission 6 起的分類器訓練資料都有同樣的性質，這裡保持一致。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
for name, model_dir, simplified in RERANKERS:
    model, tok = load_reranker(model_dir)
    scored[name]["train"] = scored_train(name, model_dir, model, tok, simplified, train_candidates)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
train_base_scored = [averaged(a, b) for a, b in zip(scored["roberta"]["train"], scored["deberta"]["train"])]
train_base_ranked = to_ranked(train_base_scored)
assert len(train_base_ranked) == len(train_df)

# 訓練集的第二跳：與 dev／test 相同的規則
train_anchors = {(p, s) for ranked in train_base_ranked for p, s in ranked[:HOP_FROM_TOP]}
sentence_links.update(load_sentence_links({p for p, _ in train_anchors} - {p for p, _ in anchors}))
train_hop_pages = [hop_pages(r) for r in train_base_ranked]
load_page_sentences({p for pages in train_hop_pages for p in pages})
train_hop_candidates = [preselect_sentences(c, pages, HOP_SENTENCES) for c, pages in zip(train_df["claim"], train_hop_pages)]
print(f"訓練集第二跳頁面數：平均 {np.mean(list(map(len, train_hop_pages))):.1f}；有候選句的 claim {sum(map(bool, train_hop_candidates))}/{len(train_df)}")
train_hop_scored = {}
for name, model_dir, simplified in RERANKERS:
    model, tok = load_reranker(model_dir)
    train_hop_scored[name] = scored_train(name, model_dir, model, tok, simplified, train_hop_candidates, split="trainhop", prefix="sub17")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
train_hop_avg = [averaged(a, b) for a, b in zip(train_hop_scored["roberta"], train_hop_scored["deberta"])]
train_top5 = [apply_hop(own, hop) for own, hop in zip(train_base_scored, train_hop_avg)]
train_ranked = [final_ranking(top5, ranked) for top5, ranked in zip(train_top5, train_base_ranked)]
changed_train = [top5 != ranked[:EVIDENCE_TOP_K] for top5, ranked in zip(train_top5, train_base_ranked)]
print(f"訓練集第 5 句被取代：{sum(changed_train)}/{len(train_df)}")
print(f"訓練集 Evidence Recall@5（僅供參考，re-ranker 見過這些 claim）：{evidence_recall(train_base_ranked, train_df, 5):.4f} → {evidence_recall(train_ranked, train_df, 5):.4f}")'''))

cells.append(md(cb(29)))
final = cb(30)
final = R(final, '''def final_ranking(top5, ranked):
    return top5 + [x for x in ranked if x not in top5]
''', '')
final = R(final, '"source": "sub15 evidence + hyperlink second hop" if USE_HOP else "sub15 evidence (hop not adopted)"',
          '"source": "sub16b evidence (sub15 evidence + hyperlink second hop)"')
final = '# Modified with help from Claude (Anthropic): submission-16b final evidence (final_ranking moved to the hop cell).\n' + final
cells.append(code(final))

# ---------------------------------------------------------------- 4
cls_md = c15(31)
cls_md = R(cls_md, "## 4. Classification：四個模型的 Ensemble（以新 re-ranker 的 context 重新訓練）",
           "## 4. Classification：四個模型的 Ensemble（以含第二跳的 context 重新訓練）")
cls_md = R(cls_md, "**本次的 re-ranker 改為第 3.2 節的平均 re-ranker**，與 dev／test 使用的完全相同（submission 6／14 的分類器用的是 submission 6 的 RoBERTa re-ranker）：",
           "**本次的排序改為第 3.4 節「平均 re-ranker＋超連結第二跳」**，與 dev／test 使用的完全相同（submission 15／16b 的分類器用的是沒有第二跳的排序）：")
cells.append(md(cls_md))
recipe = c15(32)
recipe = R(recipe, '''def gold_first_evidence(group, ranked):
    """標準證據依 re-ranker 的名次排在最前面；沒被選到的排在其後，再補上 re-ranker 的其他句子。"""
    rank_of = {tuple(e): r for r, e in enumerate(ranked)}
    gold = sorted({(item[2], item[3]) for item in group}, key=lambda g: rank_of.get(g, len(ranked)))''',
'''def gold_first_evidence(group, ranked):
    """標準證據依 re-ranker 的名次排在最前面；沒被選到的排在其後，再補上 re-ranker 的其他句子。
    名次相同（都沒被選到）時依（頁面, 句子編號）排序，不依 set 的順序，結果可重現。"""
    rank_of = {tuple(e): r for r, e in enumerate(ranked)}
    gold = sorted({(item[2], item[3]) for item in group}, key=lambda g: (rank_of.get(g, len(ranked)), g))''')
recipe = R(recipe, '# Written with help from Claude (Anthropic), a generative AI assistant.\n',
           '# Modified with help from Claude (Anthropic): submission-6 recipe on hop rankings; deterministic gold order.\n# Written with help from Claude (Anthropic), a generative AI assistant.\n')
cells.append(code(recipe))

cells.append(md(R(R(c15(34), '把機率存到 `OUTPUT_DIR/cls_probs_sub15_<模型>_<fingerprint>.pt`，權重存到 `cls_model_sub15_<模型>_<fingerprint>/`',
                    '把機率存到 `OUTPUT_DIR/cls_probs_sub17_<模型>_<fingerprint>.pt`，權重存到 `cls_model_sub17_<模型>_<fingerprint>/`'),
                  '訓練設定與 submission 6／13 相同', '訓練設定與 submission 6／13／15 相同')))
train = c15(35)
train = R(train, 'train_fp = fingerprint("sub15", model_name,', 'train_fp = fingerprint("sub17", model_name,')
train = R(train, 'model_dir = OUTPUT_DIR / f"cls_model_sub15_{short_name}_{train_fp}"', 'model_dir = OUTPUT_DIR / f"cls_model_sub17_{short_name}_{train_fp}"')
train = R(train, 'cache_path = OUTPUT_DIR / f"cls_probs_sub15_{short_name}_', 'cache_path = OUTPUT_DIR / f"cls_probs_sub17_{short_name}_')
train = R(train, '# Modified with help from Claude (Anthropic): submission-6 training loop with a fourth member (t2s input, float32 load).',
          '# Modified with help from Claude (Anthropic): submission-15 training loop, sub17 file names.')
cells.append(code(train))
cells.append(md(c15(36)))
cells.append(code(c15(37)))
cells.append(md(cb(35)))
cells.append(code(cb(36)))

# ---------------------------------------------------------------- 5
cells.append(md("""## 5. Validation：與 submission 16b 比較

**對照組 submission 16b**：同樣的 dev／test 證據（3.3 節已檢查逐筆相同），分類器為 submission 15 的權重（沒有第二跳的訓練 context）。
其機率由 submission 15 的機率加上 submission 16b 對證據改變的 claim 重新推論的結果重建，並檢查能重現 `submission-16b.csv` 的全部標籤。
因為證據相同，兩者的差異只來自分類器的訓練資料。

另外列出「submission 16b＋17 八模型平均」作為參考（每種模型兩份不同訓練資料的 ensemble），它不是本次預先決定的提交版本，只另存一份 CSV 供比較。

提交規則（事先固定）：submission 17 的 strict 題數 ≥ submission 16b ＋ `UPLOAD_MIN_GAIN`（9 題）才上傳。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
import glob
gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
evidence_found = torch.tensor([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])
multi = torch.tensor(multi_page)

# 重建 submission 16b 的機率：submission 15 的機率，證據改變的 claim 換成 submission 16b 的重新推論結果。
changed_idx = {"dev": [i for i, x in enumerate(changed_dev) if x], "test": [i for i, x in enumerate(changed_test) if x]}
sub16b_probs = {}
for model_name, (_, probs_file) in SUB15_CLASSIFIERS.items():
    probs = torch.load(OUTPUT_DIR / probs_file, map_location="cpu", weights_only=True)
    files = glob.glob(str(OUTPUT_DIR / f"cls_probs_sub16b_{model_name.split('/')[-1]}_*.pt"))
    assert len(files) == 1, files
    updates = torch.load(files[0], map_location="cpu", weights_only=True)
    for split in ("dev", "test"):
        probs[split] = probs[split].clone()
        probs[split][changed_idx[split]] = updates[split]
    sub16b_probs[model_name] = probs
sub16b_csv = pd.read_csv(SUB16B_SUBMISSION)
sub16b_test = torch.stack([p["test"] for p in sub16b_probs.values()]).mean(0)
assert [labels[i] for i in sub16b_test.argmax(1).tolist()] == sub16b_csv["predicted_label"].tolist(), "無法重現 submission-16b.csv"
print("重建的 submission 16b 機率重現 submission-16b.csv 的全部 6,000 個標籤。")

arms = {
    "submission 16b（對照）": {s: torch.stack([sub16b_probs[m][s] for m, _ in ENSEMBLE]).mean(0) for s in ("dev", "test")},
    "submission 17（本次）": {"dev": dev_probs, "test": test_probs},
    "submission 16b＋17 八模型平均（參考）": {s: torch.stack([sub16b_probs[m][s] for m, _ in ENSEMBLE]
                                                + [(dev_probabilities if s == "dev" else test_probabilities)[m] for m, _ in ENSEMBLE]).mean(0)
                                     for s in ("dev", "test")},
}
def summary(dev_p):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & evidence_found
    return hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()),
                 "cfever": hit.float().mean().item(), "multi_page_strict": int(hit[multi].sum()),
                 "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)}}
print("單一模型 dev Accuracy（submission 16b → 17）：")
for m, _ in ENSEMBLE:
    print(f"  {m:46s} {label_accuracy(sub16b_probs[m]['dev'], dev_df):.4f} → {member_accuracy[m]:.4f}")
metrics, hits = {}, {}
for name, p in arms.items():
    hits[name], metrics[name] = summary(p["dev"])
    r = metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {metrics[name]['accuracy']:.4f}  CFEVER {metrics[name]['cfever']:.4f} "
          f"({metrics[name]['strict_hits']}/3000)  多頁 strict {metrics[name]['multi_page_strict']}/{int(multi.sum())}  "
          f"recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}")
base, new = hits["submission 16b（對照）"], hits["submission 17（本次）"]
metrics["strict_fixed_vs_sub16b"], metrics["strict_broken_vs_sub16b"] = int((new & ~base).sum()), int((base & ~new).sum())
print("相對 submission 16b：strict 修正", metrics["strict_fixed_vs_sub16b"], "題、變錯", metrics["strict_broken_vs_sub16b"], "題")
need = metrics["submission 16b（對照）"]["strict_hits"] + UPLOAD_MIN_GAIN
upload = metrics["submission 17（本次）"]["strict_hits"] >= need
metrics["upload"] = bool(upload)
print(f"提交規則（strict ≥ {need}）：", "上傳 submission-17.csv" if upload else "不上傳，保留 submission 16b")
confusion = pd.crosstab(pd.Series([labels[i] for i in gold_ids.tolist()], name="標準"),
                        pd.Series(dev_predictions, name="預測")).reindex(index=labels, columns=labels, fill_value=0)
print(confusion)
metrics["confusion"] = confusion.to_dict()
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")'''))
cells.append(md(cb(39)))
cells.append(code(cb(40)))

# ---------------------------------------------------------------- 6
cells.append(md("""## 6. 產生 submission.csv

提交檔需要 `id`、`predicted_label`、`predicted_evidence` 三欄。證據使用 `json.dumps()` 轉成合法 JSON 字串，NEI 的證據填 `[]`。
保持測試資料的 ID 與順序。提交檔為 `submission-17.csv`；八模型平均另存為 `submission-17-eight-model.csv`，僅供比較。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv(find_data_file("sample_submission.csv"))
for name, filename in [("submission 17（本次）", f"{EXPERIMENT_TAG}.csv"),
                       ("submission 16b＋17 八模型平均（參考）", f"{EXPERIMENT_TAG}-eight-model.csv")]:
    predictions = [labels[i] for i in arms[name]["test"].argmax(1).tolist()]
    submission = pd.DataFrame({
        "id": test_df["id"],
        "predicted_label": predictions,
        "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                               for label, evidence in zip(predictions, test_evidence)],
    })
    assert list(submission.columns) == list(sample_submission.columns)
    assert submission["id"].tolist() == sample_submission["id"].tolist() == sub16b_csv["id"].tolist()
    submission.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8")
    print(OUTPUT_DIR / filename, submission["predicted_label"].value_counts().to_dict(),
          "與 submission 16b 不同的標籤：", int((submission["predicted_label"] != sub16b_csv["predicted_label"]).sum()))'''))

cells.append(md("""# Report — Submission 17

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

Your private leaderboard score: **待公布後填入**

本報告對應 `NLP_HW3_NTHU_115065538_submission17.ipynb` 與 `bert_student_output/submission-17.csv`。執行完成後，依第 3～5 節的輸出填入標示「待填」的數字。

**評估範圍：** dev 共 3,000 題，supports、refutes、NOT ENOUGH INFO 各 1,000 題。Document／Evidence Recall 只計算 2,000 題可驗證 claim；
strict CFEVER 對 supports／refutes 同時要求標籤正確與前 5 句包含一組完整證據，NEI 只要求標籤正確。

---

## 1. Describe your method for retrieving Wikipedia documents and report Recall@N

**方法：標題比對（30 頁）與 fine-tuned BGE-M3（20 頁）混合檢索，再以句子分數重排頁面；超連結第二跳補上第二個頁面。**（與 submission 16b 相同）

| 方法 | Recall@1 | Recall@5 | Recall@10 | 其他範圍 |
|---|---:|---:|---:|---:|
| 標題比對 | 0.4875 | 0.8160 | 0.8540 | @30：0.8635 |
| Dense（fine-tuned） | 0.7870 | 0.9025 | 0.9185 | @20：0.9325 |
| 混合候選全部頁面 | — | — | — | 0.9500 |
| 句子分數重排＋超連結第二跳 | 0.8585 | 0.9535 | 0.9575 | — |

## 2. Describe your method for retrieving evidence and report Recall@N

**方法：字元 bigram 預篩 100 句，兩個 cross-encoder（RoBERTa-large、Erlangshen-DeBERTa-v2-710M）打分並平均；再以超連結第二跳取代第 5 句。**（與 submission 16b 相同）

| 證據 | Recall@1 | Recall@5 | Recall@10 | 多頁 claim R@5 |
|---|---:|---:|---:|---:|
| 平均 re-ranker | 0.5015 | 0.8955 | 0.9215 | 0.406 |
| **＋超連結第二跳** | 0.5015 | 0.9030 | 0.9325 | 0.488 |

## 3. Describe your classification method and report Accuracy

**方法：四個模型平均機率的 ensemble；本次以含第二跳的 context 重新訓練四個模型。**
訓練資料沿用 submission 6 的流程（標準證據優先、移除證據產生 NEI、改數字／反義詞／否定產生 refutes，三類各 11,085 筆，共 33,255 筆），
context 中的非標準證據句與 NEI 的 context 改由「平均 re-ranker＋超連結第二跳」選出，與 dev／test 一致。訓練集第 5 句被取代：**待填**。

| 分類器 | submission 16b dev Accuracy | submission 17 dev Accuracy |
|---|---:|---:|
| RoBERTa-large | 0.7567 | 待填 |
| MacBERT-large | 0.7647 | 待填 |
| Erlangshen-NLI | 0.7713 | 待填 |
| Erlangshen-DeBERTa-710M | 0.7780 | 待填 |
| **四模型平均** | 0.7850 | **待填** |

## 4. Additional analysis

| dev | submission 16b | submission 17 |
|---|---:|---:|
| Classification Accuracy | 0.7850 | 待填 |
| Strict CFEVER | 0.7557 | 待填 |
| 多頁 claim strict | 86/244 | 待填 |
| strict 修正／變錯（相對 submission 16b） | — | 待填 |

- 混淆矩陣與各類別 recall：待填（第 5 節輸出）。
- 八模型平均（參考，非預先決定的提交版本）：待填。
- 限制：re-ranker 是用訓練 claim 訓練的，訓練集的排序比 dev 準，訓練 context 中的證據品質仍高於推論時；submission 6 起即是如此。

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
out = ROOT / 'NLP_HW3_NTHU_115065538_submission17.ipynb'
assert not out.exists()
for cc in nb.cells:
    if cc.cell_type == 'code': compile(cc.source, 'cell', 'exec')
nbf.write(nb, out)
print('wrote', out, len(nb.cells), 'cells; all code compiles')
