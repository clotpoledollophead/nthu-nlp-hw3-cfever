"""Generate NLP_HW3_NTHU_115065538_submission17b.ipynb (sub-4 layout): sub 16b evidence + 8-model seed ensemble (no training)."""
import json, nbformat as nbf
from pathlib import Path
ROOT = Path('/workspace/S115065538/nthu-nlp-hw3-cfever')
s16b = json.loads((ROOT / 'past_notebooks/submission15-16/NLP_HW3_NTHU_115065538_submission16b.ipynb').read_text())
def cb(i): return ''.join(s16b['cells'][i]['source'])
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
def R(text, old, new):
    assert old in text, old[:80]
    return text.replace(old, new, 1)
cells = []

cells.append(md("""# CFEVER：三階段事實查核作業

本作業的三個階段：

1. **Document Retrieval**：混合檢索。標題比對取前 30 頁，加上 fine-tune 過的 `BAAI/bge-m3` dense retriever 取前 20 頁，兩份清單合併（與 submission 16b 相同）。
2. **Evidence Retrieval**：字元 bigram 快速篩選 100 句後，用兩個 cross-encoder re-ranker 打分並平均，取前 5 句，再以 Wikipedia 超連結第二跳取代第 5 句
   （與 submission 16b 相同，程式會檢查 dev／test 證據逐筆相同）。
3. **Classification**：**八個分類器的 ensemble**（新），平均機率，不加類別偏移量。

**本次唯一的改變（相對 submission 16b）：每種分類器用兩份獨立訓練的權重（seed ensemble）。**
submission 16 執行時，因 `gold_first_evidence` 的排序依 Python set 的順序，訓練資料有 1 筆 context 不同，submission 15 的四個分類器因此被完整重新訓練了一次。
這四個重新訓練的模型與原本的模型在 dev 上只有 90～93% 的預測相同：同樣的設定、不同的訓練過程，犯的錯不完全一樣。
把兩份權重平均（RoBERTa-large、MacBERT-large、Erlangshen-NLI、Erlangshen-DeBERTa-710M 各兩份，共八個）可以降低單次訓練的隨機性。
先前 submission 14＋15 的八模型平均在 dev strict 上比 submission 15 多 3 題。

不需要訓練：兩組分類器在 submission 15 證據上的機率都已存檔，只對第二跳改變證據的 claim（dev 960、test 1,880 題）重新推論。
mDeBERTa（submission 16 的第五個成員，單一模型 0.756）不加入。

**事先決定的規則**：strict dev 至少比 submission 16b（0.7557，2267 題）高 0.003（9 題，即 ≥ 2276 題）才上傳 `submission-17b.csv`；否則保留 submission 16b。

請由上而下執行（使用 **nlp-hw3** kernel）。所有模型皆為參數少於 1B 的 encoder，不使用 LLM。預估約 30～45 分鐘（讀取 Wikipedia、八個分類器各推論約 2,800 題）。
可與 submission 17 同時執行（輸出檔名不同）。
本 notebook 在 Claude（Anthropic 的生成式 AI）協助下完成，修改過的程式格開頭皆有註明。

此檔為 **submission17b** 版本。"""))

# ---------------------------------------------------------------- 1
cells.append(md(cb(1)))
cells.append(code(cb(2)))
params = cb(3)
params = R(params, '# Modified with help from Claude (Anthropic): submission 16b parameters (sub-15 models frozen + hyperlink second hop).',
           '# Modified with help from Claude (Anthropic): submission 17b parameters (sub-16b evidence + 8-model seed ensemble).')
params = R(params, 'EXPERIMENT_TAG = "submission-16b"', 'EXPERIMENT_TAG = "submission-17b"')
params = R(params, '# Submission 16b：檢索、re-ranker、分類器全部沿用 submission 15；只新增超連結第二跳。',
           '# Submission 17b：檢索、re-ranker、第二跳全部沿用 submission 16b；分類器改為兩組權重共八個模型。')
params = R(params, 'HOP_MIN_GAIN = 0.005    # dev Evidence Recall@5 至少提升這麼多才採用',
           '''HOP_MIN_GAIN = 0.005    # dev Evidence Recall@5 至少提升這麼多才採用（submission 16b 已採用）
# 第二組權重：submission 16 執行時重新訓練的 submission 15 分類器（相同設定，獨立的訓練過程）
RETRAINED_CLASSIFIERS = {
    "hfl/chinese-roberta-wwm-ext-large": ("cls_model_sub15r_chinese-roberta-wwm-ext-large_886cae00502b",
                                          "cls_probs_sub15r_chinese-roberta-wwm-ext-large_418dabf729f5.pt"),
    "hfl/chinese-macbert-large": ("cls_model_sub15r_chinese-macbert-large_5c7cb3ceb064",
                                  "cls_probs_sub15r_chinese-macbert-large_23e261cffc3f.pt"),
    "IDEA-CCNL/Erlangshen-Roberta-330M-NLI": ("cls_model_sub15r_Erlangshen-Roberta-330M-NLI_be2c2cbd829f",
                                              "cls_probs_sub15r_Erlangshen-Roberta-330M-NLI_b034f6d4ce0f.pt"),
    "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": ("cls_model_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_f4627bf42fa8",
                                                     "cls_probs_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_ddc5919ca056.pt"),
}
SUB16B_EVIDENCE = OUTPUT_DIR / "past_submissions/submission-16b/submission-16b-evidence.json"
SUB16B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-16b/submission-16b.csv"
UPLOAD_MIN_GAIN = 9     # strict dev 至少比 submission 16b 多 9 題（0.003）才上傳''')
params = R(params, 'for model_dir, probs_file in SUB15_CLASSIFIERS.values():',
           'for model_dir, probs_file in list(SUB15_CLASSIFIERS.values()) + list(RETRAINED_CLASSIFIERS.values()):')
params = R(params, 'for path in [PINNED_EMBEDDINGS, SUB14_EVIDENCE, SUB14_SUBMISSION, SUB15_SUBMISSION]:',
           'for path in [PINNED_EMBEDDINGS, SUB14_EVIDENCE, SUB14_SUBMISSION, SUB15_SUBMISSION, SUB16B_EVIDENCE, SUB16B_SUBMISSION]:')
cells.append(code(params))

# ---------------------------------------------------------------- 2, 3: identical to sub 16b
for i in range(4, 28):
    cells.append((md if s16b['cells'][i]['cell_type'] == 'markdown' else code)(cb(i)))
cells.append(md(cb(27).replace('### 3.3 超連結第二跳（新）', '### 3.3 超連結第二跳（與 submission 16b 相同）')))
cells.pop(-2)  # drop the duplicate 3.3 markdown copied by the loop
hop = cb(28)
hop = R(hop, "print(f\"規則：提升 {hop_r5 - base_r5:+.4f}，門檻 +{HOP_MIN_GAIN} → {'採用第二跳' if USE_HOP else '不採用（證據與 submission 15 相同，不需上傳）'}\")",
        '''print(f"規則：提升 {hop_r5 - base_r5:+.4f}，門檻 +{HOP_MIN_GAIN} → {'採用第二跳' if USE_HOP else '不採用'}")
sub16b_evidence = json.loads(SUB16B_EVIDENCE.read_text(encoding="utf-8"))
assert USE_HOP and sub16b_evidence["use_hop"], "submission 16b 採用了第二跳，這裡也應採用"
assert hop_evidence["dev"] == sub16b_evidence["dev_evidence"], "dev 證據與 submission 16b 不同"
assert hop_evidence["test"] == sub16b_evidence["test_evidence"], "test 證據與 submission 16b 不同"
print("dev／test 第二跳證據與 submission 16b 逐筆相同。")''')
hop = '# Modified with help from Claude (Anthropic): submission-16b hop cell, now checked against the sub-16b evidence.\n' + hop
cells.append(code(hop))
cells.append(md(cb(29)))
cells.append(code(R(cb(30), '"source": "sub15 evidence + hyperlink second hop" if USE_HOP else "sub15 evidence (hop not adopted)"',
                    '"source": "sub16b evidence (sub15 evidence + hyperlink second hop)"')))

# ---------------------------------------------------------------- 4
cells.append(md("""## 4. Classification：八個分類器（兩組權重，不重新訓練）

將 claim 與證據作為一組文字配對：`[CLS] claim [SEP] context [SEP]`（Erlangshen-NLI 為 context 在前；DeBERTa 先轉簡體）。
context 由前 5 個證據句組成：同一頁的句子放在一起、依原始句子順序排列，前面加上頁面標題。

| 組別 | 來源 | 權重 |
|---|---|---|
| 第一組（submission 16b 使用的權重） | submission 15 上傳版本 | `SUB15_CLASSIFIERS` |
| 第二組（新加入） | submission 16 執行時重新訓練的 submission 15 分類器 | `RETRAINED_CLASSIFIERS` |

兩組的設定與訓練資料相同（只有 1 筆 context 的句子順序不同），差別在訓練過程的隨機性。
每個模型先讀取 submission 15 證據上的機率，再**只對第二跳改變證據的 claim 重新推論**（第一組直接讀取 submission 16b 的快取）。
程式會檢查第一組的四個模型能重現 `submission-15.csv` 與 `submission-16b.csv` 的全部標籤。"""))
cells.append(code('''# Modified with help from Claude (Anthropic): submission-16b classification cell, extended to two weight sets.
# Written with help from Claude (Anthropic), a generative AI assistant.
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

# (組別, 模型名稱, 權重資料夾, submission 15 證據上的機率, 快取檔名前綴)
MEMBERS = ([("A", m, d, f, "sub16b") for m, (d, f) in SUB15_CLASSIFIERS.items()]
           + [("B", m, d, f, "sub17b") for m, (d, f) in RETRAINED_CLASSIFIERS.items()])
base_probs = {(g, m): torch.load(OUTPUT_DIR / f, map_location="cpu", weights_only=True) for g, m, _, f, _ in MEMBERS}
sub15_csv = pd.read_csv(SUB15_SUBMISSION)
sub15_test_pred = [labels[i] for i in torch.stack([base_probs[("A", m)]["test"] for m in SUB15_CLASSIFIERS]).mean(0).argmax(1).tolist()]
assert sub15_test_pred == sub15_csv["predicted_label"].tolist(), "submission 15 的機率無法重現 submission-15.csv"
print("第一組的機率重現 submission-15.csv 的全部 6,000 個標籤。")

changed = {"dev": [i for i, x in enumerate(changed_dev) if x], "test": [i for i, x in enumerate(changed_test) if x]}
contexts = {"dev": dev_contexts, "test": test_contexts}
claims = {"dev": list(dev_df["claim"]), "test": list(test_df["claim"])}
dev_probabilities, test_probabilities, member_accuracy = {}, {}, {}
for group, model_name, model_dir, _, prefix in MEMBERS:
    probs = {split: base_probs[(group, model_name)][split].clone() for split in ("dev", "test")}
    cache_key = fingerprint("sub16b_classifier_v1", model_dir, {s: [(i, contexts[s][i]) for i in changed[s]] for s in changed})
    cache_path = OUTPUT_DIR / f"cls_probs_{prefix}_{model_name.split('/')[-1]}_{cache_key}.pt"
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
    dev_probabilities[(group, model_name)], test_probabilities[(group, model_name)] = probs["dev"], probs["test"]
    member_accuracy[(group, model_name)] = label_accuracy(probs["dev"], dev_df)
    print(f"[{group}] {model_name}: dev Accuracy {label_accuracy(base_probs[(group, model_name)]['dev'], dev_df):.4f} → {member_accuracy[(group, model_name)]:.4f}")
print(f"重新推論的 claim：dev {len(changed['dev'])}，test {len(changed['test'])}")

sub16b_csv = pd.read_csv(SUB16B_SUBMISSION)
group_a_test = torch.stack([test_probabilities[("A", m)] for m in SUB15_CLASSIFIERS]).mean(0)
assert [labels[i] for i in group_a_test.argmax(1).tolist()] == sub16b_csv["predicted_label"].tolist(), "第一組無法重現 submission-16b.csv"
print("第一組的機率重現 submission-16b.csv 的全部 6,000 個標籤。")
for m in SUB15_CLASSIFIERS:
    agree = (dev_probabilities[("A", m)].argmax(1) == dev_probabilities[("B", m)].argmax(1)).float().mean().item()
    print(f"兩組權重的 dev 預測一致率：{m:46s} {agree:.3f}")'''))
cells.append(md("""### Ensemble Prediction

平均八個模型的機率，直接選機率最大的類別；八個成員固定全部採用（每種模型兩份權重，權重相同），不加類別偏移量。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
dev_probs = torch.stack(list(dev_probabilities.values())).mean(0)
test_probs = torch.stack(list(test_probabilities.values())).mean(0)
dev_predictions = [labels[i] for i in dev_probs.argmax(1).tolist()]
test_predictions = [labels[i] for i in test_probs.argmax(1).tolist()]
print("前 5 筆測試預測：", test_predictions[:5])'''))
cells.append(md(cb(35)))
cells.append(code(cb(36)))

# ---------------------------------------------------------------- 5
cells.append(md("""## 5. Validation：與 submission 16b 比較

三組使用完全相同的 dev／test 證據，差異只來自分類器：

- **submission 16b（對照）**：第一組四個模型。
- **submission 17b（本次）**：兩組共八個模型。
- **第二組四個模型（參考）**：只用重新訓練的權重，看單一組的隨機差異有多大。

提交規則（事先固定）：submission 17b 的 strict 題數 ≥ submission 16b ＋ `UPLOAD_MIN_GAIN`（9 題）才上傳。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
evidence_found = torch.tensor([row.label.upper() == "NOT ENOUGH INFO" or any(
    {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])
multi = torch.tensor(multi_page)
def group_mean(g, probabilities):
    return torch.stack([probabilities[(g, m)] for m in SUB15_CLASSIFIERS]).mean(0)
arms = {"submission 16b（對照）": (group_mean("A", dev_probabilities), group_mean("A", test_probabilities)),
        "submission 17b（本次）": (dev_probs, test_probs),
        "第二組四模型（參考）": (group_mean("B", dev_probabilities), group_mean("B", test_probabilities))}
metrics, hits = {"members_dev_accuracy": {f"[{g}] {m}": a for (g, m), a in member_accuracy.items()}}, {}
for name, (p, _) in arms.items():
    pred = p.argmax(1)
    hits[name] = (pred == gold_ids) & evidence_found
    metrics[name] = {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hits[name].sum()),
                     "cfever": hits[name].float().mean().item(), "multi_page_strict": int(hits[name][multi].sum()),
                     "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                         for i, l in enumerate(labels)}}
    r = metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {metrics[name]['accuracy']:.4f}  CFEVER {metrics[name]['cfever']:.4f} ({metrics[name]['strict_hits']}/3000)  "
          f"多頁 strict {metrics[name]['multi_page_strict']}/{int(multi.sum())}  recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}")
base, new = hits["submission 16b（對照）"], hits["submission 17b（本次）"]
metrics["strict_fixed_vs_sub16b"], metrics["strict_broken_vs_sub16b"] = int((new & ~base).sum()), int((base & ~new).sum())
print("相對 submission 16b：strict 修正", metrics["strict_fixed_vs_sub16b"], "題、變錯", metrics["strict_broken_vs_sub16b"], "題")
need = metrics["submission 16b（對照）"]["strict_hits"] + UPLOAD_MIN_GAIN
upload = metrics["submission 17b（本次）"]["strict_hits"] >= need
metrics["upload"] = bool(upload)
print(f"提交規則（strict ≥ {need}）：", "上傳 submission-17b.csv" if upload else "不上傳，保留 submission 16b")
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
保持測試資料的 ID 與順序，輸出 `submission-17b.csv`，並列出與 submission 16b 不同的標籤數（證據與 submission 16b 相同）。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv(find_data_file("sample_submission.csv"))
submission = pd.DataFrame({
    "id": test_df["id"],
    "predicted_label": test_predictions,
    "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                           for label, evidence in zip(test_predictions, test_evidence)],
})
assert list(submission.columns) == list(sample_submission.columns)
assert submission["id"].tolist() == sample_submission["id"].tolist() == sub16b_csv["id"].tolist()
output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"
submission.to_csv(output, index=False, encoding="utf-8")
print(output, submission["predicted_label"].value_counts().to_dict())
print("與 submission 16b 不同的標籤：", int((submission["predicted_label"] != sub16b_csv["predicted_label"]).sum()), "題")'''))

cells.append(md("""# Report — Submission 17b

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

Your private leaderboard score: **待公布後填入**

本報告對應 `NLP_HW3_NTHU_115065538_submission17b.ipynb` 與 `bert_student_output/submission-17b.csv`。執行完成後，依第 4～5 節的輸出填入標示「待填」的數字。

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

**方法：八個模型平均機率的 ensemble**：RoBERTa-large、MacBERT-large、Erlangshen-NLI、Erlangshen-DeBERTa-710M 各兩份獨立訓練的權重（相同設定與訓練資料）。不加類別偏移量。

| 分類器 | 第一組 dev Accuracy | 第二組 dev Accuracy | 兩組預測一致率 |
|---|---:|---:|---:|
| RoBERTa-large | 0.7567 | 待填 | 待填 |
| MacBERT-large | 0.7647 | 待填 | 待填 |
| Erlangshen-NLI | 0.7713 | 待填 | 待填 |
| Erlangshen-DeBERTa-710M | 0.7780 | 待填 | 待填 |
| **平均** | 0.7850（四模型） | 待填（四模型） | 八模型：**待填** |

## 4. Additional analysis

| dev | submission 16b | submission 17b |
|---|---:|---:|
| Classification Accuracy | 0.7850 | 待填 |
| Strict CFEVER | 0.7557 | 待填 |
| 多頁 claim strict | 86/244 | 待填 |
| strict 修正／變錯（相對 submission 16b） | — | 待填 |

- 第二組四模型單獨的 strict：待填（衡量單次訓練的隨機差異）。
- 混淆矩陣與各類別 recall：待填（第 5 節輸出）。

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
out = ROOT / 'NLP_HW3_NTHU_115065538_submission17b.ipynb'
assert not out.exists()
for cc in nb.cells:
    if cc.cell_type == 'code': compile(cc.source, 'cell', 'exec')
nbf.write(nb, out)
print('wrote', out, len(nb.cells), 'cells; all code compiles')
