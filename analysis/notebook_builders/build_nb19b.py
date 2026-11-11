"""Generate the submission 19b notebook from the submission 18 notebook (cell sources only).

19b: multi-sentence evidence. A conditional re-ranker (claim + the top-1 evidence sentence -> next sentence), initialised from
     the sub-6 RoBERTa re-ranker and trained on training claims whose gold set has 2+ sentences, re-orders slots 2-5:
     final score = averaged first-stage score + mu * standardised conditional score, over the first-stage top 20
     (own candidates plus the 5 best hop candidates). mu is chosen on 2,000 held-out training claims (dev unused).
     Classification: the 17b ensemble (A + B, 8 models) unchanged; claims whose evidence changed are re-predicted.
     Upload only if strict dev >= 2292. Related work: AdMIRaL (Aly & Vlachos, EMNLP 2022).
Probe (scratchpad, 2026-11-11): holdout mu=1.5; dev evidence coverage 1806 -> 1820 (+21 / -7).
"""
import copy, json
import nbformat as nbf
from pathlib import Path
ROOT = Path('/workspace/S115065538/nthu-nlp-hw3-cfever')
SRC = json.loads((ROOT / 'past_notebooks/submission18/NLP_HW3_NTHU_115065538_submission18.ipynb').read_text())
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
def s(i): return ''.join(SRC['cells'][i]['source'])
def R(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old[:90])
    return text.replace(old, new)

ADMIRAL = "Aly & Vlachos, *Natural Logic-guided Autoregressive Multi-hop Document Retrieval for Fact Verification*, EMNLP 2022（arXiv:2212.05276）"
cells = []
cells.append(md(f"""# CFEVER：三階段事實查核作業

本作業的三個階段：

1. **Document Retrieval**：混合檢索。標題比對取前 30 頁，加上 fine-tune 過的 `BAAI/bge-m3` dense retriever 取前 20 頁，兩份清單合併（與 submission 16b／17b 相同）。
2. **Evidence Retrieval**：字元 bigram 快速篩選 100 句後，用兩個 cross-encoder re-ranker 打分並平均；超連結第二跳（與 submission 16b 相同）。
   **本次新增：條件式 re-ranker**（3.5 節）——在已選出第一句證據的條件下，為其餘候選句重新打分，決定第 2～5 句。
3. **Classification**：與 submission 17b 完全相同的八個模型（A＋B），不重新訓練；只有證據改變的 claim 重新推論。

**為什麼（dev 上的分析）：** 17b 的 723 個 strict 錯誤中，有 194 題可驗證 claim 的前 5 句沒有包含完整的標準證據，其中 160 題需要兩句以上的證據；
在 92 題中，缺少的句子其實已在候選句裡，只是排在第 6～10 名。原本的兩個 re-ranker 每次只看「claim＋一個句子」，看不出某句要與第一句合起來才能證明 claim。
規則式的重排（每頁句數上限、補上第二個頁面的開頭句、依 claim 尚未被涵蓋的字詞加分）都沒有幫助（最多＋2 題），因此改用學習式的條件 re-ranker，
概念類似 {ADMIRAL} 的「以已取得的證據為條件，再檢索下一份證據」。

**事先決定的規則**：strict dev ≥ **2292／3000（0.7640）**，即比 submission 17b（2277）高 0.005 以上，才上傳 `submission-19b.csv`；否則保留 submission 17b。

請由上而下執行（使用 **nlp-hw3** kernel），**不要與其他訓練中的 notebook 同時執行**（GPU 記憶體不足）。
預估時間（A6000）：條件 re-ranker 訓練約 30 分鐘、打分約 10 分鐘、八個分類器只推論改變的 claim 約 10 分鐘；權重、分數與機率都會存檔重用。
本 notebook 在 Claude（Anthropic 的生成式 AI）協助下完成，修改過的程式格開頭皆有註明。

此檔為 **submission19b** 版本。"""))

cells.append(md(s(1)))
cells.append(code(s(2)))
p = s(3)
p = R(p, '# Modified with help from Claude (Anthropic): submission 18 parameters (sub-16b evidence + a third classifier group).',
      '# Modified with help from Claude (Anthropic): submission 19b parameters (sub-16b evidence re-ordered by a conditional re-ranker; 17b classifiers).')
p = R(p, 'EXPERIMENT_TAG = "submission-18"', 'EXPERIMENT_TAG = "submission-19b"')
p = R(p, '# Submission 18：檢索、re-ranker、第二跳沿用 submission 16b；第三組分類器（submission 15 的流程，seed 2027）＋17b 的兩組，十二個模型平均。',
      '# Submission 19b：檢索、re-ranker、第二跳沿用 submission 16b，再以條件 re-ranker 決定第 2～5 句；分類沿用 17b 的八個模型（不重新訓練）。')
p = R(p, 'CLS_SEED = 2027            # 第三組分類器的訓練 seed（第一、二組為 2026）；資料增強仍用 SEED，訓練資料與 submission 15 相同',
      '''CLS_SEED = 2027            # 本次不訓練分類器（保留參數，與 submission 18 相同）
# 條件 re-ranker（事先固定，3.5 節）：輸入「claim［已選證據］第一句」與一個候選句；由 submission 6 的 RoBERTa re-ranker 初始化，
# 以至少兩句標準證據的訓練 claim 訓練 1 epoch。mu 只用 2,000 個保留的訓練 claim 選擇（不看 dev）。
COND_RERANK = {"pool": 20, "negatives": 8, "holdout": 2000, "max_length": 256, "batch_size": 16, "lr": 1e-5, "epochs": 1,
               "hop_candidates": 5, "mu_grid": [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3], "seed": 2026}''')
cells.append(code(p))

for i in range(4, 33):
    c = SRC['cells'][i]
    cells.append((md if c['cell_type'] == 'markdown' else code)(s(i)))

# ------------------------------------------------------------ 3.5
cells.append(md("""### 3.5 條件 re-ranker：以第一句證據為條件，決定第 2～5 句（新）

1. **候選句**：兩個 re-ranker 的平均分數排序（3.2 節）＋超連結第二跳分數最高的 5 句（3.3 節），去除重複後取前 `pool`（20）句；第 1 名固定為第一句證據（anchor）。
2. **訓練資料**（只用訓練集）：對每個標準證據組至少兩句的訓練 claim，輪流以組內每一句當 anchor：同組的其他句子為正例；
   平均 re-ranker 前 25 名中不屬於任何標準證據組的句子隨機取 8 句為負例。輸入為 `claim［已選證據］anchor 句子` 與候選句（都加上頁面標題）。
3. **模型**：由 submission 6 的 RoBERTa-large re-ranker 初始化，訓練 1 epoch（lr 1e-5、batch 16、max length 256），權重存到 `models/rerankers/cond_rerank_*`，重跑時直接讀取。
4. **合併分數**：第 2～20 名的候選句依「平均 re-ranker 分數 ＋ mu × 標準化後的條件分數」重新排序，取前 4 句加上 anchor 成為最終 5 句。
   mu 從 `mu_grid` 中選擇，標準是**保留的 2,000 個訓練 claim**（不參與訓練）上完整證據的涵蓋數；dev 只用來報告結果。
5. mu＝0 時近似原本的排序（不含第二跳只取代第 5 句的規則）。

小規模試跑（scratchpad，相同設定）：保留集選出 mu＝1.5；dev 完整證據涵蓋 1,806 → 1,820（新增 21 題、失去 7 題）。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
# 條件 re-ranker：在已選出第一句證據的條件下為其餘候選句打分（概念參考 AdMIRaL, Aly & Vlachos, EMNLP 2022）。
cond_rng = random.Random(COND_RERANK["seed"])
train_scored = [averaged(a, b) for a, b in zip(scored["roberta"]["train"], scored["deberta"]["train"])]
order = list(range(len(train_df)))
cond_rng.shuffle(order)
holdout = sorted(order[:COND_RERANK["holdout"]])
holdout_set = set(holdout)

def gold_sets(row):
    return [] if row.label.upper() == "NOT ENOUGH INFO" else [{(x[2], x[3]) for x in g} for g in row.evidence]
def has_text(key):
    return key[1] in page_sentences.get(key[0], {})
def cond_first(claim, anchor):
    return claim + "［已選證據］" + sentence_text(*anchor)

cond_firsts, cond_seconds, cond_targets = [], [], []
for i, row in enumerate(train_df.itertuples()):
    if i in holdout_set:
        continue
    for group in gold_sets(row):
        if len(group) < 2:
            continue
        pool = [(p, s) for _, p, s in train_scored[i][:COND_RERANK["pool"] + 5] if (p, s) not in group]
        for anchor in sorted(group):
            if not has_text(anchor):
                continue
            first = cond_first(row.claim, anchor)
            for positive in sorted(group - {anchor}):
                if has_text(positive):
                    cond_firsts.append(first); cond_seconds.append(sentence_text(*positive)); cond_targets.append(1)
            for negative in cond_rng.sample(pool, min(COND_RERANK["negatives"], len(pool))):
                cond_firsts.append(first); cond_seconds.append(sentence_text(*negative)); cond_targets.append(0)
print(f"條件 re-ranker 訓練配對：{len(cond_targets)}（正例 {sum(cond_targets)}）；保留的訓練 claim：{len(holdout)}")

cond_dir = RERANKER_DIR / f"cond_rerank_roberta_{fingerprint('cond_rerank_v1', COND_RERANK, PINNED_RERANK_DIR.name, cond_firsts, cond_seconds, cond_targets)}"
cond_tok = AutoTokenizer.from_pretrained(PINNED_RERANK_DIR, local_files_only=True)
if (cond_dir / "config.json").exists():
    print("讀取已存的條件 re-ranker：", cond_dir)
    cond_model = AutoModelForSequenceClassification.from_pretrained(cond_dir, dtype=torch.float32).to(device)
else:
    torch.manual_seed(COND_RERANK["seed"])
    cond_model = AutoModelForSequenceClassification.from_pretrained(PINNED_RERANK_DIR, dtype=torch.float32, local_files_only=True).to(device)
    cond_model = train_pair_model(cond_model, cond_tok, cond_firsts, cond_seconds, cond_targets, COND_RERANK["max_length"],
                                  COND_RERANK["batch_size"], COND_RERANK["epochs"], COND_RERANK["lr"], 1, seed=COND_RERANK["seed"])
    cond_model.save_pretrained(cond_dir)
    cond_tok.save_pretrained(cond_dir)
    print("已儲存條件 re-ranker：", cond_dir)

def candidate_pool(own, hop):
    """平均 re-ranker 的排序加上第二跳最好的幾句，去除重複，依平均分數排序，取前 pool 句。"""
    merged = sorted(own + hop[:COND_RERANK["hop_candidates"]], key=lambda x: -x[0])
    unique = list({(p, s): (v, p, s) for v, p, s in reversed(merged)}.values())
    return sorted(unique, key=lambda x: -x[0])[:COND_RERANK["pool"]]

def cond_scores(name, claims, pools):
    """回傳每個 claim 的 {(頁面, 句子編號): 條件分數}；anchor 為 pool 的第 1 名。結果依輸入快取。"""
    key = fingerprint("cond_scores_v1", cond_dir.name, claims, [[(p, s) for _, p, s in pool] for pool in pools])
    path = SCORES_DIR / f"cond_scores_{name}_{key}.json"
    if path.exists():
        return [{(p, s): v for p, s, v in items} for items in json.loads(path.read_text())]
    firsts, seconds, owners = [], [], []
    for n, (claim, pool) in enumerate(zip(claims, pools)):
        anchor = (pool[0][1], pool[0][2])
        for _, p, s in pool[1:]:
            firsts.append(cond_first(claim, anchor)); seconds.append(sentence_text(p, s)); owners.append((n, p, s))
    logits = pair_logits(cond_model, cond_tok, firsts, seconds, COND_RERANK["max_length"], 128)
    values = (logits[:, 1] - logits[:, 0]).tolist()
    out = [[] for _ in claims]
    for (n, p, s), v in zip(owners, values):
        out[n].append((p, s, v))
    path.write_text(json.dumps(out, ensure_ascii=False))
    return [{(p, s): v for p, s, v in items} for items in out]

holdout_pools = [train_scored[i][:COND_RERANK["pool"]] for i in holdout]
hop_avg = {split: [averaged(a, b) for a, b in zip(hop_scored[split]["roberta"], hop_scored[split]["deberta"])] for split in ("dev", "test")}
split_pools = {split: [candidate_pool(own, hop) for own, hop in zip(base_scored[split], hop_avg[split])] for split in ("dev", "test")}
holdout_cond = cond_scores("holdout", [train_df.at[i, "claim"] for i in holdout], holdout_pools)
split_cond = {"dev": cond_scores("dev", list(dev_df["claim"]), split_pools["dev"]),
              "test": cond_scores("test", list(test_df["claim"]), split_pools["test"])}
del cond_model
if device.type == "cuda":
    torch.cuda.empty_cache()
cond_values = np.array([v for d in holdout_cond for v in d.values()])
cond_mean, cond_std = float(cond_values.mean()), float(cond_values.std())

def select(pool, cond, mu):
    rest = sorted(pool[1:], key=lambda x: -(x[0] + mu * (cond[(x[1], x[2])] - cond_mean) / cond_std))
    return [[pool[0][1], pool[0][2]]] + [[p, s] for _, p, s in rest[:EVIDENCE_TOP_K - 1]]

holdout_df = train_df.iloc[holdout].reset_index(drop=True)
holdout_top5 = [[[p, s] for _, p, s in pool[:EVIDENCE_TOP_K]] for pool in holdout_pools]
print(f"保留集（{int((holdout_df['label'].str.upper() != 'NOT ENOUGH INFO').sum())} 題可驗證）原本前 5 句的 Evidence Recall@5：{evidence_recall(holdout_top5, holdout_df, 5):.4f}")
best_mu, best_recall = None, -1.0
for mu in COND_RERANK["mu_grid"]:
    recall = evidence_recall([select(pool, cond, mu) for pool, cond in zip(holdout_pools, holdout_cond)], holdout_df, 5)
    print(f"  mu={mu}: 保留集 Evidence Recall@5 {recall:.4f}")
    if recall > best_recall + 1e-12:
        best_mu, best_recall = mu, recall
print("依保留集選出的 mu：", best_mu)

sub16b_dev_evidence, sub16b_test_evidence = dev_evidence, test_evidence   # submission 16b／17b 的證據（3.3 節）
def keep_if_same(new, old):
    """只有順序不同、句子相同時沿用 16b 的證據，避免 context 不必要地改變。"""
    return old if set(map(tuple, new)) == set(map(tuple, old)) else new
cond_evidence = {split: [keep_if_same(select(pool, cond, best_mu), old)
                         for pool, cond, old in zip(split_pools[split], split_cond[split], sub16b)]
                 for split, sub16b in (("dev", sub16b_dev_evidence), ("test", sub16b_test_evidence))}
cond_changed = {"dev": [a != b for a, b in zip(sub16b_dev_evidence, cond_evidence["dev"])],
                "test": [a != b for a, b in zip(sub16b_test_evidence, cond_evidence["test"])]}
cb, cn = covered(sub16b_dev_evidence), covered(cond_evidence["dev"])
print(f"證據改變的 claim：dev {sum(cond_changed['dev'])}/{len(dev_df)}，test {sum(cond_changed['test'])}/{len(test_df)}")
print(f"dev Evidence Recall@5：{evidence_recall(sub16b_dev_evidence, dev_df, 5):.4f} → {evidence_recall(cond_evidence['dev'], dev_df, 5):.4f}"
      f"（完整證據 {sum(cb)} → {sum(cn)}：新增 {sum(n and not b for b, n in zip(cb, cn))} 題、失去 {sum(b and not n for b, n in zip(cb, cn))} 題）")
print(f"多頁 claim（{len(multi_df)} 題）Evidence Recall@5：{multi_recall(sub16b_dev_evidence):.4f} → {multi_recall(cond_evidence['dev']):.4f}")

dev_evidence, test_evidence = cond_evidence["dev"], cond_evidence["test"]
dev_contexts = [build_context(e) for e in dev_evidence]
test_contexts = [build_context(e) for e in test_evidence]
evidence_recall_at5 = evidence_recall(dev_evidence, dev_df, 5)
evidence_artifact = {"source": "sub16b candidates re-ordered by a conditional re-ranker (slots 2-5)", "mu": best_mu,
                     "cond_reranker": cond_dir.name, "dev_ids": list(dev_df["id"]), "test_ids": list(test_df["id"]),
                     "dev_evidence": dev_evidence, "test_evidence": test_evidence,
                     "fingerprint": fingerprint(dev_evidence, test_evidence)}
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-evidence.json").write_text(json.dumps(evidence_artifact, ensure_ascii=False), encoding="utf-8")'''))

# ------------------------------------------------------------ 4
cells.append(md("""## 4. Classification：沿用 submission 17b 的八個模型（不重新訓練）

分類器與 submission 17b 完全相同（A：submission 15 上傳版本；B：submission 16 執行時重新訓練的 `cls_model_sub15r_*`；各四個模型，平均八個機率）。
context 的組成方式也相同（同頁句子依原始順序排列、加上頁面標題）。

- 證據與 submission 16b／17b 相同的 claim：直接使用 17b 已存的機率（程式檢查 A＋B 能重現 `submission-17b.csv`）。
- 證據被條件 re-ranker 改變的 claim：讀取八個模型已存的權重，只對這些 claim 重新推論，機率依輸入快取到 `cache/cls_probs/cls_probs_sub19b_*`。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
import glob
labels = ["supports", "refutes", "NOT ENOUGH INFO"]
label_to_id = {"SUPPORTS": 0, "REFUTES": 1, "NOT ENOUGH INFO": 2}

def label_accuracy(probabilities, data):
    predicted = probabilities.argmax(dim=1).tolist()
    return sum(labels[p].upper() == g.upper() for p, g in zip(predicted, data["label"])) / len(data)

def member_inputs(model_name, claims, contexts):
    """依模型決定輸入：T2S 中的模型先轉簡體；EVIDENCE_FIRST 中的模型用 (context, claim)。"""
    claims, contexts = list(claims), list(contexts)
    if model_name in T2S:
        claims, contexts = [to_simplified(x) for x in claims], [to_simplified(x) for x in contexts]
    return (contexts, claims) if model_name in EVIDENCE_FIRST else (claims, contexts)

hop_changed_idx = {"dev": [i for i, x in enumerate(changed_dev) if x], "test": [i for i, x in enumerate(changed_test) if x]}
def reconstructed(classifiers, update_prefix):
    """submission 15 證據上的機率，證據被第二跳改變的 claim 換成重新推論的結果（submission 16b／17b 的快取）。"""
    out = {}
    for model_name, (_, probs_file) in classifiers.items():
        probs = torch.load(PROBS_DIR / probs_file, map_location="cpu", weights_only=True)
        files = glob.glob(str(PROBS_DIR / f"cls_probs_{update_prefix}_{model_name.split('/')[-1]}_*.pt"))
        assert len(files) == 1, files
        updates = torch.load(files[0], map_location="cpu", weights_only=True)
        out[model_name] = {}
        for split in ("dev", "test"):
            out[model_name][split] = probs[split].clone()
            out[model_name][split][hop_changed_idx[split]] = updates[split]
    return out

old_probs = {"A": reconstructed(SUB15_CLASSIFIERS, "sub16b"), "B": reconstructed(RETRAINED_CLASSIFIERS, "sub17b")}
def mean_probs(probs, split):
    return torch.stack([probs[g][m][split] for g in probs for m, _ in ENSEMBLE]).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]
sub17b_csv = pd.read_csv(SUB17B_SUBMISSION)
assert to_labels(mean_probs(old_probs, "test")) == sub17b_csv["predicted_label"].tolist(), "A＋B 無法重現 submission-17b.csv"
print("A＋B 重現 submission-17b.csv 的全部 6,000 個標籤。")

changed_idx = {split: [i for i, x in enumerate(cond_changed[split]) if x] for split in ("dev", "test")}
split_data = {"dev": (dev_df, dev_contexts), "test": (test_df, test_contexts)}
new_probs = {}
for group, classifiers in (("A", SUB15_CLASSIFIERS), ("B", RETRAINED_CLASSIFIERS)):
    new_probs[group] = {}
    for model_name, (model_dir, _) in classifiers.items():
        inputs = {split: ([split_data[split][0]["claim"].iloc[i] for i in changed_idx[split]],
                          [split_data[split][1][i] for i in changed_idx[split]]) for split in ("dev", "test")}
        path = PROBS_DIR / f"cls_probs_sub19b_{model_dir}_{fingerprint(model_dir, inputs)}.pt"
        if REUSE_CACHED_PROBS and path.exists():
            updates = torch.load(path, map_location="cpu", weights_only=True)
        else:
            tok = AutoTokenizer.from_pretrained(CLASSIFIER_DIR / model_dir)
            member = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER_DIR / model_dir, dtype=torch.float32).to(device)
            updates = {split: pair_logits(member, tok, *member_inputs(model_name, *inputs[split]), MAX_LENGTH, BATCH_SIZE * 8).softmax(dim=1)
                       for split in ("dev", "test")}
            torch.save(updates, path)
            del member
            if device.type == "cuda":
                torch.cuda.empty_cache()
        new_probs[group][model_name] = {}
        for split in ("dev", "test"):
            new_probs[group][model_name][split] = old_probs[group][model_name][split].clone()
            new_probs[group][model_name][split][changed_idx[split]] = updates[split]
        print(f"{group} {model_name}：dev Accuracy {label_accuracy(old_probs[group][model_name]['dev'], dev_df):.4f} → "
              f"{label_accuracy(new_probs[group][model_name]['dev'], dev_df):.4f}")

dev_probs, test_probs = mean_probs(new_probs, "dev"), mean_probs(new_probs, "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
print("前 5 筆測試預測：", test_predictions[:5])'''))
cells.append(md(s(39)))
cells.append(code(s(40)))

# ------------------------------------------------------------ 5
cells.append(md("""## 5. Validation：與 submission 17b 比較

- **submission 17b（對照）**：16b 的證據＋A＋B 八個模型（2277／3000）。
- **submission 19b（本次）**：條件 re-ranker 的證據＋同樣八個模型（證據改變的 claim 重新推論）。**只有這個組合用於提交規則。**
- **只換證據（參考）**：條件 re-ranker 的證據，但標籤沿用 17b，用來分開「證據變好」與「標籤改變」的影響。

提交規則（事先固定）：submission 19b 的 strict 題數 ≥ `UPLOAD_MIN_STRICT`（2292）才上傳。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
def found(evidence):
    return torch.tensor([row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, evidence[i][:5])) for group in row.evidence)
        for i, row in enumerate(dev_df.itertuples())])
multi = torch.tensor(multi_page)
def summary(dev_p, evidence_found):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & evidence_found
    return hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()),
                 "cfever": hit.float().mean().item(), "multi_page_strict": int(hit[multi].sum()),
                 "evidence_full_sr": int(evidence_found[gold_ids != 2].sum()),
                 "refutes_as_nei": int(((gold_ids == 1) & (pred == 2)).sum()),
                 "nei_as_refutes": int(((gold_ids == 2) & (pred == 1)).sum()),
                 "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)}}
MAIN = "submission 19b（本次）"
arms = {"submission 17b（對照）": (mean_probs(old_probs, "dev"), found(sub16b_dev_evidence)),
        MAIN: (dev_probs, found(dev_evidence)),
        "只換證據（參考，標籤沿用 17b）": (mean_probs(old_probs, "dev"), found(dev_evidence))}
metrics, hits = {"mu": best_mu, "changed_dev": len(changed_idx["dev"]), "changed_test": len(changed_idx["test"])}, {}
for name, (p, f) in arms.items():
    hits[name], metrics[name] = summary(p, f)
    r, x = metrics[name]["recall_by_class"], metrics[name]
    print(f"{name}: Accuracy {x['accuracy']:.4f}  CFEVER {x['cfever']:.4f} ({x['strict_hits']}/3000)  完整證據 {x['evidence_full_sr']}/2000  "
          f"多頁 strict {x['multi_page_strict']}/{int(multi.sum())}  recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}")
assert metrics["submission 17b（對照）"]["strict_hits"] == 2277, "對照組應為 submission 17b 的 2277 題"
base, new = hits["submission 17b（對照）"], hits[MAIN]
metrics["strict_fixed_vs_sub17b"], metrics["strict_broken_vs_sub17b"] = int((new & ~base).sum()), int((base & ~new).sum())
print("相對 submission 17b：strict 修正", metrics["strict_fixed_vs_sub17b"], "題、變錯", metrics["strict_broken_vs_sub17b"], "題")
upload = metrics[MAIN]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["upload"] = bool(upload)
print(f"提交規則（strict ≥ {UPLOAD_MIN_STRICT}）：", "上傳 submission-19b.csv" if upload else "不上傳，保留 submission 17b")
_ = (OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")'''))
cells.append(md(s(43)))
cells.append(code(s(44)))

cells.append(md("""## 6. 產生 submission.csv

提交檔需要 `id`、`predicted_label`、`predicted_evidence` 三欄。證據使用 `json.dumps()` 轉成合法 JSON 字串，NEI 的證據填 `[]`。
保持測試資料的 ID 與順序，輸出 `submission-19b.csv`，並列出與 submission 17b 不同的標籤數。"""))
cells.append(code(s(46)))

cells.append(md(f"""# Report — Submission 19b

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

Your private leaderboard score: **待公布後填入**

本報告對應 `NLP_HW3_NTHU_115065538_submission19b.ipynb` 與 `bert_student_output/submission-19b.csv`。執行完成後，依第 3.5～5 節的輸出填入標示「待填」的數字。

---

## 1. Describe your method for retrieving Wikipedia documents and report Recall@N

與 submission 16b／17b 相同：標題比對（30 頁）與 fine-tuned BGE-M3（20 頁）混合檢索；Document Recall@5 0.9535（句子分數重排＋超連結第二跳）。

## 2. Describe your method for retrieving evidence and report Recall@N

字元 bigram 預篩 100 句 → 兩個 cross-encoder 平均 → 超連結第二跳的候選句 → **條件 re-ranker 決定第 2～5 句**（mu＝待填，由保留的訓練 claim 選出）。

| 證據 | Recall@5 | 多頁 claim R@5 | 完整證據（2,000 題） |
|---|---:|---:|---:|
| 平均 re-ranker＋第二跳（16b／17b） | 0.9030 | 0.488 | 1806 |
| **＋條件 re-ranker（19b）** | 待填 | 待填 | 待填 |

## 3. Describe your classification method and report Accuracy

與 submission 17b 相同的八個模型（RoBERTa-L、MacBERT-L、Erlangshen-NLI、Erlangshen-DeBERTa-710M，各兩份權重），平均機率；證據改變的 claim 重新推論。Accuracy：待填。

## 4. Additional analysis

| dev | 17b | **19b** | 只換證據（標籤沿用 17b） |
|---|---:|---:|---:|
| Strict CFEVER | 0.7590（2277） | 待填 | 待填 |
| strict 修正／變錯（相對 17b） | — | 待填 | — |

## 5. Generative AI Usage Statement

本 notebook 使用 Claude（Anthropic，透過 Claude Code）協助撰寫與修改程式及說明，修改過的程式格開頭皆有註明。所有預測都來自參數少於 1B 的 encoder。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024. [官方專案](https://github.com/IKMLab/CFEVER)
- {ADMIRAL}. [ACL Anthology](https://aclanthology.org/2022.emnlp-main.411/)
- [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)
- [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)
- [hfl/chinese-macbert-large](https://huggingface.co/hfl/chinese-macbert-large)
- [IDEA-CCNL/Erlangshen-Roberta-330M-NLI](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-NLI)
- [IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese](https://huggingface.co/IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese)
- [OpenCC](https://github.com/BYVoid/OpenCC)"""))

nb = nbf.v4.new_notebook(cells=cells, metadata=copy.deepcopy(SRC['metadata']))
out = ROOT / 'NLP_HW3_NTHU_115065538_submission19b.ipynb'
assert not out.exists(), out
for cc in nb.cells:
    if cc.cell_type == 'code':
        compile(cc.source, 'cell', 'exec')
nbf.write(nb, out)
print('wrote', out, len(nb.cells), 'cells; all code compiles')
