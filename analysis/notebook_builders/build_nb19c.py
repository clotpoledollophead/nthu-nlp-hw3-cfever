"""Generate the submission 19c notebook from the submission 18 notebook (cell sources only).

19c: a new classifier group (O) trained exactly like sub-18 group C (sub-15 recipe, classifier seed 2027), except
     that part of the synthetic NOT ENOUGH INFO slots use *omission* examples in the spirit of
     Atanasova et al., "Fact Checking with Insufficient Evidence" (TACL 2022): the context stays on-topic but loses
     the information the claim needs.
       - partial evidence: drop one sentence of a multi-sentence gold set (1,500, predeclared);
       - key clause: in a supports example, delete the clause(s) holding a claim-specific span
         (a number with its unit, a 3+ digit number, or a 《title》) so that span appears nowhere in the context (1,500).
     The remaining NEI slots keep the original "remove all gold sentences" examples. Same total (5,271 NEI augmentations),
     same rng calls for everything else, so O differs from C only in these 3,000 NEI examples.
     Prediction (predeclared): 12-model average A + B (17b) + O. Upload only if strict dev >= 2292.
Motivation: 17b's NEI->refutes errors (127) and sub 19 (LLM refutes) trading NEI recall for refutes recall.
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

PAPER = "Atanasova, Simonsen, Lioma & Augenstein, *Fact Checking with Insufficient Evidence*, TACL 10:746–763, 2022（arXiv:2204.02007）"
cells = []

# ------------------------------------------------------------ intro
cells.append(md(f"""# CFEVER：三階段事實查核作業

本作業的三個階段：

1. **Document Retrieval**：混合檢索。標題比對取前 30 頁，加上 fine-tune 過的 `BAAI/bge-m3` dense retriever 取前 20 頁，兩份清單合併（與 submission 16b／17b 相同）。
2. **Evidence Retrieval**：字元 bigram 快速篩選 100 句後，用兩個 cross-encoder re-ranker 打分並平均，取前 5 句，再以 Wikipedia 超連結第二跳取代第 5 句
   （與 submission 16b 相同，程式會檢查 dev／test 證據逐筆相同）。
3. **Classification**：RoBERTa-large、MacBERT-large、Erlangshen-NLI、Erlangshen-DeBERTa-710M 各三份權重，共十二個模型平均機率，不加類別偏移量。

**本次的改變（相對 submission 17b）：** 新的一組四個分類器（O）。訓練方式與 submission 18 的第三組（C）完全相同（seed 2027），
只把一部分合成的 NOT ENOUGH INFO 改成「**刪掉關鍵資訊、但仍與主題相關**」的例子，做法參考 {PAPER}：

- **部分證據**（1,500 筆）：需要多句證據的 claim，只刪掉其中一句標準證據，其餘證據保留。
- **刪除關鍵子句**（1,500 筆）：supports 的例子中，刪掉證據裡含有 claim 關鍵資訊（數字＋單位、三位數以上的數字、《書名》）的子句，其他內容保留。
- 其餘 NEI 名額沿用原本的「移除全部標準證據」（2,271 筆）；NEI 總數、refutes 與其他訓練資料都與 C 相同。

為什麼：

- 17b 在 dev 上有 127 題 NEI 被判成 refutes：證據與主題相關、但沒有足以判斷的資訊時，模型傾向回答 refutes。
- 原本合成的 NEI 把標準證據整句移除，剩下的句子常常與 claim 無關，太容易分辨；論文指出模型最難判斷的是「只少了一個修飾語或數字」的證據。
- submission 19 的 LLM refutes 讓 refutes recall 上升，但 NEI recall 下降（NEI → refutes 127 → 142），strict 2275，沒有超過 17b。
  19c 從另一邊著手：教模型分辨「證據不夠」與「證據矛盾」。
- O 與 C 只差這 3,000 筆 NEI，因此「O 單獨」與「C 單獨」（2268）的差就是這個改變的效果。

**事先決定的規則**：strict dev ≥ **2292／3000（0.7640）**，即比 submission 17b（2277）高 0.005 以上，才上傳 `submission-19c.csv`；否則保留 submission 17b。

請由上而下執行（使用 **nlp-hw3** kernel），**不要與其他訓練中的 notebook 同時執行**（GPU 記憶體不足）。
預估時間（A6000）：四個分類器約 4 小時；已存的權重與機率會自動重用，中斷後可重跑。不需要下載新的模型或資料。
本 notebook 在 Claude（Anthropic 的生成式 AI）協助下完成，修改過的程式格開頭皆有註明。

此檔為 **submission19c** 版本。"""))

# ------------------------------------------------------------ 1
cells.append(md(s(1)))
cells.append(code(s(2)))
p = s(3)
p = R(p, '# Modified with help from Claude (Anthropic): submission 18 parameters (sub-16b evidence + a third classifier group).',
      '# Modified with help from Claude (Anthropic): submission 19c parameters (sub-16b evidence + a classifier group trained with omission-based NEI examples).')
p = R(p, 'EXPERIMENT_TAG = "submission-18"', 'EXPERIMENT_TAG = "submission-19c"')
p = R(p, '# Submission 18：檢索、re-ranker、第二跳沿用 submission 16b；第三組分類器（submission 15 的流程，seed 2027）＋17b 的兩組，十二個模型平均。',
      '# Submission 19c：檢索、re-ranker、第二跳沿用 submission 16b；新的一組分類器（與 18 的 C 相同，但部分 NEI 改為「刪除關鍵資訊」的例子）＋17b 的兩組，十二個模型平均。')
p = R(p, 'SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"\n',
      'SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"\n'
      'SUB18_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18/submission-18.csv"\n'
      'SUB18B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18b/submission-18b.csv"\n')
p = R(p, 'CLS_SEED = 2027            # 第三組分類器的訓練 seed（第一、二組為 2026）；資料增強仍用 SEED，訓練資料與 submission 15 相同',
      '''CLS_SEED = 2027            # 與 submission 18 的 C 相同，O 與 C 只差 NEI 的合成方式；資料增強的抽樣仍用 SEED
# 刪除關鍵資訊的 NEI（事先固定）：做法參考 Atanasova et al., "Fact Checking with Insufficient Evidence", TACL 2022
# （arXiv:2204.02007，https://aclanthology.org/2022.tacl-1.43/）；只用 CFEVER 訓練集，不需下載外部資料。
OMISSION_NEI = {"partial_evidence": 1500, "key_clause": 1500, "seed": 2027}''')
p = R(p, '''                                                     "cls_probs_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_ddc5919ca056.pt"),
}''', '''                                                     "cls_probs_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_ddc5919ca056.pt"),
}
# 參考組（只用於第 5 節的比較，不進入提交的平均）：
# C＝submission 18（submission 15 的流程，seed 2027）；N＝submission 18b（OCNLI warm-up）；G＝submission 19（LLM refutes，seed 2028）
SUB18_CLASSIFIERS = {
    "hfl/chinese-roberta-wwm-ext-large": "cls_probs_sub18_chinese-roberta-wwm-ext-large_5fa43fc29d4b.pt",
    "hfl/chinese-macbert-large": "cls_probs_sub18_chinese-macbert-large_61756dee9b73.pt",
    "IDEA-CCNL/Erlangshen-Roberta-330M-NLI": "cls_probs_sub18_Erlangshen-Roberta-330M-NLI_f1d01c38b91e.pt",
    "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": "cls_probs_sub18_Erlangshen-DeBERTa-v2-710M-Chinese_2e0dd6c098bf.pt",
}
SUB18B_CLASSIFIERS = {
    "hfl/chinese-roberta-wwm-ext-large": "cls_probs_sub18b_chinese-roberta-wwm-ext-large_9b8589eef79f.pt",
    "hfl/chinese-macbert-large": "cls_probs_sub18b_chinese-macbert-large_136aeca6f790.pt",
    "IDEA-CCNL/Erlangshen-Roberta-330M-NLI": "cls_probs_sub18_Erlangshen-Roberta-330M-NLI_f1d01c38b91e.pt",
    "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": "cls_probs_sub18b_Erlangshen-DeBERTa-v2-710M-Chinese_89a8af302494.pt",
}
SUB19_CLASSIFIERS = {
    "hfl/chinese-roberta-wwm-ext-large": "cls_probs_sub19_chinese-roberta-wwm-ext-large_33bbb1a69146.pt",
    "hfl/chinese-macbert-large": "cls_probs_sub19_chinese-macbert-large_633b035e26ec.pt",
    "IDEA-CCNL/Erlangshen-Roberta-330M-NLI": "cls_probs_sub19_Erlangshen-Roberta-330M-NLI_8b4fcdf41761.pt",
    "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": "cls_probs_sub19_Erlangshen-DeBERTa-v2-710M-Chinese_68f4446af3fa.pt",
}''')
p = R(p, 'SUB16B_EVIDENCE, SUB16B_SUBMISSION, SUB17B_SUBMISSION]:',
      'SUB16B_EVIDENCE, SUB16B_SUBMISSION, SUB17B_SUBMISSION, SUB18_SUBMISSION, SUB18B_SUBMISSION]:')
cells.append(code(p))

# ------------------------------------------------------------ 2, 3 (unchanged)
for i in range(4, 33):
    c = SRC['cells'][i]
    cells.append((md if c['cell_type'] == 'markdown' else code)(s(i)))

# ------------------------------------------------------------ 4
cm = s(33)
cm = R(cm, '## 4. Classification：第三組四個分類器＋17b 的兩組，十二個模型的 Ensemble',
       '## 4. Classification：新一組四個分類器（刪除關鍵資訊的 NEI）＋17b 的兩組，十二個模型的 Ensemble')
cm = R(cm, '''- **NOT ENOUGH INFO（證據移除）**：''',
       '''- **NOT ENOUGH INFO（本次新增：刪除關鍵資訊）**：先加入第 4.1 節的「部分證據」與「刪除關鍵子句」例子（各 1,500 筆），其餘名額才用下面的證據移除。
- **NOT ENOUGH INFO（證據移除）**：''')
cells.append(md(cm))

cells.append(md(f"""### 4.1 刪除關鍵資訊：與主題相關、但不足以判斷的 NEI 訓練資料（新）

**方法來源：** {PAPER}。[論文](https://aclanthology.org/2022.tacl-1.43/)
論文把證據中的一部分（整句、子句、修飾語、日期或數字）刪掉，觀察標籤是否變成「證據不足」，並用這類例子訓練模型，使「證據不足的判斷」與事實查核的表現都提升。
本次只用 CFEVER 訓練集與規則做出這類例子，不需要人工標註或外部資料；為了減少標籤雜訊，每種刪除都有自動檢查。

1. **部分證據**（`OMISSION_NEI["partial_evidence"]`＝1,500）：claim 的標準證據組至少有兩句時，隨機刪掉其中一句；其餘標準證據排在最前面，再補上 re-ranker 選出的非標準證據句，共 5 句。
   檢查：剩下的 5 句不能包含**任何一組**完整的標準證據（有些 claim 有多組證據）。
2. **刪除關鍵子句**（`OMISSION_NEI["key_clause"]`＝1,500，只用 supports）：從 claim 找出具體的資訊——數字＋單位（例如 `3月`、`5名`、`1989年`）、三位數以上的數字、《書名》，由長到短嘗試。
   在 context（標準證據優先的 5 句，與 supports 原本的 context 相同）中，把含有該資訊的子句（以「，」「；」切開）刪掉，保留同一句的其他子句。
   檢查：刪除後整個 context 不再出現該資訊；它不能出現在頁面標題中（標題會放在 context 前面）；每個被修改的句子至少留下 6 個字。
3. 兩種例子分別從打亂後的可驗證 claim 中依序挑選（`OMISSION_NEI["seed"]`），每個 claim 最多用一次。標籤都是 NOT ENOUGH INFO。

訓練集中符合條件的 claim：部分證據約 7,000 個、刪除關鍵子句約 2,450 個，因此兩種各取 1,500 個都足夠。
下一格會印出各種例子的數量與範例（刪除前後的 context），請確認刪掉的確實是 claim 需要的資訊。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
# 參考 Atanasova et al., TACL 2022：刪掉證據中 claim 需要的部分，讓 context 仍與主題相關、但不足以判斷（NOT ENOUGH INFO）。
CLAUSE_SPLIT = re.compile(r"(?<=[，；,;])")
NUM_UNIT = re.compile(r"(?<!\\d)(\\d+(?:\\.\\d+)?)([年月日歲名人位個次屆座號萬億%])?")

def key_spans(claim):
    """claim 中的具體資訊，由長到短：《書名》、數字＋單位、三位數以上的數字（比對前先移除空格）。"""
    text = normalize(claim)
    spans = [m.group() for m in re.finditer(r"《[^》]{1,30}》", text)]
    spans += [m.group() for m in NUM_UNIT.finditer(text) if m.group(2) or len(m.group(1)) >= 3]
    return sorted(dict.fromkeys(spans), key=len, reverse=True)

def edited_context(evidence, edits):
    """與 build_context 相同，但 edits 中的 (頁面, 句子編號) 換成修改後的文字。"""
    parts = []
    for page in dict.fromkeys(page for page, _ in evidence):
        sentence_ids = sorted(sid for p, sid in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(edits.get((page, sid), page_sentences[page][sid]) for sid in sentence_ids))
    return " ".join(parts)

def drop_key_clause(claim, evidence):
    """刪掉含有 claim 關鍵資訊的子句；回傳（新的 context, 關鍵資訊），不符合檢查時回傳 None。"""
    titles = "".join(base_title(page) for page, _ in evidence)
    context = build_context(evidence)
    for span in key_spans(claim):
        pattern = re.compile(r"(?<!\\d)" + re.escape(span) + r"(?!\\d)")
        if pattern.search(titles) or not pattern.search(normalize(context)):
            continue
        edits, ok = {}, True
        for page, sid in evidence:
            text = page_sentences[page][sid]
            if not pattern.search(normalize(text)):
                continue
            kept = "".join(c for c in CLAUSE_SPLIT.split(text) if not pattern.search(normalize(c)))
            kept = kept.strip().rstrip(" ，；、,;").strip()
            if len(normalize(kept)) < 6:
                ok = False
                break
            edits[(page, sid)] = kept if kept.endswith("。") else kept + " 。"
        if not ok:
            continue
        new_context = edited_context(evidence, edits)
        if not pattern.search(normalize(new_context)):
            return new_context, span
    return None

def omission_nei_examples(sources):
    """sources：(訓練資料索引, 標準證據組)。回傳 [(claim, context, 種類)]：部分證據在前、刪除關鍵子句在後。"""
    omit_rng = random.Random(OMISSION_NEI["seed"])
    order = omit_rng.sample(sources, len(sources))
    partial, clause = [], []
    for i, group in order:
        claim = train_df.at[i, "claim"]
        all_groups = [{(item[2], item[3]) for item in g} for g in train_df.at[i, "evidence"]]
        gold = sorted({(item[2], item[3]) for item in group})
        if len(partial) < OMISSION_NEI["partial_evidence"] and len(gold) >= 2:
            dropped = omit_rng.choice(gold)
            kept = [list(g) for g in gold if g != dropped]
            others = [e for e in train_ranked[i] if tuple(e) not in set().union(*all_groups)]
            evidence = (kept + others)[:EVIDENCE_TOP_K]
            if not any(g <= set(map(tuple, evidence)) for g in all_groups):
                partial.append((claim, build_context(evidence), "NEI：部分證據"))
                continue
        if len(clause) < OMISSION_NEI["key_clause"] and train_df.at[i, "label"].upper() == "SUPPORTS":
            result = drop_key_clause(claim, gold_first_evidence(group, train_ranked[i]))
            if result is not None:
                clause.append((claim, result[0], "NEI：刪除關鍵子句"))
                if len(clause) <= 3:
                    print(f"刪除關鍵子句 範例（{result[1]}）：{claim}\\n  刪除前：{build_context(gold_first_evidence(group, train_ranked[i]))[:150]}\\n  刪除後：{result[0][:150]}")
    for claim, context, _ in partial[:2]:
        print(f"部分證據 範例：{claim}\\n  context：{context[:150]}")
    print("刪除關鍵資訊的 NEI：部分證據", len(partial), "筆，刪除關鍵子句", len(clause), "筆")
    assert len(partial) == OMISSION_NEI["partial_evidence"] and len(clause) == OMISSION_NEI["key_clause"], "符合條件的 claim 不足"
    return partial + clause'''))

rc = s(34)
rc = R(rc, '# Modified with help from Claude (Anthropic): submission-6 recipe on the sub-15 ranking; deterministic gold order (stable caches).',
       '# Modified with help from Claude (Anthropic): submission-6 recipe on the sub-15 ranking; NEI slots filled first with omission examples (4.1).')
rc = R(rc, '''    # NOT ENOUGH INFO：移除標準證據句。
    need = target - counts[label_to_id["NOT ENOUGH INFO"]]
    for i, group in rng.sample(verifiable_sources, min(need, len(verifiable_sources))):
''', '''    # NOT ENOUGH INFO：先加入刪除關鍵資訊的例子（4.1 節），其餘名額移除全部標準證據句。
    need = target - counts[label_to_id["NOT ENOUGH INFO"]]
    removal_order = rng.sample(verifiable_sources, min(need, len(verifiable_sources)))   # 與 submission 15 相同的亂數呼叫，refutes 的抽樣不受影響
    omission = omission_nei_examples(verifiable_sources)[:need]
    for claim, context, kind in omission:
        cls_claims.append(claim)
        cls_contexts.append(context)
        cls_targets.append(label_to_id["NOT ENOUGH INFO"])
        augmentation_counts[kind] += 1
    for i, group in removal_order[:need - len(omission)]:
''')
cells.append(code(rc))

tm = s(35)
tm = R(tm, '只有訓練 seed 改為 `CLS_SEED`（2027）', '訓練 seed 與 submission 18 的 C 相同（`CLS_SEED`＝2027），只有 NEI 的合成方式（4.1 節）不同')
tm = R(tm, 'cls_probs_sub18*_<模型>', 'cls_probs_sub19c_<模型>')
tm = R(tm, 'cls_model_sub18*_<模型>', 'cls_model_sub19c_<模型>')
cells.append(md(tm))

tr = s(36)
tr = R(tr, '# Modified with help from Claude (Anthropic): submission-15 training loop, seed CLS_SEED, sub18 file names.',
       '# Modified with help from Claude (Anthropic): submission-15 training loop, seed CLS_SEED, sub19c file names (no NLI warm-up).')
tr = R(tr, '''NLI_WARMUP_MEMBERS = set()   # submission 18b 才做 OCNLI warm-up
nli_warmup = None
''', '')
tr = R(tr, '''    warm = model_name in NLI_WARMUP_MEMBERS
    prefix = "sub18b" if warm else "sub18"     # 沒有 warm-up 的模型與 submission 18 共用 fingerprint 與檔案
    train_fp = fingerprint("sub18", ''', '''    prefix = "sub19c"
    train_fp = fingerprint("sub19c", ''')
tr = R(tr, ', *([NLI_WARMUP, OCNLI_URLS] if warm else []))', ')')
tr = R(tr, '''            if warm:
                member = nli_warmup(model_name, member_tokenizer)
            elif model_name in NLI_HEAD_ORDER:''', '''            if model_name in NLI_HEAD_ORDER:''')
cells.append(code(tr))

cells.append(md("""### Ensemble Prediction：十二個模型

三組各四個模型，平均十二個機率，直接選機率最大的類別；全部成員固定採用，不依 dev 挑選，也不加類別偏移量。

| 組別 | 權重 | 訓練 |
|---|---|---|
| A | submission 15 上傳版本 | submission 15 的流程，seed 2026 |
| B | submission 16 執行時重新訓練（`cls_model_sub15r_*`） | 同上 |
| O | 本次 | 與 submission 18 的 C 相同（seed 2027），但 3,000 筆 NEI 改為刪除關鍵資訊（4.1 節） |

A、B 的 dev／test 機率由已存的機率重建（submission 15 證據上的機率，第二跳改變證據的 claim 換成 16b／17b 重新推論的結果），
並檢查 A 能重現 `submission-16b.csv`、A＋B 能重現 `submission-17b.csv` 的全部標籤。
第 5 節另外讀取 submission 18（C）、18b（N）、19（G）已存的機率作為參考，它們不進入提交的平均；程式也檢查 A＋B＋C、A＋B＋N 能重現 `submission-18.csv`、`submission-18b.csv`。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
import glob
changed_idx = {"dev": [i for i, x in enumerate(changed_dev) if x], "test": [i for i, x in enumerate(changed_test) if x]}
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
            out[model_name][split][changed_idx[split]] = updates[split]
    return out

def cached_group(probs_files):
    """讀取已在 submission 16b 證據上推論的 dev／test 機率（submission 18／18b／19）；檔案不存在的模型略過。"""
    return {m: torch.load(PROBS_DIR / f, map_location="cpu", weights_only=True)
            for m, f in probs_files.items() if (PROBS_DIR / f).is_file()}

NEW_GROUP = "O"
group_probs = {"A": reconstructed(SUB15_CLASSIFIERS, "sub16b"), "B": reconstructed(RETRAINED_CLASSIFIERS, "sub17b"),
               "C": cached_group(SUB18_CLASSIFIERS), "N": cached_group(SUB18B_CLASSIFIERS), "G": cached_group(SUB19_CLASSIFIERS),
               NEW_GROUP: {m: {"dev": dev_probabilities[m], "test": test_probabilities[m]} for m, _ in ENSEMBLE}}
def group_mean(groups, split, members=None):
    members = members or [m for m, _ in ENSEMBLE]
    return torch.stack([group_probs[g][m][split] for g in groups for m in members]).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]
sub16b_csv, sub17b_csv = pd.read_csv(SUB16B_SUBMISSION), pd.read_csv(SUB17B_SUBMISSION)
assert to_labels(group_mean("A", "test")) == sub16b_csv["predicted_label"].tolist(), "第一組無法重現 submission-16b.csv"
assert to_labels(group_mean("AB", "test")) == sub17b_csv["predicted_label"].tolist(), "第一、二組無法重現 submission-17b.csv"
assert len(group_probs["C"]) == 4 and to_labels(group_mean("ABC", "test")) == pd.read_csv(SUB18_SUBMISSION)["predicted_label"].tolist(), \\
    "A＋B＋C 無法重現 submission-18.csv"
assert len(group_probs["N"]) == 4 and to_labels(group_mean("ABN", "test")) == pd.read_csv(SUB18B_SUBMISSION)["predicted_label"].tolist(), \\
    "A＋B＋N 無法重現 submission-18b.csv"
assert len(group_probs["G"]) == 4, "找不到 submission 19（G）的機率"
print("A、A＋B、A＋B＋C、A＋B＋N 分別重現 submission-16b／17b／18／18b.csv 的全部 6,000 個標籤。")

dev_probs, test_probs = group_mean("AB" + NEW_GROUP, "dev"), group_mean("AB" + NEW_GROUP, "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
print("前 5 筆測試預測：", test_predictions[:5])'''))
cells.append(md(s(39)))
cells.append(code(s(40)))

# ------------------------------------------------------------ 5
cells.append(md("""## 5. Validation：與 submission 17b 比較

所有組合使用完全相同的 dev／test 證據，差異只來自分類器：

- **submission 17b（對照）**：A＋B 八個模型，目前上傳的版本（2277／3000）。
- **submission 19c（本次）**：A＋B＋O 十二個模型。**只有這一個組合用於提交規則**，其餘僅供參考。
- **submission 18、18b、19（參考）**：A＋B＋C（2277）、A＋B＋N（2283）、A＋B＋G（2275），同樣是十二個模型。
- **O 單獨 vs. C 單獨（2268）**：兩組只差 3,000 筆 NEI 的合成方式（seed 與其餘訓練資料都相同），是這次改變最直接的比較。
- **目標錯誤**：gold NEI 判成 refutes（17b：127）、gold refutes 判成 NEI（17b：182）。O 應該減少前者，且不明顯增加後者。

提交規則（事先固定）：submission 19c 的 strict 題數 ≥ `UPLOAD_MIN_STRICT`（2292）才上傳。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
evidence_found = torch.tensor([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])
multi = torch.tensor(multi_page)
MAIN = "submission 19c（本次，A＋B＋O）"
arms = {"submission 17b（對照，A＋B）": "AB", MAIN: "ABO", "submission 18（參考，A＋B＋C）": "ABC",
        "submission 18b（參考，A＋B＋N）": "ABN", "submission 19（參考，A＋B＋G）": "ABG",
        "O 單獨（參考）": "O", "C 單獨（參考，18）": "C", "N 單獨（參考，18b）": "N", "G 單獨（參考，19）": "G",
        "submission 16b（參考，A）": "A", "B 單獨（參考）": "B"}
def summary(dev_p):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & evidence_found
    return hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()),
                 "cfever": hit.float().mean().item(), "multi_page_strict": int(hit[multi].sum()),
                 "refutes_as_nei": int(((gold_ids == 1) & (pred == 2)).sum()),
                 "nei_as_refutes": int(((gold_ids == 2) & (pred == 1)).sum()),
                 "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)}}
print("單一模型 dev Accuracy（A／B／C／N／G／O）：")
metrics = {"members_dev_accuracy": {}}
for m, _ in ENSEMBLE:
    accs = [label_accuracy(group_probs[g][m]["dev"], dev_df) for g in "ABCNGO"]
    metrics["members_dev_accuracy"][m] = dict(zip("ABCNGO", accs))
    print(f"  {m:46s} " + " / ".join(f"{a:.4f}" for a in accs))
hits = {}
for name, groups in arms.items():
    hits[name], metrics[name] = summary(group_mean(groups, "dev"))
    r, x = metrics[name]["recall_by_class"], metrics[name]
    print(f"{name}: Accuracy {x['accuracy']:.4f}  CFEVER {x['cfever']:.4f} ({x['strict_hits']}/3000)  "
          f"多頁 strict {x['multi_page_strict']}/{int(multi.sum())}  recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}  "
          f"refutes→NEI {x['refutes_as_nei']}  NEI→refutes {x['nei_as_refutes']}")
assert metrics["submission 17b（對照，A＋B）"]["strict_hits"] == 2277, "對照組應為 submission 17b 的 2277 題"
base, new = hits["submission 17b（對照，A＋B）"], hits[MAIN]
metrics["strict_fixed_vs_sub17b"], metrics["strict_broken_vs_sub17b"] = int((new & ~base).sum()), int((base & ~new).sum())
print("相對 submission 17b：strict 修正", metrics["strict_fixed_vs_sub17b"], "題、變錯", metrics["strict_broken_vs_sub17b"], "題")
upload = metrics[MAIN]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["upload"] = bool(upload)
print(f"提交規則（strict ≥ {UPLOAD_MIN_STRICT}）：", "上傳 submission-19c.csv" if upload else "不上傳，保留 submission 17b")
confusion = pd.crosstab(pd.Series([labels[i] for i in gold_ids.tolist()], name="標準"),
                        pd.Series(dev_predictions, name="預測")).reindex(index=labels, columns=labels, fill_value=0)
print(confusion)
metrics["confusion_gold_rows"] = {g: confusion.loc[g].to_dict() for g in labels}
_ = (OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")'''))
cells.append(md(s(43)))
cells.append(code(s(44)))

# ------------------------------------------------------------ 6
cells.append(md("""## 6. 產生 submission.csv

提交檔需要 `id`、`predicted_label`、`predicted_evidence` 三欄。證據使用 `json.dumps()` 轉成合法 JSON 字串，NEI 的證據填 `[]`。
保持測試資料的 ID 與順序，輸出 `submission-19c.csv`（十二個模型：A＋B＋O），並列出與 submission 17b 不同的標籤數（證據與 submission 16b／17b 相同）。"""))
cells.append(code(s(46)))

# ------------------------------------------------------------ report
cells.append(md(f"""# Report — Submission 19c

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

Your private leaderboard score: **待公布後填入**

本報告對應 `NLP_HW3_NTHU_115065538_submission19c.ipynb` 與 `bert_student_output/submission-19c.csv`。執行完成後，依第 4～5 節的輸出填入標示「待填」的數字。

**評估範圍：** dev 共 3,000 題，supports、refutes、NOT ENOUGH INFO 各 1,000 題。Document／Evidence Recall 只計算 2,000 題可驗證 claim；
strict CFEVER 對 supports／refutes 同時要求標籤正確與前 5 句包含一組完整證據，NEI 只要求標籤正確。

---

## 1. Describe your method for retrieving Wikipedia documents and report Recall@N

**方法：標題比對（30 頁）與 fine-tuned BGE-M3（20 頁）混合檢索，再以句子分數重排頁面；超連結第二跳補上第二個頁面。**（與 submission 16b／17b 相同）

| 方法 | Recall@1 | Recall@5 | Recall@10 | 其他範圍 |
|---|---:|---:|---:|---:|
| 標題比對 | 0.4875 | 0.8160 | 0.8540 | @30：0.8635 |
| Dense（fine-tuned） | 0.7870 | 0.9025 | 0.9185 | @20：0.9325 |
| 混合候選全部頁面 | — | — | — | 0.9500 |
| 句子分數重排＋超連結第二跳 | 0.8585 | 0.9535 | 0.9575 | — |

## 2. Describe your method for retrieving evidence and report Recall@N

**方法：字元 bigram 預篩 100 句，兩個 cross-encoder（RoBERTa-large、Erlangshen-DeBERTa-v2-710M）打分並平均；再以超連結第二跳取代第 5 句。**（與 submission 16b／17b 相同）

| 證據 | Recall@1 | Recall@5 | Recall@10 | 多頁 claim R@5 |
|---|---:|---:|---:|---:|
| 平均 re-ranker | 0.5015 | 0.8955 | 0.9215 | 0.406 |
| **＋超連結第二跳** | 0.5015 | 0.9030 | 0.9325 | 0.488 |

## 3. Describe your classification method and report Accuracy

**方法：十二個模型平均機率的 ensemble。** 新的一組（O）與 submission 18 的 C 訓練方式相同（seed 2027），
但 5,271 筆合成 NEI 中有 3,000 筆改為參考 Atanasova et al.（TACL 2022）的「刪除關鍵資訊」例子：部分證據 1,500 筆、刪除關鍵子句 1,500 筆；
其餘 2,271 筆維持移除全部標準證據。三類各 11,085 筆，共 33,255 筆。

| 分類器 | A（seed 2026） | B（seed 2026，重訓） | C（seed 2027） | O（本次） |
|---|---:|---:|---:|---:|
| RoBERTa-large | 0.7567 | 0.7643 | 0.7583 | 待填 |
| MacBERT-large | 0.7647 | 0.7613 | 0.7620 | 待填 |
| Erlangshen-NLI | 0.7713 | 0.7713 | 0.7727 | 待填 |
| Erlangshen-DeBERTa-710M | 0.7780 | 0.7873 | 0.7750 | 待填 |
| **四模型平均** | 0.7850 | 0.7850 | 0.7853 | **待填** |

刪除關鍵資訊的範例：待填（第 4 節輸出）。

## 4. Additional analysis

| dev | 17b（A＋B） | **19c（A＋B＋O）** | 18（A＋B＋C） | 19（A＋B＋G） | O 單獨 | C 單獨 |
|---|---:|---:|---:|---:|---:|---:|
| Classification Accuracy | 0.7873 | 待填 | 0.7870 | 0.7877 | 待填 | 0.7853 |
| Strict CFEVER | 0.7590（2277） | 待填 | 0.7590（2277） | 0.7583（2275） | 待填 | 0.7560（2268） |
| NEI → refutes | 127 | 待填 | 129 | 142 | 待填 | 136 |
| refutes → NEI | 182 | 待填 | 184 | 169 | 待填 | 182 |
| recall S/R/N | 0.836/0.721/0.805 | 待填 | 0.834/0.723/0.804 | 0.834/0.736/0.793 | 待填 | 0.829/0.732/0.795 |
| strict 修正／變錯（相對 17b） | — | 待填 | 22／22 | 34／36 | — | — |

- 提交規則（strict ≥ 2292）：待填。

## 5. Generative AI Usage Statement

本 notebook 使用 Claude（Anthropic，透過 Claude Code）協助撰寫與修改程式及說明，修改過的程式格開頭皆有註明。
本次的訓練資料只來自 CFEVER 訓練集與規則，沒有使用 LLM 產生資料；dev／test 的所有預測都來自參數少於 1B 的 encoder。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024. [官方專案](https://github.com/IKMLab/CFEVER)
- {PAPER}. [ACL Anthology](https://aclanthology.org/2022.tacl-1.43/)
- [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)
- [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)
- [hfl/chinese-macbert-large](https://huggingface.co/hfl/chinese-macbert-large)
- [IDEA-CCNL/Erlangshen-Roberta-330M-NLI](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-NLI)
- [IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese](https://huggingface.co/IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese)
- [OpenCC](https://github.com/BYVoid/OpenCC)"""))

nb = nbf.v4.new_notebook(cells=cells, metadata=copy.deepcopy(SRC['metadata']))
out = ROOT / 'NLP_HW3_NTHU_115065538_submission19c.ipynb'
assert not out.exists(), out
for cc in nb.cells:
    if cc.cell_type == 'code':
        compile(cc.source, 'cell', 'exec')
nbf.write(nb, out)
print('wrote', out, len(nb.cells), 'cells; all code compiles')
