"""Generate the submission 19 notebook from the submission 18b notebook (cell sources only).

19: a fourth classifier group (W) whose RoBERTa-L, MacBERT-L and DeBERTa-710M are warmed up on
    OCNLI + CMNLI (about 442k public Chinese NLI pairs, about 9x 18b's OCNLI-only warm-up) before the
    sub-15 CFEVER fine-tune; Erlangshen-NLI gets no warm-up but a new seed. Classifier seed 2028.
    Prediction: 16-model average A + B (17b) + N (18b's OCNLI group, read from its caches) + W.
    Upload only if strict dev >= 2292 (17b 2277 + 0.005), same rule as 18 / 18b.
"""
import copy, json
import nbformat as nbf
from pathlib import Path
ROOT = Path('/workspace/S115065538/nthu-nlp-hw3-cfever')
SRC = json.loads((ROOT / 'NLP_HW3_NTHU_115065538_submission18b.ipynb').read_text())
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
def s(i): return ''.join(SRC['cells'][i]['source'])
def R(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old[:90])
    return text.replace(old, new)

CMNLI_URL = "https://storage.googleapis.com/cluebenchmark/tasks/cmnli_public.zip"
cells = []

# ------------------------------------------------------------ intro
cells.append(md("""# CFEVER：三階段事實查核作業

本作業的三個階段：

1. **Document Retrieval**：混合檢索。標題比對取前 30 頁，加上 fine-tune 過的 `BAAI/bge-m3` dense retriever 取前 20 頁，兩份清單合併（與 submission 16b／17b／18b 相同）。
2. **Evidence Retrieval**：字元 bigram 快速篩選 100 句後，用兩個 cross-encoder re-ranker 打分並平均，取前 5 句，再以 Wikipedia 超連結第二跳取代第 5 句
   （與 submission 16b 相同，程式會檢查 dev／test 證據逐筆相同）。
3. **Classification**：RoBERTa-large、MacBERT-large、Erlangshen-NLI、Erlangshen-DeBERTa-710M 各四份權重，共十六個模型平均機率，不加類別偏移量。

**本次的改變（相對 submission 18b）：** 第四組四個分類器（W），訓練前的 NLI warm-up 改用 **OCNLI＋CMNLI**（約 44 萬筆，為 18b 只用 OCNLI 的約 9 倍）。

- submission 18b 的結果：OCNLI warm-up 的第三組（N）是目前最好的四模型組（2271，A 為 2267、B 為 2265），refutes recall 0.734（A／B 為 0.719／0.707），
  RoBERTa、MacBERT 單一模型各約 +0.01；但十二個模型平均只比 17b 多 6 題（2283），未達上傳門檻。方向有效、幅度不足，因此本次加大 NLI 資料量。
- **外部資料：** OCNLI（Hu et al., Findings of EMNLP 2020；[CLUEbenchmark/OCNLI](https://github.com/CLUEbenchmark/OCNLI)）與
  CMNLI（CLUE benchmark，Xu et al., COLING 2020；[CLUEbenchmark/CLUE](https://github.com/CLUEbenchmark/CLUE)；由 MNLI 與 XNLI 翻譯成中文）。
  兩者都由程式在第一次執行時自動下載，不需手動準備。
- RoBERTa-large、MacBERT-large、Erlangshen-DeBERTa-710M：OCNLI＋CMNLI 混合 1 epoch，再以 submission 15 的流程 fine-tune。
- Erlangshen-Roberta-330M-NLI 本身已在中文 NLI 上訓練，不做 warm-up，只換 seed 重新訓練（不與 18／18b 共用，避免同一個模型在平均中出現兩次）。
- 分類器訓練的 seed 為 2028（A／B 為 2026，N 為 2027）。

最終預測為十六個模型平均：17b 的兩組（A、B）＋18b 的第三組（N，讀取已存的機率）＋本次的第四組（W）。

**事先決定的規則**：strict dev ≥ **2292／3000（0.7640）**，即比 submission 17b（2277）高 0.005 以上，才上傳 `submission-19.csv`；否則保留 submission 17b。

請由上而下執行（使用 **nlp-hw3** kernel），**不要與其他訓練中的 notebook 同時執行**（兩個 DeBERTa-710M 同時訓練會超過 GPU 記憶體）。
所有模型皆為參數少於 1B 的 encoder，不使用 LLM；OCNLI 與 CMNLI 第一次執行時下載（需要 Internet，CMNLI 約 31 MB）。
預估時間（A6000）：NLI warm-up 約 3.5～4 小時、四個分類器約 4 小時；已存的權重與機率會自動重用，中斷後可重跑。
本 notebook 在 Claude（Anthropic 的生成式 AI）協助下完成，修改過的程式格開頭皆有註明。

此檔為 **submission19** 版本。"""))

# ------------------------------------------------------------ 1
cells.append(md(s(1)))
cells.append(code(s(2)))
p = s(3)
p = R(p, '# Modified with help from Claude (Anthropic): submission 18b parameters (sub-16b evidence + a third classifier group with OCNLI warm-up).',
      '# Modified with help from Claude (Anthropic): submission 19 parameters (sub-16b evidence + a fourth classifier group with OCNLI+CMNLI warm-up).')
p = R(p, 'EXPERIMENT_TAG = "submission-18b"', 'EXPERIMENT_TAG = "submission-19"')
p = R(p, '# Submission 18b：檢索、re-ranker、第二跳沿用 submission 16b；第三組分類器（submission 15 的流程＋OCNLI warm-up，seed 2027）＋17b 的兩組，十二個模型平均。',
      '# Submission 19：檢索、re-ranker、第二跳沿用 submission 16b；第四組分類器（submission 15 的流程＋OCNLI＋CMNLI warm-up，seed 2028）＋17b 的兩組＋18b 的第三組，十六個模型平均。')
p = R(p, 'SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"\n',
      'SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"\n'
      'SUB18B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18b/submission-18b.csv"\n')
p = R(p, '''# 外部資料：OCNLI（Original Chinese NLI；Hu et al., Findings of EMNLP 2020；CLUE benchmark 官方 GitHub：https://github.com/CLUEbenchmark/OCNLI）
# 第 4 節的程式第一次執行時從下列網址下載到 bert_student_output/data/，之後直接讀取。
# OCNLI warm-up（事先固定）：標籤對應 entailment→supports、contradiction→refutes、neutral→NEI；簡體轉繁體（DeBERTa 輸入仍會轉回簡體）''',
      '''# 外部資料（第 4 節的程式第一次執行時從下列網址下載到 bert_student_output/data/，之後直接讀取）：
# - OCNLI（Original Chinese NLI；Hu et al., Findings of EMNLP 2020；CLUE benchmark 官方 GitHub：https://github.com/CLUEbenchmark/OCNLI）
# - CMNLI（CLUE benchmark 的中文 MNLI，由 MNLI 與 XNLI 翻譯；Xu et al., COLING 2020；https://github.com/CLUEbenchmark/CLUE ，
#   下載網址取自該 README 的資料連結）
# NLI warm-up（事先固定）：標籤對應 entailment→supports、contradiction→refutes、neutral→NEI；去掉標籤為 "-" 的資料；
# 簡體轉繁體（DeBERTa 輸入仍會轉回簡體）；OCNLI 與 CMNLI 的訓練集合併後打亂，訓練 1 epoch''')
p = R(p, 'OCNLI_LABELS = {"entailment"', f'CMNLI_URL = "{CMNLI_URL}"\nOCNLI_LABELS = {{"entailment"')
p = R(p, '''NLI_WARMUP = {"epochs": 1, "max_length": 128, "batch_size": 32,''',
      '''NLI_WARMUP = {"data": ["ocnli_train", "cmnli_train"], "epochs": 1, "max_length": 128, "batch_size": 32,''')
p = R(p, 'to_traditional = opencc.OpenCC("s2t").convert   # OCNLI 簡體 → 繁體',
      'to_traditional = opencc.OpenCC("s2t").convert   # OCNLI／CMNLI 簡體 → 繁體')
p = R(p, 'CLS_SEED = 2027            # 第三組分類器的訓練 seed（第一、二組為 2026）',
      'CLS_SEED = 2028            # 第四組分類器的訓練 seed（第一、二組為 2026，第三組 N 為 2027）')
p = R(p, '''                                                     "cls_probs_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_ddc5919ca056.pt"),
}''', '''                                                     "cls_probs_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_ddc5919ca056.pt"),
}
# 第三組 N：submission 18b（OCNLI warm-up，seed 2027；Erlangshen-NLI 與 submission 18 共用），讀取已存的 dev／test 機率
SUB18B_CLASSIFIERS = {
    "hfl/chinese-roberta-wwm-ext-large": ("cls_model_sub18b_chinese-roberta-wwm-ext-large_57cb5fb1dd90",
                                          "cls_probs_sub18b_chinese-roberta-wwm-ext-large_9b8589eef79f.pt"),
    "hfl/chinese-macbert-large": ("cls_model_sub18b_chinese-macbert-large_47fafad85c24",
                                  "cls_probs_sub18b_chinese-macbert-large_136aeca6f790.pt"),
    "IDEA-CCNL/Erlangshen-Roberta-330M-NLI": ("cls_model_sub18_Erlangshen-Roberta-330M-NLI_67f8cc9854a7",
                                              "cls_probs_sub18_Erlangshen-Roberta-330M-NLI_f1d01c38b91e.pt"),
    "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": ("cls_model_sub18b_Erlangshen-DeBERTa-v2-710M-Chinese_77bdc4a74129",
                                                     "cls_probs_sub18b_Erlangshen-DeBERTa-v2-710M-Chinese_89a8af302494.pt"),
}''')
p = R(p, 'for model_dir, probs_file in list(SUB15_CLASSIFIERS.values()) + list(RETRAINED_CLASSIFIERS.values()):',
      'for model_dir, probs_file in list(SUB15_CLASSIFIERS.values()) + list(RETRAINED_CLASSIFIERS.values()) + list(SUB18B_CLASSIFIERS.values()):')
p = R(p, 'SUB16B_EVIDENCE, SUB16B_SUBMISSION, SUB17B_SUBMISSION]:',
      'SUB16B_EVIDENCE, SUB16B_SUBMISSION, SUB17B_SUBMISSION, SUB18B_SUBMISSION]:')
cells.append(code(p))

# ------------------------------------------------------------ 2, 3 (unchanged from 18b)
for i in range(4, 33):
    c = SRC['cells'][i]
    cells.append((md if c['cell_type'] == 'markdown' else code)(s(i)))

# ------------------------------------------------------------ 4
cm = R(s(33), '## 4. Classification：第三組四個分類器（OCNLI warm-up）＋17b 的兩組，十二個模型的 Ensemble',
       '## 4. Classification：第四組四個分類器（OCNLI＋CMNLI warm-up）＋17b、18b 的三組，十六個模型的 Ensemble')
cells.append(md(cm))
cells.append(code(s(34)))

tm = s(35)
tm = tm[:tm.index('### OCNLI warm-up（新）')]
tm = R(tm, '只有訓練 seed 改為 `CLS_SEED`（2027）', '只有訓練 seed 改為 `CLS_SEED`（2028）')
tm = R(tm, 'cls_probs_sub18*_<模型>', 'cls_probs_sub19_<模型>')
tm = R(tm, 'cls_model_sub18*_<模型>', 'cls_model_sub19_<模型>')
tm += """### NLI warm-up：OCNLI＋CMNLI（新）

**外部資料來源（兩者皆由下一格程式第一次執行時以 `requests` 下載到 `bert_student_output/data/`，之後直接讀取；不需手動下載）：**

| 資料 | 來源 | 下載網址 | 訓練筆數 |
|---|---|---|---:|
| OCNLI（Original Chinese NLI；Hu et al., Findings of EMNLP 2020） | [CLUEbenchmark/OCNLI](https://github.com/CLUEbenchmark/OCNLI) 官方 GitHub | `OCNLI_URLS` | 50,437 |
| CMNLI（CLUE 的中文 MNLI，由 MNLI 與 XNLI 翻譯；Xu et al., COLING 2020） | [CLUEbenchmark/CLUE](https://github.com/CLUEbenchmark/CLUE) README 的資料連結 | `CMNLI_URL`（zip，內含 `train.json`、`dev.json`） | 391,783 |

submission 18b 只用 OCNLI（5 萬筆）warm-up：單一模型與 refutes recall 都有提升，但幅度太小。本次把兩份訓練集合併（約 44 萬筆）後打亂，訓練 1 epoch，其餘設定與 18b 相同：

| 設定 | 值 |
|---|---|
| 標籤對應 | entailment → supports、contradiction → refutes、neutral → NEI（分類層直接沿用到 CFEVER）；去掉標籤為 "-" 的資料 |
| 輸入 | premise 對應 context、hypothesis 對應 claim，順序與 CFEVER 相同（`member_inputs`） |
| 文字 | 兩者都是簡體，先以 OpenCC `s2t` 轉繁體；DeBERTa 的輸入照常再轉回簡體 |
| 超參數 | 1 epoch、max length 128、batch 32、10% warmup；learning rate RoBERTa／MacBERT 2e-5、DeBERTa 1e-5；seed 2028 |

warm-up 後的權重存到 `models/classifiers/nli_warm_<模型>_<fingerprint>/`，並印出 OCNLI 與 CMNLI dev 的 accuracy 作為檢查
（18b 只用 OCNLI 時，OCNLI dev 為 RoBERTa 0.7715、MacBERT 0.7922）。
Erlangshen-NLI 不做 warm-up，以 seed 2028 重新訓練（檔名前綴 `sub19`）。"""
cells.append(md(tm))

tr = s(36)
tr = R(tr, '# Modified with help from Claude (Anthropic): submission-15 training loop, seed CLS_SEED, sub18 file names; OCNLI warm-up.',
       '# Modified with help from Claude (Anthropic): submission-15 training loop, seed CLS_SEED, sub19 file names; OCNLI+CMNLI warm-up.')
tr = R(tr, '''    prefix = "sub18b" if warm else "sub18"     # 沒有 warm-up 的模型與 submission 18 共用 fingerprint 與檔案
    train_fp = fingerprint("sub18", ''', '''    prefix = "sub19"
    train_fp = fingerprint("sub19", ''')
tr = R(tr, '*([NLI_WARMUP, OCNLI_URLS] if warm else []))', '*([NLI_WARMUP, OCNLI_URLS, CMNLI_URL] if warm else []))')
tr = R(tr, '''ocnli = {split: load_ocnli(split) for split in ("train", "dev")}
print("OCNLI：", {split: (len(v[2]), dict(collections.Counter(labels[t] for t in v[2]))) for split, v in ocnli.items()})
print("範例：", ocnli["train"][0][0], "／", ocnli["train"][1][0], "→", labels[ocnli["train"][2][0]])
''', '''def load_cmnli(split):
    """下載（只在第一次）CLUE 的 cmnli_public.zip，讀取其中的 train.json／dev.json；格式與 OCNLI 相同。"""
    import zipfile
    path = OUTPUT_DIR / "data" / "cmnli_public.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        import requests
        response = requests.get(CMNLI_URL, timeout=600)
        response.raise_for_status()
        path.write_bytes(response.content)
        print("已下載 CMNLI：", CMNLI_URL, "→", path)
    with zipfile.ZipFile(path) as archive:
        lines = archive.read(f"cmnli_public/{split}.json").decode("utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    rows = [r for r in rows if r.get("label") in OCNLI_LABELS]
    return ([to_traditional(r["sentence1"]) for r in rows], [to_traditional(r["sentence2"]) for r in rows],
            [label_to_id[OCNLI_LABELS[r["label"]]] for r in rows])

nli_data = {"ocnli_" + split: load_ocnli(split) for split in ("train", "dev")}
nli_data.update({"cmnli_" + split: load_cmnli(split) for split in ("train", "dev")})
for name, v in nli_data.items():
    print(name, len(v[2]), dict(collections.Counter(labels[t] for t in v[2])))
nli_train = tuple(sum((list(nli_data[name][k]) for name in NLI_WARMUP["data"]), []) for k in range(3))
print("NLI warm-up 訓練資料：", len(nli_train[2]), "筆")
print("CMNLI 範例：", nli_data["cmnli_train"][0][0], "／", nli_data["cmnli_train"][1][0], "→", labels[nli_data["cmnli_train"][2][0]])
''')
tr = R(tr, '''    """在 OCNLI 上訓練 1 epoch，回傳已在 device 上、分類層為 supports／refutes／NEI 順序的模型；權重另存以便重用。"""''',
       '''    """在 OCNLI＋CMNLI 上訓練 1 epoch，回傳已在 device 上、分類層為 supports／refutes／NEI 順序的模型；權重另存以便重用。"""''')
tr = R(tr, "fingerprint('ocnli_warmup_v1', model_name, NLI_WARMUP, OCNLI_URLS, CLS_SEED)",
       "fingerprint('nli_warmup_v2', model_name, NLI_WARMUP, OCNLI_URLS, CMNLI_URL, CLS_SEED)")
tr = R(tr, 'print("讀取已存的 OCNLI warm-up 權重：", warm_dir)', 'print("讀取已存的 NLI warm-up 權重：", warm_dir)')
tr = R(tr, 'print("---------- OCNLI warm-up", model_name, "----------")', 'print("---------- NLI warm-up（OCNLI＋CMNLI）", model_name, "----------")')
tr = R(tr, '        premises, hypotheses, targets = ocnli["train"]\n', '        premises, hypotheses, targets = nli_train\n')
tr = R(tr, 'print("已儲存 OCNLI warm-up 權重：", warm_dir)', 'print("已儲存 NLI warm-up 權重：", warm_dir)')
tr = R(tr, '''    premises, hypotheses, targets = ocnli["dev"]
    dev_pred = pair_logits(model, tok, *member_inputs(model_name, hypotheses, premises),
                           NLI_WARMUP["max_length"], 64).argmax(1)
    print(f"{model_name} OCNLI dev Accuracy：{(dev_pred == torch.tensor(targets)).float().mean().item():.4f}")''',
       '''    for name in ("ocnli_dev", "cmnli_dev"):
        premises, hypotheses, targets = nli_data[name]
        dev_pred = pair_logits(model, tok, *member_inputs(model_name, hypotheses, premises),
                               NLI_WARMUP["max_length"], 64).argmax(1)
        print(f"{model_name} {name} Accuracy：{(dev_pred == torch.tensor(targets)).float().mean().item():.4f}")''')
cells.append(code(tr))

cells.append(md("""### Ensemble Prediction：十六個模型

四組各四個模型，平均十六個機率，直接選機率最大的類別；全部成員固定採用，不依 dev 挑選，也不加類別偏移量。

| 組別 | 權重 | 訓練 |
|---|---|---|
| A | submission 15 上傳版本 | submission 15 的流程，seed 2026 |
| B | submission 16 執行時重新訓練（`cls_model_sub15r_*`） | 同上 |
| N | submission 18b | seed 2027，三個模型先做 OCNLI warm-up |
| W | 本次 | seed 2028，三個模型先做 OCNLI＋CMNLI warm-up |

A、B 的 dev／test 機率由已存的機率重建（submission 15 證據上的機率，第二跳改變證據的 claim 換成 16b／17b 重新推論的結果）；
N 直接讀取 submission 18b 存下的機率。程式檢查 A 能重現 `submission-16b.csv`、A＋B 能重現 `submission-17b.csv`、A＋B＋N 能重現 `submission-18b.csv` 的全部標籤。"""))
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

def cached_group(classifiers):
    """直接讀取已在 submission 16b 證據上推論的 dev／test 機率（submission 18b 的第三組）。"""
    return {m: {k: v for k, v in torch.load(PROBS_DIR / probs_file, map_location="cpu", weights_only=True).items()}
            for m, (_, probs_file) in classifiers.items()}

NEW_GROUP = "W"
group_probs = {"A": reconstructed(SUB15_CLASSIFIERS, "sub16b"), "B": reconstructed(RETRAINED_CLASSIFIERS, "sub17b"),
               "N": cached_group(SUB18B_CLASSIFIERS),
               NEW_GROUP: {m: {"dev": dev_probabilities[m], "test": test_probabilities[m]} for m, _ in ENSEMBLE}}
def group_mean(groups, split):
    return torch.stack([group_probs[g][m][split] for g in groups for m, _ in ENSEMBLE]).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]
sub16b_csv, sub17b_csv, sub18b_csv = (pd.read_csv(p) for p in (SUB16B_SUBMISSION, SUB17B_SUBMISSION, SUB18B_SUBMISSION))
assert to_labels(group_mean("A", "test")) == sub16b_csv["predicted_label"].tolist(), "第一組無法重現 submission-16b.csv"
assert to_labels(group_mean("AB", "test")) == sub17b_csv["predicted_label"].tolist(), "第一、二組無法重現 submission-17b.csv"
assert to_labels(group_mean("ABN", "test")) == sub18b_csv["predicted_label"].tolist(), "A＋B＋N 無法重現 submission-18b.csv"
print("A 重現 submission-16b.csv、A＋B 重現 submission-17b.csv、A＋B＋N 重現 submission-18b.csv 的全部 6,000 個標籤。")

dev_probs, test_probs = group_mean("ABN" + NEW_GROUP, "dev"), group_mean("ABN" + NEW_GROUP, "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
print("前 5 筆測試預測：", test_predictions[:5])'''))
cells.append(md(s(39)))
cells.append(code(s(40)))

# ------------------------------------------------------------ 5
cells.append(md("""## 5. Validation：與 submission 17b、18b 比較

所有組合使用完全相同的 dev／test 證據，差異只來自分類器：

- **submission 17b（對照）**：A＋B 八個模型，目前上傳的版本（2277／3000）。
- **submission 18b（參考）**：A＋B＋N 十二個模型（2283，未上傳）。
- **submission 19（本次）**：A＋B＋N＋W 十六個模型。**只有這一個組合用於提交規則**，其餘僅供參考。
- **A＋B＋W（參考）**：不含 N，與 18b 對照，看 OCNLI＋CMNLI 是否比只用 OCNLI 好。
- **第四組四模型（參考，W）**：與 N（2271）、A（2267）、B（2265）比較單一組的水準。

提交規則（事先固定）：submission 19 的 strict 題數 ≥ `UPLOAD_MIN_STRICT`（2292）才上傳。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
evidence_found = torch.tensor([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])
multi = torch.tensor(multi_page)
MAIN = "submission 19（本次，A＋B＋N＋W）"
arms = {"submission 17b（對照，A＋B）": "AB", "submission 18b（參考，A＋B＋N）": "ABN", MAIN: "ABNW",
        "A＋B＋W（參考）": "ABW", "第四組四模型（參考，W）": "W", "第三組四模型（參考，N）": "N",
        "submission 16b（參考，A）": "A", "第二組四模型（參考，B）": "B"}
def summary(dev_p):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & evidence_found
    return hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()),
                 "cfever": hit.float().mean().item(), "multi_page_strict": int(hit[multi].sum()),
                 "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)}}
print("單一模型 dev Accuracy（A／B／N／W）：")
metrics = {"members_dev_accuracy": {}}
for m, _ in ENSEMBLE:
    accs = [label_accuracy(group_probs[g][m]["dev"], dev_df) for g in "ABNW"]
    metrics["members_dev_accuracy"][m] = dict(zip("ABNW", accs))
    print(f"  {m:46s} " + " / ".join(f"{a:.4f}" for a in accs))
hits = {}
for name, groups in arms.items():
    hits[name], metrics[name] = summary(group_mean(groups, "dev"))
    r = metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {metrics[name]['accuracy']:.4f}  CFEVER {metrics[name]['cfever']:.4f} "
          f"({metrics[name]['strict_hits']}/3000)  多頁 strict {metrics[name]['multi_page_strict']}/{int(multi.sum())}  "
          f"recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}")
assert metrics["submission 17b（對照，A＋B）"]["strict_hits"] == 2277, "對照組應為 submission 17b 的 2277 題"
assert metrics["submission 18b（參考，A＋B＋N）"]["strict_hits"] == 2283, "submission 18b 應為 2283 題"
base, new = hits["submission 17b（對照，A＋B）"], hits[MAIN]
metrics["strict_fixed_vs_sub17b"], metrics["strict_broken_vs_sub17b"] = int((new & ~base).sum()), int((base & ~new).sum())
print("相對 submission 17b：strict 修正", metrics["strict_fixed_vs_sub17b"], "題、變錯", metrics["strict_broken_vs_sub17b"], "題")
upload = metrics[MAIN]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["upload"] = bool(upload)
print(f"提交規則（strict ≥ {UPLOAD_MIN_STRICT}）：", "上傳 submission-19.csv" if upload else "不上傳，保留 submission 17b")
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
保持測試資料的 ID 與順序，輸出 `submission-19.csv`（十六個模型），並列出與 submission 17b 不同的標籤數（證據與 submission 16b／17b 相同）。"""))
cells.append(code(s(46)))

# ------------------------------------------------------------ report
cells.append(md("""# Report — Submission 19

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

Your private leaderboard score: **待公布後填入**

本報告對應 `NLP_HW3_NTHU_115065538_submission19.ipynb` 與 `bert_student_output/submission-19.csv`。執行完成後，依第 4～5 節的輸出填入標示「待填」的數字。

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

**方法：十六個模型平均機率的 ensemble。** 第四組的 RoBERTa-large、MacBERT-large、DeBERTa-710M 先在 OCNLI＋CMNLI（約 44 萬筆，從 CLUE benchmark 官方來源下載）上 warm-up 1 epoch，
再以 submission 15 的流程 fine-tune（seed 2028）；Erlangshen-NLI 已是 NLI 模型，直接 fine-tune。
訓練資料沿用 submission 6／15 的流程（標準證據優先、移除證據產生 NEI、改數字／反義詞／否定產生 refutes，三類各 11,085 筆，共 33,255 筆）。

| 分類器 | A（seed 2026） | B（seed 2026，重訓） | N（18b，OCNLI） | W（本次，OCNLI＋CMNLI） |
|---|---:|---:|---:|---:|
| RoBERTa-large | 0.7567 | 0.7643 | 0.7673 | 待填 |
| MacBERT-large | 0.7647 | 0.7613 | 0.7720 | 待填 |
| Erlangshen-NLI | 0.7713 | 0.7713 | 0.7727 | 待填 |
| Erlangshen-DeBERTa-710M | 0.7780 | 0.7873 | 0.7860 | 待填 |
| **四模型平均** | 0.7850 | 0.7850 | 0.7847 | **待填** |

| warm-up 後的 NLI dev Accuracy | OCNLI dev | CMNLI dev |
|---|---:|---:|
| RoBERTa-large | 待填 | 待填 |
| MacBERT-large | 待填 | 待填 |
| DeBERTa-710M | 待填 | 待填 |

## 4. Additional analysis

| dev | 17b（A＋B） | 18b（A＋B＋N） | **19（A＋B＋N＋W）** | A＋B＋W | W 單獨 |
|---|---:|---:|---:|---:|---:|
| Classification Accuracy | 0.7873 | 0.7883 | 待填 | 待填 | 待填 |
| Strict CFEVER | 0.7590（2277） | 0.7610（2283） | 待填 | 待填 | 待填 |
| 多頁 claim strict | 85/244 | 84/244 | 待填 | 待填 | 待填 |
| recall S/R/N | 0.836/0.721/0.805 | 0.832/0.728/0.805 | 待填 | 待填 | 待填 |
| strict 修正／變錯（相對 17b） | — | 28／22 | 待填 | — | — |

- 混淆矩陣：待填（第 5 節輸出）。
- 提交規則（strict ≥ 2292）：待填。

## 5. Generative AI Usage Statement

本 notebook 使用 Claude（Anthropic，透過 Claude Code）協助撰寫與修改程式及說明，修改過的程式格開頭皆有註明。所有模型皆為參數少於 1B 的 encoder，未使用 LLM 產生預測。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024. [官方專案](https://github.com/IKMLab/CFEVER)
- [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)
- [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)
- [hfl/chinese-macbert-large](https://huggingface.co/hfl/chinese-macbert-large)
- [IDEA-CCNL/Erlangshen-Roberta-330M-NLI](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-NLI)
- [IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese](https://huggingface.co/IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese)
- Hu et al., *OCNLI: Original Chinese Natural Language Inference*, Findings of EMNLP 2020. [資料](https://github.com/CLUEbenchmark/OCNLI)
- Xu et al., *CLUE: A Chinese Language Understanding Evaluation Benchmark*, COLING 2020. [資料（CMNLI）](https://github.com/CLUEbenchmark/CLUE)
- Williams et al., *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference* (MNLI), NAACL 2018; Conneau et al., *XNLI*, EMNLP 2018（CMNLI 的原始英文資料）
- [OpenCC](https://github.com/BYVoid/OpenCC)"""))

nb = nbf.v4.new_notebook(cells=cells, metadata=copy.deepcopy(SRC['metadata']))
out = ROOT / 'NLP_HW3_NTHU_115065538_submission19.ipynb'
assert not out.exists(), out
for cc in nb.cells:
    if cc.cell_type == 'code':
        compile(cc.source, 'cell', 'exec')
nbf.write(nb, out)
print('wrote', out, len(nb.cells), 'cells; all code compiles')
