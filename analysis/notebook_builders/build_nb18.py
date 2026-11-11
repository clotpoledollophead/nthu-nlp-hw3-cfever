"""Generate submission 18 and 18b notebooks from the (relayouted) submission 17 notebook.

18 : third training run of the sub-15 recipe (classifier seed 2027) -> 12-model average with the two
     17b groups (A = sub-15 uploaded weights, B = sub-15r retrained copies), on sub-16b evidence.
18b: same, but RoBERTa-L, MacBERT-L and DeBERTa-710M are first warmed up on OCNLI (public Chinese NLI)
     before CFEVER fine-tuning (Erlangshen-NLI is already NLI-trained and is shared with 18).
Both: upload only if strict dev >= 2292 (17b 2277 + 0.005).
"""
import copy, json, sys
import nbformat as nbf
from pathlib import Path
ROOT = Path('/workspace/S115065538/nthu-nlp-hw3-cfever')
SRC = json.loads((ROOT / 'NLP_HW3_NTHU_115065538_submission17.ipynb').read_text())
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
def s(i): return ''.join(SRC['cells'][i]['source'])
def R(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old[:90])
    return text.replace(old, new)

OCNLI = {"train": "https://raw.githubusercontent.com/CLUEbenchmark/OCNLI/main/data/ocnli/train.50k.json",
         "dev": "https://raw.githubusercontent.com/CLUEbenchmark/OCNLI/main/data/ocnli/dev.json"}


def build(variant):
    B = variant == '18b'
    tag = 'submission-18b' if B else 'submission-18'
    new_group = 'N' if B else 'C'
    cells = []

    # ------------------------------------------------------------ intro
    change = ("""**本次的改變（相對 submission 17b）：** 第三組四個分類器，訓練前先在 **OCNLI**（公開的中文自然語言推論資料集，約 5 萬筆；來源：CLUE benchmark 官方 GitHub
[CLUEbenchmark/OCNLI](https://github.com/CLUEbenchmark/OCNLI)，由程式自動下載）上 warm-up。

submission 17b 的錯誤分析（`analysis/error_analysis_17b/`）顯示：723 個 strict 失分中 46% 是「前 5 句已含標準證據，標籤仍判錯」，
其中最大宗是 refutes → NEI（140 題）。這些 claim 多半與證據**隱含矛盾**（例如「在大學教書」對「從大學畢業」、「巡迴」對「首航」），
而現有的 refutes 增強只有改數字與反義詞。NLI 資料的 contradiction 類正是這種「不靠否定詞的矛盾」。

- RoBERTa-large、MacBERT-large、Erlangshen-DeBERTa-710M：OCNLI 1 epoch（entailment→supports、contradiction→refutes、neutral→NEI，保留分類層），再以 submission 15 的流程 fine-tune。
- Erlangshen-Roberta-330M-NLI 本身已在中文 NLI 上訓練，不再 warm-up；與 submission 18 第三組的同一個模型共用權重（fingerprint 相同，哪本先跑就由另一本讀取）。
- 分類器訓練的 seed 為 2027（submission 15／15r 為 2026）。

最終預測為十二個模型平均：17b 的兩組（第一組 A、第二組 B）＋本次的第三組（N）。""" if B else
              """**本次的改變（相對 submission 17b）：** 以 submission 15 的流程再訓練第三組四個分類器（分類器訓練 seed 改為 2027），最終預測為十二個模型平均：
17b 的兩組（第一組 A＝submission 15 上傳版本、第二組 B＝submission 16 執行時重新訓練的版本）＋本次的第三組（C）。

submission 17b 的進步（+10 題）來自平均兩次訓練，而不是哪一組權重較好（兩組單獨為 2267 與 2265 題）。
錯誤分析（`analysis/error_analysis_17b/`）顯示八個模型意見不一的 854 題正確率只有約 0.57，第三組的目標是這些題目。
submission 17 的經驗是：訓練方式不同的模型加入平均反而下降，因此第三組完全沿用 submission 15 的訓練資料與設定，只換 seed。""")
    cells.append(md(f"""# CFEVER：三階段事實查核作業

本作業的三個階段：

1. **Document Retrieval**：混合檢索。標題比對取前 30 頁，加上 fine-tune 過的 `BAAI/bge-m3` dense retriever 取前 20 頁，兩份清單合併（與 submission 16b／17b 相同）。
2. **Evidence Retrieval**：字元 bigram 快速篩選 100 句後，用兩個 cross-encoder re-ranker 打分並平均，取前 5 句，再以 Wikipedia 超連結第二跳取代第 5 句
   （與 submission 16b／17b 相同，程式會檢查 dev／test 證據逐筆相同）。
3. **Classification**：RoBERTa-large、MacBERT-large、Erlangshen-NLI、Erlangshen-DeBERTa-710M 各三份權重，共十二個模型平均機率，不加類別偏移量。

{change}

**事先決定的規則**：strict dev ≥ **2292／3000（0.7640）**，即比目前最佳的 submission 17b（2277）高 0.005 以上，才上傳 `{tag}.csv`；否則保留 submission 17b。

請由上而下執行（使用 **nlp-hw3** kernel）。所有模型皆為參數少於 1B 的 encoder，不使用 LLM{"；OCNLI 第一次執行時從 GitHub 下載（需要 Internet）" if B else ""}。
預估時間（A6000）：{"OCNLI warm-up 約 1～1.5 小時、" if B else ""}四個分類器約 3～4 小時；已存的分數、權重與機率會自動重用，中斷後可重跑。
本 notebook 在 Claude（Anthropic 的生成式 AI）協助下完成，修改過的程式格開頭皆有註明。

此檔為 **submission{variant}** 版本。"""))

    # ------------------------------------------------------------ 1
    cells.append(md(s(1)))
    cells.append(code(s(2)))
    p = s(3)
    p = R(p, '# Modified with help from Claude (Anthropic): submission 17 parameters (sub-16b evidence + classifiers retrained on hop contexts).',
          f'# Modified with help from Claude (Anthropic): submission {variant} parameters (sub-16b evidence + a third classifier group{" with OCNLI warm-up" if B else ""}).')
    p = R(p, 'EXPERIMENT_TAG = "submission-17"', f'EXPERIMENT_TAG = "{tag}"')
    p = R(p, '# Submission 17：檢索、re-ranker、第二跳全部沿用 submission 16b；以含第二跳的 context 重新訓練四個分類器。',
          f'# Submission {variant}：檢索、re-ranker、第二跳沿用 submission 16b；第三組分類器（submission 15 的流程{"＋OCNLI warm-up" if B else ""}，seed 2027）＋17b 的兩組，十二個模型平均。')
    p = R(p, 'UPLOAD_MIN_GAIN = 9     # strict dev 至少比 submission 16b 多 9 題（0.003）才上傳（0.005 = 2,000 題中的 10 題）。',
          '''SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"
UPLOAD_MIN_STRICT = 2292   # 事先固定：strict dev ≥ 2292／3000（submission 17b 的 2277 ＋ 0.005）才上傳
CLS_SEED = 2027            # 第三組分類器的訓練 seed（第一、二組為 2026）；資料增強仍用 SEED，訓練資料與 submission 15 相同''')
    p = R(p, '''    "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": ("cls_model_sub15_Erlangshen-DeBERTa-v2-710M-Chinese_ec0f97945336",
                                                     "cls_probs_sub15_Erlangshen-DeBERTa-v2-710M-Chinese_ed39024d5b9d.pt"),
}''', '''    "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": ("cls_model_sub15_Erlangshen-DeBERTa-v2-710M-Chinese_ec0f97945336",
                                                     "cls_probs_sub15_Erlangshen-DeBERTa-v2-710M-Chinese_ed39024d5b9d.pt"),
}
# 第二組：submission 16 執行時以相同流程重新訓練的 submission 15 分類器（submission 17b 使用）
RETRAINED_CLASSIFIERS = {
    "hfl/chinese-roberta-wwm-ext-large": ("cls_model_sub15r_chinese-roberta-wwm-ext-large_886cae00502b",
                                          "cls_probs_sub15r_chinese-roberta-wwm-ext-large_418dabf729f5.pt"),
    "hfl/chinese-macbert-large": ("cls_model_sub15r_chinese-macbert-large_5c7cb3ceb064",
                                  "cls_probs_sub15r_chinese-macbert-large_23e261cffc3f.pt"),
    "IDEA-CCNL/Erlangshen-Roberta-330M-NLI": ("cls_model_sub15r_Erlangshen-Roberta-330M-NLI_be2c2cbd829f",
                                              "cls_probs_sub15r_Erlangshen-Roberta-330M-NLI_b034f6d4ce0f.pt"),
    "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": ("cls_model_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_f4627bf42fa8",
                                                     "cls_probs_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_ddc5919ca056.pt"),
}''')
    if B:
        p = R(p, 'CLS_SEED = 2027            # 第三組分類器的訓練 seed',
              f'''# 外部資料：OCNLI（Original Chinese NLI；Hu et al., Findings of EMNLP 2020；CLUE benchmark 官方 GitHub：https://github.com/CLUEbenchmark/OCNLI）
# 第 4 節的程式第一次執行時從下列網址下載到 bert_student_output/data/，之後直接讀取。
# OCNLI warm-up（事先固定）：標籤對應 entailment→supports、contradiction→refutes、neutral→NEI；簡體轉繁體（DeBERTa 輸入仍會轉回簡體）
OCNLI_URLS = {json.dumps(OCNLI, indent=4)}
OCNLI_LABELS = {{"entailment": "SUPPORTS", "contradiction": "REFUTES", "neutral": "NOT ENOUGH INFO"}}
NLI_WARMUP_MEMBERS = {{"hfl/chinese-roberta-wwm-ext-large", "hfl/chinese-macbert-large",
                      "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese"}}   # Erlangshen-NLI 已是 NLI 模型
NLI_WARMUP = {{"epochs": 1, "max_length": 128, "batch_size": 32,
              "lr": {{"hfl/chinese-roberta-wwm-ext-large": 2e-5, "hfl/chinese-macbert-large": 2e-5,
                     "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": 1e-5}}}}
import opencc
to_traditional = opencc.OpenCC("s2t").convert   # OCNLI 簡體 → 繁體
CLS_SEED = 2027            # 第三組分類器的訓練 seed''')
    p = R(p, 'for model_dir, probs_file in SUB15_CLASSIFIERS.values():',
          'for model_dir, probs_file in list(SUB15_CLASSIFIERS.values()) + list(RETRAINED_CLASSIFIERS.values()):')
    p = R(p, 'raise FileNotFoundError(f"Required submission-15 classifier missing: {model_dir} / {probs_file}")',
          'raise FileNotFoundError(f"Required classifier missing: {model_dir} / {probs_file}")')
    p = R(p, 'for path in [PINNED_EMBEDDINGS, SUB14_EVIDENCE, SUB14_SUBMISSION, SUB15_SUBMISSION, SUB16B_EVIDENCE, SUB16B_SUBMISSION]:',
          'for path in [PINNED_EMBEDDINGS, SUB14_EVIDENCE, SUB14_SUBMISSION, SUB15_SUBMISSION, SUB16B_EVIDENCE, SUB16B_SUBMISSION, SUB17B_SUBMISSION]:')
    cells.append(code(p))
    cells.append(md(s(4)))
    cells.append(code(s(5)))

    # ------------------------------------------------------------ 2 (unchanged)
    for i in range(6, 19):
        c = SRC['cells'][i]
        cells.append((md if c['cell_type'] == 'markdown' else code)(s(i)))

    # ------------------------------------------------------------ 3
    cells.append(md(R(s(19), '4. **訓練集也做相同的排序與第二跳**（3.4 節，新）：分類器的訓練 context 由此產生。',
                      '4. **訓練集只做 re-ranker 排序、不做第二跳**（3.4 節，與 submission 15 相同；submission 17 對訓練集做第二跳後 dev 較差）：分類器的訓練 context 由此產生。')))
    for i in (20, 21):
        cells.append((md if SRC['cells'][i]['cell_type'] == 'markdown' else code)(s(i)))
    tp = s(22)
    tp = R(tp, 'def train_pair_model(model, tok, firsts, seconds, targets, max_length, batch_size, epochs, lr, grad_accum=1):',
           'def train_pair_model(model, tok, firsts, seconds, targets, max_length, batch_size, epochs, lr, grad_accum=1, seed=SEED):')
    tp = R(tp, '    rng = random.Random(SEED)\n', '    rng = random.Random(seed)   # 資料順序的 seed（第三組分類器傳入 CLS_SEED）\n')
    tp = '# Modified with help from Claude (Anthropic): train_pair_model takes the shuffling seed.\n' + tp
    cells.append(code(tp))
    for i in range(23, 28):
        cells.append((md if SRC['cells'][i]['cell_type'] == 'markdown' else code)(s(i)))
    hop = R(s(28), 'sentence_links = load_sentence_links({p for p, _ in anchors})   # 3.4 節再加入訓練集的連結',
            'sentence_links = load_sentence_links({p for p, _ in anchors})')
    hop = R(hop, '# Modified with help from Claude (Anthropic): submission-16b hop cell, now checked against the sub-16b evidence.',
            '# Modified with help from Claude (Anthropic): submission-16b hop cell, checked against the sub-16b evidence.')
    cells.append(code(hop))
    cells.append(md("""### 3.4 訓練集的排序（與 submission 15 相同）

兩個 re-ranker 為 24,012 筆訓練 claim 的 100 個候選句打分（讀取 submission 15 存下的分段快取，不需重新打分），以 dev 的標準化常數平均。
訓練集**不做**第二跳：第三組要與第一、二組用相同的訓練資料，平均才會有效（submission 17 以第二跳的訓練 context 重新訓練，單獨與加入平均都較差）。"""))
    cells.append(code('''# Modified with help from Claude (Anthropic): sub-15 training ranking (no training-set hop).
# Written with help from Claude (Anthropic), a generative AI assistant.
for name, model_dir, simplified in RERANKERS:
    model, tok = load_reranker(model_dir)
    scored[name]["train"] = scored_train(name, model_dir, model, tok, simplified, train_candidates)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
train_ranked = to_ranked([averaged(a, b) for a, b in zip(scored["roberta"]["train"], scored["deberta"]["train"])])
assert len(train_ranked) == len(train_df)
print("訓練集排序完成：", len(train_ranked), f"；Evidence Recall@5（僅供參考）{evidence_recall(train_ranked, train_df, 5):.4f}")'''))
    cells.append(md(s(31)))
    cells.append(code(s(32)))

    # ------------------------------------------------------------ 4
    cm = s(33)
    cm = R(cm, '## 4. Classification：四個模型的 Ensemble（以含第二跳的 context 重新訓練）',
           f'## 4. Classification：第三組四個分類器{"（OCNLI warm-up）" if B else ""}＋17b 的兩組，十二個模型的 Ensemble')
    cm = R(cm, '訓練資料的 context 與測試時一樣，都來自 re-ranker 的前 5 句。**本次的排序改為第 3.4 節「平均 re-ranker＋超連結第二跳」**，與 dev／test 使用的完全相同（submission 15／16b 的分類器用的是沒有第二跳的排序）：',
           '訓練資料的 context 與測試時一樣，都來自 re-ranker 的前 5 句（第 3.4 節的平均 re-ranker，與 submission 15 相同）：')
    cells.append(md(cm))
    rc = R(s(34), '# Modified with help from Claude (Anthropic): submission-6 recipe on hop rankings; deterministic gold order.',
           '# Modified with help from Claude (Anthropic): submission-6 recipe on the sub-15 ranking; deterministic gold order (stable caches).')
    cells.append(code(rc))

    tm = s(35)
    tm = R(tm, '訓練設定與 submission 6／13／15 相同（2 epochs、batch 4 × gradient accumulation 4、max length 512、10% warmup、weight decay 0.01、seed 2026）',
           '訓練設定與 submission 6／13／15 相同（2 epochs、batch 4 × gradient accumulation 4、max length 512、10% warmup、weight decay 0.01），只有訓練 seed 改為 `CLS_SEED`（2027）')
    tm = R(tm, '把機率存到 `OUTPUT_DIR/cls_probs_sub17_<模型>_<fingerprint>.pt`，權重存到 `cls_model_sub17_<模型>_<fingerprint>/`',
           '把機率存到 `cache/cls_probs/cls_probs_sub18*_<模型>_<fingerprint>.pt`，權重存到 `models/classifiers/cls_model_sub18*_<模型>_<fingerprint>/`')
    if B:
        tm += """

### OCNLI warm-up（新）

**外部資料來源：** OCNLI（Original Chinese Natural Language Inference，Hu et al., Findings of EMNLP 2020），CLUE benchmark 官方 GitHub
[CLUEbenchmark/OCNLI](https://github.com/CLUEbenchmark/OCNLI) 的 `data/ocnli/train.50k.json` 與 `data/ocnli/dev.json`。
下一格程式第一次執行時以 `requests` 從 `OCNLI_URLS` 下載到 `bert_student_output/data/`，之後直接讀取；不需手動下載。

`NLI_WARMUP_MEMBERS` 中的三個模型先在 OCNLI 訓練集（50,486 筆，去掉沒有共識標籤的 49 筆，共 50,437 筆）上訓練 1 epoch，再進行上面的 CFEVER fine-tune：

| 設定 | 值 |
|---|---|
| 標籤對應 | entailment → supports、contradiction → refutes、neutral → NEI（分類層直接沿用到 CFEVER） |
| 輸入 | premise 對應 context、hypothesis 對應 claim，順序與 CFEVER 相同（`member_inputs`） |
| 文字 | OCNLI 是簡體，先以 OpenCC `s2t` 轉繁體；DeBERTa 的輸入照常再轉回簡體 |
| 超參數 | 1 epoch、max length 128、batch 32、10% warmup；learning rate RoBERTa／MacBERT 2e-5、DeBERTa 1e-5；seed 2027 |

warm-up 後的權重存到 `models/classifiers/nli_warm_<模型>_<fingerprint>/`，並印出 OCNLI dev 的 accuracy 作為檢查（OCNLI 公開結果中，large 模型約 0.78～0.80）。
Erlangshen-NLI 的 fingerprint 與 submission 18 第三組相同（檔名前綴 `sub18`），兩本 notebook 共用。"""
    cells.append(md(tm))

    tr = s(36)
    tr = R(tr, '# Modified with help from Claude (Anthropic): submission-15 training loop, sub17 file names.',
           f'# Modified with help from Claude (Anthropic): submission-15 training loop, seed CLS_SEED, sub18 file names{"; OCNLI warm-up" if B else ""}.')
    tr = R(tr, '''for model_name, learning_rate in ENSEMBLE:
    short_name = model_name.split("/")[-1]
    train_fp = fingerprint("sub17", model_name, learning_rate, EPOCHS, BATCH_SIZE, GRAD_ACCUM, MAX_LENGTH, SEED,
                           cls_claims, cls_contexts, cls_targets, NLI_HEAD_ORDER.get(model_name),
                           model_name in EVIDENCE_FIRST, model_name in T2S)
    model_dir = CLASSIFIER_DIR / f"cls_model_sub17_{short_name}_{train_fp}"
    cache_path = PROBS_DIR / f"cls_probs_sub17_{short_name}_{fingerprint(str(OUTPUT_DIR / model_dir.name), inference_fingerprint)}.pt"''',
           '''for model_name, learning_rate in ENSEMBLE:
    short_name = model_name.split("/")[-1]
    warm = model_name in NLI_WARMUP_MEMBERS
    prefix = "sub18b" if warm else "sub18"     # 沒有 warm-up 的模型與 submission 18 共用 fingerprint 與檔案
    train_fp = fingerprint("sub18", model_name, learning_rate, EPOCHS, BATCH_SIZE, GRAD_ACCUM, MAX_LENGTH, SEED, CLS_SEED,
                           cls_claims, cls_contexts, cls_targets, NLI_HEAD_ORDER.get(model_name),
                           model_name in EVIDENCE_FIRST, model_name in T2S, *([NLI_WARMUP, OCNLI_URLS] if warm else []))
    model_dir = CLASSIFIER_DIR / f"cls_model_{prefix}_{short_name}_{train_fp}"
    cache_path = PROBS_DIR / f"cls_probs_{prefix}_{short_name}_{fingerprint(str(OUTPUT_DIR / model_dir.name), inference_fingerprint)}.pt"''')
    tr = R(tr, '''            torch.manual_seed(SEED)
            member_tokenizer = AutoTokenizer.from_pretrained(model_name)
            if model_name in NLI_HEAD_ORDER:''', '''            torch.manual_seed(CLS_SEED)
            member_tokenizer = AutoTokenizer.from_pretrained(model_name)
            if warm:
                member = nli_warmup(model_name, member_tokenizer)
            elif model_name in NLI_HEAD_ORDER:''')
    tr = R(tr, 'cls_targets, MAX_LENGTH, BATCH_SIZE, EPOCHS, learning_rate, GRAD_ACCUM)',
           'cls_targets, MAX_LENGTH, BATCH_SIZE, EPOCHS, learning_rate, GRAD_ACCUM, seed=CLS_SEED)')
    warm_code = '''
def load_ocnli(split):
    """下載（只在第一次）並讀取 OCNLI，回傳 premise、hypothesis（轉繁體）與 CFEVER 標籤編號。"""
    path = OUTPUT_DIR / "data" / f"ocnli_{split}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        import requests   # requests 使用 certifi 的憑證；部分環境的 urllib 會出現 SSL 驗證錯誤
        response = requests.get(OCNLI_URLS[split], timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
        print("已下載 OCNLI", split, "：", OCNLI_URLS[split], "→", path)
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    rows = [r for r in rows if r["label"] in OCNLI_LABELS]   # 去掉沒有共識標籤（"-"）的資料
    return ([to_traditional(r["sentence1"]) for r in rows], [to_traditional(r["sentence2"]) for r in rows],
            [label_to_id[OCNLI_LABELS[r["label"]]] for r in rows])

ocnli = {split: load_ocnli(split) for split in ("train", "dev")}
print("OCNLI：", {split: (len(v[2]), dict(collections.Counter(labels[t] for t in v[2]))) for split, v in ocnli.items()})
print("範例：", ocnli["train"][0][0], "／", ocnli["train"][1][0], "→", labels[ocnli["train"][2][0]])

def nli_warmup(model_name, tok):
    """在 OCNLI 上訓練 1 epoch，回傳已在 device 上、分類層為 supports／refutes／NEI 順序的模型；權重另存以便重用。"""
    short_name = model_name.split("/")[-1]
    warm_dir = CLASSIFIER_DIR / f"nli_warm_{short_name}_{fingerprint('ocnli_warmup_v1', model_name, NLI_WARMUP, OCNLI_URLS, CLS_SEED)}"
    if (warm_dir / "config.json").exists():
        print("讀取已存的 OCNLI warm-up 權重：", warm_dir)
        model = AutoModelForSequenceClassification.from_pretrained(warm_dir, dtype=torch.float32).to(device)
    else:
        print("---------- OCNLI warm-up", model_name, "----------")
        torch.manual_seed(CLS_SEED)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, dtype=torch.float32, num_labels=3,
            id2label=dict(enumerate(labels)), label2id={label: index for index, label in enumerate(labels)},
        ).to(device)
        premises, hypotheses, targets = ocnli["train"]
        model = train_pair_model(model, tok, *member_inputs(model_name, hypotheses, premises), targets,
                                 NLI_WARMUP["max_length"], NLI_WARMUP["batch_size"], NLI_WARMUP["epochs"],
                                 NLI_WARMUP["lr"][model_name], 1, seed=CLS_SEED)
        model.save_pretrained(warm_dir)
        print("已儲存 OCNLI warm-up 權重：", warm_dir)
    premises, hypotheses, targets = ocnli["dev"]
    dev_pred = pair_logits(model, tok, *member_inputs(model_name, hypotheses, premises),
                           NLI_WARMUP["max_length"], 64).argmax(1)
    print(f"{model_name} OCNLI dev Accuracy：{(dev_pred == torch.tensor(targets)).float().mean().item():.4f}")
    return model
'''
    if B:
        tr = R(tr, '\ninference_fingerprint = ', warm_code + '\ninference_fingerprint = ')
    else:
        tr = R(tr, '\ninference_fingerprint = ', '\nNLI_WARMUP_MEMBERS = set()   # submission 18b 才做 OCNLI warm-up\nnli_warmup = None\n\ninference_fingerprint = ')
    cells.append(code(tr))

    cells.append(md(f"""### Ensemble Prediction：十二個模型

三組各四個模型，平均十二個機率，直接選機率最大的類別；全部成員固定採用，不依 dev 挑選，也不加類別偏移量。

| 組別 | 權重 | 訓練 |
|---|---|---|
| A | submission 15 上傳版本 | submission 15 的流程，seed 2026 |
| B | submission 16 執行時重新訓練（`cls_model_sub15r_*`） | 同上 |
| {new_group} | 本次 | submission 15 的流程，seed 2027{"，三個模型先做 OCNLI warm-up" if B else ""} |

A、B 的 dev／test 機率由已存的機率重建（submission 15 證據上的機率，第二跳改變證據的 claim 換成 16b／17b 重新推論的結果），
並檢查 A 能重現 `submission-16b.csv`、A＋B 能重現 `submission-17b.csv` 的全部標籤。"""))
    cells.append(code(f'''# Written with help from Claude (Anthropic), a generative AI assistant.
import glob
changed_idx = {{"dev": [i for i, x in enumerate(changed_dev) if x], "test": [i for i, x in enumerate(changed_test) if x]}}
def reconstructed(classifiers, update_prefix):
    """submission 15 證據上的機率，證據被第二跳改變的 claim 換成重新推論的結果（submission 16b／17b 的快取）。"""
    out = {{}}
    for model_name, (_, probs_file) in classifiers.items():
        probs = torch.load(PROBS_DIR / probs_file, map_location="cpu", weights_only=True)
        files = glob.glob(str(PROBS_DIR / f"cls_probs_{{update_prefix}}_{{model_name.split('/')[-1]}}_*.pt"))
        assert len(files) == 1, files
        updates = torch.load(files[0], map_location="cpu", weights_only=True)
        out[model_name] = {{}}
        for split in ("dev", "test"):
            out[model_name][split] = probs[split].clone()
            out[model_name][split][changed_idx[split]] = updates[split]
    return out

NEW_GROUP = "{new_group}"
group_probs = {{"A": reconstructed(SUB15_CLASSIFIERS, "sub16b"), "B": reconstructed(RETRAINED_CLASSIFIERS, "sub17b"),
               NEW_GROUP: {{m: {{"dev": dev_probabilities[m], "test": test_probabilities[m]}} for m, _ in ENSEMBLE}}}}
def group_mean(groups, split):
    return torch.stack([group_probs[g][m][split] for g in groups for m, _ in ENSEMBLE]).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]
sub16b_csv, sub17b_csv = pd.read_csv(SUB16B_SUBMISSION), pd.read_csv(SUB17B_SUBMISSION)
assert to_labels(group_mean("A", "test")) == sub16b_csv["predicted_label"].tolist(), "第一組無法重現 submission-16b.csv"
assert to_labels(group_mean("AB", "test")) == sub17b_csv["predicted_label"].tolist(), "第一、二組無法重現 submission-17b.csv"
print("第一組重現 submission-16b.csv、第一＋二組重現 submission-17b.csv 的全部 6,000 個標籤。")

dev_probs, test_probs = group_mean("AB" + NEW_GROUP, "dev"), group_mean("AB" + NEW_GROUP, "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
print("前 5 筆測試預測：", test_predictions[:5])'''))
    cells.append(md(s(39)))
    cells.append(code(s(40)))

    # ------------------------------------------------------------ 5
    cells.append(md(f"""## 5. Validation：與 submission 17b 比較

三種組合使用完全相同的 dev／test 證據，差異只來自分類器：

- **submission 17b（對照）**：A＋B 八個模型，目前 dev 最佳（2277／3000）。
- **submission {variant}（本次）**：A＋B＋{new_group} 十二個模型。
- **第三組四模型（參考）**：只用 {new_group}，與 A（submission 16b，2267）、B（2265）比較單一組的水準{"，看 OCNLI warm-up 是否讓單一組變好" if B else ""}。

提交規則（事先固定）：submission {variant} 的 strict 題數 ≥ `UPLOAD_MIN_STRICT`（2292）才上傳。"""))
    cells.append(code(f'''# Written with help from Claude (Anthropic), a generative AI assistant.
gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
evidence_found = torch.tensor([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {{(item[2], item[3]) for item in group}} <= set(map(tuple, dev_evidence[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])
multi = torch.tensor(multi_page)
arms = {{"submission 17b（對照，A＋B）": "AB", "submission {variant}（本次，A＋B＋{new_group}）": "AB" + NEW_GROUP,
        "第三組四模型（參考，{new_group}）": NEW_GROUP, "submission 16b（參考，A）": "A", "第二組四模型（參考，B）": "B"}}
def summary(dev_p):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & evidence_found
    return hit, {{"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()),
                 "cfever": hit.float().mean().item(), "multi_page_strict": int(hit[multi].sum()),
                 "recall_by_class": {{l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)}}}}
print("單一模型 dev Accuracy（A／B／{new_group}）：")
metrics = {{"members_dev_accuracy": {{}}}}
for m, _ in ENSEMBLE:
    accs = [label_accuracy(group_probs[g][m]["dev"], dev_df) for g in "AB" + NEW_GROUP]
    metrics["members_dev_accuracy"][m] = dict(zip("AB" + NEW_GROUP, accs))
    print(f"  {{m:46s}} " + " / ".join(f"{{a:.4f}}" for a in accs))
hits = {{}}
for name, groups in arms.items():
    hits[name], metrics[name] = summary(group_mean(groups, "dev"))
    r = metrics[name]["recall_by_class"]
    print(f"{{name}}: Accuracy {{metrics[name]['accuracy']:.4f}}  CFEVER {{metrics[name]['cfever']:.4f}} "
          f"({{metrics[name]['strict_hits']}}/3000)  多頁 strict {{metrics[name]['multi_page_strict']}}/{{int(multi.sum())}}  "
          f"recall S/R/N {{r['supports']:.3f}}/{{r['refutes']:.3f}}/{{r['NOT ENOUGH INFO']:.3f}}")
assert metrics["submission 17b（對照，A＋B）"]["strict_hits"] == 2277, "對照組應為 submission 17b 的 2277 題"
base, new = hits["submission 17b（對照，A＋B）"], hits["submission {variant}（本次，A＋B＋{new_group}）"]
metrics["strict_fixed_vs_sub17b"], metrics["strict_broken_vs_sub17b"] = int((new & ~base).sum()), int((base & ~new).sum())
print("相對 submission 17b：strict 修正", metrics["strict_fixed_vs_sub17b"], "題、變錯", metrics["strict_broken_vs_sub17b"], "題")
upload = metrics["submission {variant}（本次，A＋B＋{new_group}）"]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["upload"] = bool(upload)
print(f"提交規則（strict ≥ {{UPLOAD_MIN_STRICT}}）：", "上傳 {tag}.csv" if upload else "不上傳，保留 submission 17b")
confusion = pd.crosstab(pd.Series([labels[i] for i in gold_ids.tolist()], name="標準"),
                        pd.Series(dev_predictions, name="預測")).reindex(index=labels, columns=labels, fill_value=0)
print(confusion)
metrics["confusion"] = confusion.to_dict()
(OUTPUT_DIR / f"{{EXPERIMENT_TAG}}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")'''))
    cells.append(md(s(43)))
    cells.append(code(s(44)))

    # ------------------------------------------------------------ 6
    cells.append(md(f"""## 6. 產生 submission.csv

提交檔需要 `id`、`predicted_label`、`predicted_evidence` 三欄。證據使用 `json.dumps()` 轉成合法 JSON 字串，NEI 的證據填 `[]`。
保持測試資料的 ID 與順序，輸出 `{tag}.csv`（十二個模型），並列出與 submission 17b 不同的標籤數（證據與 submission 16b／17b 相同）。"""))
    cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv(find_data_file("sample_submission.csv"))
submission = pd.DataFrame({
    "id": test_df["id"],
    "predicted_label": test_predictions,
    "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                           for label, evidence in zip(test_predictions, test_evidence)],
})
assert list(submission.columns) == list(sample_submission.columns)
assert submission["id"].tolist() == sample_submission["id"].tolist() == sub17b_csv["id"].tolist()
output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"
submission.to_csv(output, index=False, encoding="utf-8")
print(output, submission["predicted_label"].value_counts().to_dict(),
      "與 submission 17b 不同的標籤：", int((submission["predicted_label"] != sub17b_csv["predicted_label"]).sum()))'''))

    # ------------------------------------------------------------ report
    cls_method = ("**方法：十二個模型平均機率的 ensemble。** 第三組的 RoBERTa-large、MacBERT-large、DeBERTa-710M 先在 OCNLI（50,437 筆，從 CLUEbenchmark/OCNLI 官方 GitHub 下載）上 warm-up 1 epoch，"
                  "再以 submission 15 的流程 fine-tune（seed 2027）；Erlangshen-NLI 已是 NLI 模型，直接 fine-tune。" if B else
                  "**方法：十二個模型平均機率的 ensemble。** 第三組以 submission 15 的流程重新訓練（seed 2027）。")
    warm_rows = """
| OCNLI warm-up 後的 OCNLI dev Accuracy | RoBERTa-large 待填、MacBERT-large 待填、DeBERTa-710M 待填 |""" if B else ""
    cells.append(md(f"""# Report — Submission {variant}

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

Your private leaderboard score: **待公布後填入**

本報告對應 `NLP_HW3_NTHU_115065538_submission{variant}.ipynb` 與 `bert_student_output/{tag}.csv`。執行完成後，依第 4～5 節的輸出填入標示「待填」的數字。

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

{cls_method}
訓練資料沿用 submission 6／15 的流程（標準證據優先、移除證據產生 NEI、改數字／反義詞／否定產生 refutes，三類各 11,085 筆，共 33,255 筆）。

| 分類器 | A（seed 2026） | B（seed 2026，重訓） | {new_group}（本次） |
|---|---:|---:|---:|
| RoBERTa-large | 0.7567 | 0.7643 | 待填 |
| MacBERT-large | 0.7647 | 0.7613 | 待填 |
| Erlangshen-NLI | 0.7713 | 0.7713 | 待填 |
| Erlangshen-DeBERTa-710M | 0.7780 | 0.7873 | 待填 |
| **四模型平均** | 0.7850 | 0.7850 | **待填** |
{warm_rows}

## 4. Additional analysis

| dev | submission 17b（A＋B） | submission {variant}（A＋B＋{new_group}） | 第三組單獨 |
|---|---:|---:|---:|
| Classification Accuracy | 0.7873 | 待填 | 待填 |
| Strict CFEVER | 0.7590（2277） | 待填 | 待填 |
| 多頁 claim strict | 85/244 | 待填 | 待填 |
| recall S/R/N | 0.836/0.721/0.805 | 待填 | 待填 |
| strict 修正／變錯（相對 17b） | — | 待填 | — |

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
{"- Hu et al., *OCNLI: Original Chinese Natural Language Inference*, Findings of EMNLP 2020. [資料](https://github.com/CLUEbenchmark/OCNLI)" + chr(10) if B else ""}- [OpenCC](https://github.com/BYVoid/OpenCC)"""))

    nb = nbf.v4.new_notebook(cells=cells, metadata=copy.deepcopy(SRC['metadata']))
    out = ROOT / f'NLP_HW3_NTHU_115065538_submission{variant}.ipynb'
    assert not out.exists(), out
    for cc in nb.cells:
        if cc.cell_type == 'code':
            compile(cc.source, 'cell', 'exec')
    nbf.write(nb, out)
    print('wrote', out, len(nb.cells), 'cells; all code compiles')


for v in sys.argv[1:] or ['18', '18b']:
    build(v)
