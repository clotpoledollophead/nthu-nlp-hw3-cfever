"""Generate the submission 19d notebook from the submission 18 notebook (cell sources only).

19d: BEVERS-style aggregation (DeHaven & Scott, FEVER workshop 2023). Evidence = sub 16b/17b. No classifier training.
    Features per claim (predeclared, 39):
      - concatenated input: mean probabilities of each classifier group A, B (17b), C (18), N (18b), G (19), O (19c)  -> 18
      - singleton input: the 8 A+B classifiers on (claim, one evidence sentence) for each of the 5 slots, averaged   -> 15
      - retrieval score of each of the 5 slots (averaged re-ranker z-score)                                         -> 5
      - number of distinct pages among the 5 slots                                                                  -> 1
    Aggregator: XGBoost trained on dev (as BEVERS does), with weight 0 for supports/refutes dev claims whose full gold
    evidence is not in the top 5 (their label can't score under strict CFEVER); plain BEVERS weighting is a reference arm. Dev score = out-of-fold predictions of a nested CV
    (outer 5 folds stratified by label; inner 4-fold grid search). Test = model fit on all dev with the grid chosen by 4-fold CV.
    Upload only if out-of-fold strict dev >= 2292.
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

BEVERS = "DeHaven & Scott, *BEVERS: A General, Simple, and Performant Framework for Automatic Fact Verification*, FEVER Workshop 2023（arXiv:2303.16974）"
XGB = "Chen & Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016"
cells = []
cells.append(md(f"""# CFEVER：三階段事實查核作業

本作業的三個階段：

1. **Document Retrieval**：混合檢索。標題比對取前 30 頁，加上 fine-tune 過的 `BAAI/bge-m3` dense retriever 取前 20 頁，兩份清單合併（與 submission 16b／17b 相同）。
2. **Evidence Retrieval**：字元 bigram 快速篩選 100 句後，兩個 cross-encoder re-ranker 平均，取前 5 句，再以超連結第二跳取代第 5 句（與 submission 16b／17b 相同）。
3. **Classification**：**本次新增：BEVERS 式的整合（aggregation）**，參考 {BEVERS}。不訓練新的分類器。

**做法：** BEVERS（CFEVER 排行榜第一名的系統）同時使用兩種分類輸入——把 5 句證據**串在一起**（concatenated）的預測，以及每一句證據**單獨**與 claim 配對（singleton）的預測——
再把這些機率與檢索分數交給 gradient boosting（XGBoost）分類器決定最終標籤；它在 FEVER 上比只用串接輸入多 0.2 FEVER score。本次對應的特徵（共 39 個）：

- **串接輸入**：已存的六組分類器（A、B＝17b；C＝18；N＝18b；G＝19；O＝19c）各自四個模型的平均機率（18 個）。
- **單句輸入**：17b 的八個模型（A＋B）對「claim＋第 i 句證據（加上頁面標題）」的預測，八個模型平均，5 句各 3 個機率（15 個）。
- **檢索分數**：5 句證據各自的平均 re-ranker 分數（5 個），以及 5 句來自幾個不同頁面（1 個）。

**訓練與評估：** 與 BEVERS 相同，整合模型用 **dev** 訓練（前面的模型都在 train 上訓練，train 上的機率過於樂觀）。
為了讓 dev 分數誠實，dev 的預測全部來自 **nested cross-validation 的 out-of-fold 預測**：外層 5 折（依標籤分層），每折的超參數只用該折的訓練部分以 4 折交叉驗證選擇。
test 的預測則用全部 dev 訓練的模型（超參數以 4 折交叉驗證選擇）。

**事先決定的規則**：out-of-fold strict dev ≥ **2292／3000（0.7640）**，即比 submission 17b（2277）高 0.005 以上，才上傳 `submission-19d.csv`；否則保留 submission 17b。

**需要先執行完 submission 19c**（O 組的機率）。請由上而下執行（使用 **nlp-hw3** kernel），不要與其他訓練中的 notebook 同時執行。
預估時間（A6000）：前面的檢索步驟讀取快取約 15 分鐘、八個模型的單句推論約 20 分鐘、XGBoost 交叉驗證數分鐘（CPU）。若沒有安裝 `xgboost`，程式會自動以 pip 安裝。
本 notebook 在 Claude（Anthropic 的生成式 AI）協助下完成，修改過的程式格開頭皆有註明。

此檔為 **submission19d** 版本。"""))

cells.append(md(s(1)))
cells.append(code(s(2)))
p = s(3)
p = R(p, '# Modified with help from Claude (Anthropic): submission 18 parameters (sub-16b evidence + a third classifier group).',
      '# Modified with help from Claude (Anthropic): submission 19d parameters (sub-16b evidence; BEVERS-style XGBoost aggregation, no new classifiers).')
p = R(p, 'EXPERIMENT_TAG = "submission-18"', 'EXPERIMENT_TAG = "submission-19d"')
p = R(p, '# Submission 18：檢索、re-ranker、第二跳沿用 submission 16b；第三組分類器（submission 15 的流程，seed 2027）＋17b 的兩組，十二個模型平均。',
      '# Submission 19d：檢索、re-ranker、第二跳沿用 submission 16b；以 XGBoost 整合六組分類器的串接預測、17b 八個模型的單句預測與檢索分數（BEVERS）。')
p = R(p, 'SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"\n',
      'SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"\n'
      'SUB18_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18/submission-18.csv"\n'
      'SUB18B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18b/submission-18b.csv"\n')
p = R(p, 'CLS_SEED = 2027            # 第三組分類器的訓練 seed（第一、二組為 2026）；資料增強仍用 SEED，訓練資料與 submission 15 相同',
      f'''CLS_SEED = 2027            # 本次不訓練分類器（保留參數，與 submission 18 相同）
# BEVERS 式整合（事先固定）：{BEVERS.replace('*', '')}；XGBoost：{XGB.replace('*', '')}（https://github.com/dmlc/xgboost）。
AGGREGATION = {{"groups": ["A", "B", "C", "N", "G", "O"], "outer_folds": 5, "inner_folds": 4,
               "grid": {{"max_depth": [2, 3, 4], "n_estimators": [100, 300], "learning_rate": [0.05, 0.1]}},
               "subsample": 0.8, "colsample_bytree": 0.8, "seed": 2026}}''')
p = R(p, '''                                                     "cls_probs_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_ddc5919ca056.pt"),
}''', '''                                                     "cls_probs_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_ddc5919ca056.pt"),
}
# 其他已存的分類器組（都在 submission 16b 的證據上推論）：C＝18、N＝18b、G＝19；O＝19c（檔名依 fingerprint，以 glob 讀取）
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

for i in range(4, 33):
    c = SRC['cells'][i]
    cells.append((md if c['cell_type'] == 'markdown' else code)(s(i)))

# ------------------------------------------------------------ 4
cells.append(md("""## 4. Classification：BEVERS 式整合（不訓練新的分類器）

### 4.1 讀取已存的六組分類器機率（串接輸入）

六組都是在 submission 16b 的證據上推論的四模型組（RoBERTa-L、MacBERT-L、Erlangshen-NLI、Erlangshen-DeBERTa-710M）。
A、B 由已存的機率重建，並檢查 A＋B 重現 `submission-17b.csv`；C、N 檢查 A＋B＋C、A＋B＋N 重現 `submission-18.csv`、`submission-18b.csv`。"""))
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
    return {m: torch.load(PROBS_DIR / f, map_location="cpu", weights_only=True) for m, f in probs_files.items()}

def globbed_group(prefix):
    """submission 19c 的 O 組：檔名含 fingerprint，每個模型必須恰好一個檔案。"""
    out = {}
    for m, _ in ENSEMBLE:
        files = glob.glob(str(PROBS_DIR / f"cls_probs_{prefix}_{m.split('/')[-1]}_*.pt"))
        assert len(files) == 1, f"找不到或有多個 {prefix} 的機率（請先執行 submission 19c）：{files}"
        out[m] = torch.load(files[0], map_location="cpu", weights_only=True)
    return out

group_probs = {"A": reconstructed(SUB15_CLASSIFIERS, "sub16b"), "B": reconstructed(RETRAINED_CLASSIFIERS, "sub17b"),
               "C": cached_group(SUB18_CLASSIFIERS), "N": cached_group(SUB18B_CLASSIFIERS), "G": cached_group(SUB19_CLASSIFIERS),
               "O": globbed_group("sub19c")}
def group_mean(groups, split):
    return torch.stack([group_probs[g][m][split] for g in groups for m, _ in ENSEMBLE]).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]
sub17b_csv = pd.read_csv(SUB17B_SUBMISSION)
assert to_labels(group_mean("AB", "test")) == sub17b_csv["predicted_label"].tolist(), "A＋B 無法重現 submission-17b.csv"
assert to_labels(group_mean("ABC", "test")) == pd.read_csv(SUB18_SUBMISSION)["predicted_label"].tolist(), "A＋B＋C 無法重現 submission-18.csv"
assert to_labels(group_mean("ABN", "test")) == pd.read_csv(SUB18B_SUBMISSION)["predicted_label"].tolist(), "A＋B＋N 無法重現 submission-18b.csv"
print("A＋B、A＋B＋C、A＋B＋N 分別重現 submission-17b／18／18b.csv。")
for g in AGGREGATION["groups"]:
    print(f"  {g} 組四模型平均 dev Accuracy：{label_accuracy(group_mean(g, 'dev'), dev_df):.4f}")'''))

cells.append(md("""### 4.2 單句輸入（singleton）與檢索分數

17b 的八個模型（A＋B，已存的權重）對每一句證據單獨推論：輸入為 claim 與「頁面標題：該句」（與 context 的格式相同，只是只有一句），
NLI 模型仍為證據在前、DeBERTa 仍先轉簡體。八個模型的機率平均後，依證據的順序（第 1～5 句）排列。機率依輸入快取到 `cache/cls_probs/cls_probs_sub19dsingle_*`。
檢索分數為該句的平均 re-ranker 分數（3.2 節；第二跳的句子使用第二跳候選的分數）。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
hop_avg = {split: [averaged(a, b) for a, b in zip(hop_scored[split]["roberta"], hop_scored[split]["deberta"])] for split in ("dev", "test")}
split_data = {"dev": (dev_df, dev_evidence), "test": (test_df, test_evidence)}

def slot_scores(split):
    """每個 claim 的 5 句證據的平均 re-ranker 分數（沒有分數時填 NaN）。"""
    out = []
    for own, hop, evidence in zip(base_scored[split], hop_avg[split], split_data[split][1]):
        score = {(p, s): v for v, p, s in hop}
        score.update({(p, s): v for v, p, s in own})
        out.append([score.get(tuple(e), float("nan")) for e in evidence] + [float("nan")] * (EVIDENCE_TOP_K - len(evidence)))
    return np.array(out)

single_probs = {}
for split in ("dev", "test"):
    data, evidence = split_data[split]
    owners, claims, contexts = [], [], []
    for i, (claim, ev) in enumerate(zip(data["claim"], evidence)):
        for slot, (p, sid) in enumerate(ev[:EVIDENCE_TOP_K]):
            owners.append((i, slot)); claims.append(claim); contexts.append(build_context([[p, sid]]))
    total = torch.zeros(len(claims), 3)
    for group, classifiers in (("A", SUB15_CLASSIFIERS), ("B", RETRAINED_CLASSIFIERS)):
        for model_name, (model_dir, _) in classifiers.items():
            path = PROBS_DIR / f"cls_probs_sub19dsingle_{split}_{model_dir}_{fingerprint(model_dir, claims, contexts)}.pt"
            if REUSE_CACHED_PROBS and path.exists():
                probs = torch.load(path, map_location="cpu", weights_only=True)
            else:
                tok = AutoTokenizer.from_pretrained(CLASSIFIER_DIR / model_dir)
                member = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER_DIR / model_dir, dtype=torch.float32).to(device)
                probs = pair_logits(member, tok, *member_inputs(model_name, claims, contexts), MAX_LENGTH, BATCH_SIZE * 16).softmax(dim=1)
                torch.save(probs, path)
                del member
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            total += probs
            print(f"單句推論完成：{split} {group} {model_name}")
    array = np.full((len(data), EVIDENCE_TOP_K, 3), np.nan)
    for (i, slot), row in zip(owners, (total / 8).numpy()):
        array[i, slot] = row
    single_probs[split] = array

def features(split):
    concat = np.concatenate([group_mean(g, split).numpy() for g in AGGREGATION["groups"]], axis=1)            # 18
    single = single_probs[split].reshape(len(split_data[split][0]), -1)                                    # 15
    pages = np.array([[len({p for p, _ in ev})] for ev in split_data[split][1]])                            # 1
    return np.concatenate([concat, single, slot_scores(split), pages], axis=1).astype(np.float32)          # 5 + 1
X_dev, X_test = features("dev"), features("test")
y_dev = np.array([label_to_id[l.upper()] for l in dev_df["label"]])
print("特徵維度：", X_dev.shape, X_test.shape)'''))

cells.append(md(f"""### 4.3 XGBoost 整合與 nested cross-validation

**來源：** {XGB}；套件 [`xgboost`](https://github.com/dmlc/xgboost)（Apache-2.0），沒有安裝時由下一格以 pip 自動安裝。

1. **外層 5 折**（依 dev 標籤分層，seed 2026）：每折的模型只用其他 4 折訓練，預測這一折；3,000 題的 dev 預測全部是 out-of-fold，用於第 5 節的分數與提交規則。
2. **內層 4 折**：每個外層折的超參數，只用該折的訓練部分，從事先固定的 12 組（`max_depth` 2／3／4 × `n_estimators` 100／300 × `learning_rate` 0.05／0.1）中以 4 折平均 log loss 選擇。
3. **test**：以全部 dev 做 4 折交叉驗證選超參數，再用全部 dev 訓練，預測 test。
4. **與 strict metric 一致的權重（本次的調整）**：supports／refutes 的 dev claim 若前 5 句沒有完整的標準證據（約 194 題），
   無論預測哪個標籤 strict 都拿不到分；讓 XGBoost 學這些題目的標籤，只會把模型推向「證據不足時也猜 supports／refutes」，反而傷害 NEI。
   因此訓練時這些題目的權重為 0（只影響訓練；所有 dev 題目都有 out-of-fold 預測並計分）。test 的證據沒有標準答案，不需要權重。
   BEVERS 原版（所有題目權重相同）列為第 5 節的參考。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
import itertools, subprocess, sys
try:
    import xgboost as xgb
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "xgboost==3.2.0"])
    import xgboost as xgb
print("xgboost", xgb.__version__)

def stratified_folds(y, k, seed):
    """依標籤分層的 k 折：每個類別各自打亂後輪流分配到各折。"""
    rng_f = np.random.RandomState(seed)
    fold = np.zeros(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng_f.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold

GRID = [dict(zip(AGGREGATION["grid"], values)) for values in itertools.product(*AGGREGATION["grid"].values())]
class Booster:
    """xgboost 原生 API 的小包裝（不需要 scikit-learn）：fit／predict_proba。"""
    def __init__(self, params):
        self.params = params
    def fit(self, X, y, w=None):
        config = {"objective": "multi:softprob", "num_class": 3, "tree_method": "hist", "nthread": 8,
                  "subsample": AGGREGATION["subsample"], "colsample_bytree": AGGREGATION["colsample_bytree"],
                  "seed": AGGREGATION["seed"], "max_depth": self.params["max_depth"], "eta": self.params["learning_rate"]}
        self.booster = xgb.train(config, xgb.DMatrix(X, label=y, weight=w), num_boost_round=self.params["n_estimators"])
        return self
    def predict_proba(self, X):
        return self.booster.predict(xgb.DMatrix(X))

def make_model(params):
    return Booster(params)

def choose_params(X, y, w, seed):
    """以內層 k 折的加權平均 log loss 選超參數。"""
    fold = stratified_folds(y, AGGREGATION["inner_folds"], seed)
    best = None
    for params in GRID:
        losses = []
        for f in range(AGGREGATION["inner_folds"]):
            model = make_model(params).fit(X[fold != f], y[fold != f], w[fold != f])
            p = np.clip(model.predict_proba(X[fold == f]), 1e-7, 1)
            nll = -np.log(p[np.arange((fold == f).sum()), y[fold == f]])
            losses.append((nll * w[fold == f]).sum() / w[fold == f].sum())
        if best is None or np.mean(losses) < best[0] - 1e-12:
            best = (float(np.mean(losses)), params)
    return best[1]

# 與 strict metric 一致的權重：supports／refutes 的 claim 若前 5 句沒有完整的標準證據，無論標籤為何 strict 都拿不到分，訓練時權重為 0。
dev_full_evidence = np.array([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])
w_strict = dev_full_evidence.astype(np.float32)
w_plain = np.ones(len(y_dev), dtype=np.float32)
print(f"訓練權重：{int(w_strict.sum())} 題權重 1，{int((w_strict == 0).sum())} 題（證據不完整的 supports／refutes）權重 0")

outer = stratified_folds(y_dev, AGGREGATION["outer_folds"], AGGREGATION["seed"])
def out_of_fold(X, w, verbose=False):
    """nested CV：外層每折以其他折訓練（內層選超參數），回傳 out-of-fold 機率與各折超參數。"""
    oof, chosen = np.zeros((len(y_dev), 3)), []
    for f in range(AGGREGATION["outer_folds"]):
        params = choose_params(X[outer != f], y_dev[outer != f], w[outer != f], AGGREGATION["seed"] + 1 + f)
        oof[outer == f] = make_model(params).fit(X[outer != f], y_dev[outer != f], w[outer != f]).predict_proba(X[outer == f])
        chosen.append(params)
        if verbose:
            print(f"外層第 {f + 1} 折：{params}，該折 Accuracy {(oof[outer == f].argmax(1) == y_dev[outer == f]).mean():.4f}")
    return oof, chosen

oof, chosen = out_of_fold(X_dev, w_strict, verbose=True)
final_params = choose_params(X_dev, y_dev, w_strict, AGGREGATION["seed"])
final_model = make_model(final_params).fit(X_dev, y_dev, w_strict)
print("test 使用的超參數（全部 dev 的 4 折交叉驗證）：", final_params)
dev_probs = torch.tensor(oof, dtype=torch.float32)
test_probs = torch.tensor(final_model.predict_proba(X_test), dtype=torch.float32)
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
print("前 5 筆測試預測：", test_predictions[:5])'''))
cells.append(md(s(39)))
cells.append(code(s(40)))

# ------------------------------------------------------------ 5
cells.append(md("""## 5. Validation：與 submission 17b 比較

所有組合使用完全相同的 dev／test 證據（submission 16b），差異只來自最後的分類：

- **submission 17b（對照）**：A＋B 八個模型平均（2277／3000）。
- **submission 19d（本次）**：XGBoost 整合的 **out-of-fold** 預測。**只有這一個組合用於提交規則。**
- **參考**：六組二十四個模型直接平均（不需訓練的整合）、不加權的 XGBoost（BEVERS 原版）、只用串接特徵的 XGBoost（同樣 nested CV），用來看權重、單句特徵與檢索分數的貢獻。

提交規則（事先固定）：submission 19d 的 out-of-fold strict 題數 ≥ `UPLOAD_MIN_STRICT`（2292）才上傳。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
gold_ids = torch.tensor(y_dev)
evidence_found = torch.tensor([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])
multi = torch.tensor(multi_page)
def summary(dev_p):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & evidence_found
    return hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()),
                 "cfever": hit.float().mean().item(), "multi_page_strict": int(hit[multi].sum()),
                 "refutes_as_nei": int(((gold_ids == 1) & (pred == 2)).sum()),
                 "nei_as_refutes": int(((gold_ids == 2) & (pred == 1)).sum()),
                 "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)}}

plain_oof, _ = out_of_fold(X_dev, w_plain)                                            # BEVERS 原版：所有 dev 題目權重相同
concat_only, _ = out_of_fold(X_dev[:, :3 * len(AGGREGATION["groups"])], w_strict)    # 只用串接特徵

MAIN = "submission 19d（本次，XGBoost out-of-fold）"
arms = {"submission 17b（對照，A＋B 平均）": group_mean("AB", "dev"), MAIN: dev_probs,
        "六組平均（參考，A＋B＋C＋N＋G＋O）": group_mean("ABCNGO", "dev"),
        "XGBoost 不加權（參考，BEVERS 原版，out-of-fold）": torch.tensor(plain_oof, dtype=torch.float32),
        "XGBoost 只用串接特徵（參考，out-of-fold）": torch.tensor(concat_only, dtype=torch.float32)}
metrics, hits = {"final_params": final_params, "outer_params": chosen}, {}
for name, p in arms.items():
    hits[name], metrics[name] = summary(p)
    r, x = metrics[name]["recall_by_class"], metrics[name]
    print(f"{name}: Accuracy {x['accuracy']:.4f}  CFEVER {x['cfever']:.4f} ({x['strict_hits']}/3000)  "
          f"recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}  "
          f"refutes→NEI {x['refutes_as_nei']}  NEI→refutes {x['nei_as_refutes']}")
assert metrics["submission 17b（對照，A＋B 平均）"]["strict_hits"] == 2277, "對照組應為 submission 17b 的 2277 題"
base, new = hits["submission 17b（對照，A＋B 平均）"], hits[MAIN]
metrics["strict_fixed_vs_sub17b"], metrics["strict_broken_vs_sub17b"] = int((new & ~base).sum()), int((base & ~new).sum())
print("相對 submission 17b：strict 修正", metrics["strict_fixed_vs_sub17b"], "題、變錯", metrics["strict_broken_vs_sub17b"], "題")
upload = metrics[MAIN]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["upload"] = bool(upload)
print(f"提交規則（strict ≥ {UPLOAD_MIN_STRICT}）：", "上傳 submission-19d.csv" if upload else "不上傳，保留 submission 17b")
gain = final_model.booster.get_score(importance_type="gain")
names = [f"{g}_{l}" for g in AGGREGATION["groups"] for l in ("S", "R", "N")] + \\
        [f"single{k + 1}_{l}" for k in range(EVIDENCE_TOP_K) for l in ("S", "R", "N")] + \\
        [f"score{k + 1}" for k in range(EVIDENCE_TOP_K)] + ["pages"]
metrics["feature_importance"] = dict(sorted(((n, float(gain.get(f"f{k}", 0.0))) for k, n in enumerate(names)), key=lambda x: -x[1]))
print("最重要的 10 個特徵：", list(metrics["feature_importance"].items())[:10])
_ = (OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")'''))
cells.append(md(s(43)))
cells.append(code(s(44)))

cells.append(md("""## 6. 產生 submission.csv

提交檔需要 `id`、`predicted_label`、`predicted_evidence` 三欄。證據使用 `json.dumps()` 轉成合法 JSON 字串，NEI 的證據填 `[]`。
保持測試資料的 ID 與順序，輸出 `submission-19d.csv`（XGBoost 以全部 dev 訓練的模型），並列出與 submission 17b 不同的標籤數（證據與 17b 相同）。"""))
cells.append(code(s(46)))

cells.append(md(f"""# Report — Submission 19d

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

Your private leaderboard score: **待公布後填入**

本報告對應 `NLP_HW3_NTHU_115065538_submission19d.ipynb` 與 `bert_student_output/submission-19d.csv`。執行完成後，依第 4～5 節的輸出填入標示「待填」的數字。

---

## 1. Describe your method for retrieving Wikipedia documents and report Recall@N

與 submission 16b／17b 相同：標題比對（30 頁）與 fine-tuned BGE-M3（20 頁）混合檢索；Document Recall@5 0.9535。

## 2. Describe your method for retrieving evidence and report Recall@N

與 submission 16b／17b 相同：bigram 預篩 100 句、兩個 cross-encoder 平均、超連結第二跳；Evidence Recall@5 0.9030。

## 3. Describe your classification method and report Accuracy

**BEVERS 式整合**：六組已訓練的分類器（24 個模型）的串接預測、17b 八個模型的單句預測、檢索分數，共 39 個特徵，以 XGBoost 在 dev 上訓練。
dev 分數為 nested cross-validation 的 out-of-fold 預測（外層 5 折、內層 4 折選超參數）。證據不完整的 supports／refutes dev 題目訓練權重為 0（與 strict metric 一致）。Accuracy：待填（17b：0.7873）。

## 4. Additional analysis

| dev | 17b（A＋B 平均） | **19d（加權 XGBoost, OOF）** | 六組平均 | 不加權 XGBoost（BEVERS） | 只用串接特徵 |
|---|---:|---:|---:|---:|---:|
| Classification Accuracy | 0.7873 | 待填 | 待填 | 待填 | 待填 |
| Strict CFEVER | 0.7590（2277） | 待填 | 待填 | 待填 | 待填 |
| strict 修正／變錯（相對 17b） | — | 待填 | — | — | — |

- 最重要的特徵：待填。
- 注意：整合模型使用 dev 標籤訓練；dev 分數為 out-of-fold，test 使用全部 dev 訓練的模型。

## 5. Generative AI Usage Statement

本 notebook 使用 Claude（Anthropic，透過 Claude Code）協助撰寫與修改程式及說明，修改過的程式格開頭皆有註明。
特徵中的 G 組（submission 19）是以開源 LLM（Qwen2.5-7B-Instruct）產生部分訓練資料所訓練的分類器；所有預測都來自參數少於 1B 的 encoder 與 XGBoost，LLM 不參與預測。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024. [官方專案](https://github.com/IKMLab/CFEVER)
- {BEVERS}. [arXiv](https://arxiv.org/abs/2303.16974)
- {XGB}. [xgboost](https://github.com/dmlc/xgboost)
- Atanasova et al., *Fact Checking with Insufficient Evidence*, TACL 2022（O 組，submission 19c）
- Qwen Team, *Qwen2.5 Technical Report*, arXiv:2412.15115（G 組的訓練資料，submission 19）
- [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)
- [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)
- [hfl/chinese-macbert-large](https://huggingface.co/hfl/chinese-macbert-large)
- [IDEA-CCNL/Erlangshen-Roberta-330M-NLI](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-NLI)
- [IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese](https://huggingface.co/IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese)
- [OpenCC](https://github.com/BYVoid/OpenCC)"""))

nb = nbf.v4.new_notebook(cells=cells, metadata=copy.deepcopy(SRC['metadata']))
out = ROOT / 'NLP_HW3_NTHU_115065538_submission19d.ipynb'
assert not out.exists(), out
for cc in nb.cells:
    if cc.cell_type == 'code':
        compile(cc.source, 'cell', 'exec')
nbf.write(nb, out)
print('wrote', out, len(nb.cells), 'cells; all code compiles')
