# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission20_crossfit.ipynb (written from scratch, no source notebook).

Submission 20: a fourth classifier group (X) trained on train + dev by 5-fold cross-fitting.
Evidence is unchanged from submission 16b/17b. The notebook reads the tracked caches
(re-ranker scores, evidence JSON, classifier probabilities), so it needs no retriever or
re-ranker weights. Run from the project root:  python analysis/notebook_builders/build_nb20_crossfit.py
"""
import json
import sys
from pathlib import Path

OUT = Path("NLP_HW3_NTHU_115065538_submission20_crossfit.ipynb")
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 20 — 用 train＋dev 交叉訓練的第四組分類器

Submission 17b（目前的最終版本）的分類器只用 `train.jsonl` 訓練。`dev.jsonl` 有 3,000 筆人工標註的 claim，
其中 refutes、NEI 各 1,000 筆，正是分類器最常混淆的兩類（train 只有 7,113／5,814 筆）。
本次把 dev 也拿來訓練，並用 **5-fold cross-fitting** 保留一個不偏的 dev 分數：

1. dev 依「同一來源的 claim 群組」切成 5 折（同組的改寫句不會跨折）。
2. 每一折：用 train＋其餘 4 折 dev 訓練四個分類器（流程與 submission 15 完全相同），預測「沒看過的那一折 dev」與全部 test。
3. dev 的機率全部來自沒看過該題的模型（out-of-fold），可以直接和 17b 比較；test 的機率是 5 個 fold 模型的平均。
4. 最終預測（事先固定）：17b 的兩組（A、B）＋新的一組（X），十二個成員平均，不加類別偏移量。

檢索、re-ranker、超連結第二跳都沿用 submission 16b／17b 的結果，證據逐筆相同。
本 notebook 直接讀取先前存下的快取（re-ranker 分數、證據、分類器機率），不需要 retriever／re-ranker 的權重；
這些快取由 `past_notebooks/` 中 submission 14–18 的 notebook 產生。所有預測都來自 1B 參數以下的 encoder，沒有使用 LLM。
""")

md("## 1. 套件與參數")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
import collections
import glob
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # 減少 GPU 記憶體碎片
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup
import opencc

SEED = 2026                 # data augmentation 的 seed（與 submission 15 相同）
CLS_SEED = 2029             # 第四組分類器的訓練 seed（A、B 為 2026，C 為 2027，G 為 2028）
FOLD_SEED = 2029            # dev 分折的 seed
N_FOLDS = 5
EVIDENCE_TOP_K = 5
EPOCHS, BATCH_SIZE, GRAD_ACCUM, MAX_LENGTH = 2, 4, 4, 512   # 與 submission 15 相同
UPLOAD_MIN_STRICT = 2292    # 事先固定：strict dev ≥ 2292／3000（17b 的 2277 ＋ 0.005）才上傳
EXPERIMENT_TAG = "submission-20-crossfit"
CACHE_PREFIX = "sub20"

DEBERTA_NAME = "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese"
REF_MODELS = [              # A、B、C 三組的四個模型（固定，用來重現先前的結果）
    ("hfl/chinese-roberta-wwm-ext-large", 2e-5),
    ("hfl/chinese-macbert-large", 2e-5),
    ("IDEA-CCNL/Erlangshen-Roberta-330M-NLI", 2e-5),
    (DEBERTA_NAME, 1e-5),
]
ENSEMBLE = list(REF_MODELS)  # 第四組（X）訓練的模型
NLI_HEAD_ORDER = {"IDEA-CCNL/Erlangshen-Roberta-330M-NLI": [2, 0, 1]}
EVIDENCE_FIRST = {"IDEA-CCNL/Erlangshen-Roberta-330M-NLI"}
T2S = {DEBERTA_NAME}
# DeBERTa-710M 以 batch 4 訓練在 24 GB GPU 上會記憶體不足，改為 batch 2 × accumulation 8（等效 batch 仍為 16，梯度相同）。
MEMBER_BATCH = {DEBERTA_NAME: (2, 8)}
TRAIN_LIMIT = None           # 只在 smoke test 時設定（每折只用前幾筆訓練）

# Smoke test：SUB20_SMOKE=1 時只跑 1 個模型、2 折、少量資料，檔名另外加上 smoke，不會影響正式結果。
SMOKE = os.environ.get("SUB20_SMOKE") == "1"
if SMOKE:
    ENSEMBLE, N_FOLDS, TRAIN_LIMIT = [REF_MODELS[1]], 2, 240
    EXPERIMENT_TAG, CACHE_PREFIX = "submission-20-smoke", "sub20smoke"
# 兩張 GPU 平行訓練：第二個行程設 SUB20_WORKER=1（只訓練、不彙整），並以相反順序取工作。
WORKER = os.environ.get("SUB20_WORKER") == "1"

OUTPUT_DIR = Path("bert_student_output")
SCORES_DIR, PROBS_DIR = OUTPUT_DIR / "cache/rerank_scores", OUTPUT_DIR / "cache/cls_probs"
CLASSIFIER_DIR = OUTPUT_DIR / "models/classifiers"
LOCK_DIR = PROBS_DIR / "locks"
LOCK_DIR.mkdir(parents=True, exist_ok=True)
SUB14_EVIDENCE = OUTPUT_DIR / "past_submissions/submission-14/submission-14-evidence.json"
SUB16B_EVIDENCE = OUTPUT_DIR / "past_submissions/submission-16b/submission-16b-evidence.json"
SUB16B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-16b/submission-16b.csv"
SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"
SUB18_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18/submission-18.csv"

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"
AMP_DTYPE = torch.bfloat16 if USE_AMP and torch.cuda.is_bf16_supported() else torch.float16
to_simplified = opencc.OpenCC("t2s").convert
print("使用裝置：", device, "混合精度：", AMP_DTYPE if USE_AMP else "無", "| smoke：", SMOKE, "| worker：", WORKER)

def fingerprint(*parts):
    """把任意可 JSON 化的內容雜湊成 12 碼，用來辨識快取是否由相同的輸入產生。"""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(json.dumps(part, ensure_ascii=False, default=str).encode("utf-8"))
    return digest.hexdigest()[:12]
''')

md("""
## 2. 資料、排序與證據（讀取快取）

- **訓練集排序**：兩個 re-ranker（RoBERTa-L、DeBERTa-710M）對每個 claim 的 100 個候選句的分數（submission 15 的快取），
  各自用 dev 的平均數／標準差標準化後相加。
- **dev 排序**：同一組 re-ranker 的 dev 分數（submission 14 的快取）。dev claim 作為訓練資料時用這個排序，與訓練集的做法一致（不含第二跳）。
- **dev／test 的最終證據**：submission 16b 的證據（含超連結第二跳），與 17b 逐筆相同。

程式會檢查由快取重建的 dev 前 5 句與 submission 14 的證據相同。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        return pd.read_json(file, lines=True)

train_df, dev_df = read_jsonl("train.jsonl"), read_jsonl("dev.jsonl")
test_df = read_jsonl("test.jsonl")[["id", "claim"]]
print("訓練／驗證／測試筆數：", len(train_df), len(dev_df), len(test_df))

def load_scores(pattern):
    files = glob.glob(str(SCORES_DIR / pattern))
    assert len(files) == 1, (pattern, files)
    return [[tuple(x) for x in items] for items in json.loads(Path(files[0]).read_text())]

scored = {}
for name in ("roberta", "deberta"):
    scored[name] = {"dev": load_scores(f"rerank_scores_sub14_{name}_dev_*.json"), "train": []}
    for start in range(0, len(train_df), 2000):
        scored[name]["train"] += load_scores(f"rerank_scores_sub15_{name}_train{start:05d}_*.json")
    assert len(scored[name]["train"]) == len(train_df) and len(scored[name]["dev"]) == len(dev_df)

def score_stats(items_list):
    values = np.array([s for items in items_list for s, _, _ in items])
    return float(values.mean()), float(values.std())
stats = {name: score_stats(scored[name]["dev"]) for name in scored}

def averaged(roberta_items, deberta_items):
    """每個 (頁面, 句子) 的標準化分數相加；兩份清單包含相同的候選句。"""
    (mr, sr), (md_, sd) = stats["roberta"], stats["deberta"]
    other = {(p, s): (v - md_) / sd for v, p, s in deberta_items}
    merged = [((v - mr) / sr + other[(p, s)], p, s) for v, p, s in roberta_items]
    return [[p, s] for _, p, s in sorted(merged, key=lambda x: -x[0])]

train_ranked = [averaged(a, b) for a, b in zip(scored["roberta"]["train"], scored["deberta"]["train"])]
dev_ranked = [averaged(a, b) for a, b in zip(scored["roberta"]["dev"], scored["deberta"]["dev"])]
del scored

sub14_evidence = json.loads(SUB14_EVIDENCE.read_text(encoding="utf-8"))
sub16b_evidence = json.loads(SUB16B_EVIDENCE.read_text(encoding="utf-8"))
for artifact in (sub14_evidence, sub16b_evidence):
    assert artifact["dev_ids"] == list(dev_df["id"]) and artifact["test_ids"] == list(test_df["id"])
assert [r[:EVIDENCE_TOP_K] for r in dev_ranked] == sub14_evidence["dev_evidence"], "dev 排序與 submission 14 不同"
dev_evidence, test_evidence = sub16b_evidence["dev_evidence"], sub16b_evidence["test_evidence"]
changed_idx = {split: [i for i, (a, b) in enumerate(zip(sub14_evidence[f"{split}_evidence"], sub16b_evidence[f"{split}_evidence"])) if a != b]
               for split in ("dev", "test")}
print("由快取重建的 dev 前 5 句與 submission 14 逐筆相同；最終證據使用 submission 16b（第二跳改變 dev",
      len(changed_idx["dev"]), "題、test", len(changed_idx["test"]), "題）。")

# 讀取需要的頁面句子：排序中的頁面、標準證據頁面、最終證據頁面。
needed_pages = set()
for ranked_list, data in ((train_ranked, train_df), (dev_ranked, dev_df)):
    for ranked in ranked_list:
        needed_pages.update(page for page, _ in ranked)
    for row in data.itertuples():
        if row.label.upper() != "NOT ENOUGH INFO":
            needed_pages.update(item[2] for group in row.evidence for item in group)
for evidence_list in (dev_evidence, test_evidence):
    for evidence in evidence_list:
        needed_pages.update(page for page, _ in evidence)

page_sentences = {}   # 頁面 id -> {原始句子編號: 句子文字}
with Path("wiki_pages.jsonl").open(encoding="utf-8") as file:
    for line in file:
        page = json.loads(line)
        if page["id"] not in needed_pages:
            continue
        sentences = {}
        for raw in page["lines"].split("\\n"):
            parts = raw.split("\\t")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].strip():
                sentences[int(parts[0])] = parts[1].strip()
        page_sentences[page["id"]] = sentences
print("已載入句子的頁面數：", len(page_sentences))

def base_title(page_id):
    """'大同區_(臺灣)' -> '大同區'。頁面 id 中的底線代表空格。"""
    return re.sub(r"_\\(.*\\)$", "", page_id).replace("_", " ").replace(" ", "")

def build_context(evidence):
    """同一頁的句子放在一起、依原始句子順序排列，前面加上頁面標題（與 submission 6／14 相同）。"""
    parts = []
    for page in dict.fromkeys(page for page, _ in evidence):
        sentence_ids = sorted(sid for p, sid in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(page_sentences[page][sid] for sid in sentence_ids))
    return " ".join(parts)

dev_contexts = [build_context(e) for e in dev_evidence]
test_contexts = [build_context(e) for e in test_evidence]
inference_fingerprint = fingerprint(list(dev_df["claim"]), dev_contexts, list(test_df["claim"]), test_contexts)
''')

md("""
## 3. 分類器的訓練資料（submission 15 的流程）

`build_training(data, ranked_list)` 把 submission 15 的流程包成函式，可用在任何有標籤的資料上：

- supports／refutes：標準證據排在最前面，再補上 re-ranker 的其他句子，共 5 句。
- NEI：re-ranker 的前 5 句。
- 三個類別補到相同筆數：NEI 以「移除標準證據句」產生；refutes 以改數字、反義詞、否定改寫 supports claim。

**檢查**：只用 train 呼叫這個函式，得到的訓練資料 fingerprint 必須等於 submission 18 第三組分類器的資料夾名稱，
表示由快取重建的資料與先前 notebook 完全相同。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
# The recipe is the submission-15 training-data cell, wrapped in a function so it can run on train + dev folds.
labels = ["supports", "refutes", "NOT ENOUGH INFO"]
label_to_id = {"SUPPORTS": 0, "REFUTES": 1, "NOT ENOUGH INFO": 2}

ANTONYMS = [("支持", "反對"), ("增加", "減少"), ("上升", "下降"), ("擴大", "縮小"), ("最大", "最小"),
            ("最高", "最低"), ("最早", "最晚"), ("最長", "最短"), ("最多", "最少"), ("之前", "之後"),
            ("以前", "以後"), ("早期", "晚期"), ("東部", "西部"), ("南部", "北部"), ("東方", "西方"),
            ("熱帶", "溫帶"), ("成功", "失敗"), ("勝利", "失敗"), ("允許", "禁止"), ("合法", "非法"),
            ("正面", "負面"), ("優點", "缺點"), ("多數", "少數"), ("高於", "低於"), ("大於", "小於"),
            ("內部", "外部"), ("國內", "國外"), ("古代", "現代"), ("公立", "私立"), ("男性", "女性"),
            ("開始", "結束"), ("出生", "逝世"), ("第一", "最後"), ("贊成", "反對")]
ANTONYM_MAP = {a: b for a, b in ANTONYMS} | {b: a for a, b in ANTONYMS}
ANTONYM_PATTERN = re.compile("|".join(sorted(map(re.escape, ANTONYM_MAP), key=len, reverse=True)))
NEGATABLE_IS = re.compile(r"(?<![不但還就總凡可若要只或正即於也])是(?!否)")

def perturb_number(claim, group, rng):
    titles = "".join(item[2] for item in group)
    spans = [m for m in re.finditer(r"\\d+", claim) if m.group() not in titles]
    if not spans:
        return None
    m = rng.choice(spans)
    value = int(m.group())
    if 1000 <= value <= 2100 and len(m.group()) == 4:       # 年份
        new_value = value + rng.choice([-1, 1]) * rng.randint(1, 30)
    else:
        delta = max(1, int(value * rng.uniform(0.2, 0.6)))
        new_value = value + delta if value < 2 or rng.random() < 0.5 else value - delta
    if new_value == value or new_value < 0:
        return None
    return claim[:m.start()] + str(new_value) + claim[m.end():]

def swap_antonym(claim, group, rng):
    matches = list(ANTONYM_PATTERN.finditer(claim))
    if not matches:
        return None
    m = rng.choice(matches)
    return claim[:m.start()] + ANTONYM_MAP[m.group()] + claim[m.end():]

def negate(claim, group, rng):
    if "不是" in claim:
        return None
    m = NEGATABLE_IS.search(claim)
    return None if m is None else claim[:m.start()] + "不是" + claim[m.end():]

def find_gold_group(row):
    """回傳第一組所有句子都讀得到的標準證據組；找不到則回傳 None。"""
    return next((g for g in row.evidence if all(item[3] in page_sentences.get(item[2], {}) for item in g)), None)

def gold_first_evidence(group, ranked):
    """標準證據依 re-ranker 的名次排在最前面；名次相同時依（頁面, 句子編號）排序，結果可重現。"""
    rank_of = {tuple(e): r for r, e in enumerate(ranked)}
    gold = sorted({(item[2], item[3]) for item in group}, key=lambda g: (rank_of.get(g, len(ranked)), g))
    gold = [list(g) for g in gold][:EVIDENCE_TOP_K]
    others = [e for e in ranked if e not in gold]
    return gold + others[:EVIDENCE_TOP_K - len(gold)]

def build_training(data, ranked_list, verbose=False):
    """回傳 (claims, contexts, targets)。data 的第 i 列對應 ranked_list[i]。"""
    data = data.reset_index(drop=True)
    claims, contexts, targets = [], [], []
    supports_sources, verifiable_sources = [], []
    for i, row in enumerate(data.itertuples()):
        label = row.label.upper()
        ranked = ranked_list[i]
        if label == "NOT ENOUGH INFO":
            evidence = ranked[:EVIDENCE_TOP_K]
        else:
            group = find_gold_group(row)
            if group is None:
                continue   # 找不到標準證據文字；略過以免標籤雜訊。
            evidence = gold_first_evidence(group, ranked)
            verifiable_sources.append((i, group))
            if label == "SUPPORTS":
                supports_sources.append((i, group))
        claims.append(row.claim); contexts.append(build_context(evidence)); targets.append(label_to_id[label])
    original = collections.Counter(labels[t] for t in targets)

    def add_example(claim, evidence, label):
        claims.append(claim); contexts.append(build_context(evidence)); targets.append(label_to_id[label.upper()])

    rng = random.Random(SEED)
    counts = collections.Counter(targets)
    target = max(counts.values())
    augmentation_counts = collections.Counter()
    # NOT ENOUGH INFO：移除標準證據句。
    need = target - counts[label_to_id["NOT ENOUGH INFO"]]
    for i, group in rng.sample(verifiable_sources, min(need, len(verifiable_sources))):
        all_gold = {(item[2], item[3]) for g in data.at[i, "evidence"] for item in g}
        evidence = [e for e in ranked_list[i] if tuple(e) not in all_gold][:EVIDENCE_TOP_K]
        if evidence:
            add_example(data.at[i, "claim"], evidence, "NOT ENOUGH INFO")
            augmentation_counts["NEI：移除證據"] += 1
    # refutes：依序嘗試改數字、反義詞、否定。
    need = target - counts[label_to_id["REFUTES"]]
    shuffled = rng.sample(supports_sources, len(supports_sources))
    for rule_name, rule in [("refutes：改數字", perturb_number), ("refutes：反義詞", swap_antonym), ("refutes：否定", negate)]:
        unused = []
        for i, group in shuffled:
            if sum(v for k, v in augmentation_counts.items() if k.startswith("refutes")) >= need:
                unused.append((i, group))
                continue
            new_claim = rule(data.at[i, "claim"], group, rng)
            if new_claim is None or new_claim == data.at[i, "claim"]:
                unused.append((i, group))
                continue
            add_example(new_claim, gold_first_evidence(group, ranked_list[i]), "refutes")
            augmentation_counts[rule_name] += 1
        shuffled = unused   # 每個 supports claim 最多產生一筆 refutes
    # 仍不足的類別：隨機重複原始資料。
    counts = collections.Counter(targets)
    original_count = len(targets) - sum(augmentation_counts.values())
    for label_id, count in counts.items():
        pool = [j for j in range(original_count) if targets[j] == label_id]
        for j in rng.choices(pool, k=target - count):
            claims.append(claims[j]); contexts.append(contexts[j]); targets.append(label_id)
            augmentation_counts[f"{labels[label_id]}：重複原始資料"] += 1
    if verbose:
        print("  原始：", dict(original), "｜augmentation：", dict(augmentation_counts), "｜合計", len(claims))
    return claims, contexts, targets

# 檢查：只用 train 重建的資料，fingerprint 必須等於 submission 18 第三組（C，seed 2027）的資料夾名稱。
print("只用 train（submission 15／18 的訓練資料）：")
check_claims, check_contexts, check_targets = build_training(train_df, train_ranked, verbose=True)
for model_name, learning_rate in REF_MODELS:
    fp = fingerprint("sub18", model_name, learning_rate, EPOCHS, BATCH_SIZE, GRAD_ACCUM, MAX_LENGTH, SEED, 2027,
                     check_claims, check_contexts, check_targets, NLI_HEAD_ORDER.get(model_name),
                     model_name in EVIDENCE_FIRST, model_name in T2S)
    expected = CLASSIFIER_DIR / f"cls_model_sub18_{model_name.split('/')[-1]}_{fp}"
    assert expected.is_dir(), f"重建的訓練資料與 submission 18 不同：{expected.name}"
print("重建的訓練資料與 submission 18 的四個 fingerprint 完全相同。")
del check_claims, check_contexts, check_targets
''')

md("""
## 4. dev 分折與各折的訓練資料

CFEVER 的 claim 是成組撰寫的：同一句原始敘述改寫出數個 claim，id 連續。同組的 claim 內容幾乎相同，
若分到不同折，模型等於看過答案。dev 的 id 間距不是 1–6 就是 8 以上，因此以「間距大於 6」切出群組，
整組分到同一折。每一折的訓練資料 = train（24,012 筆）＋其餘 4 折的 dev（約 2,400 筆），再套用上一節的流程。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
order = sorted(range(len(dev_df)), key=lambda i: dev_df.at[i, "id"])
group_of, group = {}, 0
for previous, current in zip([None] + order[:-1], order):
    if previous is not None and dev_df.at[current, "id"] - dev_df.at[previous, "id"] > 6:
        group += 1
    group_of[current] = group
groups = list(range(group + 1))
random.Random(FOLD_SEED).shuffle(groups)
fold_of_group = {g: n % N_FOLDS for n, g in enumerate(groups)}
dev_fold = np.array([fold_of_group[group_of[i]] for i in range(len(dev_df))])
print("dev 群組數：", len(groups), "；各折筆數：", np.bincount(dev_fold).tolist())
for fold in range(N_FOLDS):
    print(f"  fold {fold} 標籤：", dev_df.loc[dev_fold == fold, "label"].str.upper().value_counts().to_dict())

fold_training = []
for fold in range(N_FOLDS):
    keep = np.where(dev_fold != fold)[0]
    data = pd.concat([train_df[["id", "claim", "label", "evidence"]], dev_df.iloc[keep][["id", "claim", "label", "evidence"]]], ignore_index=True)
    ranked_list = train_ranked + [dev_ranked[i] for i in keep]
    print(f"fold {fold}：train {len(train_df)} ＋ dev {len(keep)}")
    training = build_training(data, ranked_list, verbose=True)
    if TRAIN_LIMIT:
        picked = random.Random(SEED).sample(range(len(training[0])), TRAIN_LIMIT)
        training = tuple([column[j] for j in picked] for column in training)
    fold_training.append(training)
''')

md("""
## 5. 訓練第四組分類器（4 個模型 × 5 折）

訓練設定與 submission 15 相同：2 epochs、batch 4 × gradient accumulation 4、最長 512 tokens、
learning rate 2e-5（DeBERTa-710M 為 1e-5，且以 batch 2 × accumulation 8 訓練以免記憶體不足，等效 batch 相同）、linear warmup 10%、bfloat16 混合精度。
Erlangshen-NLI 沿用原本的 NLI 分類層並把證據放在前面；DeBERTa 的輸入先轉為簡體。

每個（fold, 模型）訓練完立刻預測全部 dev 與 test，機率存成快取（檔名含訓練資料與輸入的 fingerprint），
權重不保留（20 個模型約 34 GB）。快取已存在就直接讀取。

兩張 GPU 可以同時跑：兩個行程各自以 lock 檔認領工作，不會重複訓練。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
# train_pair_model / pair_logits / member_inputs / load_with_nli_head are unchanged from submission 15–18.
def train_pair_model(model, tok, firsts, seconds, targets, max_length, batch_size, epochs, lr, grad_accum=1, seed=SEED):
    """以文字配對 (first, second) 訓練分類模型；動態 padding、混合精度、每 grad_accum 個 batch 更新一次。"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    batches_per_epoch = math.ceil(len(firsts) / batch_size)
    total_updates = epochs * math.ceil(batches_per_epoch / grad_accum)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_updates), total_updates)
    scaler = torch.amp.GradScaler(enabled=USE_AMP and AMP_DTYPE == torch.float16)
    order = list(range(len(firsts)))
    rng = random.Random(seed)
    for epoch in range(epochs):
        model.train()
        rng.shuffle(order)
        total_loss, step = 0.0, 0
        optimizer.zero_grad()
        for step, start in enumerate(range(0, len(order), batch_size), start=1):
            batch_ids = order[start:start + batch_size]
            inputs = tok([firsts[i] for i in batch_ids], [seconds[i] for i in batch_ids],
                         truncation=True, padding=True, max_length=max_length, return_tensors="pt").to(device)
            batch_targets = torch.tensor([targets[i] for i in batch_ids], device=device)
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                loss = model(**inputs, labels=batch_targets).loss
            scaler.scale(loss / grad_accum).backward()
            if step % grad_accum == 0 or step == batches_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            total_loss += loss.item()
            if step % (8000 // batch_size) == 0:
                print(f"  epoch {epoch + 1}, step {step}/{batches_per_epoch}, average loss = {total_loss / step:.4f}", flush=True)
        print(f"  epoch {epoch + 1} 完成, average loss = {total_loss / max(step, 1):.4f}", flush=True)
    return model

def pair_logits(model, tok, firsts, seconds, max_length, batch_size):
    """回傳每個文字配對的 logits（CPU tensor）。依長度排序後分批，減少 padding。"""
    model.eval()
    order = sorted(range(len(firsts)), key=lambda i: len(firsts[i]) + len(seconds[i]))
    logits = torch.empty(len(firsts), model.config.num_labels)
    with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            inputs = tok([firsts[i] for i in ids], [seconds[i] for i in ids], truncation=True, padding=True,
                         max_length=max_length, return_tensors="pt").to(device)
            logits[ids] = model(**inputs).logits.float().cpu()
    return logits

def member_inputs(model_name, claims, contexts):
    """依模型決定輸入：T2S 中的模型先轉簡體；EVIDENCE_FIRST 中的模型用 (context, claim)。"""
    claims, contexts = list(claims), list(contexts)
    if model_name in T2S:
        claims, contexts = [to_simplified(x) for x in claims], [to_simplified(x) for x in contexts]
    return (contexts, claims) if model_name in EVIDENCE_FIRST else (claims, contexts)

def load_with_nli_head(model_name):
    """載入已有 NLI 分類層的模型，把分類層的列重新排成 supports／refutes／NEI 的順序。"""
    model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float32)
    order = torch.tensor(NLI_HEAD_ORDER[model_name])
    with torch.no_grad():
        model.classifier.weight.copy_(model.classifier.weight[order].clone())
        model.classifier.bias.copy_(model.classifier.bias[order].clone())
    model.config.id2label = dict(enumerate(labels))
    model.config.label2id = {label: index for index, label in enumerate(labels)}
    return model

def job_paths(fold, model_name, learning_rate):
    claims, contexts, targets = fold_training[fold]
    train_fp = fingerprint(CACHE_PREFIX, fold, N_FOLDS, FOLD_SEED, model_name, learning_rate, EPOCHS, BATCH_SIZE, GRAD_ACCUM,
                           MAX_LENGTH, SEED, CLS_SEED, claims, contexts, targets, NLI_HEAD_ORDER.get(model_name),
                           model_name in EVIDENCE_FIRST, model_name in T2S, *MEMBER_BATCH.get(model_name, ()))
    stem = f"cls_probs_{CACHE_PREFIX}_f{fold}_{model_name.split('/')[-1]}_{fingerprint(train_fp, inference_fingerprint)}"
    return PROBS_DIR / f"{stem}.pt", LOCK_DIR / f"{stem}.lock"

def try_lock(lock_path):
    """建立 lock 檔認領工作；若持有者的行程已不存在（先前中斷），移除後重新認領。"""
    for _ in range(2):
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode()); os.close(fd)
            return True
        except FileExistsError:
            try:
                os.kill(int(lock_path.read_text() or 0), 0)
                return False          # 另一個行程正在訓練
            except (ProcessLookupError, ValueError, FileNotFoundError):
                lock_path.unlink(missing_ok=True)
    return False

def run_job(fold, model_name, learning_rate, cache_path):
    claims, contexts, targets = fold_training[fold]
    print(f"========== fold {fold}｜{model_name}｜{len(claims)} 筆 ==========", flush=True)
    started = time.time()
    torch.manual_seed(CLS_SEED)
    tok = AutoTokenizer.from_pretrained(model_name)
    if model_name in NLI_HEAD_ORDER:
        model = load_with_nli_head(model_name).to(device)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, dtype=torch.float32, num_labels=3, id2label=dict(enumerate(labels)),
            label2id={label: index for index, label in enumerate(labels)}).to(device)
    batch_size, grad_accum = MEMBER_BATCH.get(model_name, (BATCH_SIZE, GRAD_ACCUM))
    model = train_pair_model(model, tok, *member_inputs(model_name, claims, contexts), targets,
                             MAX_LENGTH, batch_size, EPOCHS, learning_rate, grad_accum, seed=CLS_SEED)
    probs = {split: pair_logits(model, tok, *member_inputs(model_name, data["claim"], ctx), MAX_LENGTH, BATCH_SIZE * 8).softmax(dim=1)
             for split, data, ctx in [("dev", dev_df, dev_contexts), ("test", test_df, test_contexts)]}
    temporary = cache_path.with_suffix(".tmp")
    torch.save(probs, temporary)
    os.replace(temporary, cache_path)
    held_out = torch.tensor(dev_fold == fold)
    gold = torch.tensor([label_to_id[l.upper()] for l in dev_df["label"]])
    accuracy = (probs["dev"].argmax(1) == gold)[held_out].float().mean().item()
    print(f"  已儲存 {cache_path.name}；held-out dev Accuracy {accuracy:.4f}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

jobs = [(fold, name, lr) for fold in range(N_FOLDS) for name, lr in ENSEMBLE]
if WORKER:
    jobs = jobs[::-1]
while True:
    waiting = 0
    for fold, model_name, learning_rate in jobs:
        cache_path, lock_path = job_paths(fold, model_name, learning_rate)
        if cache_path.exists():
            continue
        if not try_lock(lock_path):
            waiting += 1
            continue
        try:
            if not cache_path.exists():
                run_job(fold, model_name, learning_rate, cache_path)
        finally:
            lock_path.unlink(missing_ok=True)
    if waiting == 0 or WORKER:
        break
    time.sleep(60)   # 其餘工作由另一個行程訓練中，等它完成
print("本行程的訓練工作完成。")
if WORKER:
    raise SystemExit(0)   # 第二個行程只負責訓練，彙整由主要的 notebook 執行
''')

md("""
## 6. 彙整與驗證

- **X 組的 dev 機率**：每一題取「沒看過這一題」的那個 fold 模型（out-of-fold），每個模型型別一份。
- **X 組的 test 機率**：每個模型型別取 5 個 fold 模型的平均。
- **A、B、C 組**：從快取重建（A＝submission 15／16b，B＝17b 的第二組，C＝submission 18 的第三組，只換 seed、不含 dev 資料）。
  程式檢查 A、A＋B、A＋B＋C 能重現 `submission-16b.csv`、`submission-17b.csv`、`submission-18.csv` 的全部標籤。

| 組合 | 說明 |
|---|---|
| A＋B（對照） | submission 17b，目前的最終版本，strict 2277 |
| **A＋B＋X（本次，事先固定）** | 十二個成員平均 |
| X | 只用新的一組；直接對照是 C（同流程、不含 dev 資料，strict 2268） |
| A＋B＋C（參考） | submission 18：多一組只換 seed 的模型，沒有進步 |

dev 上 X 的每個型別只有 1 個模型（out-of-fold），test 上是 5 個模型的平均，所以 dev 分數對 X 略為保守。

**類別先驗對齊（只列出，不採用）**：dev 與官方 test 的三個類別各佔 1/3，而 17b 在 dev 上預測 1001／917／1082。
把機率加上偏移量使三類預測數相同，Accuracy 略升但 strict 沒有進步（事前以 17b 的快取驗證過：2277 → 2278），因此不用於提交。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
def load_probs(path):
    return torch.load(path, map_location="cpu", weights_only=True)

def reconstructed(base_prefix, update_prefix):
    """submission 15 證據上的機率，第二跳改變證據的 claim 換成重新推論的結果（16b／17b 的快取）。"""
    out = {}
    for model_name, _ in REF_MODELS:
        short = model_name.split("/")[-1]
        base, update = (glob.glob(str(PROBS_DIR / f"cls_probs_{p}_{short}_*.pt")) for p in (base_prefix, update_prefix))
        assert len(base) == 1 and len(update) == 1, (base, update)
        probs, updates = load_probs(base[0]), load_probs(update[0])
        out[model_name] = {}
        for split in ("dev", "test"):
            out[model_name][split] = probs[split].clone()
            out[model_name][split][changed_idx[split]] = updates[split]
    return out

def direct(prefix):
    out = {}
    for model_name, _ in REF_MODELS:
        files = glob.glob(str(PROBS_DIR / f"cls_probs_{prefix}_{model_name.split('/')[-1]}_*.pt"))
        assert len(files) == 1, files
        out[model_name] = load_probs(files[0])
    return out

group_probs = {"A": reconstructed("sub15", "sub16b"), "B": reconstructed("sub15r", "sub17b"), "C": direct("sub18"), "X": {}}
fold_index = torch.tensor(dev_fold)
for model_name, learning_rate in ENSEMBLE:
    per_fold = [load_probs(job_paths(fold, model_name, learning_rate)[0]) for fold in range(N_FOLDS)]
    dev_oof = torch.empty(len(dev_df), 3)
    for fold in range(N_FOLDS):
        dev_oof[fold_index == fold] = per_fold[fold]["dev"][fold_index == fold]
    group_probs["X"][model_name] = {"dev": dev_oof, "test": torch.stack([p["test"] for p in per_fold]).mean(0),
                                    "dev_in_fold_mean": torch.stack([p["dev"] for p in per_fold]).mean(0)}

def group_mean(groups, split):
    return torch.stack([probs[split] for g in groups for probs in group_probs[g].values()]).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]

sub17b_csv = pd.read_csv(SUB17B_SUBMISSION)
assert to_labels(group_mean("A", "test")) == pd.read_csv(SUB16B_SUBMISSION)["predicted_label"].tolist(), "A 無法重現 submission-16b.csv"
assert to_labels(group_mean("AB", "test")) == sub17b_csv["predicted_label"].tolist(), "A＋B 無法重現 submission-17b.csv"
assert to_labels(group_mean("ABC", "test")) == pd.read_csv(SUB18_SUBMISSION)["predicted_label"].tolist(), "A＋B＋C 無法重現 submission-18.csv"
print("A、A＋B、A＋B＋C 分別重現 submission-16b／17b／18 的全部 6,000 個標籤。")

gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
evidence_found = torch.tensor([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])

def summary(dev_p):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & evidence_found
    return hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()), "cfever": hit.float().mean().item(),
                 "predicted_counts": torch.bincount(pred, minlength=3).tolist(),
                 "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)},
                 "refutes_to_nei": int(((gold_ids == 1) & (pred == 2)).sum()), "nei_to_refutes": int(((gold_ids == 2) & (pred == 1)).sum())}

metrics = {"members_dev_accuracy": {}, "folds": np.bincount(dev_fold).tolist()}
print("單一模型 dev Accuracy（A／B／C／X out-of-fold）：")
for model_name, _ in REF_MODELS:
    accs = {g: (group_probs[g][model_name]["dev"].argmax(1) == gold_ids).float().mean().item()
            for g in "ABCX" if model_name in group_probs[g]}
    metrics["members_dev_accuracy"][model_name] = accs
    print(f"  {model_name:46s} " + " / ".join(f"{g} {a:.4f}" for g, a in accs.items()))

PRIMARY = "submission 20（本次，A＋B＋X）"
CONTROL = "submission 17b（對照，A＋B）"
arms = {CONTROL: "AB", PRIMARY: "ABX", "第四組（X，out-of-fold）": "X", "第三組（參考，C）": "C",
        "submission 18（參考，A＋B＋C）": "ABC", "submission 16b（參考，A）": "A", "第二組（參考，B）": "B"}
hits = {}
for name, groups in arms.items():
    hits[name], metrics[name] = summary(group_mean(groups, "dev"))
    m, r = metrics[name], metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {m['accuracy']:.4f}  CFEVER {m['cfever']:.4f} ({m['strict_hits']}/3000)  "
          f"recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}  "
          f"refutes→NEI {m['refutes_to_nei']}  NEI→refutes {m['nei_to_refutes']}")
if not SMOKE:
    assert metrics[CONTROL]["strict_hits"] == 2277, "對照組應為 submission 17b 的 2277 題"
for name in (PRIMARY, "第四組（X，out-of-fold）"):
    fixed, broken = int((hits[name] & ~hits[CONTROL]).sum()), int((hits[CONTROL] & ~hits[name]).sum())
    metrics[name]["strict_fixed_vs_sub17b"], metrics[name]["strict_broken_vs_sub17b"] = fixed, broken
    print(f"{name} 相對 17b：strict 修正 {fixed} 題、變錯 {broken} 題")
print("各折 strict（17b → 本次）：", [(int(hits[CONTROL][fold_index == f].sum()), int(hits[PRIMARY][fold_index == f].sum())) for f in range(N_FOLDS)])

# 類別先驗對齊（只列出）：偏移量使三類的預測數相同；不使用標籤。
def prior_match_bias(probs, iterations=300):
    log_p, bias, target = probs.clamp_min(1e-9).log(), torch.zeros(3), len(probs) / 3
    for it in range(iterations):
        counts = torch.bincount((log_p + bias).argmax(1), minlength=3).float()
        if (counts - target).abs().max() <= 1:
            break
        bias = bias + 0.5 / (1 + it / 20) * (math.log(target) - counts.clamp_min(1).log())
    return bias - bias.mean()
for name in (CONTROL, PRIMARY):
    p = group_mean(arms[name], "dev")
    bias = prior_match_bias(p)
    _, matched = summary(p.clamp_min(1e-9).log() + bias)
    metrics[name]["prior_matched"] = {"bias": bias.tolist(), "accuracy": matched["accuracy"], "strict_hits": matched["strict_hits"]}
    print(f"先驗對齊（只列出）{name}: Accuracy {matched['accuracy']:.4f}  strict {matched['strict_hits']}  偏移量 {[round(b, 3) for b in bias.tolist()]}")

upload = metrics[PRIMARY]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["upload"] = bool(upload)
print(f"提交規則（A＋B＋X strict ≥ {UPLOAD_MIN_STRICT}）：", f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標，保留 submission 17b")
dev_probs, test_probs = group_mean(arms[PRIMARY], "dev"), group_mean(arms[PRIMARY], "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
confusion = pd.crosstab(pd.Series([labels[i] for i in gold_ids.tolist()], name="標準"),
                        pd.Series(dev_predictions, name="預測")).reindex(index=labels, columns=labels, fill_value=0)
print(confusion)
metrics["confusion_gold_rows"] = {gold: confusion.loc[gold].to_dict() for gold in labels}
''')

md("""
## 7. 產生 submission.csv

證據與 submission 16b／17b 相同；NEI 的證據欄為空。另外輸出只用 X 組的版本（`-xonly`）供參考。

test 的後半（id ≥ 32000，2,997 筆）是樣板產生的 claim，17b 已幾乎全對，因此另外列出這一半有幾個標籤與 17b 不同，
用來確認新的分類器沒有改壞這些題目。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv("sample_submission.csv")
synthetic = (test_df["id"] >= 32000).to_numpy()
def write_submission(predictions, suffix=""):
    submission = pd.DataFrame({
        "id": test_df["id"],
        "predicted_label": predictions,
        "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                               for label, evidence in zip(predictions, test_evidence)],
    })
    assert list(submission.columns) == list(sample_submission.columns)
    assert submission["id"].tolist() == sample_submission["id"].tolist() == sub17b_csv["id"].tolist()
    output = OUTPUT_DIR / f"{EXPERIMENT_TAG}{suffix}.csv"
    submission.to_csv(output, index=False, encoding="utf-8")
    different = (submission["predicted_label"] != sub17b_csv["predicted_label"]).to_numpy()
    real_counts = submission.loc[~synthetic, "predicted_label"].value_counts().to_dict()
    print(output, "｜與 17b 不同的標籤：真實題", int(different[~synthetic].sum()), "、樣板題", int(different[synthetic].sum()),
          "｜真實題預測分布：", real_counts)
    return {"file": output.name, "labels_changed_vs_17b_real": int(different[~synthetic].sum()),
            "labels_changed_vs_17b_synthetic": int(different[synthetic].sum()), "real_half_predicted": real_counts}

metrics["test"] = {"primary": write_submission(test_predictions),
                   "x_only": write_submission(to_labels(group_mean("X", "test")), "-xonly")}
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print("已儲存", f"{EXPERIMENT_TAG}-dev-diagnostics.json")
''')

md("""
# Report — Submission 20

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：檢索與證據沿用 submission 16b／17b。分類器新增第四組（X）：四個模型各以 5-fold cross-fitting 訓練在
train＋4/5 dev 上，dev 的預測全部來自沒看過該題的模型，test 取 5 個 fold 模型的平均。最終預測為 A＋B＋X 十二個成員的平均。

**結果**：尚未執行完成（2026-11-12 依使用者要求中止）；完成後見第 6 節的輸出與 `bert_student_output/submission-20-crossfit-dev-diagnostics.json`；摘要記錄在 `EXPERIMENT_LOG.md`。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集；dev／test 三類各 1,000 筆）。
- DeHaven & Scott, *BEVERS*, FEVER Workshop 2023（CFEVER 論文中最強的系統）。
- Wolpert, *Stacked Generalization*, 1992；Breiman, *Bagging Predictors*, 1996（cross-fitting／out-of-fold 預測）。
- 模型：`hfl/chinese-roberta-wwm-ext-large`、`hfl/chinese-macbert-large`、`IDEA-CCNL/Erlangshen-Roberta-330M-NLI`、
  `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese`（皆由 Hugging Face 在程式中下載）。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫，並由 Claude 依使用者的要求執行；
各程式格開頭已標示。訓練流程（資料增強、訓練迴圈、輸入格式）沿用 submission 15–18 的程式。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
