# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission20c.ipynb.

Submission 20c: a second-pass conditional LLM reranker. The query is the claim plus the first-pass top
sentence, so a sentence that only matters together with another one (multi-sentence evidence) can score
high. The data cell and the first-pass cell are copied verbatim from the submission 20b notebook (the
first-pass scores come from 20b's cache); the rest is new. The LoRA adapter is saved.
Run from the project root:  python analysis/notebook_builders/build_nb20c.py [--force]
"""
import json
import sys
from pathlib import Path

SOURCE = Path("past_notebooks/submission20/NLP_HW3_NTHU_115065538_submission20b.ipynb")
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission20c.ipynb")
src_cells = json.loads(SOURCE.read_text(encoding="utf-8"))["cells"]
src_code = ["".join(c["source"]) for c in src_cells if c["cell_type"] == "code"]
DATA_CELL, FIRST_PASS_CELL, COMBINE_CELL, CSV_CELL = src_code[1], src_code[2], src_code[3], src_code[4]
assert "def read_jsonl" in DATA_CELL and "control_evidence" in DATA_CELL
assert "PROMPT_PREFIX" in FIRST_PASS_CELL and "def combined" in COMBINE_CELL and "submission.to_csv" in CSV_CELL
COMBINE_FUNCS = COMBINE_CELL[:COMBINE_CELL.index("ALL = (")]
LABELS_AND_METRICS = COMBINE_CELL[COMBINE_CELL.index("# 17b 的標籤"):COMBINE_CELL.index("gain = metrics")]
CSV_CODE = CSV_CELL.replace('"source": f"sub20b: {final_name}", "llm_reranker": LLM_RERANKER',
                            '"source": f"sub20c: {final_name}", "llm_reranker": LLM_RERANKER, "conditional_adapter": str(ADAPTER_DIR)')
assert CSV_CODE != CSV_CELL

# Labels: submission 20 (A + B + the two LoRA LLM classifiers, ten members) instead of 17b.
LABEL_SWAPS = [
    ('# 17b 的標籤：從機率快取重建 A＋B 八個模型的平均（第二跳改變證據的 claim 用 16b／17b 重新推論的結果）。',
     '# submission 20 的標籤：A＋B 八個 encoder（第二跳改變證據的 claim 用 16b／17b 重新推論的結果）加上兩個 LLM 分類器，共十個模型的平均。'),
    ('members = reconstructed("sub15", "sub16b") + reconstructed("sub15r", "sub17b")',
     'llm_label_files = sorted(glob.glob(str(PROBS_DIR / "cls_probs_sub20llm_Qwen*.pt")))\n'
     'assert len(llm_label_files) == 2, llm_label_files\n'
     'members = reconstructed("sub15", "sub16b") + reconstructed("sub15r", "sub17b") + '
     '[torch.load(f, map_location="cpu", weights_only=True) for f in llm_label_files]'),
    ('assert test_predictions == sub17b_csv["predicted_label"].tolist(), "無法重現 submission-17b.csv 的標籤"',
     'assert test_predictions == label_csv["predicted_label"].tolist(), "無法重現 submission-20.csv 的標籤"'),
    ('print("標籤與 submission-17b.csv 的 6,000 筆完全相同。")', 'print("標籤與 submission-20.csv 的 6,000 筆完全相同。")'),
    ('metrics[CONTROL]["strict_hits_with_17b_labels"] == 2277', 'metrics[CONTROL]["strict_hits"] == 2296'),
]
for old, new in LABEL_SWAPS:
    assert old in LABELS_AND_METRICS, old
    LABELS_AND_METRICS = LABELS_AND_METRICS.replace(old, new)
COMMON_SWAPS = [("sub17b_csv", "label_csv"), ("SUB17B_SUBMISSION", "LABEL_SUBMISSION"),
                ("strict_hits_with_17b_labels", "strict_hits"), ("strict（17b 標籤）", "strict（sub 20 標籤）")]
CSV_SWAPS = [("_vs_17b_", "_vs_sub20_"), ("與 17b 不同的證據欄", "與 submission 20 不同的證據欄")]
for old, new in COMMON_SWAPS:
    LABELS_AND_METRICS = LABELS_AND_METRICS.replace(old, new)
    CSV_CODE = CSV_CODE.replace(old, new)
for old, new in CSV_SWAPS:
    assert old in CSV_CODE, old
    CSV_CODE = CSV_CODE.replace(old, new)
assert "17b_labels" not in LABELS_AND_METRICS + CSV_CODE and "sub17b_csv" not in LABELS_AND_METRICS + CSV_CODE

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 20c — 第二輪的條件式 LLM re-ranker

Submission 20b 把 `Qwen3-Reranker-0.6B` 加為第三個 re-ranker，dev Evidence Recall@5 由 0.9030 升到 0.9075（未達 +0.005 的門檻）。
分析 20b 沒排進前 5、但已在候選句裡的 95 題：**77 題的標準證據需要兩句以上**，52 題跨頁。
每個 re-ranker 都是「claim 對一個句子」獨立打分，而多句證據的第二句單獨看常與 claim 無關（例如「X 出生於 Y」要先知道 claim 講的是 X）。

本次加入**第二輪、條件式的 re-ranker**：query 是「claim＋第一輪排第 1 的句子」，再為其餘候選句打分，用來決定第 4、5 句。

| 模型 | 參數量 | 來源 |
|---|---:|---|
| `Qwen/Qwen3-Reranker-0.6B`（新的 LoRA adapter） | 約 0.60B | Hugging Face（Apache-2.0），程式中下載 |

流程：

1. 候選句與第一輪分數沿用 submission 20b（兩個 encoder re-ranker＋20b 的 LLM re-ranker，讀取快取）。
2. 第一輪排第 1 的句子當作「已找到的證據」；第二輪模型為其餘候選句（own＋hop）打分。
3. **選句（事先固定）**：第一輪自己頁面的前 3 句，加上其餘候選句（own＋hop）中「第一輪分數／3＋第二輪標準化分數」最高的 2 句。
4. 標籤沿用 submission 20（A＋B 八個 encoder＋兩個 LLM 分類器，public 0.891）；本次只改變證據欄。

**事先固定的規則**：
- 採用新證據需同時滿足：dev Evidence Recall@5 ≥ 16b＋0.005（0.9080），**而且**高於「同樣的前 3＋2 結構、只用第一輪分數」的對照組
  （該對照組本身已是 0.9080，所以第二輪必須帶來額外的提升，否則增益只來自選句結構）。
- strict dev ≥ 2311（submission 20 的 2296＋15，與先前 2292＝2277＋15 相同的幅度）才上傳；標籤相同，差異只來自證據。

第二輪的 LoRA adapter 會存在 `bert_student_output/models/`，之後可直接載入、不必重新訓練。
""")

md("""
## 1. 套件與參數

單張 24 GB GPU 即可執行；預設使用第二張 GPU（`CUDA_VISIBLE_DEVICES=1`）。`SUB20C_SMOKE=1` 是快速測試（少量訓練配對、只為前 50 題打分，輸出檔名加上 smoke）。
第一輪的參數必須與 submission 20b 相同，才能讀到 20b 的分數快取。
""")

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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")   # 預設用第二張 GPU；只有一張 GPU 時改成 "0"
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import get_linear_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model

SEED = 2026
EVIDENCE_TOP_K = 5
MIN_RECALL_GAIN = 0.005     # 事先固定：dev Evidence Recall@5 至少比 16b 高這麼多才採用新證據
UPLOAD_MIN_STRICT = 2311    # 事先固定：strict dev ≥ submission 20 的 2296＋15（與 2292＝2277＋15 相同的幅度）才上傳
FIRST_SLOTS = 3             # 事先固定：第一輪的前 3 句保留，第 4、5 句由第二輪決定
EXPERIMENT_TAG = "submission-20c"

# ---- 第一輪（與 submission 20b 完全相同，用來讀取 20b 的分數快取）----
RERANK_SEED = 2031
POOL_TOP = 20
CACHE_PREFIX = "sub20b"
LLM_RERANKER = "Qwen/Qwen3-Reranker-0.6B"
MAX_PARAMETERS = 1_000_000_000
LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS = 16, 32, 0.05, "all-linear"
RERANK_LR, RERANK_EPOCHS, RERANK_BATCH, RERANK_GRAD_ACCUM = 1e-4, 1, 16, 1
RERANK_NEGATIVES = 8
MAX_CLAIM_TOKENS, MAX_SENTENCE_TOKENS = 128, 192
SCORE_BATCH = 48
TRAIN_PAIR_LIMIT = None

# ---- 第二輪（條件式 re-ranker，本次新訓練）----
COND_PREFIX_TAG = "sub20c"
COND_SEED = 2032
COND_LR, COND_EPOCHS, COND_BATCH, COND_GRAD_ACCUM = 1e-4, 1, 8, 2   # 有效 batch 16；batch 16 在完整資料上會超過 24 GB
COND_NEGATIVES = 4          # 每個 claim（以第一輪第 1 句為已找到的證據）抽 4 個 hard negatives
COND_GROUP_NEGATIVES = 2    # 多句證據組的額外配對（以組內另一句為已找到的證據）抽 2 個 hard negatives
COND_SCORE_BATCH = 32
COND_PAIR_LIMIT, COND_SCORE_CLAIMS = None, None

SMOKE = os.environ.get("SUB20C_SMOKE") == "1"
if SMOKE:
    COND_PAIR_LIMIT, COND_SCORE_CLAIMS = 800, 50
    EXPERIMENT_TAG, COND_PREFIX_TAG = "submission-20c-smoke", "sub20csmoke"

REF_MODELS = ["chinese-roberta-wwm-ext-large", "chinese-macbert-large", "Erlangshen-Roberta-330M-NLI",
              "Erlangshen-DeBERTa-v2-710M-Chinese"]   # submission 20 的 encoder 分類器（只讀取機率快取）

OUTPUT_DIR = Path("bert_student_output")
SCORES_DIR, PROBS_DIR = OUTPUT_DIR / "cache/rerank_scores", OUTPUT_DIR / "cache/cls_probs"
MODELS_DIR = OUTPUT_DIR / "models"
SUB14_EVIDENCE = OUTPUT_DIR / "past_submissions/submission-14/submission-14-evidence.json"
SUB16B_EVIDENCE = OUTPUT_DIR / "past_submissions/submission-16b/submission-16b-evidence.json"
LABEL_SUBMISSION = next(p for p in (OUTPUT_DIR / "past_submissions/submission-20/submission-20.csv", OUTPUT_DIR / "submission-20.csv") if p.exists())

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"
AMP_DTYPE = torch.bfloat16 if USE_AMP and torch.cuda.is_bf16_supported() else torch.float16
print("使用裝置：", device, "混合精度：", AMP_DTYPE if USE_AMP else "無", "| smoke：", SMOKE)

def fingerprint(*parts):
    """把任意可 JSON 化的內容雜湊成 12 碼，用來辨識快取是否由相同的輸入產生。"""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(json.dumps(part, ensure_ascii=False, default=str).encode("utf-8"))
    return digest.hexdigest()[:12]
''')

md("""
## 2. 資料與 encoder re-ranker 的分數（讀取快取；與 submission 20b 相同）
""")
code(DATA_CELL)

md("""
## 3. 第一輪：submission 20b 的 LLM re-ranker 分數（讀取快取）

這一格與 submission 20b 相同；fingerprint 相同時直接讀取 `rerank_scores_sub20b_llm_*.json`，不會重新訓練。
""")
code(FIRST_PASS_CELL)

md("""
## 4. 第一輪的合併分數

三個 re-ranker 的分數各自用 dev 候選句上的平均數／標準差標準化後相加（與 submission 20b 相同）。第一輪排第 1 的自己頁面句子是第二輪的「已找到的證據」。
""")
code(COMBINE_FUNCS + '''
ALL = ("roberta", "deberta", "llm")
first = {split: combined(split, ALL) for split in ("dev", "test")}
anchor = {split: [(own[0][1], own[0][2]) for own, _ in first[split]] for split in ("dev", "test")}
dev_gold_sets = [set() if row.label.upper() == "NOT ENOUGH INFO" else {(item[2], item[3]) for group in row.evidence for item in group}
                 for row in dev_df.itertuples()]
print("dev：第一輪第 1 句是標準證據句的可驗證 claim：", sum(a in g for a, g in zip(anchor["dev"], dev_gold_sets) if g), "/", verifiable)
''')

md("""
## 5. 第二輪：條件式 re-ranker（LoRA，新訓練並存檔）

**輸入格式**（Qwen3-Reranker 的格式，query 多一行已找到的證據）：

```
<Instruct>: Given a claim and one evidence sentence already found, retrieve another Wikipedia sentence that is also needed to support or refute the claim
<Query>: {claim}
<Found>: {標題：已找到的句子}
<Document>: {標題：候選句}
```

**訓練配對**（只用 train）：
- 每個可驗證 claim：已找到的證據 = 兩個 encoder re-ranker 在 train 上排第 1 的句子（模擬測試時的情況，可能是錯的）；
  正例 = 其他所有標準證據句；負例 = 前 20 句中 4 句非標準證據句。
- 每個多句證據組（第 1 句不在組內時）：已找到的證據 = 組內隨機一句；正例 = 組內其他句；負例 = 2 句。這部分直接教「互補的第二句」。

**訓練**：與 20b 相同（LoRA rank 16、alpha 32、lr 1e-4、1 epoch、batch 8 × gradient accumulation 2、no／yes 的 cross-entropy），從原始模型重新開始訓練一個新的 adapter。
訓練後 adapter 存到 `bert_student_output/models/sub20c_conditional_lora_<fingerprint>/`；資料夾已存在時直接載入、跳過訓練。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
COND_PREFIX = ("<|im_start|>system\\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
               "Note that the answer can only be \\"yes\\" or \\"no\\".<|im_end|>\\n<|im_start|>user\\n"
               "<Instruct>: Given a claim and one evidence sentence already found, retrieve another Wikipedia sentence "
               "that is also needed to support or refute the claim\\n<Query>: ")
COND_FOUND = "\\n<Found>: "

def encode_cond(tok, claims, founds, sentences):
    ids = lambda text: tok.encode(text, add_special_tokens=False)
    prefix, found, middle, suffix = ids(COND_PREFIX), ids(COND_FOUND), ids(PROMPT_MIDDLE), ids(PROMPT_SUFFIX)
    trunc = lambda texts, n: tok(list(texts), add_special_tokens=False, truncation=True, max_length=n)["input_ids"]
    claim_ids, found_ids, doc_ids = trunc(claims, MAX_CLAIM_TOKENS), trunc(founds, MAX_SENTENCE_TOKENS), trunc(sentences, MAX_SENTENCE_TOKENS)
    return [prefix + q + found + f + middle + d + suffix for q, f, d in zip(claim_ids, found_ids, doc_ids)]

# ---- 訓練配對 ----
rng = random.Random(COND_SEED)
cond_pairs = []   # (claim, 已找到的句子, 候選句, 標籤)
has = lambda key: key[1] in page_sentences.get(key[0], {})
for i, row in enumerate(train_df.itertuples()):
    if row.label.upper() == "NOT ENOUGH INFO":
        continue
    gold = {(item[2], item[3]) for group in row.evidence for item in group if has((item[2], item[3]))}
    top = [(p, s) for _, p, s in base["train"][i][:POOL_TOP]]
    if not gold or not top:
        continue
    negatives = [x for x in top[1:] if x not in gold]
    found = top[0]
    for cand in sorted(gold - {found}):
        cond_pairs.append((row.claim, found, cand, 1))
    for cand in rng.sample(negatives, min(COND_NEGATIVES, len(negatives))):
        cond_pairs.append((row.claim, found, cand, 0))
    for group in row.evidence:
        members = sorted({(item[2], item[3]) for item in group if has((item[2], item[3]))})
        if len(members) < 2 or found in members:
            continue
        other = rng.choice(members)
        cond_pairs += [(row.claim, other, cand, 1) for cand in members if cand != other]
        cond_pairs += [(row.claim, other, cand, 0) for cand in rng.sample(negatives, min(COND_GROUP_NEGATIVES, len(negatives)))]
if COND_PAIR_LIMIT:
    cond_pairs = random.Random(SEED).sample(cond_pairs, COND_PAIR_LIMIT)
print("第二輪訓練配對：", len(cond_pairs), "，正例", sum(x[3] for x in cond_pairs), "，負例", sum(1 - x[3] for x in cond_pairs))

# ---- 要評分的配對：dev／test 每題，第一輪第 1 句以外的候選句（own＋hop）----
cond_items = []
for split in ("dev", "test"):
    for n in range(len(pool[split]["own"])):
        if COND_SCORE_CLAIMS and n >= COND_SCORE_CLAIMS:
            continue
        for kind in ("own", "hop"):
            cond_items += [(split, kind, n, p, s) for p, s in pool[split][kind][n] if (p, s) != anchor[split][n]]

cond_train_fp = fingerprint(COND_PREFIX_TAG, LLM_RERANKER, LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS, COND_LR, COND_EPOCHS,
                            COND_BATCH, COND_GRAD_ACCUM, COND_SEED, MAX_CLAIM_TOKENS, MAX_SENTENCE_TOKENS,
                            COND_PREFIX, COND_FOUND, PROMPT_MIDDLE, PROMPT_SUFFIX, cond_pairs)
ADAPTER_DIR = MODELS_DIR / f"{COND_PREFIX_TAG}_conditional_lora_{cond_train_fp}"
cond_cache = SCORES_DIR / f"rerank_scores_{COND_PREFIX_TAG}_cond_{fingerprint(cond_train_fp, cond_items, anchor)}.json"
if cond_cache.exists():
    cond_scores = json.loads(cond_cache.read_text())
    print("讀取 fingerprint 相同的第二輪分數：", cond_cache.name)
else:
    started = time.time()
    torch.manual_seed(COND_SEED)
    tok = AutoTokenizer.from_pretrained(LLM_RERANKER)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(LLM_RERANKER, dtype=torch.float32).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters < MAX_PARAMETERS, f"{LLM_RERANKER} 有 {parameters:,} 個參數，超過 1B"
    answer_ids = [tok.encode(word, add_special_tokens=False) for word in ("no", "yes")]
    assert all(len(x) == 1 for x in answer_ids), "no／yes 必須各是一個 token"
    answer_ids = torch.tensor([x[0] for x in answer_ids], device=device)

    if (ADAPTER_DIR / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, ADAPTER_DIR)
        print("載入已存的第二輪 LoRA adapter：", ADAPTER_DIR, flush=True)
    else:
        model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                                 target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(f"模型參數量：{parameters:,}；LoRA 可訓練參數：{sum(p.numel() for p in trainable):,}", flush=True)
        encoded = encode_cond(tok, [x[0] for x in cond_pairs], [sentence_text(*x[1]) for x in cond_pairs], [sentence_text(*x[2]) for x in cond_pairs])
        targets_all = [x[3] for x in cond_pairs]
        optimizer = torch.optim.AdamW(trainable, lr=COND_LR, weight_decay=0.01)
        batches_per_epoch = math.ceil(len(encoded) / COND_BATCH)
        total_updates = COND_EPOCHS * math.ceil(batches_per_epoch / COND_GRAD_ACCUM)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_updates), total_updates)
        order = list(range(len(encoded)))
        shuffle_rng = random.Random(COND_SEED)
        for epoch in range(COND_EPOCHS):
            model.train()
            shuffle_rng.shuffle(order)
            total_loss, step = 0.0, 0
            optimizer.zero_grad()
            for step, start in enumerate(range(0, len(order), COND_BATCH), start=1):
                batch_ids = order[start:start + COND_BATCH]
                input_ids, attention = collate([encoded[j] for j in batch_ids], tok.pad_token_id)
                targets = torch.tensor([targets_all[j] for j in batch_ids], device=device)
                with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                    logits = no_yes_logits(model, input_ids, attention, answer_ids)
                loss = torch.nn.functional.cross_entropy(logits.float(), targets)
                (loss / COND_GRAD_ACCUM).backward()
                if step % COND_GRAD_ACCUM == 0 or step == batches_per_epoch:
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()
                total_loss += loss.item()
                if step % 500 == 0 or (SMOKE and step % 10 == 0):
                    print(f"  epoch {epoch + 1}, step {step}/{batches_per_epoch}, average loss = {total_loss / step:.4f}", flush=True)
            print(f"  epoch {epoch + 1} 完成, average loss = {total_loss / max(step, 1):.4f}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
        ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ADAPTER_DIR)
        (ADAPTER_DIR / "sub20c_training_info.json").write_text(json.dumps({
            "base_model": LLM_RERANKER, "fingerprint": cond_train_fp, "pairs": len(cond_pairs), "positives": sum(targets_all),
            "lora": [LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS], "lr": COND_LR, "epochs": COND_EPOCHS, "batch": COND_BATCH,
            "prompt_prefix": COND_PREFIX, "found_marker": COND_FOUND}, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已儲存第二輪 LoRA adapter：", ADAPTER_DIR, flush=True)
        if device.type == "cuda":
            print(f"  訓練時 GPU 記憶體峰值：{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

    model.eval()
    claims_of = {"dev": list(dev_df["claim"]), "test": list(test_df["claim"])}
    encoded = encode_cond(tok, [claims_of[split][n] for split, _, n, _, _ in cond_items],
                          [sentence_text(*anchor[split][n]) for split, _, n, _, _ in cond_items],
                          [sentence_text(page, sid) for _, _, _, page, sid in cond_items])
    order = sorted(range(len(encoded)), key=lambda j: len(encoded[j]))
    cond_scores = [0.0] * len(encoded)
    with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        for start in range(0, len(order), COND_SCORE_BATCH):
            ids = order[start:start + COND_SCORE_BATCH]
            input_ids, attention = collate([encoded[j] for j in ids], tok.pad_token_id)
            logits = no_yes_logits(model, input_ids, attention, answer_ids).float().cpu()
            for j, value in zip(ids, (logits[:, 1] - logits[:, 0]).tolist()):
                cond_scores[j] = value
            if (start // COND_SCORE_BATCH) % 1000 == 0:
                print(f"  評分 {min(start + COND_SCORE_BATCH, len(order))}/{len(order)} 個配對；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
    cond_cache.write_text(json.dumps(cond_scores))
    print(f"已為 {len(cond_scores)} 個配對打分並儲存 {cond_cache.name}；共 {(time.time() - started) / 60:.1f} 分鐘", flush=True)
    if device.type == "cuda":
        print(f"  GPU 記憶體峰值：{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

cond = {split: [dict() for _ in pool[split]["own"]] for split in ("dev", "test")}
for (split, _, n, page, sid), value in zip(cond_items, cond_scores):
    cond[split][n][(page, sid)] = value
dev_cond_values = np.array([v for d in cond["dev"] for v in d.values()])
cond_stat = (float(dev_cond_values.mean()), float(dev_cond_values.std()))
print("第二輪分數在 dev 候選句上的平均數／標準差：", tuple(round(x, 3) for x in cond_stat))
''')

md("""
## 6. 選句、對照組與事先固定的規則

| 選句方式 | 說明 |
|---|---|
| submission 16b（對照） | 兩個 encoder re-ranker；第二跳取代第 5 句 |
| submission 20b（參考） | 三個 re-ranker；16b 的規則 |
| 前 3＋2，只用第一輪（結構對照） | 第一輪自己頁面前 3 句，其餘候選句（own＋hop）依第一輪分數取 2 句 |
| **前 3＋2，第一輪／3＋第二輪（本次，事先固定）** | 第 4、5 句依「第一輪分數／3＋第二輪標準化分數」 |
| 前 3＋2，只用第二輪（參考） | 第 4、5 句只看第二輪 |
| 前 4＋1，第一輪／3＋第二輪（參考） | 只讓第二輪決定第 5 句 |

第一輪分數是三個標準化分數的和，除以 3 後與第二輪的標準化分數同一尺度，兩者權重相同（事先固定，不在 dev 上調整）。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
def two_stage(split, keep, first_weight, cond_weight):
    out = []
    for n, (own, hop_items) in enumerate(first[split]):
        top = own[:keep]
        rest = []
        for value, p, s in own[keep:] + hop_items:
            c = cond[split][n].get((p, s))
            c = 0.0 if c is None else (c - cond_stat[0]) / cond_stat[1]
            rest.append((first_weight * value / 3 + cond_weight * c, p, s))
        rest.sort(key=lambda x: -x[0])
        out.append([[p, s] for _, p, s in top + rest[:EVIDENCE_TOP_K - keep]])
    return out

PRIMARY, CONTROL, STRUCTURE = "前 3＋2，第一輪／3＋第二輪（本次）", "submission 16b（對照）", "前 3＋2，只用第一輪（結構對照）"
arms = {CONTROL: control_evidence,
        "submission 20b（參考）": {split: select_16b_rule(split, ALL) for split in ("dev", "test")},
        STRUCTURE: {split: two_stage(split, FIRST_SLOTS, 1, 0) for split in ("dev", "test")},
        PRIMARY: {split: two_stage(split, FIRST_SLOTS, 1, 1) for split in ("dev", "test")},
        "前 3＋2，只用第二輪（參考）": {split: two_stage(split, FIRST_SLOTS, 0, 1) for split in ("dev", "test")},
        "前 4＋1，第一輪／3＋第二輪（參考）": {split: two_stage(split, FIRST_SLOTS + 1, 1, 1) for split in ("dev", "test")}}

''' + LABELS_AND_METRICS + '''
gain = metrics[PRIMARY]["evidence_recall_at5"] - metrics[CONTROL]["evidence_recall_at5"]
beats_structure = metrics[PRIMARY]["complete_evidence"] > metrics[STRUCTURE]["complete_evidence"]
ADOPT = gain >= MIN_RECALL_GAIN - 1e-9 and beats_structure
final = arms[PRIMARY] if ADOPT else control_evidence
final_name = PRIMARY if ADOPT else CONTROL
upload = ADOPT and metrics[PRIMARY]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["recall_gain"], metrics["beats_structure_control"] = gain, bool(beats_structure)
metrics["adopt_new_evidence"], metrics["upload"] = bool(ADOPT), bool(upload)
print(f"規則一：Evidence Recall@5 {gain:+.4f}（門檻 +{MIN_RECALL_GAIN}），高於結構對照：{beats_structure} → "
      f"{'採用新證據' if ADOPT else '不採用，保留 submission 16b 的證據'}")
print(f"規則二（strict ≥ {UPLOAD_MIN_STRICT}）：", f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標，保留 submission 20")

# 第二輪救回的題目：結構對照沒有完整、本次完整的 claim 中，多句證據的比例。
primary_hits = evidence_hits(arms[PRIMARY]["dev"], dev_df)
structure_hits = evidence_hits(arms[STRUCTURE]["dev"], dev_df)
multi_sentence = [bool(g) and all(len(group) > 1 for group in row.evidence) for g, row in zip(dev_gold_sets, dev_df.itertuples())]
fixed = [i for i, (a, b) in enumerate(zip(primary_hits, structure_hits)) if a and not b]
broken = [i for i, (a, b) in enumerate(zip(primary_hits, structure_hits)) if b and not a]
metrics["vs_structure"] = {"fixed": len(fixed), "broken": len(broken), "fixed_multi_sentence": sum(multi_sentence[i] for i in fixed)}
print("相對結構對照：救回", len(fixed), "題（其中多句證據", metrics["vs_structure"]["fixed_multi_sentence"], "題）、失去", len(broken), "題")
''')

md("""
## 7. 產生 submission.csv

標籤與 submission 20 完全相同，只有證據欄可能不同；NEI 的證據欄為空。
""")
code(CSV_CODE)

md("""
# Report — Submission 20c

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：Document retrieval 與候選句沿用 submission 16b，第一輪分數沿用 submission 20b（兩個 encoder re-ranker＋LoRA fine-tune 的
`Qwen/Qwen3-Reranker-0.6B`）。新增第二輪條件式 re-ranker：同一個基礎模型、新的 LoRA adapter，query 為 claim 加上第一輪排第 1 的句子，
用來挑出與它互補的第 4、5 句（針對需要多句證據的 claim）。標籤沿用 submission 20（八個 encoder＋兩個 LLM 分類器）。

**結果**：見第 6 節的輸出與 `bert_student_output/submission-20c-dev-diagnostics.json`；摘要記錄在 `EXPERIMENT_LOG.md`。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- Stammbach & Neumann, *Team DOMLIN: Exploiting Evidence Enhancement for the FEVER Shared Task*, FEVER 2019；
  Qi et al., *Answering Complex Open-domain Questions Through Iterative Query Generation*, EMNLP 2019（以已找到的證據為條件做第二輪檢索）。
- Zhang et al., *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models*, arXiv:2506.05176；
  模型 `Qwen/Qwen3-Reranker-0.6B`（Apache-2.0，由 Hugging Face 在程式中下載）。
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022；Hugging Face `peft` 套件。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。
LLM re-ranker（Qwen3-Reranker-0.6B）是檢索模型的一部分，參數量小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
