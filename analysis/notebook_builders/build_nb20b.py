# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission20b.ipynb (written from scratch).

Submission 20b: an LLM reranker under 1B parameters (Qwen/Qwen3-Reranker-0.6B, LoRA fine-tuned on
CFEVER claim-sentence pairs) is added as a third scorer in evidence selection. Labels stay those of
submission 17b (cached probabilities). The notebook reads the tracked caches only.
Run from the project root:  python analysis/notebook_builders/build_nb20b.py [--force]
"""
import json
import sys
from pathlib import Path

OUT = Path("NLP_HW3_NTHU_115065538_submission20b.ipynb")
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 20b — 在 Evidence Retrieval 加入 1B 以下的 LLM re-ranker

Submission 16b／17b 的證據由兩個 encoder re-ranker（RoBERTa-L、DeBERTa-710M）的分數相加決定，dev Evidence Recall@5 為 0.9030。
但標準證據其實大多已在候選句裡：「兩個 re-ranker 的前 20 句＋第二跳候選句」涵蓋 0.9550 的可驗證 claim，
也就是有 5 個百分點的題目是「找到了但沒排進前 5」。本次加入第三個、架構不同的評分者：

| 模型 | 參數量 | 來源 |
|---|---:|---|
| `Qwen/Qwen3-Reranker-0.6B` | 約 0.60B | Hugging Face（Apache-2.0），程式中下載 |

它是專門為「query–document 配對評分」訓練的 decoder LLM：輸入 claim 與一個句子，取下一個 token 為 `yes`／`no` 的 logit 差當作相關分數。
本 notebook 用 **LoRA** 在 CFEVER 訓練集的（claim, 句子）配對上 fine-tune 它，再為 dev／test 的候選句打分。

流程：

1. 候選句（不變）：每個 claim 取兩個 encoder re-ranker 平均分數的前 20 句，加上 submission 16b 的第二跳候選句。
2. LLM re-ranker 為這些候選句打分；三個 re-ranker 的分數各自標準化後相加（權重相同，事先固定）。
3. 選句規則與 submission 16b 相同：自己頁面的前 5 句，最高分的第二跳句子若高於第 5 句則取代它。
4. 標籤沿用 submission 17b（八個 encoder 的機率快取）；本次只改變證據欄。

**事先固定的規則**：dev Evidence Recall@5 至少比 16b 高 0.005（≥ 0.9080）才採用新證據；strict dev ≥ 2292 才上傳。

LLM 只用在 re-ranking，而且在 1B 參數以下。本 notebook 讀取先前存下的快取（encoder re-ranker 的分數、第二跳候選句、分類器機率），
不需要 retriever／encoder 的權重。
""")

md("""
## 1. 套件與參數

單張 24 GB GPU 即可執行；預設使用第二張 GPU（`CUDA_VISIBLE_DEVICES=1`），可與 submission 20 同時執行。`SUB20B_SMOKE=1` 是快速測試（只用少量配對訓練，輸出檔名另外加上 smoke）。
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
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")   # 預設用第二張 GPU，可與 submission 20（第一張）同時執行；只有一張 GPU 時改成 "0"
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model

SEED = 2026
RERANK_SEED = 2031
EVIDENCE_TOP_K = 5
POOL_TOP = 20               # 每個 claim 交給 LLM re-ranker 的句數（兩個 encoder re-ranker 平均分數的前幾句）
MIN_RECALL_GAIN = 0.005     # 事先固定：dev Evidence Recall@5 至少提升這麼多才採用新證據
UPLOAD_MIN_STRICT = 2292    # 事先固定：strict dev ≥ 2292／3000 才上傳
EXPERIMENT_TAG = "submission-20b"
CACHE_PREFIX = "sub20b"

LLM_RERANKER = "Qwen/Qwen3-Reranker-0.6B"
MAX_PARAMETERS = 1_000_000_000
LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS = 16, 32, 0.05, "all-linear"
RERANK_LR, RERANK_EPOCHS, RERANK_BATCH, RERANK_GRAD_ACCUM = 1e-4, 1, 16, 1
RERANK_NEGATIVES = 8        # 每個 claim 的負例數，從前 20 句中的非標準證據句抽樣（hard negatives）
MAX_CLAIM_TOKENS, MAX_SENTENCE_TOKENS = 128, 192
SCORE_BATCH = 48            # 評分時的 batch（96 會用到約 17 GB）
TRAIN_PAIR_LIMIT = None

SMOKE = os.environ.get("SUB20B_SMOKE") == "1"
if SMOKE:
    TRAIN_PAIR_LIMIT, EXPERIMENT_TAG, CACHE_PREFIX = 800, "submission-20b-smoke", "sub20bsmoke"

REF_MODELS = ["chinese-roberta-wwm-ext-large", "chinese-macbert-large", "Erlangshen-Roberta-330M-NLI",
              "Erlangshen-DeBERTa-v2-710M-Chinese"]   # 17b 的分類器（只讀取機率快取）

OUTPUT_DIR = Path("bert_student_output")
SCORES_DIR, PROBS_DIR = OUTPUT_DIR / "cache/rerank_scores", OUTPUT_DIR / "cache/cls_probs"
SUB14_EVIDENCE = OUTPUT_DIR / "past_submissions/submission-14/submission-14-evidence.json"
SUB16B_EVIDENCE = OUTPUT_DIR / "past_submissions/submission-16b/submission-16b-evidence.json"
SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"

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
## 2. 資料與 encoder re-ranker 的分數（讀取快取）

- dev／test：兩個 encoder re-ranker 對 100 個候選句的分數（submission 14 的快取）與對第二跳候選句的分數（submission 16b 的快取）。
- train：兩個 encoder re-ranker 對 100 個候選句的分數（submission 15 的快取），用來挑 LLM re-ranker 的訓練負例。

**檢查**：用快取重做 submission 16b 的選句（平均分數前 5 句＋第二跳取代第 5 句），必須與 `submission-16b-evidence.json` 逐筆相同。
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

encoder_scored = {}   # [名稱][split] -> 每個 claim 的 [(分數, 頁面, 句子編號)]
for name in ("roberta", "deberta"):
    encoder_scored[name] = {split: load_scores(f"rerank_scores_sub14_{name}_{split}_*.json") for split in ("dev", "test")}
    encoder_scored[name]["devhop"] = load_scores(f"rerank_scores_sub16b_{name}_devhop_*.json")
    encoder_scored[name]["testhop"] = load_scores(f"rerank_scores_sub16b_{name}_testhop_*.json")
    encoder_scored[name]["train"] = []
    for start in range(0, len(train_df), 2000):
        encoder_scored[name]["train"] += load_scores(f"rerank_scores_sub15_{name}_train{start:05d}_*.json")

def score_stats(items_list):
    values = np.array([s for items in items_list for s, _, _ in items])
    return float(values.mean()), float(values.std())
stats = {name: score_stats(encoder_scored[name]["dev"]) for name in encoder_scored}   # 與 submission 14–16b 相同

def averaged(roberta_items, deberta_items):
    """兩個 encoder re-ranker 的標準化分數相加，由高到低排序：[(分數, 頁面, 句子編號)]。"""
    (mr, sr), (md_, sd) = stats["roberta"], stats["deberta"]
    other = {(p, s): (v - md_) / sd for v, p, s in deberta_items}
    return sorted([((v - mr) / sr + other[(p, s)], p, s) for v, p, s in roberta_items], key=lambda x: -x[0])

base = {split: [averaged(a, b) for a, b in zip(encoder_scored["roberta"][split], encoder_scored["deberta"][split])]
        for split in ("dev", "test", "train")}
hop = {split: [averaged(a, b) for a, b in zip(encoder_scored["roberta"][split + "hop"], encoder_scored["deberta"][split + "hop"])]
       for split in ("dev", "test")}

def apply_hop(own, hop_items):
    """submission 16b 的規則：自己頁面的前 5 句；最高分的第二跳句子高於第 5 句時取代第 5 句。"""
    top = list(own[:EVIDENCE_TOP_K])
    if hop_items and (len(top) < EVIDENCE_TOP_K or hop_items[0][0] > top[-1][0]):
        top = top[:EVIDENCE_TOP_K - 1] + [hop_items[0]] if len(top) == EVIDENCE_TOP_K else top + [hop_items[0]]
    return [[p, s] for _, p, s in top]

sub16b_evidence = json.loads(SUB16B_EVIDENCE.read_text(encoding="utf-8"))
assert sub16b_evidence["dev_ids"] == list(dev_df["id"]) and sub16b_evidence["test_ids"] == list(test_df["id"])
control_evidence = {split: [apply_hop(o, h) for o, h in zip(base[split], hop[split])] for split in ("dev", "test")}
assert control_evidence["dev"] == sub16b_evidence["dev_evidence"], "dev 證據無法重現 submission 16b"
assert control_evidence["test"] == sub16b_evidence["test_evidence"], "test 證據無法重現 submission 16b"
print("由快取重做的選句與 submission 16b 的 dev／test 證據逐筆相同。")

# LLM re-ranker 要評分的候選句：平均分數前 POOL_TOP 句（own）＋第二跳候選句（hop）。
pool = {split: {"own": [[(p, s) for _, p, s in items[:POOL_TOP]] for items in base[split]],
                "hop": [[(p, s) for _, p, s in items] for items in hop[split]]} for split in ("dev", "test")}
print("每個 claim 的候選句數（own＋hop）：dev 平均",
      round(float(np.mean([len(a) + len(b) for a, b in zip(pool["dev"]["own"], pool["dev"]["hop"])])), 1),
      "，test 平均", round(float(np.mean([len(a) + len(b) for a, b in zip(pool["test"]["own"], pool["test"]["hop"])])), 1))

# 讀取需要的頁面句子。
needed_pages = set()
for split in ("dev", "test"):
    for kind in ("own", "hop"):
        for items in pool[split][kind]:
            needed_pages.update(p for p, _ in items)
for items in base["train"]:
    needed_pages.update(p for _, p, _ in items[:POOL_TOP])
for row in train_df.itertuples():
    if row.label.upper() != "NOT ENOUGH INFO":
        needed_pages.update(item[2] for group in row.evidence for item in group)

page_sentences = {}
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
    return re.sub(r"_\\(.*\\)$", "", page_id).replace("_", " ").replace(" ", "")

def sentence_text(page_id, sentence_id):
    """在句子前加上頁面標題（與 encoder re-ranker 的輸入相同）。"""
    return base_title(page_id) + "：" + page_sentences[page_id][sentence_id]

def evidence_hits(evidence, data):
    """每個可驗證 claim 的前 5 句是否完整涵蓋任一組標準證據。"""
    return [row.label.upper() != "NOT ENOUGH INFO" and any(
                {(item[2], item[3]) for item in group} <= set(map(tuple, evidence[i][:EVIDENCE_TOP_K])) for group in row.evidence)
            for i, row in enumerate(data.itertuples())]
verifiable = int((dev_df["label"].str.upper() != "NOT ENOUGH INFO").sum())
control_hits = evidence_hits(control_evidence["dev"], dev_df)
pool_union = [[list(x) for x in a] + [list(x) for x in b] for a, b in zip(pool["dev"]["own"], pool["dev"]["hop"])]
pool_hits = [row.label.upper() != "NOT ENOUGH INFO" and any({(item[2], item[3]) for item in group} <= set(map(tuple, pool_union[i])) for group in row.evidence)
             for i, row in enumerate(dev_df.itertuples())]
print(f"dev Evidence Recall@5（submission 16b）：{sum(control_hits) / verifiable:.4f}；候選句的上限：{sum(pool_hits) / verifiable:.4f}")
''')

md("""
## 3. 用 LoRA fine-tune LLM re-ranker

**輸入格式**（Qwen3-Reranker 官方格式）：

```
<|im_start|>system
Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
<|im_start|>user
<Instruct>: Given a claim, retrieve the Wikipedia sentence that supports or refutes the claim
<Query>: {claim}
<Document>: {標題：句子}<|im_end|>
<|im_start|>assistant
<think>

</think>

```

分數 = 最後一個位置上 `yes` 與 `no` 兩個 token 的 logit 差。

**訓練配對**（只用 train）：正例是標準證據句；負例從該 claim「兩個 encoder re-ranker 平均分數的前 20 句」中抽 8 句非標準證據句
（hard negatives；所有證據組的標準句都排除，避免把正確的句子當成負例）。

**訓練**：LoRA（rank 16、alpha 32、dropout 0.05，加在所有線性層；原模型權重凍結）、對 `no`／`yes` 兩個 logit 做 cross-entropy、
AdamW、learning rate 1e-4、1 epoch、batch 16、linear warmup 10%、bfloat16 混合精度。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
# Prompt format follows the Qwen3-Reranker model card (https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).
PROMPT_PREFIX = ("<|im_start|>system\\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
                 "Note that the answer can only be \\"yes\\" or \\"no\\".<|im_end|>\\n<|im_start|>user\\n"
                 "<Instruct>: Given a claim, retrieve the Wikipedia sentence that supports or refutes the claim\\n<Query>: ")
PROMPT_MIDDLE = "\\n<Document>: "
PROMPT_SUFFIX = "<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"

def encode_pairs(tok, claims, sentences):
    ids = lambda text: tok.encode(text, add_special_tokens=False)
    prefix, middle, suffix = ids(PROMPT_PREFIX), ids(PROMPT_MIDDLE), ids(PROMPT_SUFFIX)
    claim_ids = tok(list(claims), add_special_tokens=False, truncation=True, max_length=MAX_CLAIM_TOKENS)["input_ids"]
    sentence_ids = tok(list(sentences), add_special_tokens=False, truncation=True, max_length=MAX_SENTENCE_TOKENS)["input_ids"]
    return [prefix + q + middle + d + suffix for q, d in zip(claim_ids, sentence_ids)]

def collate(batch, pad_id):
    """左側 padding：每一筆的最後一個位置都是答案的位置。"""
    width = max(len(x) for x in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(batch), width), dtype=torch.long)
    for row, x in enumerate(batch):
        input_ids[row, width - len(x):] = torch.tensor(x)
        attention[row, width - len(x):] = 1
    return input_ids.to(device), attention.to(device)

def no_yes_logits(model, input_ids, attention, answer_ids):
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base_model.model(input_ids=input_ids, attention_mask=attention).last_hidden_state[:, -1]
    return base_model.lm_head(hidden)[:, answer_ids]

# ---- 訓練配對 ----
rng = random.Random(RERANK_SEED)
pair_claims, pair_sentences, pair_labels = [], [], []
for i, row in enumerate(train_df.itertuples()):
    if row.label.upper() == "NOT ENOUGH INFO":
        continue
    gold = sorted({(item[2], item[3]) for group in row.evidence for item in group
                   if item[3] in page_sentences.get(item[2], {})})
    if not gold:
        continue
    negatives = [(p, s) for _, p, s in base["train"][i][:POOL_TOP] if (p, s) not in gold]
    negatives = rng.sample(negatives, min(RERANK_NEGATIVES, len(negatives)))
    for label, items in ((1, gold), (0, negatives)):
        for page, sid in items:
            pair_claims.append(row.claim); pair_sentences.append(sentence_text(page, sid)); pair_labels.append(label)
if TRAIN_PAIR_LIMIT:
    picked = random.Random(SEED).sample(range(len(pair_labels)), TRAIN_PAIR_LIMIT)
    pair_claims, pair_sentences, pair_labels = ([column[j] for j in picked] for column in (pair_claims, pair_sentences, pair_labels))
print("訓練配對：", len(pair_labels), "，正例", sum(pair_labels), "，負例", len(pair_labels) - sum(pair_labels))

# ---- 要評分的配對（dev／test 的 own＋hop 候選句）----
score_items = [(split, kind, n, page, sid) for split in ("dev", "test") for kind in ("own", "hop")
               for n, items in enumerate(pool[split][kind]) for page, sid in items]
claims_of = {"dev": list(dev_df["claim"]), "test": list(test_df["claim"])}
train_fp = fingerprint(CACHE_PREFIX, LLM_RERANKER, LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS, RERANK_LR, RERANK_EPOCHS,
                       RERANK_BATCH, RERANK_GRAD_ACCUM, RERANK_SEED, MAX_CLAIM_TOKENS, MAX_SENTENCE_TOKENS,
                       PROMPT_PREFIX, PROMPT_MIDDLE, PROMPT_SUFFIX, pair_claims, pair_sentences, pair_labels)
cache_path = SCORES_DIR / f"rerank_scores_{CACHE_PREFIX}_llm_{fingerprint(train_fp, score_items)}.json"
if cache_path.exists():
    llm_scores = json.loads(cache_path.read_text())
    print("讀取 fingerprint 相同的 LLM re-ranker 分數：", cache_path.name)
else:
    started = time.time()
    torch.manual_seed(RERANK_SEED)
    tok = AutoTokenizer.from_pretrained(LLM_RERANKER)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(LLM_RERANKER, dtype=torch.float32).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters < MAX_PARAMETERS, f"{LLM_RERANKER} 有 {parameters:,} 個參數，超過 1B"
    answer_ids = [tok.encode(word, add_special_tokens=False) for word in ("no", "yes")]
    assert all(len(x) == 1 for x in answer_ids), "no／yes 必須各是一個 token"
    answer_ids = torch.tensor([x[0] for x in answer_ids], device=device)
    model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                             target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"模型參數量：{parameters:,}；LoRA 可訓練參數：{sum(p.numel() for p in trainable):,}", flush=True)

    encoded = encode_pairs(tok, pair_claims, pair_sentences)
    optimizer = torch.optim.AdamW(trainable, lr=RERANK_LR, weight_decay=0.01)
    batches_per_epoch = math.ceil(len(encoded) / RERANK_BATCH)
    total_updates = RERANK_EPOCHS * math.ceil(batches_per_epoch / RERANK_GRAD_ACCUM)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_updates), total_updates)
    order = list(range(len(encoded)))
    shuffle_rng = random.Random(RERANK_SEED)
    for epoch in range(RERANK_EPOCHS):
        model.train()
        shuffle_rng.shuffle(order)
        total_loss, step = 0.0, 0
        optimizer.zero_grad()
        for step, start in enumerate(range(0, len(order), RERANK_BATCH), start=1):
            batch_ids = order[start:start + RERANK_BATCH]
            input_ids, attention = collate([encoded[j] for j in batch_ids], tok.pad_token_id)
            targets = torch.tensor([pair_labels[j] for j in batch_ids], device=device)
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                logits = no_yes_logits(model, input_ids, attention, answer_ids)
            loss = torch.nn.functional.cross_entropy(logits.float(), targets)
            (loss / RERANK_GRAD_ACCUM).backward()
            if step % RERANK_GRAD_ACCUM == 0 or step == batches_per_epoch:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
            total_loss += loss.item()
            if step % 1000 == 0:
                print(f"  epoch {epoch + 1}, step {step}/{batches_per_epoch}, average loss = {total_loss / step:.4f}", flush=True)
        print(f"  epoch {epoch + 1} 完成, average loss = {total_loss / max(step, 1):.4f}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)

    model.eval()
    encoded = encode_pairs(tok, [claims_of[split][n] for split, _, n, _, _ in score_items],
                           [sentence_text(page, sid) for _, _, _, page, sid in score_items])
    order = sorted(range(len(encoded)), key=lambda j: len(encoded[j]))
    llm_scores = [0.0] * len(encoded)
    with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        for start in range(0, len(order), SCORE_BATCH):
            ids = order[start:start + SCORE_BATCH]
            input_ids, attention = collate([encoded[j] for j in ids], tok.pad_token_id)
            logits = no_yes_logits(model, input_ids, attention, answer_ids).float().cpu()
            for j, value in zip(ids, (logits[:, 1] - logits[:, 0]).tolist()):
                llm_scores[j] = value
            if (start // SCORE_BATCH) % 500 == 0:
                print(f"  評分 {min(start + SCORE_BATCH, len(order))}/{len(order)} 個配對；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
    cache_path.write_text(json.dumps(llm_scores))
    print(f"已為 {len(llm_scores)} 個配對打分並儲存 {cache_path.name}；共 {(time.time() - started) / 60:.1f} 分鐘", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

llm = {split: {kind: [dict() for _ in pool[split][kind]] for kind in ("own", "hop")} for split in ("dev", "test")}
for (split, kind, n, page, sid), value in zip(score_items, llm_scores):
    llm[split][kind][n][(page, sid)] = value
''')

md("""
## 4. 合併三個 re-ranker 並選出證據

三個 re-ranker 的分數各自用「dev 候選句（own＋hop）上的平均數／標準差」標準化後相加，權重相同（事先固定，不在 dev 上調整）。

| 選句方式 | 說明 |
|---|---|
| submission 16b（對照） | 兩個 encoder re-ranker；第二跳取代第 5 句 |
| **三個 re-ranker，16b 的規則（本次，事先固定）** | 只換評分者，選句規則不變 |
| 三個 re-ranker，own＋hop 合併後取前 5 句（參考） | 第二跳句子不限於第 5 句 |
| 只用 LLM re-ranker（參考） | 16b 的規則 |
| 兩個 encoder re-ranker，改用候選句上的標準化（參考） | 確認差異不是來自標準化方式 |
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
raw = {name: {split: {"own": [{(p, s): v for v, p, s in items} for items in encoder_scored[name][split]],
                      "hop": [{(p, s): v for v, p, s in items} for items in encoder_scored[name][split + "hop"]]}
              for split in ("dev", "test")} for name in ("roberta", "deberta")}
raw["llm"] = llm

def pool_stats(name):
    values = np.array([raw[name]["dev"][kind][n][key] for kind in ("own", "hop")
                       for n, items in enumerate(pool["dev"][kind]) for key in items])
    return float(values.mean()), float(values.std())
pool_stat = {name: pool_stats(name) for name in raw}
print("候選句上的平均數／標準差：", {k: (round(m, 3), round(s, 3)) for k, (m, s) in pool_stat.items()})

def combined(split, names):
    """回傳每個 claim 的 (own, hop)：各為 [(標準化分數和, 頁面, 句子編號)]，由高到低排序。"""
    out = []
    for n in range(len(pool[split]["own"])):
        ranked = {}
        for kind in ("own", "hop"):
            items = [(sum((raw[name][split][kind][n][key] - pool_stat[name][0]) / pool_stat[name][1] for name in names), key[0], key[1])
                     for key in pool[split][kind][n]]
            ranked[kind] = sorted(items, key=lambda x: -x[0])
        out.append((ranked["own"], ranked["hop"]))
    return out

def select_16b_rule(split, names):
    return [apply_hop(own, hop_items) for own, hop_items in combined(split, names)]
def select_unified(split, names):
    return [[[p, s] for _, p, s in sorted(own + hop_items, key=lambda x: -x[0])[:EVIDENCE_TOP_K]] for own, hop_items in combined(split, names)]

ALL = ("roberta", "deberta", "llm")
PRIMARY, CONTROL = "三個 re-ranker，16b 的規則（本次）", "submission 16b（對照）"
arms = {CONTROL: control_evidence,
        PRIMARY: {split: select_16b_rule(split, ALL) for split in ("dev", "test")},
        "三個 re-ranker，合併取前 5 句（參考）": {split: select_unified(split, ALL) for split in ("dev", "test")},
        "只用 LLM re-ranker（參考）": {split: select_16b_rule(split, ("llm",)) for split in ("dev", "test")},
        "兩個 encoder，候選句標準化（參考）": {split: select_16b_rule(split, ("roberta", "deberta")) for split in ("dev", "test")}}

# 17b 的標籤：從機率快取重建 A＋B 八個模型的平均（第二跳改變證據的 claim 用 16b／17b 重新推論的結果）。
sub14_evidence = json.loads(SUB14_EVIDENCE.read_text(encoding="utf-8"))
changed_idx = {split: [i for i, (a, b) in enumerate(zip(sub14_evidence[f"{split}_evidence"], sub16b_evidence[f"{split}_evidence"])) if a != b]
               for split in ("dev", "test")}
def reconstructed(base_prefix, update_prefix):
    out = []
    for short in REF_MODELS:
        base_file, update_file = (glob.glob(str(PROBS_DIR / f"cls_probs_{p}_{short}_*.pt")) for p in (base_prefix, update_prefix))
        assert len(base_file) == 1 and len(update_file) == 1, (base_file, update_file)
        probs = torch.load(base_file[0], map_location="cpu", weights_only=True)
        updates = torch.load(update_file[0], map_location="cpu", weights_only=True)
        member = {}
        for split in ("dev", "test"):
            member[split] = probs[split].clone()
            member[split][changed_idx[split]] = updates[split]
        out.append(member)
    return out
members = reconstructed("sub15", "sub16b") + reconstructed("sub15r", "sub17b")
labels = ["supports", "refutes", "NOT ENOUGH INFO"]
label_probs = {split: torch.stack([m[split] for m in members]).mean(0) for split in ("dev", "test")}
dev_predictions = [labels[i] for i in label_probs["dev"].argmax(1).tolist()]
test_predictions = [labels[i] for i in label_probs["test"].argmax(1).tolist()]
sub17b_csv = pd.read_csv(SUB17B_SUBMISSION)
assert test_predictions == sub17b_csv["predicted_label"].tolist(), "無法重現 submission-17b.csv 的標籤"
print("標籤與 submission-17b.csv 的 6,000 筆完全相同。")

label_correct = [p.upper() == g.upper() for p, g in zip(dev_predictions, dev_df["label"])]
is_nei = [g.upper() == "NOT ENOUGH INFO" for g in dev_df["label"]]
multi_page = [not nei and all(len({x[2] for x in g}) > 1 for g in row.evidence) for nei, row in zip(is_nei, dev_df.itertuples())]
metrics = {"pool_upper_bound": sum(pool_hits) / verifiable}
for name, evidence in arms.items():
    hits = evidence_hits(evidence["dev"], dev_df)
    strict = sum(c and (nei or h) for c, nei, h in zip(label_correct, is_nei, hits))
    metrics[name] = {"evidence_recall_at5": sum(hits) / verifiable, "complete_evidence": sum(hits),
                     "gained_vs_16b": sum(h and not c for h, c in zip(hits, control_hits)),
                     "lost_vs_16b": sum(c and not h for h, c in zip(hits, control_hits)),
                     "multi_page_complete": sum(h for h, m in zip(hits, multi_page) if m), "multi_page_total": sum(multi_page),
                     "strict_hits_with_17b_labels": strict, "cfever": strict / len(dev_df),
                     "dev_evidence_sets_changed": sum(set(map(tuple, a)) != set(map(tuple, b)) for a, b in zip(evidence["dev"], control_evidence["dev"])),
                     "test_evidence_sets_changed": sum(set(map(tuple, a)) != set(map(tuple, b)) for a, b in zip(evidence["test"], control_evidence["test"]))}
    m = metrics[name]
    print(f"{name}: Evidence Recall@5 {m['evidence_recall_at5']:.4f}（{m['complete_evidence']}/{verifiable}；新增 {m['gained_vs_16b']}、失去 {m['lost_vs_16b']}）"
          f"  多頁 {m['multi_page_complete']}/{m['multi_page_total']}  strict（17b 標籤）{m['strict_hits_with_17b_labels']}/3000"
          f"  證據集合改變 dev {m['dev_evidence_sets_changed']}、test {m['test_evidence_sets_changed']}")
if not SMOKE:
    assert abs(metrics[CONTROL]["evidence_recall_at5"] - 0.9030) < 1e-9 and metrics[CONTROL]["strict_hits_with_17b_labels"] == 2277

gain = metrics[PRIMARY]["evidence_recall_at5"] - metrics[CONTROL]["evidence_recall_at5"]
ADOPT = gain >= MIN_RECALL_GAIN - 1e-9
final = arms[PRIMARY] if ADOPT else control_evidence
final_name = PRIMARY if ADOPT else CONTROL
upload = ADOPT and metrics[PRIMARY]["strict_hits_with_17b_labels"] >= UPLOAD_MIN_STRICT
metrics["recall_gain"], metrics["adopt_new_evidence"], metrics["upload"] = gain, bool(ADOPT), bool(upload)
print(f"規則一：Evidence Recall@5 {gain:+.4f}，門檻 +{MIN_RECALL_GAIN} → {'採用新證據' if ADOPT else '不採用，保留 submission 16b 的證據'}")
print(f"規則二（strict ≥ {UPLOAD_MIN_STRICT}）：", f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標，保留 submission 17b")
''')

md("""
## 5. 產生 submission.csv

標籤與 submission 17b 完全相同，只有證據欄可能不同；NEI 的證據欄為空。
同時存下 `-evidence.json`（格式與 submission 16b 相同），之後若要在新證據上重新訓練或重新推論分類器可以直接讀取。

test 的後半（id ≥ 32000）是樣板產生的 claim，17b 的第 1 句幾乎都是它的來源句。這裡檢查新證據的前 5 句是否仍包含 17b 的第 1 句。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
dev_evidence, test_evidence = final["dev"], final["test"]
sample_submission = pd.read_csv("sample_submission.csv")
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

synthetic = (test_df["id"] >= 32000).to_numpy()
verifiable_prediction = np.array([label != "NOT ENOUGH INFO" for label in test_predictions])
kept_top1 = np.array([bool(old) and old[0] in new for old, new in zip(control_evidence["test"], test_evidence)])
changed_field = (submission["predicted_evidence"] != sub17b_csv["predicted_evidence"]).to_numpy()
metrics["test"] = {"file": output.name, "evidence_source": final_name,
                   "evidence_fields_changed_vs_17b_real": int(changed_field[~synthetic].sum()),
                   "evidence_fields_changed_vs_17b_synthetic": int(changed_field[synthetic].sum()),
                   "synthetic_sr_claims": int((synthetic & verifiable_prediction).sum()),
                   "synthetic_sr_claims_keeping_17b_top1": int((synthetic & verifiable_prediction & kept_top1).sum())}
print(output, "｜證據來源：", final_name)
print("與 17b 不同的證據欄：真實題", metrics["test"]["evidence_fields_changed_vs_17b_real"], "、樣板題", metrics["test"]["evidence_fields_changed_vs_17b_synthetic"],
      "｜樣板題（預測為 supports／refutes）仍包含 17b 第 1 句：", metrics["test"]["synthetic_sr_claims_keeping_17b_top1"], "/", metrics["test"]["synthetic_sr_claims"])
evidence_artifact = {"source": f"sub20b: {final_name}", "llm_reranker": LLM_RERANKER, "pool_top": POOL_TOP, "adopted": bool(ADOPT),
                     "dev_ids": list(dev_df["id"]), "test_ids": list(test_df["id"]),
                     "dev_evidence": dev_evidence, "test_evidence": test_evidence, "fingerprint": fingerprint(dev_evidence, test_evidence)}
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-evidence.json").write_text(json.dumps(evidence_artifact, ensure_ascii=False), encoding="utf-8")
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print("已儲存", f"{EXPERIMENT_TAG}-evidence.json、{EXPERIMENT_TAG}-dev-diagnostics.json")
''')

md("""
# Report — Submission 20b

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：Document retrieval 與候選句沿用 submission 16b。Evidence retrieval 加入第三個 re-ranker：`Qwen/Qwen3-Reranker-0.6B`
（1B 參數以下的 decoder LLM），以 LoRA 在 CFEVER 訓練集的（claim, 句子）配對上 fine-tune，為每個 claim 的前 20 句與第二跳候選句打分；
三個 re-ranker 的標準化分數相加後，依 submission 16b 的規則選出 5 句。標籤沿用 submission 17b 的八個 encoder。

**結果**：見第 4 節的輸出與 `bert_student_output/submission-20b-dev-diagnostics.json`；摘要記錄在 `EXPERIMENT_LOG.md`。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- DeHaven & Scott, *BEVERS*, FEVER Workshop 2023（以超連結再檢索、多個評分者）。
- Zhang et al., *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models*, arXiv:2506.05176；
  模型 `Qwen/Qwen3-Reranker-0.6B`（Apache-2.0，由 Hugging Face 在程式中下載；prompt 格式依其 model card）。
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
