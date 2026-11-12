# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission20.ipynb.

Submission 20: two mini LLMs under 1B parameters (Qwen3.5-0.8B, Qwen3-0.6B) fine-tuned with LoRA as extra
claim classifiers and averaged with submission 17b's eight encoders. Evidence is unchanged.
The data cell and the training-data cell are copied from the cross-fit notebook
(past_notebooks/submission20_crossfit/, cells 4 and 6); everything else is new.
Run from the project root:  python analysis/notebook_builders/build_nb20.py [--force]
"""
import json
import sys
from pathlib import Path

SOURCE = Path("past_notebooks/submission20_crossfit/NLP_HW3_NTHU_115065538_submission20_crossfit.ipynb")
OUT = Path("NLP_HW3_NTHU_115065538_submission20.ipynb")
source_cells = json.loads(SOURCE.read_text(encoding="utf-8"))["cells"]
DATA_CELL, RECIPE_CELL = "".join(source_cells[4]["source"]), "".join(source_cells[6]["source"])
assert DATA_CELL.lstrip().startswith("# Written with help from Claude") and "def build_context" in DATA_CELL
assert "def build_training" in RECIPE_CELL and "cls_model_sub18_" in RECIPE_CELL
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 20 — 加入 1B 參數以下的 mini LLM 分類器

Submission 17b（目前的最終版本）的八個分類器都是 encoder（RoBERTa／MacBERT／Erlangshen-NLI／DeBERTa）。
多訓練幾組相同架構的模型已經沒有幫助（submission 18）：十二個 encoder 全部答錯的題目佔錯誤的一半左右。
本次加入**架構不同**的成員：兩個 1B 參數以下的 decoder LLM，fine-tune 成三分類的查核模型。

| 模型 | 參數量（文字部分） | 來源 |
|---|---:|---|
| `Qwen/Qwen3.5-0.8B` | 約 0.75B（含視覺編碼器共 0.87B，本作業只用文字） | Hugging Face，程式中下載 |
| `Qwen/Qwen3-0.6B` | 約 0.60B | Hugging Face，程式中下載 |

做法：

1. 把證據與 claim 放進對話格式的 prompt，請模型回答一個字母：A（支持）、B（反駁）、C（資訊不足）。
2. 取「下一個 token」在 A／B／C 三個字母上的 logits 當作三類分數，用 cross-entropy 訓練。
   沿用語言模型原本的輸出層，不新增分類層。
   Fine-tune 方法是 **LoRA**（PEFT）：原模型的權重凍結，只訓練加在各線性層上的低秩矩陣。
3. 訓練資料與 encoder 完全相同（submission 15 的流程，只用 train，33,255 筆），dev 沒有參與訓練，可以直接比較。
4. 最終預測（事先固定）：17b 的八個 encoder（A、B 兩組）＋兩個 LLM（L 組），十個成員平均，不加類別偏移量。

檢索、re-ranker、超連結第二跳都沿用 submission 16b／17b，證據逐筆相同。LLM 只用於分類，而且都在 1B 參數以下。
本 notebook 直接讀取先前存下的快取（re-ranker 分數、證據、encoder 的機率），不需要 retriever／re-ranker／encoder 的權重。
""")

md("""
## 1. 套件與參數

單張 24 GB GPU 即可執行；兩個 LLM 依序訓練。每個模型訓練完的機率會存成快取，重新執行時直接讀取。
`SUB20_SMOKE=1` 是快速測試（只用 240 筆訓練資料，輸出檔名另外加上 smoke）。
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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # 減少 GPU 記憶體碎片
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from transformers import get_linear_schedule_with_warmup

SEED = 2026                 # data augmentation 的 seed（與 submission 15 相同）
CLS_SEED = 2030             # LLM 分類器的訓練 seed
EVIDENCE_TOP_K = 5
EPOCHS, BATCH_SIZE, GRAD_ACCUM, MAX_LENGTH = 2, 4, 4, 512   # encoder 的設定；只用來核對 submission 18 的 fingerprint
UPLOAD_MIN_STRICT = 2292    # 事先固定：strict dev ≥ 2292／3000（17b 的 2277 ＋ 0.005）才上傳
EXPERIMENT_TAG = "submission-20"
CACHE_PREFIX = "sub20llm"

# mini LLM 成員：(模型名稱, learning rate)。全部固定採用，不依 dev 挑選。
LLM_MEMBERS = [
    ("Qwen/Qwen3.5-0.8B", 2e-4),
    ("Qwen/Qwen3-0.6B", 2e-4),
]
# LoRA（PEFT）：凍結原模型，只訓練各線性層上的低秩矩陣。
LORA_RANK, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = "all-linear"   # attention 與 MLP 的所有線性層（不含輸出層）
MAX_PARAMETERS = 1_000_000_000   # 作業限制：模型必須小於 1B 參數
LLM_EPOCHS, LLM_BATCH_SIZE, LLM_GRAD_ACCUM = 2, 4, 4   # 等效 batch 16，與 encoder 相同
MAX_CONTEXT_TOKENS, MAX_CLAIM_TOKENS = 512, 128        # 證據與 claim 各自的 token 上限（超過的部分截掉）
LLM_INFER_BATCH = 16
TRAIN_LIMIT = None

SMOKE = os.environ.get("SUB20_SMOKE") == "1"
if SMOKE:
    TRAIN_LIMIT, EXPERIMENT_TAG, CACHE_PREFIX = 240, "submission-20-smoke", "sub20llmsmoke"

# 17b 的 encoder（只用來讀取機率快取與核對 fingerprint，不會重新訓練）
DEBERTA_NAME = "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese"
REF_MODELS = [
    ("hfl/chinese-roberta-wwm-ext-large", 2e-5),
    ("hfl/chinese-macbert-large", 2e-5),
    ("IDEA-CCNL/Erlangshen-Roberta-330M-NLI", 2e-5),
    (DEBERTA_NAME, 1e-5),
]
NLI_HEAD_ORDER = {"IDEA-CCNL/Erlangshen-Roberta-330M-NLI": [2, 0, 1]}
EVIDENCE_FIRST = {"IDEA-CCNL/Erlangshen-Roberta-330M-NLI"}
T2S = {DEBERTA_NAME}

OUTPUT_DIR = Path("bert_student_output")
SCORES_DIR, PROBS_DIR = OUTPUT_DIR / "cache/rerank_scores", OUTPUT_DIR / "cache/cls_probs"
CLASSIFIER_DIR = OUTPUT_DIR / "models/classifiers"
SUB14_EVIDENCE = OUTPUT_DIR / "past_submissions/submission-14/submission-14-evidence.json"
SUB16B_EVIDENCE = OUTPUT_DIR / "past_submissions/submission-16b/submission-16b-evidence.json"
SUB16B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-16b/submission-16b.csv"
SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"
SUB18_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18/submission-18.csv"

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
## 2. 資料、排序與證據（讀取快取）

- **訓練集排序**：兩個 re-ranker 對每個 claim 的 100 個候選句的分數（submission 15 的快取），各自用 dev 的平均數／標準差標準化後相加。
- **dev／test 的最終證據**：submission 16b 的證據（含超連結第二跳），與 17b 逐筆相同。

程式會檢查由快取重建的 dev 前 5 句與 submission 14 的證據相同。
""")
code(DATA_CELL)

md("""
## 3. 分類器的訓練資料（submission 15 的流程）

與 encoder 使用完全相同的訓練資料：supports／refutes 的標準證據排在最前面並補滿 5 句；NEI 用 re-ranker 的前 5 句；
三個類別以 data augmentation 補到各 11,085 筆（NEI：移除標準證據句；refutes：改數字、反義詞、否定）。

**檢查**：重建的訓練資料 fingerprint 必須等於 submission 18 第三組分類器的資料夾名稱。
""")
code(RECIPE_CELL.replace("del check_claims, check_contexts, check_targets",
                         "cls_claims, cls_contexts, cls_targets = check_claims, check_contexts, check_targets")
     + '''
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(cls_claims)), TRAIN_LIMIT)
    cls_claims, cls_contexts, cls_targets = ([column[j] for j in picked] for column in (cls_claims, cls_contexts, cls_targets))
print("LLM 分類器訓練筆數：", len(cls_claims), collections.Counter(labels[t] for t in cls_targets))
''')
assert "cls_claims, cls_contexts, cls_targets = check_claims" in "".join(cells[-1]["source"])

md("""
## 4. Mini LLM 分類器

**Prompt**（Qwen 的對話格式，關閉 thinking）：

```
<|im_start|>user
請根據證據判斷敘述。
證據：{標題：句子 …}
敘述：{claim}
選項：A 證據支持敘述　B 證據反駁敘述　C 證據不足以判斷
只回答一個字母。<|im_end|>
<|im_start|>assistant
<think>

</think>

```

模型在最後一個位置預測下一個 token；取 `A`、`B`、`C` 三個 token 的 logits 作為 supports／refutes／NEI 的分數。
證據超過 512 tokens、claim 超過 128 tokens 的部分會截掉，prompt 的其他部分不會被截到。
Batch 內以左側 padding 對齊，讓每一筆的最後一個位置都是答案的位置。

**訓練**：LoRA（rank 16、alpha 32、dropout 0.05，加在 attention 與 MLP 的所有線性層；原模型權重凍結）、
bfloat16 混合精度、AdamW、learning rate 2e-4、2 epochs、
batch 4 × gradient accumulation 4、linear warmup 10%、gradient clipping 1.0。只載入文字模型（`AutoModelForCausalLM`），
並檢查參數量小於 1B。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
PROMPT_PREFIX = "<|im_start|>user\\n請根據證據判斷敘述。\\n證據："
PROMPT_MIDDLE = "\\n敘述："
PROMPT_SUFFIX = ("\\n選項：A 證據支持敘述　B 證據反駁敘述　C 證據不足以判斷\\n只回答一個字母。<|im_end|>\\n"
                 "<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n")

def encode_prompts(tok, claims, contexts):
    """回傳每筆的 token id 清單：prefix＋證據（截斷）＋middle＋claim（截斷）＋suffix。"""
    ids = lambda text: tok.encode(text, add_special_tokens=False)
    prefix, middle, suffix = ids(PROMPT_PREFIX), ids(PROMPT_MIDDLE), ids(PROMPT_SUFFIX)
    context_ids = tok(list(contexts), add_special_tokens=False, truncation=True, max_length=MAX_CONTEXT_TOKENS)["input_ids"]
    claim_ids = tok(list(claims), add_special_tokens=False, truncation=True, max_length=MAX_CLAIM_TOKENS)["input_ids"]
    return [prefix + c + middle + q + suffix for c, q in zip(context_ids, claim_ids)]

def collate(batch, pad_id):
    """左側 padding：每一筆的最後一個位置都是答案的位置。"""
    width = max(len(x) for x in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(batch), width), dtype=torch.long)
    for row, x in enumerate(batch):
        input_ids[row, width - len(x):] = torch.tensor(x)
        attention[row, width - len(x):] = 1
    return input_ids.to(device), attention.to(device)

def answer_logits(model, input_ids, attention, answer_ids):
    """最後一個位置在 A／B／C 三個 token 上的 logits。只對最後一個位置計算輸出層，節省記憶體。"""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model   # LoRA 的矩陣已插在各線性層內
    hidden = base.model(input_ids=input_ids, attention_mask=attention).last_hidden_state[:, -1]
    return base.lm_head(hidden)[:, answer_ids]

def train_llm(model, tok, encoded, targets, answer_ids, lr, seed):
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    batches_per_epoch = math.ceil(len(encoded) / LLM_BATCH_SIZE)
    total_updates = LLM_EPOCHS * math.ceil(batches_per_epoch / LLM_GRAD_ACCUM)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_updates), total_updates)
    scaler = torch.amp.GradScaler(enabled=USE_AMP and AMP_DTYPE == torch.float16)
    order = list(range(len(encoded)))
    rng = random.Random(seed)
    for epoch in range(LLM_EPOCHS):
        model.train()
        rng.shuffle(order)
        total_loss, step = 0.0, 0
        optimizer.zero_grad()
        for step, start in enumerate(range(0, len(order), LLM_BATCH_SIZE), start=1):
            batch_ids = order[start:start + LLM_BATCH_SIZE]
            input_ids, attention = collate([encoded[i] for i in batch_ids], tok.pad_token_id)
            batch_targets = torch.tensor([targets[i] for i in batch_ids], device=device)
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                logits = answer_logits(model, input_ids, attention, answer_ids)
            loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)
            scaler.scale(loss / LLM_GRAD_ACCUM).backward()
            if step % LLM_GRAD_ACCUM == 0 or step == batches_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            total_loss += loss.item()
            if step % 1000 == 0:
                print(f"  epoch {epoch + 1}, step {step}/{batches_per_epoch}, average loss = {total_loss / step:.4f}", flush=True)
        print(f"  epoch {epoch + 1} 完成, average loss = {total_loss / max(step, 1):.4f}", flush=True)
    return model

def predict_llm(model, tok, encoded, answer_ids):
    """回傳三類機率（CPU tensor）。依長度排序後分批，減少 padding。"""
    model.eval()
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    logits = torch.empty(len(encoded), 3)
    with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        for start in range(0, len(order), LLM_INFER_BATCH):
            ids = order[start:start + LLM_INFER_BATCH]
            input_ids, attention = collate([encoded[i] for i in ids], tok.pad_token_id)
            logits[ids] = answer_logits(model, input_ids, attention, answer_ids).float().cpu()
    return logits.softmax(dim=1)

gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
llm_probs = {}
for model_name, learning_rate in LLM_MEMBERS:
    short_name = model_name.split("/")[-1]
    train_fp = fingerprint(CACHE_PREFIX, model_name, learning_rate, LLM_EPOCHS, LLM_BATCH_SIZE, LLM_GRAD_ACCUM,
                           "lora", LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS,
                           MAX_CONTEXT_TOKENS, MAX_CLAIM_TOKENS, PROMPT_PREFIX, PROMPT_MIDDLE, PROMPT_SUFFIX,
                           SEED, CLS_SEED, cls_claims, cls_contexts, cls_targets)
    cache_path = PROBS_DIR / f"cls_probs_{CACHE_PREFIX}_{short_name}_{fingerprint(train_fp, inference_fingerprint)}.pt"
    if cache_path.exists():
        llm_probs[model_name] = torch.load(cache_path, map_location="cpu", weights_only=True)
        print("讀取 fingerprint 相同的預測機率：", cache_path.name)
    else:
        print(f"========== 訓練 {model_name} ==========", flush=True)
        started = time.time()
        torch.manual_seed(CLS_SEED)
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
        parameters = sum(p.numel() for p in model.parameters())
        assert parameters < MAX_PARAMETERS, f"{model_name} 有 {parameters:,} 個參數，超過 1B"
        model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                                 target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        answer_ids = [tok.encode(letter, add_special_tokens=False) for letter in "ABC"]
        assert all(len(x) == 1 for x in answer_ids), "A／B／C 必須各是一個 token"
        answer_ids = torch.tensor([x[0] for x in answer_ids], device=device)
        # 檢查手動組合的 prompt 與模型的對話模板（關閉 thinking）相同。
        example = PROMPT_PREFIX + "範例證據" + PROMPT_MIDDLE + "範例敘述" + PROMPT_SUFFIX
        user_text = example[len("<|im_start|>user\\n"):example.index("<|im_end|>")]
        assert tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) == example, "prompt 與對話模板不同"
        train_encoded = encode_prompts(tok, cls_claims, cls_contexts)
        lengths = [len(x) for x in train_encoded]
        print(f"  模型參數量：{parameters:,}；LoRA 可訓練參數：{trainable_count:,}；訓練 prompt 長度 平均 {np.mean(lengths):.0f}、最長 {max(lengths)} tokens", flush=True)
        model = train_llm(model, tok, train_encoded, cls_targets, answer_ids, learning_rate, CLS_SEED)
        llm_probs[model_name] = {split: predict_llm(model, tok, encode_prompts(tok, data["claim"], ctx), answer_ids)
                                 for split, data, ctx in [("dev", dev_df, dev_contexts), ("test", test_df, test_contexts)]}
        temporary = cache_path.with_suffix(".tmp")
        torch.save(llm_probs[model_name], temporary)
        os.replace(temporary, cache_path)
        print(f"  已儲存 {cache_path.name}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    accuracy = (llm_probs[model_name]["dev"].argmax(1) == gold_ids).float().mean().item()
    print(f"{model_name} 單一模型 dev Accuracy：{accuracy:.4f}")
''')

md("""
## 5. 彙整與驗證

- **A、B、C 組（encoder）**：從快取重建（A＝submission 15／16b，B＝17b 的第二組，C＝submission 18 的第三組）。
  程式檢查 A、A＋B、A＋B＋C 能重現 `submission-16b.csv`、`submission-17b.csv`、`submission-18.csv` 的全部標籤。
- **L 組**：本次的兩個 mini LLM。

| 組合 | 說明 |
|---|---|
| A＋B（對照） | submission 17b，目前的最終版本，strict 2277 |
| **A＋B＋L（本次，事先固定）** | 八個 encoder＋兩個 LLM，十個成員平均 |
| L | 只用兩個 LLM |
| A＋B＋C（參考） | submission 18：多一組只換 seed 的 encoder，沒有進步 |

另外列出每個 LLM 單獨加入 17b 的結果，以及 LLM 與 encoder 的錯誤重疊程度（Jaccard）：重疊越低，ensemble 越可能受益。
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

group_probs = {"A": reconstructed("sub15", "sub16b"), "B": reconstructed("sub15r", "sub17b"), "C": direct("sub18"), "L": llm_probs}
def members(groups, split, only=None):
    return [probs[split] for g in groups for name, probs in group_probs[g].items() if only is None or g != "L" or name == only]
def group_mean(groups, split, only=None):
    return torch.stack(members(groups, split, only)).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]

sub17b_csv = pd.read_csv(SUB17B_SUBMISSION)
assert to_labels(group_mean("A", "test")) == pd.read_csv(SUB16B_SUBMISSION)["predicted_label"].tolist(), "A 無法重現 submission-16b.csv"
assert to_labels(group_mean("AB", "test")) == sub17b_csv["predicted_label"].tolist(), "A＋B 無法重現 submission-17b.csv"
assert to_labels(group_mean("ABC", "test")) == pd.read_csv(SUB18_SUBMISSION)["predicted_label"].tolist(), "A＋B＋C 無法重現 submission-18.csv"
print("A、A＋B、A＋B＋C 分別重現 submission-16b／17b／18 的全部 6,000 個標籤。")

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

metrics = {"members_dev_accuracy": {}}
print("單一模型 dev Accuracy：")
for g in "ABCL":
    for model_name, probs in group_probs[g].items():
        accuracy = (probs["dev"].argmax(1) == gold_ids).float().mean().item()
        metrics["members_dev_accuracy"][f"{g}:{model_name}"] = accuracy
        print(f"  {g}  {model_name:46s} {accuracy:.4f}")

PRIMARY, CONTROL = "submission 20（本次，A＋B＋L）", "submission 17b（對照，A＋B）"
arms = {CONTROL: ("AB", None), PRIMARY: ("ABL", None), "兩個 LLM（L）": ("L", None),
        "submission 18（參考，A＋B＋C）": ("ABC", None), "第三組 encoder（參考，C）": ("C", None)}
for model_name, _ in LLM_MEMBERS:
    arms[f"A＋B＋{model_name.split('/')[-1]}"] = ("ABL", model_name)
    arms[f"{model_name.split('/')[-1]} 單獨"] = ("L", model_name)
hits = {}
for name, (groups, only) in arms.items():
    hits[name], metrics[name] = summary(group_mean(groups, "dev", only))
    m, r = metrics[name], metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {m['accuracy']:.4f}  CFEVER {m['cfever']:.4f} ({m['strict_hits']}/3000)  "
          f"recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}  "
          f"refutes→NEI {m['refutes_to_nei']}  NEI→refutes {m['nei_to_refutes']}")
if not SMOKE:
    assert metrics[CONTROL]["strict_hits"] == 2277, "對照組應為 submission 17b 的 2277 題"
for name in arms:
    if name != CONTROL:
        metrics[name]["strict_fixed_vs_sub17b"] = int((hits[name] & ~hits[CONTROL]).sum())
        metrics[name]["strict_broken_vs_sub17b"] = int((hits[CONTROL] & ~hits[name]).sum())
print(f"{PRIMARY} 相對 17b：strict 修正 {metrics[PRIMARY]['strict_fixed_vs_sub17b']} 題、變錯 {metrics[PRIMARY]['strict_broken_vs_sub17b']} 題")

# 錯誤重疊（標籤錯誤的 Jaccard）：encoder 之間約 0.59–0.74（submission 18b 的分析）。
def label_errors(p):
    return p.argmax(1) != gold_ids
def jaccard(a, b):
    return (a & b).sum().item() / max((a | b).sum().item(), 1)
encoder_errors = label_errors(group_mean("AB", "dev"))
metrics["error_overlap"] = {}
for model_name, probs in llm_probs.items():
    errors = label_errors(probs["dev"])
    overlap = {"jaccard_vs_17b": jaccard(errors, encoder_errors), "llm_errors": int(errors.sum()),
               "17b_errors": int(encoder_errors.sum()), "17b_wrong_llm_right": int((encoder_errors & ~errors).sum())}
    metrics["error_overlap"][model_name] = overlap
    print(f"{model_name} 與 17b 的錯誤重疊 Jaccard {overlap['jaccard_vs_17b']:.3f}；17b 答錯而此模型答對 {overlap['17b_wrong_llm_right']}／{overlap['17b_errors']} 題")

upload = metrics[PRIMARY]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["upload"] = bool(upload)
print(f"提交規則（A＋B＋L strict ≥ {UPLOAD_MIN_STRICT}）：", f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標，保留 submission 17b")
dev_probs, test_probs = group_mean("ABL", "dev"), group_mean("ABL", "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
confusion = pd.crosstab(pd.Series([labels[i] for i in gold_ids.tolist()], name="標準"),
                        pd.Series(dev_predictions, name="預測")).reindex(index=labels, columns=labels, fill_value=0)
print(confusion)
metrics["confusion_gold_rows"] = {gold: confusion.loc[gold].to_dict() for gold in labels}
''')

md("""
## 6. 產生 submission.csv

證據與 submission 16b／17b 相同；NEI 的證據欄為空。

test 的後半（id ≥ 32000，2,997 筆）是樣板產生的 claim，17b 已幾乎全對，因此另外列出這一半有幾個標籤與 17b 不同，
用來確認新的成員沒有改壞這些題目。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv("sample_submission.csv")
synthetic = (test_df["id"] >= 32000).to_numpy()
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
different = (submission["predicted_label"] != sub17b_csv["predicted_label"]).to_numpy()
metrics["test"] = {"file": output.name, "labels_changed_vs_17b_real": int(different[~synthetic].sum()),
                   "labels_changed_vs_17b_synthetic": int(different[synthetic].sum()),
                   "real_half_predicted": submission.loc[~synthetic, "predicted_label"].value_counts().to_dict(),
                   "llm_only_changed_vs_17b_synthetic": int((np.array(to_labels(group_mean("L", "test"))) != sub17b_csv["predicted_label"].to_numpy())[synthetic].sum())}
print(output, "｜與 17b 不同的標籤：真實題", metrics["test"]["labels_changed_vs_17b_real"], "、樣板題", metrics["test"]["labels_changed_vs_17b_synthetic"],
      "｜只用 LLM 時樣板題不同", metrics["test"]["llm_only_changed_vs_17b_synthetic"], "｜真實題預測分布：", metrics["test"]["real_half_predicted"])
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print("已儲存", f"{EXPERIMENT_TAG}-dev-diagnostics.json")
''')

md("""
# Report — Submission 20

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：檢索與證據沿用 submission 16b／17b。分類器新增兩個 1B 參數以下的 decoder LLM（`Qwen/Qwen3.5-0.8B`、`Qwen/Qwen3-0.6B`），
以 A／B／C 選擇題的 prompt 用 LoRA fine-tune，訓練資料與 encoder 相同。最終預測為 17b 的八個 encoder 與兩個 LLM 共十個成員的平均。

**結果**：見第 5 節的輸出與 `bert_student_output/submission-20-dev-diagnostics.json`；摘要記錄在 `EXPERIMENT_LOG.md`。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- DeHaven & Scott, *BEVERS*, FEVER Workshop 2023（CFEVER 論文中最強的系統）。
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022；Hugging Face `peft` 套件。
- Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388；模型 `Qwen/Qwen3-0.6B`、`Qwen/Qwen3.5-0.8B`（Apache-2.0，由 Hugging Face 在程式中下載）。
- Encoder（只讀取先前的機率快取）：`hfl/chinese-roberta-wwm-ext-large`、`hfl/chinese-macbert-large`、
  `IDEA-CCNL/Erlangshen-Roberta-330M-NLI`、`IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese`。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。
資料增強流程沿用 submission 15–18 的程式。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
