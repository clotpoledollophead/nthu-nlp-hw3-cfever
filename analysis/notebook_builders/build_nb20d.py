# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission20d.ipynb.

Submission 20d: two more LoRA mini-LLM classifiers (group M: Qwen3.5-0.8B, Qwen3-0.6B, new seed) trained on
training data with a new refutes augmentation (entity swap via the gold page's hyperlink anchors), added to
submission 20's ten members. The parameter, data, training-data and LLM cells are derived from the
submission 20 notebook by checked string edits (sub 20's two LLMs load from their caches); the rest is new.
Run from the project root:  python analysis/notebook_builders/build_nb20d.py [--force]
"""
import json
import sys
from pathlib import Path

SOURCE = Path("past_notebooks/submission20/NLP_HW3_NTHU_115065538_submission20.ipynb")
OUT = Path("NLP_HW3_NTHU_115065538_submission20d.ipynb")
src = ["".join(c["source"]) for c in json.loads(SOURCE.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, LLM_CELL = src[0], src[1], src[2], src[3]
assert "LLM_MEMBERS = [" in PARAM_CELL and "inference_fingerprint" in DATA_CELL and "def build_training" in RECIPE_CELL
assert "def train_llm" in LLM_CELL


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # 減少 GPU 記憶體碎片',
                  'os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # 減少 GPU 記憶體碎片\n'
                  'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # 預設用第一張 GPU（submission 20c 用第二張）')
PARAM_CELL = swap(PARAM_CELL, 'UPLOAD_MIN_STRICT = 2292    # 事先固定：strict dev ≥ 2292／3000（17b 的 2277 ＋ 0.005）才上傳',
                  'UPLOAD_MIN_STRICT = 2311    # 事先固定：strict dev ≥ 2311／3000（submission 20 的 2296＋15）才上傳')
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-20"', 'EXPERIMENT_TAG = "submission-20d"')
PARAM_CELL = swap(PARAM_CELL, "import re\n", "import re\nimport shutil\n")
PARAM_CELL = swap(PARAM_CELL, "from peft import LoraConfig, get_peft_model",
                  "from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict")
PARAM_CELL = swap(PARAM_CELL, "LLM_INFER_BATCH = 16",
                  "LLM_INFER_BATCH = 16\nCHECKPOINT_EVERY = 1000   # 每 1,000 個 batch（約 5 分鐘）存一次訓練中的 checkpoint；必須是 LLM_GRAD_ACCUM 的倍數")
PARAM_CELL = swap(PARAM_CELL, 'CACHE_PREFIX = "sub20llm"',
                  'CACHE_PREFIX = "sub20llm"   # L 組（submission 20 的兩個 LLM）：讀取快取\n'
                  'AUG_CACHE_PREFIX, AUG_CLS_SEED = "sub20d", 2033   # M 組（本次）：新的 seed、加上換實體的訓練資料\n'
                  'ENTITY_SWAPS = 2000          # 事先固定：refutes augmentation 中最多 2,000 筆用「換實體」，其餘照舊（改數字、反義詞、否定）')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB20_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB20D_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, CACHE_PREFIX = 240, "submission-20-smoke", "sub20llmsmoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, AUG_CACHE_PREFIX = 240, "submission-20d-smoke", "sub20dsmoke"   # L 組仍讀取完整的快取')
PARAM_CELL = swap(PARAM_CELL, 'SUB18_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18/submission-18.csv"',
                  'SUB18_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18/submission-18.csv"\n'
                  'SUB20_SUBMISSION = next(p for p in (OUTPUT_DIR / "past_submissions/submission-20/submission-20.csv",\n'
                  '                                    OUTPUT_DIR / "submission-20.csv") if p.exists())')

# ---- training data: same recipe; build_training gets an optional list of refutes rules ----
RECIPE_CELL = swap(RECIPE_CELL, "def build_training(data, ranked_list, verbose=False):",
                   "def build_training(data, ranked_list, verbose=False, refute_rules=None):")
RECIPE_CELL = swap(RECIPE_CELL,
                   'for rule_name, rule in [("refutes：改數字", perturb_number), ("refutes：反義詞", swap_antonym), ("refutes：否定", negate)]:',
                   'for rule_name, rule in (refute_rules or [("refutes：改數字", perturb_number), ("refutes：反義詞", swap_antonym), ("refutes：否定", negate)]):')
RECIPE_CELL = RECIPE_CELL[:RECIPE_CELL.index("if TRAIN_LIMIT:")] + \
    'print("L 組（submission 20）的訓練筆數：", len(cls_claims), collections.Counter(labels[t] for t in cls_targets))\n'

# ---- LLM cell: run twice (L from cache, M new) ----
head, body = LLM_CELL[:LLM_CELL.index("gold_ids = ")], LLM_CELL[LLM_CELL.index("gold_ids = "):]
old_loop = "llm_probs = {}\nfor model_name, learning_rate in LLM_MEMBERS:\n"
assert old_loop in body
pre, loop_body = body.split(old_loop)
loop_body = "\n".join(("    " + line) if line.strip() else line for line in loop_body.splitlines())
for old, new in [("fingerprint(CACHE_PREFIX, model_name", "fingerprint(run_prefix, model_name"),
                 ("SEED, CLS_SEED, cls_claims, cls_contexts, cls_targets)", "SEED, run_seed, run_claims, run_contexts, run_targets)"),
                 ('f"cls_probs_{CACHE_PREFIX}_{short_name}_', 'f"cls_probs_{run_prefix}_{short_name}_'),
                 ("torch.manual_seed(CLS_SEED)", "torch.manual_seed(run_seed)"),
                 ('print(f"========== 訓練 {model_name} ==========", flush=True)', 'print(f"========== 訓練 {run_group} 組 {model_name} ==========", flush=True)'),
                 ("train_encoded = encode_prompts(tok, cls_claims, cls_contexts)", "train_encoded = encode_prompts(tok, run_claims, run_contexts)"),
                 ("            model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,\n"
                  "                                                     target_modules=LORA_TARGETS, bias=\"none\", task_type=\"CAUSAL_LM\"))",
                  "            adapter_dir = CLASSIFIER_DIR / f\"{run_prefix}_{short_name}_lora_{train_fp}\"   # 訓練完成的 LoRA adapter\n"
                  "            ckpt_dir = CLASSIFIER_DIR / f\"{run_prefix}_{short_name}_ckpt_{train_fp}\"    # 訓練中的 checkpoint\n"
                  "            trained = (adapter_dir / \"adapter_config.json\").exists()\n"
                  "            if trained:   # 已訓練完成（例如上次在推論時中斷）：直接載入 adapter，不重新訓練\n"
                  "                model = PeftModel.from_pretrained(model, adapter_dir)\n"
                  "                print(\"  載入已訓練完成的 LoRA adapter（跳過訓練）：\", adapter_dir, flush=True)\n"
                  "            else:\n"
                  "                model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,\n"
                  "                                                         target_modules=LORA_TARGETS, bias=\"none\", task_type=\"CAUSAL_LM\"))"),
                 ("            model = train_llm(model, tok, train_encoded, cls_targets, answer_ids, learning_rate, CLS_SEED)",
                  "            if not trained:\n"
                  "                ckpt_dir.mkdir(parents=True, exist_ok=True)\n"
                  "                model = train_llm(model, tok, train_encoded, run_targets, answer_ids, learning_rate, run_seed, ckpt_dir)\n"
                  "                model.save_pretrained(adapter_dir)   # 存下 LoRA adapter\n"
                  "                print(\"  已儲存 LoRA adapter：\", adapter_dir, flush=True)"),
                 ("            os.replace(temporary, cache_path)",
                  "            os.replace(temporary, cache_path)\n"
                  "            shutil.rmtree(ckpt_dir, ignore_errors=True)   # 機率已存檔：刪除訓練中的 checkpoint（保留最終 adapter）"),
                 ('print(f"{model_name} 單一模型 dev Accuracy：{accuracy:.4f}")', 'print(f"{run_group} 組 {model_name} 單一模型 dev Accuracy：{accuracy:.4f}")')]:
    loop_body = swap(loop_body, old, new)

# ---- train_llm with resumable checkpoints (adapter + optimizer + scheduler + position) ----
TRAIN_START, TRAIN_END = head.index("def train_llm("), head.index("def predict_llm(")
head = head[:TRAIN_START] + '''def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None):
    """與 submission 20 相同的訓練迴圈，另外每 CHECKPOINT_EVERY 個 batch 與每個 epoch 結束時存 checkpoint；
    中斷後重新執行這一格，會從最後的 checkpoint 接著訓練（shuffle 順序可重現；dropout 的亂數不保證逐位元相同）。"""
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    batches_per_epoch = math.ceil(len(encoded) / LLM_BATCH_SIZE)
    total_updates = LLM_EPOCHS * math.ceil(batches_per_epoch / LLM_GRAD_ACCUM)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_updates), total_updates)
    scaler = torch.amp.GradScaler(enabled=USE_AMP and AMP_DTYPE == torch.float16)
    state_file = None if ckpt_dir is None else Path(ckpt_dir) / "trainer_state.pt"
    start_epoch, start_step, start_loss = 0, 0, 0.0
    if state_file is not None and state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"]); scaler.load_state_dict(state["scaler"])
        start_epoch, start_step, start_loss = state["epoch"], state["step"], state["total_loss"]
        print(f"  從 checkpoint 接續訓練：epoch {start_epoch + 1}，已完成 {start_step} 個 batch", flush=True)

    def save_checkpoint(epoch, step, total_loss):
        if state_file is None:
            return
        temporary = state_file.with_suffix(".tmp")
        torch.save({"adapter": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "step": step, "total_loss": total_loss}, temporary)
        os.replace(temporary, state_file)   # 先寫暫存檔再改名，避免中斷時留下壞掉的 checkpoint

    order = list(range(len(encoded)))
    rng = random.Random(seed)
    for epoch in range(LLM_EPOCHS):
        model.train()
        rng.shuffle(order)          # 每個 epoch 都先 shuffle，接續訓練時順序與原本相同
        if epoch < start_epoch:
            continue
        resume_step = start_step if epoch == start_epoch else 0
        total_loss, step = (start_loss, resume_step) if epoch == start_epoch else (0.0, 0)
        optimizer.zero_grad()
        for step, start in enumerate(range(0, len(order), LLM_BATCH_SIZE), start=1):
            if step <= resume_step:
                continue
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
            if step % CHECKPOINT_EVERY == 0 and step < batches_per_epoch:   # CHECKPOINT_EVERY 是 LLM_GRAD_ACCUM 的倍數：存檔時沒有累積到一半的梯度
                save_checkpoint(epoch, step, total_loss)
            if step % 1000 == 0:
                print(f"  epoch {epoch + 1}, step {step}/{batches_per_epoch}, average loss = {total_loss / step:.4f}", flush=True)
        print(f"  epoch {epoch + 1} 完成, average loss = {total_loss / max(step, 1):.4f}", flush=True)
        save_checkpoint(epoch + 1, 0, 0.0)
    return model

''' + head[TRAIN_END:]
LLM_CODE = head + pre + '''run_probs = {}
LLM_RUNS = [("L", CACHE_PREFIX, CLS_SEED, cls_claims, cls_contexts, cls_targets),
            ("M", AUG_CACHE_PREFIX, AUG_CLS_SEED, aug_claims, aug_contexts, aug_targets)]
for run_group, run_prefix, run_seed, run_claims, run_contexts, run_targets in LLM_RUNS:
    llm_probs = run_probs.setdefault(run_group, {})
    for model_name, learning_rate in LLM_MEMBERS:
''' + loop_body + "\n"

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 20d — 換實體的 refutes 資料增強＋第二組 mini LLM 分類器

Submission 20（public 0.891）在 dev 上 strict 2296／3000。標籤錯誤 620 題中，最大的一類是
**標準證據已完整在前 5 句、標準答案是 refutes、模型卻判成 NEI**（138 題）。這些 claim 多半是把某個實體換成另一個
（例如「大部分錫克教徒定居於**聖母山**」，證據寫的是旁遮普邦），證據沒有直接否定它，模型就判成資訊不足；
但 CFEVER 把這類 claim 標成 refutes。現有的 refutes 資料增強只有改數字、反義詞、否定，沒有換實體。

本次：

1. **新的 refutes 資料增強：換實體**。取一個 supports 的訓練 claim，在其中找出標準證據頁面的超連結文字（實體），
   換成同一頁面上的另一個同類超連結實體（最後一個字相同，例如 …國→…國；連結文字必須就是目標頁面名稱；不出現在標準證據句、也不是頁面標題），標成 refutes。
   最多 2,000 筆，其餘 refutes 照舊；三個類別的筆數與 submission 20 相同（各 11,085 筆）。只用 train。
2. **M 組**：用這份訓練資料、新的 seed，再訓練兩個 LoRA mini LLM（`Qwen/Qwen3.5-0.8B`、`Qwen/Qwen3-0.6B`），設定與 submission 20 相同。LoRA adapter 會存檔。
3. **最終預測（事先固定）**：submission 20 的十個成員（A、B 兩組 encoder＋L 組 LLM）＋M 組，共十二個成員平均。

**檢查成員是否多餘**（submission 20 的十個成員，dev 上逐一拿掉）：拿掉任何一個 strict 都下降（−1 到 −10），
最接近多餘的是 A 組 MacBERT（−1）。因此不刪成員；「去掉 A-MacBERT」只列為參考，避免依 dev 挑選造成過度擬合。

**事先固定的規則**：strict dev ≥ 2311（submission 20 的 2296＋15）才上傳。

證據與 submission 16b／17b／20 相同。LLM 只用於分類，皆在 1B 參數以下。
""")

md("""
## 1. 套件與參數

單張 24 GB GPU 即可執行（預設第一張）；M 組兩個 LLM 依序訓練，約 2.5–3 小時。
**Checkpoint**：訓練中每 1,000 個 batch 與每個 epoch 結束時存一次（`models/classifiers/sub20d_*_ckpt_*`）；中斷後重新執行，會從最後的 checkpoint 接著訓練。每個模型訓練完存下 LoRA adapter、推論完存下機率快取，已完成的模型不會重做。`SUB20D_SMOKE=1` 是快速測試（M 組只用 240 筆訓練資料）。
""")
code(PARAM_CELL)

md("""
## 2. 資料、排序與證據（讀取快取；與 submission 20 相同）
""")
code(DATA_CELL)

md("""
## 3. 訓練資料

先重建 submission 20 的訓練資料（L 組，檢查 fingerprint 與 submission 18 相同），再加入換實體的規則重建一份給 M 組。
""")
code(RECIPE_CELL)

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 換實體：讀取 supports claim 的標準證據頁面上的超連結文字（wiki 每行為：句子編號、句子、(連結文字, 目標頁面)…）。
gold_pages = {item[2] for row in train_df.itertuples() if row.label.upper() == "SUPPORTS" for group in row.evidence for item in group}
page_anchors = {}
with Path("wiki_pages.jsonl").open(encoding="utf-8") as file:
    for line in file:
        page = json.loads(line)
        if page["id"] not in gold_pages:
            continue
        anchors = []
        for raw in page["lines"].split("\\n"):
            parts = raw.split("\\t")
            if len(parts) >= 4 and parts[0].isdigit():
                anchors += [(a.strip(), t.strip()) for a, t in zip(parts[2::2], parts[3::2])]
        # 只保留「連結文字就是目標頁面名稱」的連結（實體名稱），排除一般詞語的連結。
        page_anchors[page["id"]] = list(dict.fromkeys(
            a for a, t in anchors if 2 <= len(a) <= 15 and not re.search(r"\\s", a) and a == base_title(t.replace(" ", "_"))))
print("讀到超連結的標準證據頁面：", len(page_anchors), "／", len(gold_pages))

entity_state = {"left": 0, "examples": []}
def perturb_entity(claim, group, rng):
    """把 claim 中屬於標準證據頁面超連結的實體，換成同頁面的另一個超連結實體。"""
    if entity_state["left"] <= 0:
        return None
    pages = list(dict.fromkeys(item[2] for item in group))
    titles = pages + [base_title(p) for p in pages]
    gold_text = "".join(page_sentences.get(item[2], {}).get(item[3], "") for item in group).replace(" ", "")
    anchors = list(dict.fromkeys(a for p in pages for a in page_anchors.get(p, [])))
    clash = lambda a: any(a in t or t in a for t in titles)
    present = [a for a in anchors if a in claim and not clash(a)]
    present = [a for a in present if not any(a != b and a in b for b in present)]
    if not present:
        return None
    old = rng.choice(present)
    # 同類實體：替換的實體必須與原實體的最後一個字相同（例如 …國→…國、…州→…州、…大學→…大學），避免文法不通的 claim。
    choices = [b for b in anchors if b[-1] == old[-1] and b not in claim and b not in gold_text and old not in b and b not in old and not clash(b)]
    if not choices:
        return None
    new_claim = claim.replace(old, rng.choice(choices), 1)
    entity_state["left"] -= 1
    if len(entity_state["examples"]) < 10:
        entity_state["examples"].append((claim, new_claim))
    return new_claim

entity_state["left"] = ENTITY_SWAPS
print("M 組（加入換實體）：")
aug_claims, aug_contexts, aug_targets = build_training(
    train_df, train_ranked, verbose=True,
    refute_rules=[("refutes：換實體", perturb_entity), ("refutes：改數字", perturb_number), ("refutes：反義詞", swap_antonym), ("refutes：否定", negate)])
for before, after in entity_state["examples"][:8]:
    print("  ", before, "→", after)
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(aug_claims)), TRAIN_LIMIT)
    aug_claims, aug_contexts, aug_targets = ([column[j] for j in picked] for column in (aug_claims, aug_contexts, aug_targets))
print("M 組訓練筆數：", len(aug_claims), collections.Counter(labels[t] for t in aug_targets))
''')

md("""
## 4. Mini LLM 分類器（L 組讀取快取、M 組新訓練）

Prompt、LoRA 與訓練設定都與 submission 20 相同（A／B／C 選擇題、LoRA rank 16、lr 2e-4、2 epochs）。
L 組的 fingerprint 與 submission 20 相同，直接讀取機率快取；M 組換成新的 seed 與加入換實體的訓練資料，訓練後存下 LoRA adapter。
""")
code(LLM_CODE)

md("""
## 5. 彙整與驗證

| 組合 | 說明 |
|---|---|
| A＋B＋L（對照） | submission 20，strict 2296，public 0.891 |
| **A＋B＋L＋M（本次，事先固定）** | 十二個成員平均 |
| M | 只用 M 組 |
| A＋B＋M | 以 M 取代 L（換實體＋新 seed 對比 submission 20 的 LLM） |
| A＋B＋L＋單一 M 成員 | 每個 M 成員各自的貢獻 |
| A＋B＋L＋M，去掉 A-MacBERT（參考） | 留一法中最接近多餘的成員 |

另外列出目標錯誤類別：「refutes 且證據完整卻判成 NEI」與「NEI 判成 refutes」（換實體可能讓後者變多）。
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

group_probs = {"A": reconstructed("sub15", "sub16b"), "B": reconstructed("sub15r", "sub17b"), "L": run_probs["L"], "M": run_probs["M"]}
def members(groups, split, drop=()):
    return [probs[split] for g in groups for name, probs in group_probs[g].items() if (g, name) not in drop]
def group_mean(groups, split, drop=()):
    return torch.stack(members(groups, split, drop)).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]

sub20_csv = pd.read_csv(SUB20_SUBMISSION)
assert to_labels(group_mean("ABL", "test")) == sub20_csv["predicted_label"].tolist(), "A＋B＋L 無法重現 submission-20.csv"
print("A＋B＋L 重現 submission-20.csv 的全部 6,000 個標籤。")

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
                 "refutes_to_nei_complete_evidence": int(((gold_ids == 1) & (pred == 2) & evidence_found).sum()),
                 "nei_to_refutes": int(((gold_ids == 2) & (pred == 1)).sum()), "supports_to_refutes": int(((gold_ids == 0) & (pred == 1)).sum())}

metrics = {"members_dev_accuracy": {}}
print("單一模型 dev Accuracy：")
for g in "ABLM":
    for model_name, probs in group_probs[g].items():
        accuracy = (probs["dev"].argmax(1) == gold_ids).float().mean().item()
        metrics["members_dev_accuracy"][f"{g}:{model_name}"] = accuracy
        print(f"  {g}  {model_name:46s} {accuracy:.4f}")

PRIMARY, CONTROL = "submission 20d（本次，A＋B＋L＋M）", "submission 20（對照，A＋B＋L）"
m_names = list(group_probs["M"])
arms = {CONTROL: ("ABL", ()), PRIMARY: ("ABLM", ()), "M 組單獨": ("M", ()), "A＋B＋M（以 M 取代 L）": ("ABM", ())}
for name in m_names:
    arms[f"A＋B＋L＋M:{name.split('/')[-1]}"] = ("ABLM", tuple(("M", other) for other in m_names if other != name))
arms["A＋B＋L＋M，去掉 A-MacBERT（參考）"] = ("ABLM", (("A", "hfl/chinese-macbert-large"),))
hits = {}
for name, (groups, drop) in arms.items():
    hits[name], metrics[name] = summary(group_mean(groups, "dev", drop))
    m, r = metrics[name], metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {m['accuracy']:.4f}  CFEVER {m['cfever']:.4f} ({m['strict_hits']}/3000)  "
          f"recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}  "
          f"refutes→NEI（證據完整）{m['refutes_to_nei_complete_evidence']}  NEI→refutes {m['nei_to_refutes']}  supports→refutes {m['supports_to_refutes']}")
assert metrics[CONTROL]["strict_hits"] == 2296, "對照組應為 submission 20 的 2296 題"
for name in arms:
    if name != CONTROL:
        metrics[name]["strict_fixed_vs_sub20"] = int((hits[name] & ~hits[CONTROL]).sum())
        metrics[name]["strict_broken_vs_sub20"] = int((hits[CONTROL] & ~hits[name]).sum())
print(f"{PRIMARY} 相對 submission 20：strict 修正 {metrics[PRIMARY]['strict_fixed_vs_sub20']} 題、變錯 {metrics[PRIMARY]['strict_broken_vs_sub20']} 題")

def label_errors(p):
    return p.argmax(1) != gold_ids
def jaccard(a, b):
    return (a & b).sum().item() / max((a | b).sum().item(), 1)
control_errors = label_errors(group_mean("ABL", "dev"))
metrics["error_overlap"] = {}
for model_name, probs in group_probs["M"].items():
    errors = label_errors(probs["dev"])
    same_model_l = label_errors(group_probs["L"][model_name]["dev"])
    overlap = {"jaccard_vs_sub20": jaccard(errors, control_errors), "jaccard_vs_same_model_in_L": jaccard(errors, same_model_l),
               "sub20_wrong_member_right": int((control_errors & ~errors).sum())}
    metrics["error_overlap"][model_name] = overlap
    print(f"M 組 {model_name}：與 submission 20 的錯誤 Jaccard {overlap['jaccard_vs_sub20']:.3f}、與 L 組同一模型 {overlap['jaccard_vs_same_model_in_L']:.3f}；"
          f"submission 20 答錯而此模型答對 {overlap['sub20_wrong_member_right']} 題")

upload = metrics[PRIMARY]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["upload"] = bool(upload)
print(f"提交規則（A＋B＋L＋M strict ≥ {UPLOAD_MIN_STRICT}）：", f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標，保留 submission 20")
dev_probs, test_probs = group_mean("ABLM", "dev"), group_mean("ABLM", "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
confusion = pd.crosstab(pd.Series([labels[i] for i in gold_ids.tolist()], name="標準"),
                        pd.Series(dev_predictions, name="預測")).reindex(index=labels, columns=labels, fill_value=0)
print(confusion)
metrics["confusion_gold_rows"] = {gold: confusion.loc[gold].to_dict() for gold in labels}
''')

md("""
## 6. 產生 submission.csv

證據與 submission 16b／17b／20 相同；NEI 的證據欄為空。另外列出與 submission 20 不同的標籤數（真實題／樣板題分開）。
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
assert submission["id"].tolist() == sample_submission["id"].tolist() == sub20_csv["id"].tolist()
output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"
submission.to_csv(output, index=False, encoding="utf-8")
different = (submission["predicted_label"] != sub20_csv["predicted_label"]).to_numpy()
metrics["test"] = {"file": output.name, "labels_changed_vs_sub20_real": int(different[~synthetic].sum()),
                   "labels_changed_vs_sub20_synthetic": int(different[synthetic].sum()),
                   "real_half_predicted": submission.loc[~synthetic, "predicted_label"].value_counts().to_dict()}
print(output, "｜與 submission 20 不同的標籤：真實題", metrics["test"]["labels_changed_vs_sub20_real"],
      "、樣板題", metrics["test"]["labels_changed_vs_sub20_synthetic"], "｜真實題預測分布：", metrics["test"]["real_half_predicted"])
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print("已儲存", f"{EXPERIMENT_TAG}-dev-diagnostics.json")
''')

md("""
# Report — Submission 20d

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：檢索與證據沿用 submission 16b／17b／20。分類器在 submission 20 的十個成員（八個 encoder＋兩個 LoRA mini LLM）之外，
新增 M 組兩個 LoRA mini LLM（`Qwen/Qwen3.5-0.8B`、`Qwen/Qwen3-0.6B`，新 seed），訓練資料加入「換實體」的 refutes 資料增強
（以標準證據頁面的 Wikipedia 超連結實體替換 claim 中的實體）。最終預測為十二個成員的平均。

**結果**：見第 5 節的輸出與 `bert_student_output/submission-20d-dev-diagnostics.json`；摘要記錄在 `EXPERIMENT_LOG.md`。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- Thorne et al., *FEVER: a Large-scale Dataset for Fact Extraction and VERification*, NAACL 2018（claim 以替換實體等方式改寫成 refutes 的標註流程）。
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022；Hugging Face `peft` 套件。
- Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388；模型 `Qwen/Qwen3-0.6B`、`Qwen/Qwen3.5-0.8B`（Apache-2.0，由 Hugging Face 在程式中下載）。
- Encoder（只讀取先前的機率快取）：`hfl/chinese-roberta-wwm-ext-large`、`hfl/chinese-macbert-large`、
  `IDEA-CCNL/Erlangshen-Roberta-330M-NLI`、`IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese`。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。
資料增強流程沿用 submission 15–20 的程式並加入換實體規則。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
