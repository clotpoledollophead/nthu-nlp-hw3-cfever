# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission20f.ipynb.

Submission 20f: every encoder reads submission 20c's evidence. Sub 20c's labels were all predicted on 16b's
evidence; 20e showed that re-predicting on 20c's evidence helps (20d's M adapters: +5 strict). The encoders'
weights were deleted earlier, so the eight encoders (A, B: the sub-15 recipe and training data, two seeds) are
retrained (weights saved, resumable checkpoints) and predict on 20c's evidence. L / M / N load 20e's caches.
Final (predeclared): fresh A + L + M + N, ten members (one encoder seed: the second seed group was dead
weight on dev, A+L+M 2331 / B+L+M 2334 vs A+B+L+M 2324, consistent across split halves).
Code cells 0-5 come from the 20e builder's output (built into a temporary file) with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb20f.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission20f.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    e_path = Path(tmp) / "nb20e.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb20e.py", "--force", "--out", str(e_path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(e_path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, LLM_CELL, M_CELL = src[:6]
assert "PARTIAL_CACHE_PREFIX" in PARAM_CELL and "def build_training" in RECIPE_CELL and "def add_partial_nei" in PARTIAL_CELL
assert "LLM_RUNS = [" in LLM_CELL and "sub20dx20c" in M_CELL


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")   # 預設用第二張 GPU（submission 20d 用第一張）',
                  'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # 預設用第一張 GPU（submission 20e 用第二張）')
PARAM_CELL = swap(PARAM_CELL, 'UPLOAD_MIN_STRICT = 2329    # 事先固定：strict dev ≥ 2329／3000（submission 20c 的 2314＋15）才上傳',
                  'UPLOAD_MIN_STRICT = 2329    # 事先固定：strict dev ≥ 2329（20c 的 2314＋15）；若 submission 20e 已達標上傳，改為 20e 的 strict＋15（第 5 節）')
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-20e"', 'EXPERIMENT_TAG = "submission-20f"')
PARAM_CELL = swap(PARAM_CELL, "from transformers import AutoTokenizer, AutoModelForCausalLM",
                  "from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification\nimport opencc")
PARAM_CELL = swap(PARAM_CELL, 'PARTIAL_CACHE_PREFIX = "sub20e"   # N 組（本次）：與 L 組相同的 seed，只有 NEI 資料增強不同',
                  'PARTIAL_CACHE_PREFIX = "sub20e"   # N 組（submission 20e）：讀取快取\n'
                  'ENCODER_PREFIX = "sub20f"           # 重新訓練的 encoder（本次）\n'
                  'ENCODER_GROUPS = [("A", 2026)]   # 一組 seed、四個 encoder（REF_MODELS，submission 15 的設定）：第二組 seed 是多餘的（見說明）\n'
                  'RUN_ENCODER_GROUPS = os.environ.get("SUB20F_GROUPS", "A")\n'
                  'ENC_CHECKPOINT_EVERY = 2000   # 每 2,000 個 batch 存一次 encoder 訓練中的 checkpoint；必須是 GRAD_ACCUM 的倍數')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB20E_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB20F_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX = 240, "submission-20e-smoke", "sub20esmoke"   # L 組仍讀取完整的快取',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, ENCODER_PREFIX = 240, "submission-20f-smoke", "sub20fsmokeN", "sub20fsmoke"   # L、M 組仍讀取完整的快取')
PARAM_CELL = swap(PARAM_CELL, 'SUB20C_EVIDENCE = next(',
                  'SUB20E_DIAGNOSTICS = OUTPUT_DIR / "submission-20e-dev-diagnostics.json"   # 用來決定上傳門檻\n'
                  'SUB20C_EVIDENCE = next(')

# ---- LLM cell: 20f never trains L / N (except in the smoke test) ----
marker = 'print(f"========== 訓練 {run_group} 組 {model_name} ==========", flush=True)'
start = LLM_CELL.index(marker)
indent = LLM_CELL[LLM_CELL.rindex("\n", 0, start) + 1:start]
assert indent.strip() == ""
LLM_CELL = swap(LLM_CELL, indent + marker,
                indent + 'assert SMOKE, f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e（20f 不重新訓練 LLM）"\n' + indent + marker)

ENCODER_CELL = '''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 重新訓練 submission 15 的四個 encoder（兩組 seed），存下權重，在 20c 的證據上推論。訓練資料與 submission 15／18／20 相同（cls_*）。
to_simplified = opencc.OpenCC("t2s").convert

def member_inputs(model_name, claims, contexts):
    """依模型決定輸入：T2S 中的模型先轉簡體；EVIDENCE_FIRST 中的模型用 (context, claim)。（與 submission 15／18 相同）"""
    claims, contexts = list(claims), list(contexts)
    if model_name in T2S:
        claims, contexts = [to_simplified(x) for x in claims], [to_simplified(x) for x in contexts]
    return (contexts, claims) if model_name in EVIDENCE_FIRST else (claims, contexts)

def load_with_nli_head(model_name):
    """載入已有 NLI 分類層的模型，把分類層的列重新排成 supports／refutes／NEI 的順序。（與 submission 15／18 相同）"""
    model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float32)
    order = torch.tensor(NLI_HEAD_ORDER[model_name])
    with torch.no_grad():
        model.classifier.weight.copy_(model.classifier.weight[order].clone())
        model.classifier.bias.copy_(model.classifier.bias[order].clone())
    model.config.id2label = dict(enumerate(labels))
    model.config.label2id = {label: index for index, label in enumerate(labels)}
    return model

def train_pair_model(model, tok, firsts, seconds, targets, max_length, batch_size, epochs, lr, grad_accum, seed, ckpt_dir):
    """submission 15／18 的訓練迴圈；另外每 ENC_CHECKPOINT_EVERY 個 batch 與每個 epoch 結束時存 checkpoint，中斷後從最後的 checkpoint 接續。"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    batches_per_epoch = math.ceil(len(firsts) / batch_size)
    total_updates = epochs * math.ceil(batches_per_epoch / grad_accum)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_updates), total_updates)
    scaler = torch.amp.GradScaler(enabled=USE_AMP and AMP_DTYPE == torch.float16)
    state_file = Path(ckpt_dir) / "trainer_state.pt"
    start_epoch, start_step, start_loss = 0, 0, 0.0
    if state_file.exists():
        state = torch.load(state_file, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"]); scaler.load_state_dict(state["scaler"])
        start_epoch, start_step, start_loss = state["epoch"], state["step"], state["total_loss"]
        print(f"  從 checkpoint 接續訓練：epoch {start_epoch + 1}，已完成 {start_step} 個 batch", flush=True)

    def save_checkpoint(epoch, step, total_loss):
        temporary = state_file.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "step": step, "total_loss": total_loss}, temporary)
        os.replace(temporary, state_file)

    order = list(range(len(firsts)))
    rng = random.Random(seed)
    for epoch in range(epochs):
        model.train()
        rng.shuffle(order)
        if epoch < start_epoch:
            continue
        resume_step = start_step if epoch == start_epoch else 0
        total_loss, step = (start_loss, resume_step) if epoch == start_epoch else (0.0, 0)
        optimizer.zero_grad()
        for step, start in enumerate(range(0, len(order), batch_size), start=1):
            if step <= resume_step:
                continue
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
            if step % ENC_CHECKPOINT_EVERY == 0 and step < batches_per_epoch:
                save_checkpoint(epoch, step, total_loss)
            if step % 1000 == 0:
                print(f"  epoch {epoch + 1}, step {step}/{batches_per_epoch}, average loss = {total_loss / step:.4f}", flush=True)
        print(f"  epoch {epoch + 1} 完成, average loss = {total_loss / max(step, 1):.4f}", flush=True)
        save_checkpoint(epoch + 1, 0, 0.0)
    return model

def pair_logits(model, tok, firsts, seconds, max_length, batch_size):
    """回傳每個文字配對的 logits（CPU tensor）。依長度排序後分批，減少 padding。（與 submission 15／18 相同）"""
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

enc_claims, enc_contexts, enc_targets = cls_claims, cls_contexts, cls_targets   # submission 15／18／20 的訓練資料（fingerprint 已核對）
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(enc_claims)), TRAIN_LIMIT)
    enc_claims, enc_contexts, enc_targets = ([column[j] for j in picked] for column in (enc_claims, enc_contexts, enc_targets))
ENC_INPUTS = [("dev", dev_df, dev_contexts_20c), ("test", test_df, test_contexts_20c),   # submission 20c 的證據（本次）
              ("dev_16b", dev_df, dev_contexts), ("test_16b", test_df, test_contexts)]   # 16b 的證據：與原本的 A、B 組比較用

enc_probs = {}
for group, enc_seed in ENCODER_GROUPS:
    for model_name, learning_rate in REF_MODELS:
        short_name = model_name.split("/")[-1]
        train_fp = fingerprint(ENCODER_PREFIX, group, model_name, learning_rate, EPOCHS, BATCH_SIZE, GRAD_ACCUM, MAX_LENGTH, enc_seed,
                               enc_claims, enc_contexts, enc_targets, NLI_HEAD_ORDER.get(model_name),
                               model_name in EVIDENCE_FIRST, model_name in T2S)
        model_dir = CLASSIFIER_DIR / f"cls_model_{ENCODER_PREFIX}{group}_{short_name}_{train_fp}"   # 訓練完成的權重
        ckpt_dir = CLASSIFIER_DIR / f"cls_ckpt_{ENCODER_PREFIX}{group}_{short_name}_{train_fp}"     # 訓練中的 checkpoint
        cache_path = PROBS_DIR / f"cls_probs_{ENCODER_PREFIX}{group}_{short_name}_{fingerprint(train_fp, inference_fingerprint_20c)}.pt"
        if cache_path.exists():
            enc_probs.setdefault(group, {})[model_name] = torch.load(cache_path, map_location="cpu", weights_only=True)
            print("讀取 fingerprint 相同的預測機率：", cache_path.name)
            continue
        if group not in RUN_ENCODER_GROUPS:
            print(f"{group} 組 {model_name}：沒有快取，這次不訓練（SUB20F_GROUPS={RUN_ENCODER_GROUPS}）")
            continue
        started = time.time()
        if (model_dir / "config.json").exists():
            print("讀取已存的分類器權重，只重新推論：", model_dir, flush=True)
            tok = AutoTokenizer.from_pretrained(model_dir)
            member = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32).to(device)
        else:
            print(f"========== 訓練 {group} 組 {model_name}（seed {enc_seed}）==========", flush=True)
            torch.manual_seed(enc_seed)
            tok = AutoTokenizer.from_pretrained(model_name)
            if model_name in NLI_HEAD_ORDER:
                member = load_with_nli_head(model_name).to(device)
            else:
                member = AutoModelForSequenceClassification.from_pretrained(
                    model_name, dtype=torch.float32, num_labels=3, id2label=dict(enumerate(labels)),
                    label2id={label: index for index, label in enumerate(labels)}).to(device)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            member = train_pair_model(member, tok, *member_inputs(model_name, enc_claims, enc_contexts), enc_targets,
                                      MAX_LENGTH, BATCH_SIZE, EPOCHS, learning_rate, GRAD_ACCUM, enc_seed, ckpt_dir)
            member.save_pretrained(model_dir)
            tok.save_pretrained(model_dir)
            shutil.rmtree(ckpt_dir, ignore_errors=True)   # 權重已存檔：刪除訓練中的 checkpoint
            print("  已儲存分類器權重：", model_dir, flush=True)
        probs = {split: pair_logits(member, tok, *member_inputs(model_name, data["claim"], ctx), MAX_LENGTH, BATCH_SIZE * 8).softmax(dim=1)
                 for split, data, ctx in ENC_INPUTS}
        temporary = cache_path.with_suffix(".tmp")
        torch.save(probs, temporary)
        os.replace(temporary, cache_path)
        enc_probs.setdefault(group, {})[model_name] = probs
        print(f"  已儲存 {cache_path.name}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
        del member
        if device.type == "cuda":
            torch.cuda.empty_cache()

for group, members_ in enc_probs.items():
    for model_name, probs in members_.items():
        accuracy = {split: (probs[split].argmax(1) == gold_ids).float().mean().item() for split in ("dev", "dev_16b")}
        print(f"重新訓練的 {group} 組 {model_name:46s} dev Accuracy：20c 證據 {accuracy['dev']:.4f}／16b 證據 {accuracy['dev_16b']:.4f}")
missing = [(g, m) for g, _ in ENCODER_GROUPS for m, _ in REF_MODELS if m not in enc_probs.get(g, {})]
assert not missing, f"還有 encoder 沒有完成（{missing}）"
'''

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 20f — 所有 encoder 都在 submission 20c 的證據上推論

Submission 20c 用第二輪條件式 re-ranker 改進證據（dev strict 2314／3000），但標籤全部沿用 submission 20：
十個成員的機率都是在 **16b 的證據**上預測的。20c 讓 46 個 dev claim 的證據變完整，其中 26 題標籤仍錯（24 題判成 NEI）——
模型看到的是不完整的證據，判 NEI 合理。

Submission 20e 的 M 組（20d 存下的 LoRA adapter）改在 20c 的證據上推論：A＋B＋L＋M 從 2319（M 在 16b 證據上）升到 2324，
證據變完整的 46 題中標籤正確從 21 升到 24 題。只換兩個成員看到的證據就有 +5。

本次：

1. **重新訓練四個 encoder**（submission 15 的四個模型與設定、相同訓練資料，seed 2026），**存下權重**，
   在 20c 的證據上推論（另外也在 16b 的證據上推論，用來與原本的 A 組比較）。原本的 encoder 權重已刪除，無法只重新推論。
   **只用一組 seed**：在 20c 的證據上，A＋B＋L＋M（十二個成員）strict 2324，去掉任一組 encoder seed 反而更好（A＋L＋M 2331、B＋L＋M 2334；
   dev 隨機分成兩半 20 次，40 個半邊中分別有 30、35 個較好）。兩組 seed 是同樣的四個模型，第二組只是讓 encoder 在平均中壓過 LLM。
2. L（submission 20）、M（20d 的 adapter，20c 證據）、N（20e，20c 證據）讀取 submission 20e 的快取，不重新訓練。
3. **最終預測（事先固定）**：新的 A＋L＋M＋N，十個成員（四個 encoder、六個 LLM）平均，證據用 submission 20c 的。
   參考組「A＋L＋M＋N（舊 A）」只差在 encoder 是否看到新的證據。

**事先固定的規則**：strict dev ≥ 2329（20c 的 2314＋15）才上傳；若 submission 20e 已達標上傳，門檻改為 20e 的 strict＋15。
LLM 只用於分類，皆在 1B 參數以下。
""")

md("""
## 1. 套件與參數

**必須先完成 submission 20e**（20f 讀取 N 組的快取，不重新訓練 LLM）。單張 24 GB GPU（預設第一張）：四個 encoder 依序訓練，約 4 小時。
**Checkpoint**：訓練中每 2,000 個 batch 與每個 epoch 結束時存一次（`models/classifiers/cls_ckpt_sub20f*`，DeBERTa 約 8 GB）；中斷後重新執行，會從最後的 checkpoint 接著訓練。
每個 encoder 訓練完存下權重（`models/classifiers/cls_model_sub20f*`，四個共約 7 GB）、推論完存下機率快取，已完成的不會重做。
`SUB20F_SMOKE=1` 是快速測試（encoder 與 N 組只用 240 筆訓練資料）。
""")
code(PARAM_CELL)

md("""
## 2. 資料、排序與證據（讀取快取；另外讀取 submission 20c 的證據）
""")
code(DATA_CELL)

md("""
## 3. 訓練資料（與 submission 20e 相同；encoder 使用 L 組的那一份，即 submission 15／18／20 的訓練資料）
""")
code(RECIPE_CELL)
code(PARTIAL_CELL)

md("""
## 4. Mini LLM 分類器（L、N 組讀取 submission 20e 的快取）與 M 組（20d 的 adapter，20c 證據）
""")
code(LLM_CELL)
code(M_CELL)

md("""
## 5. 重新訓練八個 encoder，在 20c 的證據上推論
""")
code(ENCODER_CELL)

md("""
## 6. 彙整與驗證

| 組合 | 證據 | 說明 |
|---|---|---|
| A＋B＋L（對照） | 20c | submission 20c，strict 2314 |
| A＋B＋L＋M＋N | 20c | submission 20e 的最終預測（encoder 在 16b 證據上） |
| **新A＋L＋M＋N（本次，事先固定）** | 20c | 十個成員；encoder 在 20c 證據上 |
| A＋L＋M＋N（舊 A） | 20c | 只差 encoder 是否看到新的證據 |
| 新A＋L＋M、A＋L＋M | 20c | 不含 N |
| 新A＋M＋N | 20c | 只用看過 20c 證據的成員 |
| 新A＋L | 20c | |
| 新A＋L、A＋L | 16b | 重新訓練本身的差異（不換證據） |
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

on_16b = lambda group: {name: {"dev": p["dev_16b"], "test": p["test_16b"]} for name, p in group.items()}
group_probs = {"A": reconstructed("sub15", "sub16b"), "B": reconstructed("sub15r", "sub17b"), "L": run_probs["L"],
               "M": m_probs, "N": run_probs["N"], "a": enc_probs["A"],   # a：重新訓練的 encoder（20c 證據）
               "x": on_16b(enc_probs["A"])}                              # x：重新訓練的 encoder（16b 證據）
def members(groups, split):
    return [probs[split] for g in groups for probs in group_probs[g].values()]
def group_mean(groups, split):
    return torch.stack(members(groups, split)).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]

sub20_csv, sub20c_csv = pd.read_csv(SUB20_SUBMISSION), pd.read_csv(SUB20C_SUBMISSION)
assert to_labels(group_mean("ABL", "test")) == sub20_csv["predicted_label"].tolist() == sub20c_csv["predicted_label"].tolist(), \\
    "A＋B＋L 無法重現 submission-20.csv／20c.csv 的標籤"
print("A＋B＋L 重現 submission-20.csv 與 submission-20c.csv 的全部 6,000 個標籤。")
for g, fresh in (("A", "x"),):
    for name in group_probs[g]:
        agree = (group_probs[g][name]["dev"].argmax(1) == group_probs[fresh][name]["dev"].argmax(1)).float().mean().item()
        print(f"  原本的 {g} 組與重新訓練的版本（16b 證據）dev 預測相同比例：{name:46s} {agree:.3f}")

def complete_evidence(evidence_lists):
    return torch.tensor([
        row.label.upper() == "NOT ENOUGH INFO" or any(
            {(item[2], item[3]) for item in group} <= set(map(tuple, evidence_lists[i][:5])) for group in row.evidence)
        for i, row in enumerate(dev_df.itertuples())])
evidence_found = {"16b": complete_evidence(dev_evidence), "20c": complete_evidence(dev_evidence_20c)}
verifiable = gold_ids != 2
newly_complete = evidence_found["20c"] & ~evidence_found["16b"]

def summary(dev_p, found):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & found
    return hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()), "cfever": hit.float().mean().item(),
                 "predicted_counts": torch.bincount(pred, minlength=3).tolist(),
                 "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)},
                 "verifiable_complete_to_nei": int((verifiable & found & (pred == 2)).sum()),
                 "nei_to_refutes": int(((gold_ids == 2) & (pred == 1)).sum()), "nei_to_supports": int(((gold_ids == 2) & (pred == 0)).sum()),
                 "newly_complete_label_right": int(((pred == gold_ids) & newly_complete).sum())}

PRIMARY, CONTROL, SUB20E = ("submission 20f（本次，新A＋L＋M＋N，20c 證據）", "submission 20c（對照，A＋B＋L，20c 證據）",
                            "submission 20e（A＋B＋L＋M＋N，20c 證據）")
CONTROL_16B = "submission 20（A＋B＋L，16b 證據）"
arms = {CONTROL: ("ABL", "20c"), SUB20E: ("ABLMN", "20c"), PRIMARY: ("aLMN", "20c"),
        "A＋L＋M＋N（舊 A，16b 證據上的 encoder），20c 證據": ("ALMN", "20c"),
        "新A＋L＋M（不含 N），20c 證據": ("aLM", "20c"), "A＋L＋M（舊 A），20c 證據": ("ALM", "20c"),
        "新A＋M＋N（只用看過 20c 證據的成員），20c 證據": ("aMN", "20c"), "新A＋L，20c 證據": ("aL", "20c"),
        CONTROL_16B: ("ABL", "16b"), "A＋L，16b 證據": ("AL", "16b"), "新A＋L，16b 證據（只有重新訓練）": ("xL", "16b")}
metrics, hits = {}, {}
for name, (groups, ev) in arms.items():
    hits[name], metrics[name] = summary(group_mean(groups, "dev"), evidence_found[ev])
    m, r = metrics[name], metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {m['accuracy']:.4f}  CFEVER {m['cfever']:.4f} ({m['strict_hits']}/3000)  "
          f"recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}  "
          f"證據完整→NEI {m['verifiable_complete_to_nei']}  NEI→refutes {m['nei_to_refutes']}  NEI→supports {m['nei_to_supports']}  "
          f"證據變完整的 {int(newly_complete.sum())} 題中標籤正確 {m['newly_complete_label_right']}")
assert metrics[CONTROL]["strict_hits"] == 2314, "對照組應為 submission 20c 的 2314 題"
assert metrics[CONTROL_16B]["strict_hits"] == 2296, "submission 20 應為 2296 題"
for name, (_, ev) in arms.items():
    base = CONTROL if ev == "20c" else CONTROL_16B
    if name != base:
        metrics[name]["strict_fixed_vs_control"] = int((hits[name] & ~hits[base]).sum())
        metrics[name]["strict_broken_vs_control"] = int((hits[base] & ~hits[name]).sum())
print(f"{PRIMARY} 相對 submission 20c：strict 修正 {metrics[PRIMARY]['strict_fixed_vs_control']} 題、變錯 {metrics[PRIMARY]['strict_broken_vs_control']} 題")

# 上傳門檻（事先固定）：2329；若 submission 20e 已達標上傳，改為 20e 的 strict＋15。
threshold = UPLOAD_MIN_STRICT
if SUB20E_DIAGNOSTICS.exists():
    sub20e_diag = json.loads(SUB20E_DIAGNOSTICS.read_text(encoding="utf-8"))
    sub20e_primary = next(k for k in sub20e_diag if k.startswith("submission 20e（本次"))
    assert SMOKE or sub20e_diag[sub20e_primary]["strict_hits"] == metrics[SUB20E]["strict_hits"], "與 submission 20e 的結果不同"
    if sub20e_diag["upload"]:
        threshold = max(threshold, sub20e_diag[sub20e_primary]["strict_hits"] + 15)
else:
    print("找不到 submission 20e 的 diagnostics；門檻用", threshold)
upload = metrics[PRIMARY]["strict_hits"] >= threshold
metrics["upload_threshold"], metrics["upload"] = threshold, bool(upload)
print(f"提交規則（新A＋L＋M＋N strict ≥ {threshold}）：", f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標")
dev_probs, test_probs = group_mean("aLMN", "dev"), group_mean("aLMN", "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
confusion = pd.crosstab(pd.Series([labels[i] for i in gold_ids.tolist()], name="標準"),
                        pd.Series(dev_predictions, name="預測")).reindex(index=labels, columns=labels, fill_value=0)
print(confusion)
metrics["confusion_gold_rows"] = {gold: confusion.loc[gold].to_dict() for gold in labels}
''')

md("""
## 7. 產生 submission.csv

證據與 submission 20c 相同；NEI 的證據欄為空。先檢查 A＋B＋L 的標籤＋20c 證據能逐字重現 `submission-20c.csv`。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv("sample_submission.csv")
synthetic = (test_df["id"] >= 32000).to_numpy()
def make_submission(predictions):
    return pd.DataFrame({
        "id": test_df["id"],
        "predicted_label": predictions,
        "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                               for label, evidence in zip(predictions, test_evidence_20c)],
    })
assert make_submission(to_labels(group_mean("ABL", "test"))).equals(sub20c_csv), "A＋B＋L＋20c 證據無法重現 submission-20c.csv"
print("A＋B＋L 的標籤＋20c 證據逐字重現 submission-20c.csv。")
submission = make_submission(test_predictions)
assert list(submission.columns) == list(sample_submission.columns)
assert submission["id"].tolist() == sample_submission["id"].tolist() == sub20c_csv["id"].tolist()
output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"
submission.to_csv(output, index=False, encoding="utf-8")
different = (submission["predicted_label"] != sub20c_csv["predicted_label"]).to_numpy()
metrics["test"] = {"file": output.name, "labels_changed_vs_sub20c_real": int(different[~synthetic].sum()),
                   "labels_changed_vs_sub20c_synthetic": int(different[synthetic].sum()),
                   "real_half_predicted": submission.loc[~synthetic, "predicted_label"].value_counts().to_dict()}
print(output, "｜與 submission 20c 不同的標籤：真實題", metrics["test"]["labels_changed_vs_sub20c_real"],
      "、樣板題", metrics["test"]["labels_changed_vs_sub20c_synthetic"], "｜真實題預測分布：", metrics["test"]["real_half_predicted"])
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print("已儲存", f"{EXPERIMENT_TAG}-dev-diagnostics.json")
''')

md("""
# Report — Submission 20f

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：證據沿用 submission 20c（第二輪條件式 re-ranker）。四個 encoder（submission 15 的四個模型、一組 seed）以相同訓練資料重新訓練，
在 20c 的證據上推論；加上 submission 20 的 L 組、20d 的 M 組（20c 證據）、20e 的 N 組（20c 證據），十個成員平均。

**結果**：見第 6 節的輸出與 `bert_student_output/submission-20f-dev-diagnostics.json`；摘要記錄在 `EXPERIMENT_LOG.md`。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- Encoder：`hfl/chinese-roberta-wwm-ext-large`、`hfl/chinese-macbert-large`（Cui et al., 2020/2021）、
  `IDEA-CCNL/Erlangshen-Roberta-330M-NLI`、`IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese`（Fengshenbang，由 Hugging Face 在程式中下載）。
- Qiu, Han & Huang, *Evidence Absence Is Not Evidence Insufficiency*, Findings of EMNLP 2026；Tang et al., *MiniCheck*, EMNLP 2024（N 組的資料增強）。
- Hu et al., *LoRA*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388（`Qwen/Qwen3-0.6B`、`Qwen/Qwen3.5-0.8B`、`Qwen/Qwen3-Reranker-0.6B`）。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。
encoder 的訓練迴圈沿用 submission 15／18 的程式並加入 checkpoint。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
