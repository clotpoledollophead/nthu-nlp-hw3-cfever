# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 40: the encoders as the validator (a non-LLM reader for the claims the ensemble finds hard).

Same training examples as 39v (real train claims whose gold label is in the out-of-fold top two of 39a / 39b), but the
validator is group a's four fine-tuned encoders (RoBERTa-wwm-ext-large, MacBERT-large, Erlangshen-Roberta-330M-NLI,
Erlangshen-DeBERTa-v2-710M; weights from 20f), each fine-tuned 1 more epoch:
  input  = (claim + "｜候選：<label>（<conf>）或<label>（<conf>）", evidence)  [evidence first / t2s as in group a]
  loss   = cross-entropy over the two candidate labels only (the third logit is masked)
On dev / test: candidates = 28o's top two, confidences = Y's Qwen3.5-0.8B (as in 39v).
Predeclared primary: mean of the 4 encoders' two-way probabilities; where 28o's top-two margin < 0.2 and 29e's label is
one of the two, switch to the other label when it gets >= 0.5. Upload rule: dev strict >= current best + 15 (2363).
Run from the project root:  python analysis/notebook_builders/build_nb40.py [--force] [--out PATH]
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_nb38 as b38  # noqa: E402

lib = runpy.run_path(str(Path(__file__).with_name("build_nb39.py")), init_globals={"STAGE": "v"}, run_name="lib")
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission40.ipynb")


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


SETUP = lib["SETUP"]
SETUP = swap(SETUP, 'EXPERIMENT_TAG = "submission-39v"', 'EXPERIMENT_TAG = "submission-40"')
SETUP = swap(SETUP, 'SMOKE = os.environ.get("SUB39V_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB40_SMOKE") == "1"')
SETUP = swap(SETUP, '"submission-39v-smoke"', '"submission-40-smoke"')
SETUP += '''
ENC_VAL_LR_SCALE, ENC_VAL_EPOCHS = 0.5, 1   # 事先固定：group a 的 learning rate 的一半、1 epoch
ENC_VAL_PREFIX = "sub40smoke" if SMOKE else "sub40"
'''

ENC_VAL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 驗證器＝group a 的四個 encoder（20f 訓練好的權重）再訓練 1 epoch：只在兩個候選標籤之間做 cross-entropy。
from transformers import AutoModelForSequenceClassification
import opencc
to_simplified = opencc.OpenCC("t2s").convert
SHORT = {0: "支持", 1: "反駁", 2: "不足"}

def hint(pair, conf):
    return f"｜候選：{SHORT[pair[0]]}（{conf[0]:.0%}）或{SHORT[pair[1]]}（{conf[1]:.0%}）"

def enc_inputs(model_name, claims, contexts, pairs, confs):
    firsts = [c + hint(p, f) for c, p, f in zip(claims, pairs, confs)]
    seconds = list(contexts)
    if model_name in T2S:
        firsts, seconds = [to_simplified(x) for x in firsts], [to_simplified(x) for x in seconds]
    return (seconds, firsts) if model_name in EVIDENCE_FIRST else (firsts, seconds)

def masked_logits(logits, pairs_t):
    """只保留兩個候選標籤的 logits（其餘設為很小的值）。"""
    mask = torch.full_like(logits, -1e4)
    mask.scatter_(1, pairs_t, 0.0)
    return logits.float() + mask

def enc_train(model, tok, firsts, seconds, pairs, targets, lr, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    batches = math.ceil(len(firsts) / BATCH_SIZE)
    total = ENC_VAL_EPOCHS * math.ceil(batches / GRAD_ACCUM)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)
    order = list(range(len(firsts)))
    rng = random.Random(seed)
    for epoch in range(ENC_VAL_EPOCHS):
        model.train()
        rng.shuffle(order)
        optimizer.zero_grad()
        total_loss = 0.0
        for step, start in enumerate(range(0, len(order), BATCH_SIZE), start=1):
            ids = order[start:start + BATCH_SIZE]
            inputs = tok([firsts[i] for i in ids], [seconds[i] for i in ids], truncation=True, padding=True,
                         max_length=MAX_LENGTH, return_tensors="pt").to(device)
            pairs_t = torch.tensor([pairs[i] for i in ids], device=device)
            target = torch.tensor([targets[i] for i in ids], device=device)
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                logits = model(**inputs).logits
            loss = torch.nn.functional.cross_entropy(masked_logits(logits, pairs_t), target)
            (loss / GRAD_ACCUM).backward()
            if step % GRAD_ACCUM == 0 or step == batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad()
            total_loss += loss.item()
            if step % 1000 == 0:
                print(f"  step {step}/{batches}, average loss = {total_loss / step:.4f}", flush=True)
        print(f"  epoch {epoch + 1} 完成, average loss = {total_loss / max(step, 1):.4f}", flush=True)
    return model

@torch.no_grad()
def enc_two_way(model, tok, firsts, seconds, pairs):
    """回傳 (N, 2)：兩個候選標籤（依 pair 的順序）的機率。"""
    model.eval()
    order = sorted(range(len(firsts)), key=lambda i: len(firsts[i]) + len(seconds[i]))
    out = torch.empty(len(firsts), 2)
    for start in range(0, len(order), BATCH_SIZE * 8):
        ids = order[start:start + BATCH_SIZE * 8]
        inputs = tok([firsts[i] for i in ids], [seconds[i] for i in ids], truncation=True, padding=True,
                     max_length=MAX_LENGTH, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            logits = model(**inputs).logits.float()
        pairs_t = torch.tensor([pairs[i] for i in ids], device=device)
        out[ids] = logits.gather(1, pairs_t).softmax(1).cpu()
    return out

# 訓練資料：與 39v 相同（標準答案在 out-of-fold 前兩名之中的真實 train 題）
rows = torch.nonzero(in_top2).flatten().tolist()
def pair_of(probs_row):
    a, b = sorted(int(x) for x in probs_row.topk(2).indices)
    return (a, b), (float(probs_row[a]), float(probs_row[b]))
t_claims = [train_df.at[i, "claim"] for i in rows]
t_contexts = [oof_contexts[i] for i in rows]
t_pairs, t_confs = (list(x) for x in zip(*[pair_of(oof[i]) for i in rows]))
t_targets = [int(train_gold[i]) for i in rows]      # 標籤 id（0／1／2），loss 只看兩個候選
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(rows)), TRAIN_LIMIT)
    t_claims, t_contexts, t_pairs, t_confs, t_targets = ([column[j] for j in picked] for column in (t_claims, t_contexts, t_pairs, t_confs, t_targets))
print("驗證器訓練筆數：", len(t_targets), "｜答案不是信心較高者：",
      f"{sum(f[p.index(t)] < f[1 - p.index(t)] for p, f, t in zip(t_pairs, t_confs, t_targets)) / len(t_targets):.1%}")

# dev／test 的候選：28o 的前兩名（28o margin < 0.5、29e 的標籤在前兩名之中）；信心＝Y 組 Qwen3.5-0.8B
y35 = torch.load(glob.glob(str(PROBS_DIR / "cls_probs_sub27bY_Qwen3.5-0.8B_*.pt"))[0], map_location="cpu", weights_only=True)
P28 = {sp: rule_28o(sp) for sp in ("dev", "test")}
CTX = {"dev": dev_contexts_20c, "test": test_contexts_20c}
CLAIMS = {"dev": list(dev_df["claim"]), "test": list(test_df["claim"])}
BASE = {"dev": base29e.clone(), "test": torch.tensor([labels.index(x) if x in labels else labels.index(x.lower()) for x in test29e])}
real = {"dev": torch.ones(len(dev_df), dtype=torch.bool), "test": torch.tensor((test_df["id"] < 32000).to_numpy())}
CAND = {}
for sp in ("dev", "test"):
    top = P28[sp].topk(2, dim=1)
    mg = top.values[:, 0] - top.values[:, 1]
    cand = [i for i in range(len(mg)) if mg[i] < 0.5 and real[sp][i] and int(BASE[sp][i]) in top.indices[i].tolist()]
    if SMOKE:
        cand = cand[:32]
    pairs = [tuple(sorted(int(x) for x in top.indices[i])) for i in cand]
    confs = [(float(y35[sp][i][a]), float(y35[sp][i][b])) for i, (a, b) in zip(cand, pairs)]
    CAND[sp] = (cand, pairs, confs, mg)
    print(sp, "：驗證器判斷的題目（28o margin < 0.5、29e 的標籤在前兩名之中）", len(cand))

ENC_MEMBERS = [(m, lr) for m, lr in REF_MODELS]
member_out = {}
for model_name, base_lr in ENC_MEMBERS:
    short = model_name.split("/")[-1]
    src_dirs = sorted(glob.glob(str(CLASSIFIER_DIR / f"cls_model_sub20fA_{short}_*")))
    assert len(src_dirs) == 1, (short, src_dirs)
    fp = fingerprint(ENC_VAL_PREFIX, Path(src_dirs[0]).name, base_lr * ENC_VAL_LR_SCALE, ENC_VAL_EPOCHS, BATCH_SIZE, GRAD_ACCUM,
                     MAX_LENGTH, VAL_SEED, hint((1, 2), (0.6, 0.4)), t_claims, t_contexts, t_pairs, t_confs, t_targets,
                     {sp: (c[0], c[1], c[2]) for sp, c in CAND.items()})
    cache_path = PROBS_DIR / f"cls_probs_{ENC_VAL_PREFIX}val_{short}_{fp}.pt"
    if cache_path.exists():
        member_out[model_name] = torch.load(cache_path, map_location="cpu", weights_only=True)
        print("讀取快取：", cache_path.name)
        continue
    started = time.time()
    print(f"========== 驗證器：{model_name}（起點 {Path(src_dirs[0]).name}）==========", flush=True)
    torch.manual_seed(VAL_SEED)
    tok = AutoTokenizer.from_pretrained(src_dirs[0])
    model = AutoModelForSequenceClassification.from_pretrained(src_dirs[0], dtype=torch.float32).to(device)
    assert sum(p.numel() for p in model.parameters()) < MAX_PARAMETERS
    f1, s1 = enc_inputs(model_name, t_claims, t_contexts, t_pairs, t_confs)
    model = enc_train(model, tok, f1, s1, t_pairs, t_targets, base_lr * ENC_VAL_LR_SCALE, VAL_SEED)
    out = {}
    for sp, (cand, pairs, confs, _) in CAND.items():
        f2, s2 = enc_inputs(model_name, [CLAIMS[sp][i] for i in cand], [CTX[sp][i] for i in cand], pairs, confs)
        out[sp] = enc_two_way(model, tok, f2, s2, pairs)
    tmp_path = cache_path.with_suffix(".tmp")
    torch.save(out, tmp_path)
    os.replace(tmp_path, cache_path)
    member_out[model_name] = out
    print(f"  已儲存 {cache_path.name}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
    del model
    torch.cuda.empty_cache()

V = {}
for sp, (cand, pairs, confs, mg) in CAND.items():
    probs = torch.stack([member_out[m][sp] for m, _ in ENC_MEMBERS]).mean(0)
    V[sp] = {"margin": mg, "rows": {i: (p, pr) for i, p, pr in zip(cand, pairs, probs)}}
for m, _ in ENC_MEMBERS:   # 各 encoder 單獨：可判斷的難題（margin < 0.2）上的正確率
    cand, pairs, _, mg = CAND["dev"]
    dec = [j for j, i in enumerate(cand) if mg[i] < HARD_MARGIN and int(gold[i]) in pairs[j]]
    ok = sum(pairs[j][int(member_out[m]["dev"][j].argmax())] == int(gold[cand[j]]) for j in dec)
    print(f"  {m.split('/')[-1]:36s} margin < {HARD_MARGIN} 可判斷 {len(dec)} 題：{ok / max(len(dec), 1):.1%}")
'''

EVAL = lib["VAL_EVAL"]
start = EVAL.index("def apply(sp, max_margin, share):")
EVAL = "# Written with help from Claude (Anthropic), a generative AI assistant.\n" + EVAL[start:]

INTRO = """# CFEVER：Submission 40 — 以 encoder 當驗證器

與 39v 相同的訓練資料（39a／39b 的 out-of-fold 預測：標準答案在前兩名之中的真實 train 題），但驗證器是 group a 的四個 encoder
（20f 訓練好的權重）再訓練 1 epoch，只在兩個候選標籤之間判斷；輸入是 claim＋候選標籤與模型信心、證據。
encoder 與 LLM 組的意見差異最大，所以用它們來判斷 LLM 為主的 ensemble 拿不定的題目。

**事先固定的規則**：四個 encoder 的平均；28o 前兩名差距 < 0.2、且 29e 的標籤在前兩名之中時，另一個標籤 ≥ 0.5 就改判。
上傳門檻：dev strict ≥ 目前最佳＋15（2363）。
"""

if __name__ == "__main__":
    cells = [b38.cell("markdown", INTRO), b38.cell("code", SETUP), b38.cell("code", lib["DATA"]),
             b38.cell("code", lib["TRAINDATA"]), b38.cell("code", lib["PARTIAL"]), b38.cell("code", lib["LLM"]),
             b38.cell("code", lib["FOLDS_CELL"]), b38.cell("code", b38.LOADER), b38.cell("code", lib["VAL_DATA"]),
             b38.cell("code", ENC_VAL), b38.cell("code", EVAL)]
    if OUT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
    b38.write(cells, OUT)
