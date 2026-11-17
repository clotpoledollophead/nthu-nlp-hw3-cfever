# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 39: a trained validator that learns where the ensemble goes wrong.

Three notebooks (one builder; wrappers build_nb39a.py / build_nb39b.py / build_nb39v.py set STAGE):
  39a, 39b (one GPU each): out-of-fold predictions on train. Train is split into 4 folds; claim groups (id block of 20,
      or identical claim text) stay in one fold. For each fold k, Y's recipe (W recipe =
      H + OCNLI warm-up, N data without REFUTES-derived synthetic NEI, seed 2034) is retrained on the other three folds
      with Qwen3.5-0.8B and predicts the held-out fold (retrieved top-5 evidence, no gold injection) and dev.
      39a trains folds 0, 1; 39b trains folds 2, 3.
  39v: the validator. Qwen3.5-0.8B + LoRA, trained on the real train claims whose gold label is among the out-of-fold
      top two: it sees the claim, the evidence and the two candidate labels (fixed label order) with the fold model's
      confidence, and answers A or B (the gold one). On dev / test the options are 28o's top two (the probabilities
      behind 29e) and the confidences are Y's Qwen3.5-0.8B probabilities (same recipe, all of train).
Predeclared primary: on claims where 28o's top-two margin < 0.2 and 29e's label is one of the two, switch to the other
label when the validator gives it >= 0.5. Gates: beat 29e on the decidable hard dev claims, and dev strict >= 2363.
Run from the project root:  python analysis/notebook_builders/build_nb39{a,b,v}.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_nb38 as b38  # noqa: E402

STAGE = globals().get("STAGE", "a")       # "a" = folds 0, 1; "b" = folds 2, 3; "v" = validator + evaluation
NAME = "39" + STAGE
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(f"NLP_HW3_NTHU_115065538_submission{NAME}.ipynb")

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb37e.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb37e.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    base = json.loads(path.read_text(encoding="utf-8"))["cells"]


def src(marker):
    hits = [c for c in base if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hits) == 1, (marker, len(hits))
    return "".join(hits[0]["source"])


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


SETUP = src('EXPERIMENT_TAG = "submission-37e"')
SETUP = swap(SETUP, 'EXPERIMENT_TAG = "submission-37e"', f'EXPERIMENT_TAG = "submission-{NAME}"')
SETUP = swap(SETUP, 'SMOKE = os.environ.get("SUB37E_SMOKE") == "1"', f'SMOKE = os.environ.get("SUB{NAME.upper()}_SMOKE") == "1"')
SETUP = swap(SETUP, '"submission-37e-smoke"', f'"submission-{NAME}-smoke"')
SETUP += f'''
# 39：交叉擬合與驗證器的設定
FOLDS, FOLD_SEED, BLOCK = 4, 2039, 20
FOLD_MODEL = ("Qwen/Qwen3.5-0.8B", 2e-4)      # Y 組中較強的成員
FOLD_PREFIX = "sub{NAME}smokeF" if SMOKE else "sub39F"
VAL_PREFIX = "sub39vsmokeV" if SMOKE else "sub39V"
VAL_SEED, VAL_EPOCHS = 2039, 1
HARD_MARGIN, SHARE = 0.2, 0.5                 # 事先固定
'''
DATA = src("def read_jsonl(path):")
TRAINDATA = src('labels = ["supports", "refutes", "NOT ENOUGH INFO"]')
PARTIAL = src("partial_state = {")
# the N-group build at the end of the partial cell is not needed here
PARTIAL = PARTIAL[:PARTIAL.index('print("N 組（加入部分證據 → NEI）：")')]
OCNLI = src("def load_ocnli(split):")
LLM = src('PROMPT_PREFIX = "<|im_start|>user\\n請根據證據判斷敘述。')
LLM = LLM[:LLM.index("gold_ids = torch.tensor(")]

FOLDS_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 把 train 分成 4 份；同一 id 區塊（20 個連續 id）或相同 claim 文字的 claim 放在同一份，
# 讓每一份的模型都沒看過與被預測的 claim 幾乎相同的題目。
train_df = train_df.reset_index(drop=True)
parent = list(range(len(train_df)))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    parent[find(a)] = find(b)
first_of = {}
for i, row in enumerate(train_df.itertuples()):
    keys = [("block", row.id // BLOCK), ("text", row.claim)]   # 共用證據句會把幾乎全部串在一起，所以不用
    for key in keys:
        if key in first_of:
            union(i, first_of[key])
        else:
            first_of[key] = i
roots = sorted({find(i) for i in range(len(train_df))})
random.Random(FOLD_SEED).shuffle(roots)
sizes, fold_of_root = [0] * FOLDS, {}
members_of = collections.defaultdict(list)
for i in range(len(train_df)):
    members_of[find(i)].append(i)
for r in sorted(roots, key=lambda r: -len(members_of[r])):   # 由大到小放進目前最小的一份
    k = min(range(FOLDS), key=lambda f: sizes[f])
    fold_of_root[r] = k
    sizes[k] += len(members_of[r])
fold = np.array([fold_of_root[find(i)] for i in range(len(train_df))])
print("claim 群組數：", len(roots), "｜最大群組：", max(len(v) for v in members_of.values()), "｜各份筆數：", np.bincount(fold).tolist())

def make_xy(data, ranked_list):
    """X／Y 組的資料（第 9 格的作法）：N 組資料去掉由 refutes claim 產生的合成 NEI。"""
    data = data.reset_index(drop=True)
    claims, contexts, targets = build_training(data, ranked_list, partial_nei=True)
    originals = [row.claim for row in data.itertuples() if row.label.upper() == "NOT ENOUGH INFO" or find_gold_group(row) is not None]
    assert claims[:len(originals)] == originals
    source = collections.defaultdict(set)
    for row in data.itertuples():
        source[row.claim].add(row.label.upper())
    nei = label_to_id["NOT ENOUGH INFO"]
    drop = {j for j in range(len(originals), len(claims)) if targets[j] == nei and "REFUTES" in source[claims[j]]}
    kept = [j for j in range(len(claims)) if j not in drop]
    return [claims[j] for j in kept], [contexts[j] for j in kept], [targets[j] for j in kept]

# 被預測的那一份用「檢索到的前 5 句」（不放入標準證據），與 dev／test 的情況相同。
oof_contexts = [build_context(r[:EVIDENCE_TOP_K]) for r in train_ranked]
'''

TRAIN_FOLDS = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
def fold_cache(k):
    files = sorted(glob.glob(str(PROBS_DIR / f"cls_probs_{FOLD_PREFIX}{k}_*.pt")))
    return files[0] if files else None

def train_fold(k):
    model_name, learning_rate = FOLD_MODEL
    short_name = model_name.split("/")[-1]
    keep = np.flatnonzero(fold != k)
    held = np.flatnonzero(fold == k)
    claims, contexts, targets = make_xy(train_df.iloc[keep], [train_ranked[i] for i in keep])
    if TRAIN_LIMIT:
        picked = random.Random(SEED).sample(range(len(claims)), TRAIN_LIMIT)
        claims, contexts, targets = ([column[j] for j in picked] for column in (claims, contexts, targets))
        held = held[:32]
    print(f"========== 第 {k} 份：訓練 {len(claims)} 筆", {labels[t]: v for t, v in sorted(collections.Counter(targets).items())},
          f"｜預測 {len(held)} 題 ==========", flush=True)
    train_fp = fingerprint(FOLD_PREFIX, k, *RECIPE_FP["HN"], model_name, learning_rate, LLM_EPOCHS, LLM_BATCH_SIZE, LLM_GRAD_ACCUM,
                           "lora", LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS, MAX_CONTEXT_TOKENS, MAX_CLAIM_TOKENS,
                           PROMPT_PREFIX, PROMPT_MIDDLE, PROMPT_SUFFIX, SEED, P_SEED, claims, contexts, targets)
    cache_path = PROBS_DIR / f"cls_probs_{FOLD_PREFIX}{k}_{short_name}_{train_fp}.pt"
    if cache_path.exists():
        print("讀取快取：", cache_path.name)
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    started = time.time()
    torch.manual_seed(P_SEED)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
    assert sum(p.numel() for p in model.parameters()) < MAX_PARAMETERS
    letter_ids = [tok.encode(letter, add_special_tokens=False)[0] for letter in "ABC"]
    model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False).to(device)
    with torch.no_grad():
        model.cls_head.weight.copy_(model.lm_head.weight[letter_ids])
    adapter_dir = CLASSIFIER_DIR / f"{FOLD_PREFIX}{k}_{short_name}_lora_{train_fp}"
    ckpt_dir = CLASSIFIER_DIR / f"{FOLD_PREFIX}{k}_{short_name}_ckpt_{train_fp}"
    trained = (adapter_dir / "adapter_config.json").exists()
    if trained:
        model = PeftModel.from_pretrained(model, adapter_dir)
    else:
        model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                                 target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM",
                                                 modules_to_save=["cls_head"], exclude_modules=["cls_head"]))
    answer_ids = torch.tensor(letter_ids, device=device)
    if not trained:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if not (ckpt_dir / "trainer_state.pt").exists():
            model = train_llm(model, tok, encode_prompts(tok, ocnli["train"][1], ocnli["train"][0]), ocnli["train"][2],
                              answer_ids, learning_rate, P_SEED, None, epochs=WARMUP_EPOCHS)
        model = train_llm(model, tok, encode_prompts(tok, claims, contexts), targets, answer_ids, learning_rate, P_SEED, ckpt_dir)
        model.save_pretrained(adapter_dir)
    dev_n = 64 if SMOKE else len(dev_df)
    out = {"oof_idx": torch.tensor(held),
           "oof": predict_llm(model, tok, encode_prompts(tok, [train_df.at[i, "claim"] for i in held], [oof_contexts[i] for i in held]), answer_ids),
           "dev": predict_llm(model, tok, encode_prompts(tok, list(dev_df["claim"][:dev_n]), dev_contexts_20c[:dev_n]), answer_ids)}
    tmp_path = cache_path.with_suffix(".tmp")
    torch.save(out, tmp_path)
    os.replace(tmp_path, cache_path)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"  已儲存 {cache_path.name}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
    del model
    torch.cuda.empty_cache()
    return out

MY_FOLDS = __MY_FOLDS__
gold_dev = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
for k in (MY_FOLDS[:1] if SMOKE else MY_FOLDS):
    res = train_fold(k)
    oof_gold = torch.tensor([label_to_id[train_df.at[int(i), "label"].upper()] for i in res["oof_idx"]])
    print(f"第 {k} 份：held-out train Accuracy {(res['oof'].argmax(1) == oof_gold).float().mean():.4f}"
          f"｜dev Accuracy {(res['dev'].argmax(1) == gold_dev[:len(res['dev'])]).float().mean():.4f}（Y 的 Qwen3.5-0.8B：0.7870）")
'''

VAL_DATA = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 讀取 4 份的 out-of-fold 預測（39a、39b 在另一張 GPU 上訓練：完整執行時等待全部完成）。
def fold_files():
    return {k: sorted(glob.glob(str(PROBS_DIR / f"cls_probs_sub39F{k}_*.pt"))) for k in range(FOLDS)}
if not SMOKE:
    while not all(fold_files().values()):
        time.sleep(120)
    time.sleep(30)
files = {k: v[0] for k, v in fold_files().items() if v}
assert files, "沒有任何一份的快取"
oof = torch.full((len(train_df), 3), float("nan"))
fold_dev = []
for k, f in files.items():
    res = torch.load(f, map_location="cpu", weights_only=True)
    oof[res["oof_idx"]] = res["oof"].float()
    fold_dev.append(res["dev"].float())
have = ~torch.isnan(oof[:, 0])
train_gold = torch.tensor([label_to_id[x.upper()] for x in train_df["label"]])
print("out-of-fold 預測：", int(have.sum()), "／", len(train_df), "題（份：", sorted(files), "）")
print(f"  out-of-fold Accuracy {(oof[have].argmax(1) == train_gold[have]).float().mean():.4f}"
      f"｜4 份模型在 dev 的平均機率 Accuracy {(torch.stack(fold_dev).mean(0).argmax(1) == gold).float().mean():.4f}")
top2 = oof.nan_to_num(0).topk(2, dim=1)
margin = top2.values[:, 0] - top2.values[:, 1]
in_top2 = (top2.indices == train_gold[:, None]).any(1) & have
print(f"  標準答案在前兩名之中：{int(in_top2.sum())}（{in_top2.float().sum() / have.sum():.1%}）｜其中 margin < {HARD_MARGIN}：{int((in_top2 & (margin < HARD_MARGIN)).sum())}"
      f"，第一名正確 {((top2.indices[:, 0] == train_gold) & in_top2 & (margin < HARD_MARGIN)).float().sum() / (in_top2 & (margin < HARD_MARGIN)).float().sum():.1%}")
print("  前兩名的組合（標準答案在其中的題目）：", collections.Counter(tuple(sorted(labels[int(x)] for x in top2.indices[i])) for i in torch.nonzero(in_top2).flatten().tolist()))
'''

VAL_TRAIN = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
DESC = {0: "證據支持敘述", 1: "證據反駁敘述：證據中有內容與敘述矛盾", 2: "證據不足以判斷：證據沒有提到敘述的某些內容，但也沒有矛盾"}
V_PREFIX = "<|im_start|>user\n請根據證據判斷敘述。\n證據："
def v_suffix(pair, conf):
    return ("\n分類模型認為只有兩個可能：\n"
            f"A {DESC[pair[0]]}（模型信心 {conf[0]:.0%}）\nB {DESC[pair[1]]}（模型信心 {conf[1]:.0%}）\n"
            "分類模型在這類題目常出錯。請自己比對證據，判斷哪一個正確，只回答一個字母。<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")

def v_encode(tok, claims, contexts, pairs, confs):
    ids = lambda text: tok.encode(text, add_special_tokens=False)
    prefix, middle = ids(V_PREFIX), ids(PROMPT_MIDDLE)
    context_ids = tok(list(contexts), add_special_tokens=False, truncation=True, max_length=MAX_CONTEXT_TOKENS)["input_ids"]
    claim_ids = tok(list(claims), add_special_tokens=False, truncation=True, max_length=MAX_CLAIM_TOKENS)["input_ids"]
    return [prefix + c + middle + q + ids(v_suffix(p, f)) for c, q, p, f in zip(context_ids, claim_ids, pairs, confs)]

def pair_of(probs_row):
    a, b = sorted(int(x) for x in probs_row.topk(2).indices)
    return (a, b), (float(probs_row[a]), float(probs_row[b]))

rows = torch.nonzero(in_top2).flatten().tolist()
v_claims = [train_df.at[i, "claim"] for i in rows]
v_contexts = [oof_contexts[i] for i in rows]
v_pairs, v_confs = zip(*[pair_of(oof[i]) for i in rows])
v_targets = [v_pairs[j].index(int(train_gold[i])) for j, i in enumerate(rows)]
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(rows)), TRAIN_LIMIT)
    v_claims, v_contexts, v_pairs, v_confs, v_targets = ([column[j] for j in picked] for column in (v_claims, v_contexts, v_pairs, v_confs, v_targets))
print("驗證器訓練筆數：", len(v_targets), "｜答案是 A／B：", collections.Counter("AB"[t] for t in v_targets),
      "｜答案不是信心較高者：", f"{sum(f[t] < f[1 - t] for f, t in zip(v_confs, v_targets)) / len(v_targets):.1%}")

model_name, learning_rate = FOLD_MODEL
short_name = model_name.split("/")[-1]
v_tok = AutoTokenizer.from_pretrained(model_name)
if v_tok.pad_token_id is None:
    v_tok.pad_token = v_tok.eos_token
example = V_PREFIX + "範例證據" + PROMPT_MIDDLE + "範例敘述" + v_suffix((1, 2), (0.6, 0.4))
assert v_tok.apply_chat_template([{"role": "user", "content": example[len("<|im_start|>user\n"):example.index("<|im_end|>")]}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=False) == example, "prompt 與對話模板不同"
v_fp = fingerprint(VAL_PREFIX, model_name, learning_rate, VAL_EPOCHS, LLM_BATCH_SIZE, LLM_GRAD_ACCUM, "lora", LORA_RANK, LORA_ALPHA,
                   LORA_DROPOUT, LORA_TARGETS, V_PREFIX, v_suffix((1, 2), (0.6, 0.4)), VAL_SEED, v_claims, v_contexts, v_pairs, v_confs, v_targets)
v_adapter = CLASSIFIER_DIR / f"{VAL_PREFIX}_{short_name}_lora_{v_fp}"
v_ckpt = CLASSIFIER_DIR / f"{VAL_PREFIX}_{short_name}_ckpt_{v_fp}"
torch.manual_seed(VAL_SEED)
v_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
assert sum(p.numel() for p in v_model.parameters()) < MAX_PARAMETERS
v_answer = torch.tensor([v_tok.encode(x, add_special_tokens=False)[0] for x in "AB"], device=device)
if (v_adapter / "adapter_config.json").exists():
    v_model = PeftModel.from_pretrained(v_model, v_adapter)
    print("載入已訓練完成的驗證器：", v_adapter.name)
else:
    v_model = get_peft_model(v_model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                                 target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
    v_ckpt.mkdir(parents=True, exist_ok=True)
    started = time.time()
    v_model = train_llm(v_model, v_tok, v_encode(v_tok, v_claims, v_contexts, v_pairs, v_confs), v_targets, v_answer,
                        learning_rate, VAL_SEED, v_ckpt, epochs=VAL_EPOCHS)
    v_model.save_pretrained(v_adapter)
    shutil.rmtree(v_ckpt, ignore_errors=True)
    print(f"驗證器訓練完成：{(time.time() - started) / 60:.1f} 分鐘", flush=True)

def v_predict(encoded):
    v_model.eval()
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    out = torch.empty(len(encoded), 2)
    with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        for start in range(0, len(order), LLM_INFER_BATCH):
            ids = order[start:start + LLM_INFER_BATCH]
            input_ids, attention = collate([encoded[i] for i in ids], v_tok.pad_token_id)
            out[ids] = answer_logits(v_model, input_ids, attention, v_answer).float().cpu()
    return out.softmax(1)
'''

VAL_EVAL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# dev／test：選項＝28o 的前兩名；信心＝Y 組 Qwen3.5-0.8B（同樣的訓練方式、用全部 train）的機率。
y35 = torch.load(glob.glob(str(PROBS_DIR / "cls_probs_sub27bY_Qwen3.5-0.8B_*.pt"))[0], map_location="cpu", weights_only=True)
P28 = {sp: rule_28o(sp) for sp in ("dev", "test")}
CTX = {"dev": dev_contexts_20c, "test": test_contexts_20c}
CLAIMS = {"dev": list(dev_df["claim"]), "test": list(test_df["claim"])}
BASE = {"dev": base29e.clone(), "test": torch.tensor([labels.index(x) if x in labels else labels.index(x.lower()) for x in test29e])}
real = {"dev": torch.ones(len(dev_df), dtype=torch.bool), "test": torch.tensor((test_df["id"] < 32000).to_numpy())}
V = {}
for sp in ("dev", "test"):
    top = P28[sp].topk(2, dim=1)
    mg = top.values[:, 0] - top.values[:, 1]
    cand = [i for i in range(len(mg)) if mg[i] < 0.5 and real[sp][i] and int(BASE[sp][i]) in top.indices[i].tolist()]
    if SMOKE:
        cand = cand[:32]
    pairs = [tuple(sorted(int(x) for x in top.indices[i])) for i in cand]
    confs = [(float(y35[sp][i][a]), float(y35[sp][i][b])) for i, (a, b) in zip(cand, pairs)]
    probs = v_predict(v_encode(v_tok, [CLAIMS[sp][i] for i in cand], [CTX[sp][i] for i in cand], pairs, confs))
    V[sp] = {"margin": mg, "rows": {i: (p, pr) for i, p, pr in zip(cand, pairs, probs)}}
    print(sp, "：驗證器判斷的題目（28o margin < 0.5、29e 的標籤在前兩名之中）", len(cand))

def apply(sp, max_margin, share):
    pred = BASE[sp].clone()
    for i, (pair, pr) in V[sp]["rows"].items():
        if V[sp]["margin"][i] >= max_margin:
            continue
        cur = int(pred[i])
        other = pair[1] if cur == pair[0] else pair[0]
        if float(pr[pair.index(other)]) >= share:
            pred[i] = other
    return pred

base = BASE["dev"]
for mx in (0.1, HARD_MARGIN, 0.3, 0.5):
    dec = [i for i, (pair, _) in V["dev"]["rows"].items() if V["dev"]["margin"][i] < mx and int(gold[i]) in pair]
    if not dec:
        continue
    vpick = lambda i: V["dev"]["rows"][i][0][int(V["dev"]["rows"][i][1].argmax())]
    rn = [i for i in dec if set(V["dev"]["rows"][i][0]) == {1, 2}]
    acc = lambda idx, f: sum(f(i) == int(gold[i]) for i in idx) / max(len(idx), 1)
    print(f"margin < {mx}：可判斷 {len(dec)} 題｜驗證器 {acc(dec, vpick):.1%}｜29e {acc(dec, lambda i: int(base[i])):.1%}"
          f"｜其中 refutes／NEI {len(rn)} 題：驗證器 {acc(rn, vpick):.1%}｜29e {acc(rn, lambda i: int(base[i])):.1%}")

diag = {"29e": {"strict_hits": strict(base)}}
PRIMARY = f"primary: margin < {HARD_MARGIN}, switch at >= {SHARE}"
arms = [(PRIMARY, HARD_MARGIN, SHARE)] + [(f"margin < {m}, >= {s}", m, s) for m, s in
                                          ((0.1, 0.5), (0.3, 0.5), (0.5, 0.5), (0.2, 0.6), (0.2, 0.7), (0.5, 0.7))]
for name, mx, share in arms:
    pred = apply("dev", mx, share)
    fixed = int(((pred == gold) & found & ~((base == gold) & found)).sum())
    broken = int(((base == gold) & found & ~((pred == gold) & found)).sum())
    diag[name] = {"strict_hits": strict(pred), "changed": int((pred != base).sum()), "fixed": fixed, "broken": broken}
    print(f"  {name:32s} dev strict {strict(pred)}（29e 2350）｜改判 {int((pred != base).sum())}，修正 {fixed}，弄錯 {broken}")

best = json.loads((OUTPUT_DIR / "current_best.json").read_text(encoding="utf-8"))
bar = best["dev_strict"] + best["margin"]
primary = diag[PRIMARY]["strict_hits"]
upload = primary >= bar and not SMOKE
print(f"目前最佳：{best['submission']}（dev strict {best['dev_strict']}）→ 門檻 {bar}；本次 {primary}：", "達標" if upload else "未達標")

tpred = apply("test", HARD_MARGIN, SHARE)
ev29 = {int(row["id"]): row["predicted_evidence"] for row in sub29e}
out_rows = []
for n, row in enumerate(test):
    lab = labels[int(tpred[n])]
    evid = ev29[row["id"]] if lab == test29e[n] else json.dumps([] if lab == "NOT ENOUGH INFO" else [list(e) for e in EV["test"][n][:5]], ensure_ascii=False)
    out_rows.append((row["id"], lab, evid))
changed = sum(lab != test29e[n] for n, (_, lab, _) in enumerate(out_rows))
print("test 與 29e 不同的標籤：", changed, collections.Counter((test29e[n], lab) for n, (_, lab, _) in enumerate(out_rows) if lab != test29e[n]))
with (OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "predicted_label", "predicted_evidence"])
    w.writerows(out_rows)
diag["upload"] = upload
diag["test_labels_changed_vs_29e"] = changed
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(diag, ensure_ascii=False, indent=1), encoding="utf-8")
print("已寫出", OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv")
'''

INTRO = {"a": "# CFEVER：Submission 39a — 交叉擬合（第 0、1 份）\n\nY 組的訓練方式（Qwen3.5-0.8B）在 train 的 3／4 上訓練，預測剩下的 1／4 與 dev。結果給 39v 的驗證器使用。",
         "b": "# CFEVER：Submission 39b — 交叉擬合（第 2、3 份）\n\nY 組的訓練方式（Qwen3.5-0.8B）在 train 的 3／4 上訓練，預測剩下的 1／4 與 dev。結果給 39v 的驗證器使用。",
         "v": ("# CFEVER：Submission 39v — 學習 ensemble 錯在哪裡的驗證器\n\n"
               "用 39a／39b 的 out-of-fold 預測：train 的每一題都由沒看過它的模型預測，因此有約 5,000 題真實的模型錯誤。"
               "驗證器（Qwen3.5-0.8B＋LoRA）看 claim、證據、前兩名標籤與模型信心，選出正確的一個。\n\n"
               "**事先固定的規則**：28o 前兩名差距 < 0.2、且 29e 的標籤在前兩名之中時，驗證器給另一個標籤 ≥ 0.5 就改判。"
               "上傳門檻：dev strict ≥ 目前最佳＋15（2363）。")}[STAGE]

if __name__ == "__main__":
    cells = [b38.cell("markdown", INTRO), b38.cell("code", SETUP), b38.cell("code", DATA), b38.cell("code", TRAINDATA),
             b38.cell("code", PARTIAL), b38.cell("code", LLM)]
    if STAGE in ("a", "b"):
        cells += [b38.cell("code", OCNLI), b38.cell("code", FOLDS_CELL),
                  b38.cell("code", TRAIN_FOLDS.replace("__MY_FOLDS__", "[0, 1]" if STAGE == "a" else "[2, 3]"))]
    else:
        cells += [b38.cell("code", FOLDS_CELL), b38.cell("code", b38.LOADER), b38.cell("code", VAL_DATA),
                  b38.cell("code", VAL_TRAIN), b38.cell("code", VAL_EVAL)]
    if OUT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
    b38.write(cells, OUT)
