# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission43a.ipynb / 43b.ipynb: encoders of a different architecture or pretraining.

New encoder group "e", added to the encoder group a in BOTH ensembles of 29e's rule (組合甲 and 組合乙), then the same
merge rule and swap detector:
  43a: e = hfl/chinese-electra-180g-large-discriminator (335M; replaced-token-detection pretraining)
           + BAAI/bge-reranker-v2-m3 (568M; XLM-RoBERTa-large cross-encoder pretrained on query-passage relevance)
  43b: e = the two above + IDEA-CCNL/Randeng-T5-784M-MultiTask-Chinese (752M as a classifier; encoder-decoder)
  43c: e = the two above + nghuyong/ernie-3.0-xbase-zh (296M; Baidu ERNIE 3.0, entity / phrase masking and knowledge-
       graph pretraining; traditional text has 0.12% unknown tokens, so no simplified conversion)
Each new model is trained like group a's encoders (same training data, 2 epochs, batch 4 x accumulation 4, max length 512,
seed 2026, 3-way cross-entropy, 20c evidence for dev / test). The two notebooks share caches: 43a trains ELECTRA and the
reranker; 43b trains Randeng-T5 (43c: ERNIE) and waits for 43a's caches for the other two (smoke tests train everything themselves).
Fixed in advance: primary = 29e's rule with a + e in place of a in both ensembles. Bar: current_best + 15.
Run from the project root:  python analysis/notebook_builders/build_nb43{a,b}.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

VARIANT = globals().get("VARIANT", "a")
TAG = "43" + VARIANT
EXTRA = {"a": [("hfl/chinese-electra-180g-large-discriminator", 1e-5), ("BAAI/bge-reranker-v2-m3", 1e-5)],
         "b": [("IDEA-CCNL/Randeng-T5-784M-MultiTask-Chinese", 5e-5), ("hfl/chinese-electra-180g-large-discriminator", 1e-5),
               ("BAAI/bge-reranker-v2-m3", 1e-5)],
         "c": [("nghuyong/ernie-3.0-xbase-zh", 2e-5), ("hfl/chinese-electra-180g-large-discriminator", 1e-5),
               ("BAAI/bge-reranker-v2-m3", 1e-5)]}[VARIANT]
OWN = {"a": ["hfl/chinese-electra-180g-large-discriminator", "BAAI/bge-reranker-v2-m3"],
       "b": ["IDEA-CCNL/Randeng-T5-784M-MultiTask-Chinese"], "c": ["nghuyong/ernie-3.0-xbase-zh"]}[VARIANT]       # trained by this notebook (others: wait for 43a)
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(f"NLP_HW3_NTHU_115065538_submission{TAG}.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb29e.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb29e.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def code_with(marker):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hits) == 1, (marker, hits)
    return hits[0]


def edit(marker, fn):
    i = code_with(marker)
    cells[i]["source"] = fn("".join(cells[i]["source"])).splitlines(keepends=True)


def params(text):
    text = swap(text, 'EXPERIMENT_TAG = "submission-29e"', f'EXPERIMENT_TAG = "submission-{TAG}"')
    text = swap(text, 'SMOKE = os.environ.get("SUB29E_SMOKE") == "1"',
                f'EXTRA_PREFIX = "sub43E"   # 新的 encoder（e 組）：43a、43b 共用快取\n'
                f'EXTRA_MODELS = {EXTRA!r}\n'
                f'OWN_MODELS = {OWN!r}   # 本 notebook 訓練的模型；其餘等待 43a 的快取\n'
                'EXTRA_WAIT = True\n'
                f'SMOKE = os.environ.get("SUB{TAG.upper()}_SMOKE") == "1"')
    text = swap(text, '"submission-27b-smoke"', f'"submission-{TAG}-smoke"')
    text = text.replace('"sub27bsmoke', f'"sub{TAG}smoke')
    text = swap(text, f'"sub{TAG}smokeX", "sub{TAG}smokeY")', f'"sub{TAG}smokeX", "sub{TAG}smokeY")\n'
                f'    EXTRA_PREFIX, EXTRA_WAIT = "sub{TAG}smokeE", False')
    return text


edit('EXPERIMENT_TAG = "submission-29e"', params)

TRAIN_EXTRA = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# e 組：架構或預訓練方式不同的 encoder，用與 a 組相同的方式訓練（相同的訓練資料、2 epoch、batch 4×4、長度 512、seed 2026），
# 在最終證據（dev、test）上推論。權重存在 models/classifiers/、機率存成快取，已完成的不會重做。
from transformers import AutoModelForSequenceClassification
import opencc
to_simplified = opencc.OpenCC("t2s").convert
ENC_CHECKPOINT_EVERY = 2000
EXTRA_SEED = 2026

def train_pair_model(model, tok, firsts, seconds, targets, max_length, batch_size, epochs, lr, grad_accum, seed, ckpt_dir):
    """a 組 encoder 的訓練迴圈（AdamW、linear warmup 10%、梯度裁剪 1.0）；定期存 checkpoint，中斷後接續。"""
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
    model.eval()
    order = sorted(range(len(firsts)), key=lambda i: len(firsts[i]) + len(seconds[i]))
    logits = torch.empty(len(firsts), 3)
    with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            inputs = tok([firsts[i] for i in ids], [seconds[i] for i in ids], truncation=True, padding=True,
                         max_length=max_length, return_tensors="pt").to(device)
            logits[ids] = model(**inputs).logits.float().cpu()
    return logits

x_claims_e, x_contexts_e, x_targets_e = cls_claims, cls_contexts, cls_targets   # 與 a 組相同的訓練資料
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(x_claims_e)), TRAIN_LIMIT)
    x_claims_e, x_contexts_e, x_targets_e = ([column[j] for j in picked] for column in (x_claims_e, x_contexts_e, x_targets_e))
EXTRA_INPUTS = [("dev", dev_df, dev_contexts_20c), ("test", test_df, test_contexts_20c)]

extra_probs = {}
for model_name, learning_rate in EXTRA_MODELS:
    short_name = model_name.split("/")[-1]
    train_fp = fingerprint(EXTRA_PREFIX, model_name, learning_rate, EPOCHS, BATCH_SIZE, GRAD_ACCUM, MAX_LENGTH, EXTRA_SEED,
                           x_claims_e, x_contexts_e, x_targets_e)
    model_dir = CLASSIFIER_DIR / f"cls_model_{EXTRA_PREFIX}_{short_name}_{train_fp}"
    ckpt_dir = CLASSIFIER_DIR / f"cls_ckpt_{EXTRA_PREFIX}_{short_name}_{train_fp}"
    cache_path = PROBS_DIR / f"cls_probs_{EXTRA_PREFIX}_{short_name}_{fingerprint(train_fp, inference_fingerprint_20c)}.pt"
    if model_name not in OWN_MODELS and EXTRA_WAIT:
        while not cache_path.exists():   # 由 43a 訓練（另一張 GPU）
            time.sleep(120)
        time.sleep(10)
    if cache_path.exists():
        extra_probs[model_name] = torch.load(cache_path, map_location="cpu", weights_only=True)
        print("讀取快取：", cache_path.name)
        continue
    started = time.time()
    print(f"========== 訓練 e 組 {model_name}（lr {learning_rate}）==========", flush=True)
    torch.manual_seed(EXTRA_SEED)
    tok = AutoTokenizer.from_pretrained(model_name)
    member = AutoModelForSequenceClassification.from_pretrained(
        model_name, dtype=torch.float32, num_labels=3, id2label=dict(enumerate(labels)),
        label2id={label: index for index, label in enumerate(labels)}, ignore_mismatched_sizes=True).to(device)
    parameters = sum(p.numel() for p in member.parameters())
    assert parameters < MAX_PARAMETERS, (model_name, parameters)
    print(f"  參數量：{parameters:,}", flush=True)
    if member.config.is_encoder_decoder:   # Randeng-T5：encoder＋decoder 的 activation 放不進 24 GB；重算 activation（梯度相同，較慢）
        member.config.use_cache = False
        member.gradient_checkpointing_enable()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    member = train_pair_model(member, tok, list(x_claims_e), list(x_contexts_e), x_targets_e,
                              MAX_LENGTH, BATCH_SIZE, EPOCHS, learning_rate, GRAD_ACCUM, EXTRA_SEED, ckpt_dir)
    member.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    probs = {split: pair_logits(member, tok, list(data["claim"]), list(ctx), MAX_LENGTH, BATCH_SIZE * 8).softmax(dim=1)
             for split, data, ctx in EXTRA_INPUTS}
    temporary = cache_path.with_suffix(".tmp")
    torch.save(probs, temporary)
    os.replace(temporary, cache_path)
    extra_probs[model_name] = probs
    print(f"  已儲存 {cache_path.name}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
    del member
    if device.type == "cuda":
        torch.cuda.empty_cache()
for model_name, probs in extra_probs.items():
    print(f"e 組 {model_name:48s} dev Accuracy {(probs['dev'].argmax(1) == gold_ids).float().mean().item():.4f}")
'''
i = code_with('group_probs = {"A": reconstructed("sub15", "sub16b")')
cells.insert(i, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": TRAIN_EXTRA.strip("\n").splitlines(keepends=True)})


def add_group(text):
    old = '''        group_probs["a"][model_name] = load_probs(files[0])
'''
    return swap(text, old, old + 'group_probs["e"] = extra_probs   # 本次：e 組\n')


edit('group_probs = {"A": reconstructed("sub15", "sub16b")', add_group)


def evaluate(text):
    text = swap(text, 'PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"',
                'SUB29E = "submission 29e（28o＋逐組替換偵測）"\n'
                'SUB24E3, SUB27B3, SUB28O3 = f"24e＋e（{ENCODER}e＋L＋M＋{V}＋P＋W）", f"27b＋e（{ENCODER}e＋L＋M＋X＋Y）", "28o＋e"\n'
                f'PRIMARY = "submission {TAG}（本次，29e 的規則、兩個組合的 encoder 都加上 e 組）"')
    text = swap(text, 'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", PRIMARY: "SWAPB"}',
                'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", SUB29E: "SWAP29E",\n'
                '        SUB24E3: ENCODER + "eLM" + V + "PW", SUB27B3: ENCODER + "eLMXY", SUB28O3: "OVR3", PRIMARY: "SWAPB",\n'
                '        "a 單獨": ENCODER, "e 單獨": "e", "a＋e": ENCODER + "e"}')
    text = swap(text, '''def group_mean(groups, split):
    if groups != "OVR":
        return _plain_group_mean(groups, split)
    p24 = _plain_group_mean(ENCODER + "LM" + V + "PW", split).clone()
    p27b = _plain_group_mean(ENCODER + "LMXY", split)''', '''def group_mean(groups, split):
    if groups not in ("OVR", "OVR3"):
        return _plain_group_mean(groups, split)
    extra = "" if groups == "OVR" else "e"
    p24 = _plain_group_mean(ENCODER + extra + "LM" + V + "PW", split).clone()
    p27b = _plain_group_mean(ENCODER + extra + "LMXY", split)''')
    text = swap(text, 'def group_mean_swapb(split):\n    p = group_mean("OVR", split).clone()',
                'def group_mean_swapb(split, base="OVR3"):\n    p = group_mean(base, split).clone()')
    text = swap(text, '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n',
                '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n'
                '    if groups == "SWAP29E":\n        return group_mean_swapb(split, "OVR")\n')
    text = swap(text, 'for g in ("W", "K", "X", "Y"):', 'for g in ("e",):')
    text = swap(text, "    for name in (SUB24E, SUB27, SUB27B, PRIMARY):",
                '    assert metrics[SUB29E]["strict_hits"] == 2350, "無法重現 29e 的 2350"\n'
                "    for name in (SUB24E, SUB28O, SUB29E, SUB24E3, SUB27B3, SUB28O3, PRIMARY):")
    return text


edit('PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"', evaluate)

i = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and 'output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"' in "".join(c["source"]))
cells.insert(i + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
if not SMOKE:
    ref29e = pd.read_csv(OUTPUT_DIR / "past_submissions/submission-29e/submission-29e.csv")
    assert to_labels(group_mean(arms[SUB29E], "test")) == ref29e["predicted_label"].tolist(), "無法重現 submission-29e.csv"
    print("29e 的 test 標籤重現 submission-29e.csv。")
    changed = (submission["predicted_label"] != ref29e["predicted_label"]).to_numpy()
    print("本次與 29e 不同的 test 標籤：真實題", int(changed[~synthetic].sum()), "、樣板題", int(changed[synthetic].sum()))
    print(pd.crosstab(ref29e["predicted_label"][changed], submission["predicted_label"][changed]))
'''.strip("\n").splitlines(keepends=True)})

NAMES = "、".join(m.split("/")[-1] for m, _ in EXTRA)
cells[0]["source"] = f"""# CFEVER：Submission {TAG} — 架構或預訓練方式不同的 encoder（e 組：{NAMES}）

本次：新增 e 組（{NAMES}），用與 a 組相同的方式訓練，加入 29e 的兩個組合（24e、27b）的 encoder 中，再套用相同的合併規則與替換偵測。
ELECTRA 的預訓練是「找出被換掉的字」，正好對應剩下的錯誤（只差一個詞）；bge-reranker-v2-m3 已在 query–passage 配對上訓練；
Randeng-T5 是 encoder-decoder（只在 43b）；ERNIE 3.0 以實體與片語遮罩和知識圖譜預訓練（只在 43c）。

**事先固定**：主要結果＝29e 的規則，兩個組合的 encoder 都改成 a＋e。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""".splitlines(keepends=True)
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"])
text = text.replace(text.split("\n", 1)[0], f"# Report — Submission {TAG}", 1)
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
