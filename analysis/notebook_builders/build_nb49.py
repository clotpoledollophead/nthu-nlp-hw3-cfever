# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission49.ipynb: group a's four encoders retrained with an OCNLI warm-up
on entailment / contradiction only (24e's lesson applied to the encoders; 18b's encoder warm-up kept neutral).

New group "n" = the four encoders of group a (20f: same models, learning rates, inputs, training data, seed 2026, 2 epochs),
each first trained 1 epoch on OCNLI entailment / contradiction (the same 33,255 pairs as W's warm-up, same learning rate),
then on CFEVER as before. Final weights are not saved (disk); the probabilities are cached.
Fixed in advance: primary = 29e's rule with n in place of a in both ensembles (24e side and 27b side). Bar: current_best + 15.
Run from the project root:  python analysis/notebook_builders/build_nb49.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

VARIANT = globals().get("VARIANT", "")    # "" = 49 (warm-up, seed 2026); "b" = 49b (warm-up, seed 2027); "c" = 49c (no warm-up, seed 2027: control)
TAG = "49" + VARIANT
SEED_NEW = {"": 2026, "b": 2027, "c": 2027, "d": 2026, "e": 2026, "f": 2026, "g": 2026, "s": 2026, "a": 2026}[VARIANT]
# 49s：CFEVER 最後一個 epoch 每 1000 batch 取一次權重快照（加上最後的權重），平均後預測（SWA；Izmailov et al., 2018）
# 49a：CFEVER 訓練加上 FGM 對抗訓練（word embedding 上的擾動，epsilon 1.0；Miyato et al., 2017）；warm-up 不變
SWA_ON = VARIANT == "s"
FGM_EPS = 1.0 if VARIANT == "a" else 0.0
WARM_EPOCHS_NEW = 2 if VARIANT in ("e", "f", "g") else 1   # 49e／49f／49g：warm-up 2 epoch
# 49d／49f：再加 70,000 筆 CMNLI（不含 neutral）；49g：warm-up 總量為 49f 的 1.5 倍（(33,255＋70,000)×1.5 − 33,255 ＝ 121,628 筆 CMNLI）
CMNLI_MAX = {"d": 70000, "f": 70000, "g": round((33255 + 70000) * 1.5) - 33255}.get(VARIANT, 0)
WARM = VARIANT != "c"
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
                f'NEW_PREFIX = "sub{TAG}n"   # 本次：a 組 encoder（{"OCNLI warm-up（不含 neutral）後再訓練" if WARM else "對照組：不 warm-up"}，seed {SEED_NEW}）\n'
                f'SMOKE = os.environ.get("SUB{TAG.upper()}_SMOKE") == "1"')
    text = swap(text, '"submission-27b-smoke"', f'"submission-{TAG}-smoke"')
    text = text.replace('"sub27bsmoke', f'"sub{TAG}smoke')
    text = swap(text, f'"sub{TAG}smokeX", "sub{TAG}smokeY")', f'"sub{TAG}smokeX", "sub{TAG}smokeY")\n'
                f'    NEW_PREFIX = "sub{TAG}smoken"')
    return text


edit('EXPERIMENT_TAG = "submission-29e"', params)

TRAIN_NEW = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# n 組：a 組的四個 encoder（20f 的模型、learning rate、輸入方式、訓練資料、seed 2026、2 epoch），
# 每個先在 OCNLI 的 entailment／contradiction（與 W 的 warm-up 相同的 33,255 筆）上訓練 1 epoch（相同 learning rate），再訓練 CFEVER。
# 18b 的 encoder warm-up 含 neutral（+3，在雜訊內）；LLM 去掉 neutral 後（24e）才有效。最終權重不存（磁碟空間），機率存成快取。
from transformers import AutoModelForSequenceClassification
to_simplified = opencc.OpenCC("t2s").convert
ENC_CHECKPOINT_EVERY = 2000
NEW_SEED = __SEED__   # 49：與 20f 的 a 組相同（2026）；49b／49c：2027
NEW_WARM = __WARM__   # 49c（對照組）：不 warm-up
NEW_WARM_EPOCHS = __WEPOCHS__   # 49e：2；其他：1（＝WARMUP_EPOCHS）
CMNLI_MAX = __CMNLI__   # 49d：OCNLI 之外再加的 CMNLI 筆數（entailment／contradiction，隨機抽樣）
CMNLI_URL = "https://storage.googleapis.com/cluebenchmark/tasks/cmnli_public.zip"   # CLUE benchmark（Xu et al., COLING 2020）；與 submission 19 相同
SWA_ON = __SWA__   # 49s：CFEVER 最後一個 epoch 的權重平均（每 SWA_EVERY 個 batch 一次快照，再加上最後的權重）
SWA_EVERY = 1000
FGM_EPS = __FGM__   # 49a：FGM 對抗訓練的 epsilon（0 ＝ 不用）

def member_inputs(model_name, claims, contexts):
    # 依模型決定輸入：T2S 中的模型先轉簡體；EVIDENCE_FIRST 中的模型用 (context, claim)。（與 submission 15／18／20f 相同）
    claims, contexts = list(claims), list(contexts)
    if model_name in T2S:
        claims, contexts = [to_simplified(x) for x in claims], [to_simplified(x) for x in contexts]
    return (contexts, claims) if model_name in EVIDENCE_FIRST else (claims, contexts)

def load_with_nli_head(model_name):
    # 載入已有 NLI 分類層的模型，把分類層的列重新排成 supports／refutes／NEI 的順序。（與 submission 15／18／20f 相同）
    model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float32)
    order = torch.tensor(NLI_HEAD_ORDER[model_name])
    with torch.no_grad():
        model.classifier.weight.copy_(model.classifier.weight[order].clone())
        model.classifier.bias.copy_(model.classifier.bias[order].clone())
    model.config.id2label = dict(enumerate(labels))
    model.config.label2id = {label: index for index, label in enumerate(labels)}
    return model

def train_pair_model(model, tok, firsts, seconds, targets, max_length, batch_size, epochs, lr, grad_accum, seed, ckpt_dir, swa=False, fgm_eps=0.0):
    """a 組 encoder 的訓練迴圈（AdamW、linear warmup 10%、梯度裁剪 1.0）；定期存 checkpoint，中斷後接續。
    swa：最後一個 epoch 每 SWA_EVERY 個 batch 與結束時取權重快照，回傳前換成快照的平均。
    fgm_eps > 0：每個 batch 先正常 backward，再沿 word embedding 梯度方向加上 eps 長度的擾動，對擾動後的 loss 再 backward 一次，然後還原。"""
    swa_sum, swa_n = None, 0
    emb = model.get_input_embeddings().weight
    def swa_snapshot():
        nonlocal swa_sum, swa_n
        current = {k: v.detach().float().cpu() for k, v in model.state_dict().items() if v.is_floating_point()}   # CPU：GPU 放不下 710M 模型的平均
        swa_sum = current if swa_sum is None else {k: swa_sum[k] + current[k] for k in swa_sum}
        swa_n += 1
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
        swa_sum, swa_n = state.get("swa_sum"), state.get("swa_n", 0)
        if swa_sum is not None:
            swa_sum = {k: v.cpu() for k, v in swa_sum.items()}
        print(f"  從 checkpoint 接續訓練：epoch {start_epoch + 1}，已完成 {start_step} 個 batch", flush=True)

    def save_checkpoint(epoch, step, total_loss):
        temporary = state_file.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "step": step, "total_loss": total_loss,
                    "swa_sum": swa_sum, "swa_n": swa_n}, temporary)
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
            if fgm_eps > 0 and emb.grad is not None:
                norm = emb.grad.norm()
                if torch.isfinite(norm) and norm > 0:
                    delta = fgm_eps * emb.grad / norm
                    emb.data.add_(delta)
                    with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                        adv_loss = model(**inputs, labels=batch_targets).loss
                    scaler.scale(adv_loss / grad_accum).backward()
                    emb.data.sub_(delta)
            if step % grad_accum == 0 or step == batches_per_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            total_loss += loss.item()
            if swa and epoch == epochs - 1 and step % SWA_EVERY == 0 and step < batches_per_epoch:
                swa_snapshot()
            if step % ENC_CHECKPOINT_EVERY == 0 and step < batches_per_epoch:
                save_checkpoint(epoch, step, total_loss)
            if step % 1000 == 0:
                print(f"  epoch {epoch + 1}, step {step}/{batches_per_epoch}, average loss = {total_loss / step:.4f}", flush=True)
        print(f"  epoch {epoch + 1} 完成, average loss = {total_loss / max(step, 1):.4f}", flush=True)
        if swa and epoch == epochs - 1:
            swa_snapshot()
        save_checkpoint(epoch + 1, 0, 0.0)
    if swa and swa_n:
        state = model.state_dict()
        state.update({k: (swa_sum[k] / swa_n).to(state[k].dtype) for k in swa_sum})
        model.load_state_dict(state)
        print(f"  SWA：{swa_n} 個快照的平均權重", flush=True)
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

enc_claims, enc_contexts, enc_targets = cls_claims, cls_contexts, cls_targets   # 與 20f 的 a 組相同的訓練資料
nli_warm = ocnli["train"]   # (premise, hypothesis, target)：只有 entailment／contradiction（W 的 warm-up）
if CMNLI_MAX:   # 49d：CMNLI 的 entailment／contradiction（19 曾含 neutral，結果偏向 refutes）
    import zipfile
    cm_path = OUTPUT_DIR / "data" / "cmnli_public.zip"
    if not cm_path.exists():
        import requests
        response = requests.get(CMNLI_URL, timeout=600)
        response.raise_for_status()
        cm_path.write_bytes(response.content)
        print("已下載 CMNLI：", CMNLI_URL, "→", cm_path)
    with zipfile.ZipFile(cm_path) as archive:
        cm_rows = [json.loads(line) for line in archive.read("cmnli_public/train.json").decode("utf-8").splitlines() if line.strip()]
    cm_rows = [r for r in cm_rows if r.get("label") in OCNLI_LABELS and r["label"] in WARMUP_LABELS]
    cm_rows = random.Random(SEED + 49).sample(cm_rows, min(CMNLI_MAX, len(cm_rows)))
    cmnli = ([to_traditional(r["sentence1"]) for r in cm_rows], [to_traditional(r["sentence2"]) for r in cm_rows],
             [label_to_id[OCNLI_LABELS[r["label"]]] for r in cm_rows])
    order = list(range(len(nli_warm[2]) + len(cmnli[2])))
    random.Random(SEED + 50).shuffle(order)
    nli_warm = tuple([(list(a) + list(b))[j] for j in order] for a, b in zip(nli_warm, cmnli))
    print("CMNLI（不含 neutral，抽樣）：", len(cmnli[2]), collections.Counter(labels[x] for x in cmnli[2]))
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(enc_claims)), TRAIN_LIMIT)
    enc_claims, enc_contexts, enc_targets = ([column[j] for j in picked] for column in (enc_claims, enc_contexts, enc_targets))
    nli_warm = tuple(column[:TRAIN_LIMIT] for column in nli_warm)
NEW_INPUTS = [("dev", dev_df, dev_contexts_20c), ("test", test_df, test_contexts_20c)]
print("n 組：OCNLI warm-up", len(nli_warm[2]), collections.Counter(labels[t] for t in nli_warm[2]), "｜CFEVER", len(enc_targets))

new_probs = {}
for model_name, learning_rate in REF_MODELS:
    short_name = model_name.split("/")[-1]
    train_fp = fingerprint(NEW_PREFIX, model_name, learning_rate, EPOCHS, BATCH_SIZE, GRAD_ACCUM, MAX_LENGTH, NEW_SEED,
                           enc_claims, enc_contexts, enc_targets, NLI_HEAD_ORDER.get(model_name), model_name in EVIDENCE_FIRST,
                           model_name in T2S, *(("OCNLI entailment/contradiction warm-up", NEW_WARM_EPOCHS, fingerprint(nli_warm)) if NEW_WARM else ("no warm-up",)),
                           *(("CMNLI", CMNLI_URL, CMNLI_MAX) if CMNLI_MAX else ()),
                           *(("SWA", SWA_EVERY) if SWA_ON else ()), *(("FGM", FGM_EPS) if FGM_EPS else ()))
    ckpt_dir = CLASSIFIER_DIR / f"cls_ckpt_{NEW_PREFIX}_{short_name}_{train_fp}"
    cache_path = PROBS_DIR / f"cls_probs_{NEW_PREFIX}_{short_name}_{fingerprint(train_fp, inference_fingerprint_20c)}.pt"
    if cache_path.exists():
        new_probs[model_name] = torch.load(cache_path, map_location="cpu", weights_only=True)
        print("讀取快取：", cache_path.name)
        continue
    started = time.time()
    print(f"========== 訓練 n 組 {model_name}（lr {learning_rate}）==========", flush=True)
    torch.manual_seed(NEW_SEED)
    tok = AutoTokenizer.from_pretrained(model_name)
    if model_name in NLI_HEAD_ORDER:
        member = load_with_nli_head(model_name).to(device)
    else:
        member = AutoModelForSequenceClassification.from_pretrained(
            model_name, dtype=torch.float32, num_labels=3, id2label=dict(enumerate(labels)),
            label2id={label: index for index, label in enumerate(labels)}).to(device)
    assert sum(p.numel() for p in member.parameters()) < MAX_PARAMETERS, model_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if NEW_WARM and not (ckpt_dir / "trainer_state.pt").exists():   # CFEVER 的訓練還沒開始：先 warm-up（中斷後從 CFEVER 的 checkpoint 接續時不重做）
        warm_dir = ckpt_dir / "warm"
        warm_dir.mkdir(parents=True, exist_ok=True)
        print(f"  NLI warm-up：{len(nli_warm[2])} 筆，{NEW_WARM_EPOCHS} epoch", flush=True)
        member = train_pair_model(member, tok, *member_inputs(model_name, nli_warm[1], nli_warm[0]), list(nli_warm[2]),
                                  MAX_LENGTH, BATCH_SIZE, NEW_WARM_EPOCHS, learning_rate, GRAD_ACCUM, NEW_SEED, warm_dir)
        shutil.rmtree(warm_dir, ignore_errors=True)   # 磁碟空間：warm-up 的 checkpoint 很大
    member = train_pair_model(member, tok, *member_inputs(model_name, enc_claims, enc_contexts), enc_targets,
                              MAX_LENGTH, BATCH_SIZE, EPOCHS, learning_rate, GRAD_ACCUM, NEW_SEED, ckpt_dir, swa=SWA_ON, fgm_eps=FGM_EPS)
    probs = {split: pair_logits(member, tok, *member_inputs(model_name, data["claim"], ctx), MAX_LENGTH, BATCH_SIZE * 8).softmax(dim=1)
             for split, data, ctx in NEW_INPUTS}
    temporary = cache_path.with_suffix(".tmp")
    torch.save(probs, temporary)
    os.replace(temporary, cache_path)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    new_probs[model_name] = probs
    print(f"  已儲存 {cache_path.name}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
    del member
    if device.type == "cuda":
        torch.cuda.empty_cache()
for model_name, probs in new_probs.items():
    print(f"n 組 {model_name:48s} dev Accuracy {(probs['dev'].argmax(1) == gold_ids).float().mean().item():.4f}")
'''
i = code_with('group_probs = {"A": reconstructed("sub15", "sub16b")')
cells.insert(i, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": TRAIN_NEW.replace("__SEED__", str(SEED_NEW)).replace("__WARM__", str(WARM)).replace("__WEPOCHS__", str(WARM_EPOCHS_NEW)).replace("__CMNLI__", str(CMNLI_MAX)).replace("__SWA__", str(SWA_ON)).replace("__FGM__", str(FGM_EPS)).strip("\n").splitlines(keepends=True)})


def add_group(text):
    old = '''        group_probs["a"][model_name] = load_probs(files[0])
'''
    return swap(text, old, old + 'group_probs["n"] = new_probs   # 本次：n 組（a 組＋OCNLI warm-up）\n')


edit('group_probs = {"A": reconstructed("sub15", "sub16b")', add_group)


def evaluate(text):
    text = swap(text, 'PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"',
                'SUB29E = "submission 29e（28o＋逐組替換偵測）"\n'
                'SUB24E3, SUB27B3, SUB28O3 = f"24e‴（n＋L＋M＋{V}＋P＋W）", "27b‴（n＋L＋M＋X＋Y）", "28o‴（a 換成 n）"\n'
                f'PRIMARY = "submission {TAG}（本次，29e 的規則、兩個組合的 a 都換成 n）"')
    text = swap(text, 'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", PRIMARY: "SWAPB"}',
                'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", SUB29E: "SWAP29E",\n'
                '        SUB24E3: "nLM" + V + "PW", SUB27B3: "nLMXY", SUB28O3: "OVR3", PRIMARY: "SWAPB",\n'
                '        "a 單獨": ENCODER, "n 單獨": "n"}')
    text = swap(text, '''def group_mean(groups, split):
    if groups != "OVR":
        return _plain_group_mean(groups, split)
    p24 = _plain_group_mean(ENCODER + "LM" + V + "PW", split).clone()
    p27b = _plain_group_mean(ENCODER + "LMXY", split)''', '''def group_mean(groups, split):
    if groups not in ("OVR", "OVR3"):
        return _plain_group_mean(groups, split)
    enc = ENCODER if groups == "OVR" else "n"
    p24 = _plain_group_mean(enc + "LM" + V + "PW", split).clone()
    p27b = _plain_group_mean(enc + "LMXY", split)''')
    text = swap(text, 'def group_mean_swapb(split):\n    p = group_mean("OVR", split).clone()',
                'def group_mean_swapb(split, base="OVR3"):\n    p = group_mean(base, split).clone()')
    text = swap(text, '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n',
                '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n'
                '    if groups == "SWAP29E":\n        return group_mean_swapb(split, "OVR")\n')
    text = swap(text, 'for g in ("W", "K", "X", "Y"):', 'for g in ("n",):')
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

cells[0]["source"] = f"""# CFEVER：Submission {TAG} — a 組 encoder {("加上 OCNLI＋CMNLI warm-up（不含 neutral）" if CMNLI_MAX else f"加上 OCNLI warm-up（不含 neutral，{WARM_EPOCHS_NEW} epoch）") if WARM else "不 warm-up（對照組）"}，seed {SEED_NEW}{"；CFEVER 最後一個 epoch 權重平均（SWA）" if SWA_ON else ""}{f"；CFEVER 訓練加 FGM 對抗訓練（epsilon {FGM_EPS}）" if FGM_EPS else ""}

本次：重新訓練 a 組的四個 encoder（20f 的設定），每個先在 OCNLI 的 entailment／contradiction 上訓練 1 epoch，再訓練 CFEVER。
LLM 的 OCNLI warm-up 在去掉 neutral 之後（24e）才有效；encoder 的 warm-up（18b）當時含 neutral。n 組在兩個組合中都取代 a 組。

**事先固定**：主要結果＝29e 的規則，兩個組合的 a 都換成 n。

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
