# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission21.ipynb.

Submission 21: the first-pass LLM reranker of 20b/20c (LoRA on Qwen3-Reranker-0.6B, pointwise no/yes
cross-entropy) is retrained with a pairwise RankNet loss (Seetharaman et al., "Scaling Laws for Cross-Encoder
Reranking", arXiv:2603.04816: pairwise > listwise > pointwise). Same claims, same hard negatives (same seed),
same LoRA settings and learning rate; only the loss (and grouping the batch by claim) changes. The rest is
20c's pipeline: 20c's saved second-pass adapter re-scores the claims whose first-pass top sentence changes.
Labels are submission 20e's (A+B+L+M+N, predicted on 20c's evidence), so 20e is the exact control (strict 2330).
Code cells come from the 20c builder's output (built to a temp file); the param cell is edited by checked swaps.
Run from the project root:  python analysis/notebook_builders/build_nb21.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission21.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    c_path = Path(tmp) / "nb20c.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb20c.py", "--force", "--out", str(c_path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(c_path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, FIRST_PASS_CELL, COMBINE_CELL, COND_CELL, SELECT_CELL, CSV_CELL = src
assert "def encode_pairs" in FIRST_PASS_CELL and "anchor = " in COMBINE_CELL and "def encode_cond" in COND_CELL
METRICS_CODE = SELECT_CELL[SELECT_CELL.index("# submission 20 的標籤"):SELECT_CELL.index("\ngain = metrics")]
assert "for name, evidence in arms.items():" in METRICS_CODE
# Labels: submission 20e (A + B + L + M + N; M and N predicted on 20c's evidence) instead of submission 20.
for old, new in [
    ("# submission 20 的標籤：A＋B 八個 encoder（第二跳改變證據的 claim 用 16b／17b 重新推論的結果）加上兩個 LLM 分類器，共十個模型的平均。",
     "# submission 20e 的標籤：A＋B 八個 encoder、L 組兩個 LLM（submission 20）、M 組（20d 的 adapter）與 N 組（20e）各兩個 LLM（在 20c 證據上推論），共十四個模型的平均。"),
    ("members = reconstructed(\"sub15\", \"sub16b\") + reconstructed(\"sub15r\", \"sub17b\") + [torch.load(f, map_location=\"cpu\", weights_only=True) for f in llm_label_files]",
     "m_files = sorted(glob.glob(str(PROBS_DIR / \"cls_probs_sub20dx20c_Qwen*.pt\")))\n"
     "n_files = sorted(glob.glob(str(PROBS_DIR / \"cls_probs_sub20e_Qwen*.pt\")))\n"
     "assert len(m_files) == 2 and len(n_files) == 2, (m_files, n_files)\n"
     "members = reconstructed(\"sub15\", \"sub16b\") + reconstructed(\"sub15r\", \"sub17b\") + "
     "[torch.load(f, map_location=\"cpu\", weights_only=True) for f in llm_label_files + m_files + n_files]"),
    ("無法重現 submission-20.csv 的標籤", "無法重現 submission-20e.csv 的標籤"),
    ("print(\"標籤與 submission-20.csv 的 6,000 筆完全相同。\")", "print(\"標籤與 submission-20e.csv 的 6,000 筆完全相同。\")"),
    ("strict（sub 20 標籤）", "strict（20e 標籤）"),
    (" and metrics[CONTROL][\"strict_hits\"] == 2296", ""),
]:
    assert METRICS_CODE.count(old) == 1, old
    METRICS_CODE = METRICS_CODE.replace(old, new)


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'MIN_RECALL_GAIN = 0.005     # 事先固定：dev Evidence Recall@5 至少比 16b 高這麼多才採用新證據',
                  'MIN_RECALL_GAIN = 0.005     # 事先固定：dev Evidence Recall@5 至少比 submission 20c（0.9225）高這麼多才採用新證據')
PARAM_CELL = swap(PARAM_CELL, 'UPLOAD_MIN_STRICT = 2311    # 事先固定：strict dev ≥ submission 20 的 2296＋15（與 2292＝2277＋15 相同的幅度）才上傳',
                  'UPLOAD_MIN_STRICT = 2345    # 事先固定：strict dev ≥ submission 20e 的 2330＋15 才上傳')
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-20c"', 'EXPERIMENT_TAG = "submission-21"')
PARAM_CELL = swap(PARAM_CELL, "import re\n", "import re\nimport shutil\n")
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB20C_SMOKE") == "1"',
                  '# ---- 第一輪 LLM re-ranker 的 pairwise（RankNet）版本（本次新訓練）----\n'
                  'PAIR_PREFIX = "sub21"\n'
                  'PAIR_LR, PAIR_EPOCHS = RERANK_LR, RERANK_EPOCHS   # 與 submission 20b 相同（1e-4、1 epoch）\n'
                  'PAIR_GRAD_ACCUM = 2           # 每一步是一個 claim（標準句＋8 個 hard negatives，約 10 句）；每 2 個 claim 更新一次參數\n'
                  'PAIR_MAX_POSITIVES = 8        # 標準句很多的 claim 最多用 8 句（控制記憶體）\n'
                  'PAIR_CHECKPOINT_EVERY = 2000  # 每 2,000 個 claim 存一次訓練中的 checkpoint；必須是 PAIR_GRAD_ACCUM 的倍數\n'
                  'PAIR_TRAIN_CLAIMS = PAIR_SCORE_CLAIMS = None\n'
                  'SMOKE = False                 # submission 20b／20c 的部分一律讀取完整的快取\n'
                  'SMOKE21 = os.environ.get("SUB21_SMOKE") == "1"\n'
                  'if SMOKE21:   # 快速測試：只用 60 個 claim 訓練、只為前 50 題打分，輸出檔名加上 smoke\n'
                  '    PAIR_TRAIN_CLAIMS, PAIR_SCORE_CLAIMS, PAIR_PREFIX, EXPERIMENT_TAG = 60, 50, "sub21smoke", "submission-21-smoke"')
PARAM_CELL = swap(PARAM_CELL, 'LABEL_SUBMISSION = next(',
                  'SUB20C_EVIDENCE = next(p for p in (OUTPUT_DIR / "past_submissions/submission-20c/submission-20c-evidence.json",\n'
                  '                                   OUTPUT_DIR / "submission-20c-evidence.json") if p.exists())\n'
                  'LABEL_SUBMISSION = next(')
PARAM_CELL = swap(PARAM_CELL, 'LABEL_SUBMISSION = next(p for p in (OUTPUT_DIR / "past_submissions/submission-20/submission-20.csv", OUTPUT_DIR / "submission-20.csv") if p.exists())',
                  'LABEL_SUBMISSION = next(p for p in (OUTPUT_DIR / "past_submissions/submission-20e/submission-20e.csv", OUTPUT_DIR / "submission-20e.csv") if p.exists())   # 標籤：submission 20e')

PAIR_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 第一輪 LLM re-ranker，改用 pairwise（RankNet）loss 重新訓練：每個 claim 的所有標準句分數要高於它的每一個 hard negative。
# 訓練資料與 submission 20b 逐筆相同（同一個 seed 抽出的 hard negatives），只是依 claim 分組。
group_rng = random.Random(RERANK_SEED)
pair_groups, flat = [], []
for i, row in enumerate(train_df.itertuples()):
    if row.label.upper() == "NOT ENOUGH INFO":
        continue
    gold = sorted({(item[2], item[3]) for group in row.evidence for item in group
                   if item[3] in page_sentences.get(item[2], {})})
    if not gold:
        continue
    negatives = [(p, s) for _, p, s in base["train"][i][:POOL_TOP] if (p, s) not in gold]
    negatives = group_rng.sample(negatives, min(RERANK_NEGATIVES, len(negatives)))
    items = [(sentence_text(p, s), 1) for p, s in gold] + [(sentence_text(p, s), 0) for p, s in negatives]
    flat += [(row.claim, text, label) for text, label in items]
    pair_groups.append((row.claim, items))
assert flat == list(zip(pair_claims, pair_sentences, pair_labels)), "依 claim 分組後的訓練資料應與 submission 20b 逐筆相同"
usable = []
for claim, items in pair_groups:
    positives = [x for x in items if x[1] == 1][:PAIR_MAX_POSITIVES]
    negatives = [x for x in items if x[1] == 0]
    if positives and negatives:
        usable.append((claim, positives + negatives))
if PAIR_TRAIN_CLAIMS:
    usable = random.Random(SEED).sample(usable, PAIR_TRAIN_CLAIMS)
print(f"pairwise 訓練：{len(usable)} 個 claim（與 20b 相同的 {len(flat)} 個配對，依 claim 分組；沒有負例的 claim 略過），"
      f"平均每個 claim {np.mean([len(x[1]) for x in usable]):.1f} 句")

pair_score_items = [x for x in score_items if not PAIR_SCORE_CLAIMS or x[2] < PAIR_SCORE_CLAIMS]
pair_train_fp = fingerprint(PAIR_PREFIX, "ranknet", LLM_RERANKER, LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS, PAIR_LR, PAIR_EPOCHS,
                            PAIR_GRAD_ACCUM, RERANK_SEED, MAX_CLAIM_TOKENS, MAX_SENTENCE_TOKENS,
                            PROMPT_PREFIX, PROMPT_MIDDLE, PROMPT_SUFFIX, usable)
PAIR_ADAPTER_DIR = MODELS_DIR / f"{PAIR_PREFIX}_pairwise_lora_{pair_train_fp}"   # 訓練完成的 LoRA adapter
PAIR_CKPT_DIR = MODELS_DIR / f"{PAIR_PREFIX}_pairwise_ckpt_{pair_train_fp}"      # 訓練中的 checkpoint
pair_cache = SCORES_DIR / f"rerank_scores_{PAIR_PREFIX}_llmpair_{fingerprint(pair_train_fp, pair_score_items)}.json"

def load_reranker():
    tok = AutoTokenizer.from_pretrained(LLM_RERANKER)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(LLM_RERANKER, dtype=torch.float32).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters < MAX_PARAMETERS, f"{LLM_RERANKER} 有 {parameters:,} 個參數，超過 1B"
    answer_ids = [tok.encode(word, add_special_tokens=False) for word in ("no", "yes")]
    assert all(len(x) == 1 for x in answer_ids), "no／yes 必須各是一個 token"
    return tok, model, torch.tensor([x[0] for x in answer_ids], device=device)

def score_encoded(model, tok, encoded, answer_ids, batch_size, started):
    """回傳每一筆 yes 與 no 的 logit 差（與 submission 20b 的評分相同）。"""
    model.eval()
    order = sorted(range(len(encoded)), key=lambda j: len(encoded[j]))
    scores = [0.0] * len(encoded)
    with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            input_ids, attention = collate([encoded[j] for j in ids], tok.pad_token_id)
            logits = no_yes_logits(model, input_ids, attention, answer_ids).float().cpu()
            for j, value in zip(ids, (logits[:, 1] - logits[:, 0]).tolist()):
                scores[j] = value
            if (start // batch_size) % 1000 == 0:
                print(f"  評分 {min(start + batch_size, len(order))}/{len(order)} 個配對；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
    return scores

if pair_cache.exists():
    pair_scores = json.loads(pair_cache.read_text())
    print("讀取 fingerprint 相同的 pairwise LLM re-ranker 分數：", pair_cache.name)
else:
    started = time.time()
    torch.manual_seed(RERANK_SEED)
    tok, model, answer_ids = load_reranker()
    if (PAIR_ADAPTER_DIR / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, PAIR_ADAPTER_DIR)
        print("載入已訓練完成的 pairwise LoRA adapter（跳過訓練）：", PAIR_ADAPTER_DIR, flush=True)
    else:
        model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                                 target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
        trainable = [p for p in model.parameters() if p.requires_grad]
        lengths = [len(items) for _, items in usable]
        encoded_all = encode_pairs(tok, [c for c, items in usable for _ in items], [t for _, items in usable for t, _ in items])
        offsets = np.cumsum([0] + lengths)
        group_ids = [encoded_all[offsets[k]:offsets[k + 1]] for k in range(len(usable))]
        group_labels = [torch.tensor([y for _, y in items], device=device) for _, items in usable]
        optimizer = torch.optim.AdamW(trainable, lr=PAIR_LR, weight_decay=0.01)
        steps_per_epoch = len(usable)
        total_updates = PAIR_EPOCHS * math.ceil(steps_per_epoch / PAIR_GRAD_ACCUM)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_updates), total_updates)
        state_file = PAIR_CKPT_DIR / "trainer_state.pt"
        start_epoch, start_step, start_loss = 0, 0, 0.0
        if state_file.exists():   # 從 checkpoint 接續訓練
            from peft import set_peft_model_state_dict
            state = torch.load(state_file, map_location="cpu", weights_only=False)
            set_peft_model_state_dict(model, state["adapter"])
            optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
            start_epoch, start_step, start_loss = state["epoch"], state["step"], state["total_loss"]
            print(f"  從 checkpoint 接續訓練：epoch {start_epoch + 1}，已完成 {start_step} 個 claim", flush=True)

        def save_checkpoint(epoch, step, total_loss):
            from peft import get_peft_model_state_dict
            PAIR_CKPT_DIR.mkdir(parents=True, exist_ok=True)
            temporary = state_file.with_suffix(".tmp")
            torch.save({"adapter": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "epoch": epoch, "step": step, "total_loss": total_loss}, temporary)
            os.replace(temporary, state_file)

        print(f"LoRA 可訓練參數：{sum(p.numel() for p in trainable):,}；每個 claim 平均 {np.mean(lengths):.1f} 句、最多 {max(lengths)} 句", flush=True)
        order = list(range(len(usable)))
        shuffle_rng = random.Random(RERANK_SEED)
        for epoch in range(PAIR_EPOCHS):
            model.train()
            shuffle_rng.shuffle(order)
            if epoch < start_epoch:
                continue
            resume = start_step if epoch == start_epoch else 0
            total_loss, step = (start_loss, resume) if epoch == start_epoch else (0.0, 0)
            optimizer.zero_grad()
            for step, k in enumerate(order, start=1):
                if step <= resume:
                    continue
                input_ids, attention = collate(group_ids[k], tok.pad_token_id)
                with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                    logits = no_yes_logits(model, input_ids, attention, answer_ids)
                scores = (logits[:, 1] - logits[:, 0]).float()
                is_pos = group_labels[k] == 1
                diff = scores[is_pos][:, None] - scores[~is_pos][None, :]       # 每一對（標準句, hard negative）的分數差
                loss = torch.nn.functional.softplus(-diff).mean()              # RankNet：log(1 + exp(-(s_pos − s_neg)))
                (loss / PAIR_GRAD_ACCUM).backward()
                if step % PAIR_GRAD_ACCUM == 0 or step == steps_per_epoch:
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()
                total_loss += loss.item()
                if step % PAIR_CHECKPOINT_EVERY == 0 and step < steps_per_epoch:
                    save_checkpoint(epoch, step, total_loss)
                if step % 1000 == 0 or (SMOKE21 and step % 20 == 0):
                    print(f"  epoch {epoch + 1}, claim {step}/{steps_per_epoch}, average RankNet loss = {total_loss / step:.4f}；"
                          f"{(time.time() - started) / 60:.1f} 分鐘", flush=True)
            print(f"  epoch {epoch + 1} 完成, average RankNet loss = {total_loss / max(step, 1):.4f}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
            save_checkpoint(epoch + 1, 0, 0.0)
        PAIR_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(PAIR_ADAPTER_DIR)
        (PAIR_ADAPTER_DIR / "sub21_training_info.json").write_text(json.dumps({
            "base_model": LLM_RERANKER, "loss": "RankNet (pairwise logistic)", "fingerprint": pair_train_fp, "claims": len(usable),
            "lora": [LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS], "lr": PAIR_LR, "epochs": PAIR_EPOCHS,
            "grad_accum_claims": PAIR_GRAD_ACCUM}, ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.rmtree(PAIR_CKPT_DIR, ignore_errors=True)
        print("已儲存 pairwise LoRA adapter：", PAIR_ADAPTER_DIR, flush=True)
        if device.type == "cuda":
            print(f"  訓練時 GPU 記憶體峰值：{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    encoded = encode_pairs(tok, [claims_of[split][n] for split, _, n, _, _ in pair_score_items],
                           [sentence_text(page, sid) for _, _, _, page, sid in pair_score_items])
    pair_scores = score_encoded(model, tok, encoded, answer_ids, SCORE_BATCH, started)
    pair_cache.write_text(json.dumps(pair_scores))
    print(f"已為 {len(pair_scores)} 個配對打分並儲存 {pair_cache.name}；共 {(time.time() - started) / 60:.1f} 分鐘", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

# smoke 時只有前幾題有新分數，其餘沿用 20b 的分數（只用來測試流程）。
llm_pair = {split: {kind: [dict(d) for d in llm[split][kind]] for kind in ("own", "hop")} for split in ("dev", "test")}
for (split, kind, n, page, sid), value in zip(pair_score_items, pair_scores):
    llm_pair[split][kind][n][(page, sid)] = value
'''

FIRST_PAIR_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
raw["llm_pair"] = llm_pair
pool_stat["llm_pair"] = pool_stats("llm_pair")
PAIR_ALL = ("roberta", "deberta", "llm_pair")
first_pair = {split: combined(split, PAIR_ALL) for split in ("dev", "test")}
anchor_pair = {split: [(own[0][1], own[0][2]) for own, _ in first_pair[split]] for split in ("dev", "test")}
print("dev：第一輪第 1 句是標準證據句的可驗證 claim：pointwise（20c）",
      sum(a in g for a, g in zip(anchor["dev"], dev_gold_sets) if g), "／pairwise（本次）",
      sum(a in g for a, g in zip(anchor_pair["dev"], dev_gold_sets) if g), "／", verifiable)

# 第二輪分數（submission 20c 存下的條件式 adapter）：第一輪第 1 句與 20c 相同的 claim 直接沿用 20c 的分數；
# 不同的 claim 以新的第 1 句為「已找到的證據」重新打分。
cond_pair = {split: [dict() for _ in pool[split]["own"]] for split in ("dev", "test")}
todo = []
for split in ("dev", "test"):
    for n in range(len(pool[split]["own"])):
        if anchor_pair[split][n] == anchor[split][n]:
            cond_pair[split][n] = dict(cond[split][n])
        elif not PAIR_SCORE_CLAIMS or n < PAIR_SCORE_CLAIMS:
            todo += [(split, kind, n, p, s) for kind in ("own", "hop") for p, s in pool[split][kind][n] if (p, s) != anchor_pair[split][n]]
changed = {split: sum(a != b for a, b in zip(anchor[split], anchor_pair[split])) for split in ("dev", "test")}
print("第一輪第 1 句與 20c 不同的 claim：dev", changed["dev"], "、test", changed["test"], "｜需要重新打分的第二輪配對：", len(todo))
condpair_cache = SCORES_DIR / f"rerank_scores_{PAIR_PREFIX}_condpair_{fingerprint(cond_train_fp, todo, anchor_pair)}.json"
if condpair_cache.exists():
    todo_scores = json.loads(condpair_cache.read_text())
    print("讀取 fingerprint 相同的第二輪分數：", condpair_cache.name)
else:
    assert (ADAPTER_DIR / "adapter_config.json").exists(), f"找不到 submission 20c 的第二輪 adapter：{ADAPTER_DIR}"
    started = time.time()
    tok, model, answer_ids = load_reranker()
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    encoded = encode_cond(tok, [claims_of[split][n] for split, _, n, _, _ in todo],
                          [sentence_text(*anchor_pair[split][n]) for split, _, n, _, _ in todo],
                          [sentence_text(page, sid) for _, _, _, page, sid in todo])
    todo_scores = score_encoded(model, tok, encoded, answer_ids, COND_SCORE_BATCH, started)
    condpair_cache.write_text(json.dumps(todo_scores))
    print(f"已為 {len(todo_scores)} 個第二輪配對打分並儲存 {condpair_cache.name}；共 {(time.time() - started) / 60:.1f} 分鐘", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
for (split, _, n, page, sid), value in zip(todo, todo_scores):
    cond_pair[split][n][(page, sid)] = value
'''

SELECT_CODE = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
def two_stage_with(first_, cond_, split, keep, first_weight, cond_weight):
    """submission 20c 的選句：第一輪自己頁面的前 keep 句，其餘依「第一輪分數／3＋第二輪標準化分數」。"""
    out = []
    for n, (own, hop_items) in enumerate(first_[split]):
        top = own[:keep]
        rest = []
        for value, p, s in own[keep:] + hop_items:
            c = cond_[split][n].get((p, s))
            c = 0.0 if c is None else (c - cond_stat[0]) / cond_stat[1]
            rest.append((first_weight * value / 3 + cond_weight * c, p, s))
        rest.sort(key=lambda x: -x[0])
        out.append([[p, s] for _, p, s in top + rest[:EVIDENCE_TOP_K - keep]])
    return out
both = lambda fn: {split: fn(split) for split in ("dev", "test")}

CONTROL = "submission 16b（對照）"   # 以下的統計程式（與 20c 相同）用它核對 2296
REF20C = "submission 20e（pointwise 第一輪＋第二輪 = 20c 的證據，20e 的標籤；對照）"
PRIMARY = "pairwise 第一輪＋第二輪，前 3＋2（本次，事先固定）"
arms = {CONTROL: control_evidence,
        REF20C: both(lambda split: two_stage_with(first, cond, split, FIRST_SLOTS, 1, 1)),
        PRIMARY: both(lambda split: two_stage_with(first_pair, cond_pair, split, FIRST_SLOTS, 1, 1)),
        "只用 LLM re-ranker，pointwise（20b；16b 規則）": both(lambda split: select_16b_rule(split, ("llm",))),
        "只用 LLM re-ranker，pairwise（本次；16b 規則）": both(lambda split: select_16b_rule(split, ("llm_pair",))),
        "三個 re-ranker，pointwise（= 20b；16b 規則）": both(lambda split: select_16b_rule(split, ALL)),
        "三個 re-ranker，pairwise（16b 規則）": both(lambda split: select_16b_rule(split, PAIR_ALL)),
        "pairwise，前 3＋2 只用第一輪（結構對照）": both(lambda split: two_stage_with(first_pair, cond_pair, split, FIRST_SLOTS, 1, 0)),
        "四個 re-ranker（兩個 LLM 都用）＋第二輪（參考）": both(lambda split: two_stage_with(
            {s: combined(s, ALL + ("llm_pair",)) for s in ("dev", "test")}, cond, split, FIRST_SLOTS, 3 / 4, 1))}

''' + METRICS_CODE + r'''
# 核對：pointwise 版本逐筆重現 submission 20c 的證據；配上 20e 的標籤即為 submission 20e（strict 2330）。
sub20c_evidence = json.loads(SUB20C_EVIDENCE.read_text(encoding="utf-8"))
assert arms[REF20C]["dev"] == sub20c_evidence["dev_evidence"] and arms[REF20C]["test"] == sub20c_evidence["test_evidence"], "無法重現 20c 的證據"
assert abs(metrics[REF20C]["evidence_recall_at5"] - 0.9225) < 1e-9 and metrics[REF20C]["strict_hits"] == 2330
print("pointwise 版本逐筆重現 submission-20c 的 dev／test 證據（Recall@5 0.9225）；配上 20e 的標籤 strict 2330（= submission 20e）。")

# 論文的主張（pairwise 優於 pointwise）的直接比較：只用 LLM re-ranker，在自己頁面的候選句上，標準句排在第幾名。
def gold_ranks(name):
    ranks = []
    for n, row in enumerate(dev_df.itertuples()):
        if not dev_gold_sets[n]:
            continue
        own = sorted(pool["dev"]["own"][n], key=lambda key: -raw[name]["dev"]["own"][n][key])
        ranks.append(next((r for r, key in enumerate(own, start=1) if key in dev_gold_sets[n]), None))
    return ranks
metrics["llm_alone_own_pool"] = {}
for name in ("llm", "llm_pair"):
    ranks = gold_ranks(name)
    found = [r for r in ranks if r is not None]
    metrics["llm_alone_own_pool"][name] = {"recall_at_1": sum(r == 1 for r in found) / len(ranks), "recall_at_5": sum(r <= 5 for r in found) / len(ranks),
                                           "mrr": sum(1 / r for r in found) / len(ranks)}
    m = metrics["llm_alone_own_pool"][name]
    print(f"只用 {'pointwise' if name == 'llm' else 'pairwise'} LLM re-ranker（自己頁面的候選句）：任一標準句在第 1 名 {m['recall_at_1']:.4f}、前 5 名 {m['recall_at_5']:.4f}、MRR {m['mrr']:.4f}")

gain = metrics[PRIMARY]["evidence_recall_at5"] - metrics[REF20C]["evidence_recall_at5"]
ADOPT = gain >= MIN_RECALL_GAIN - 1e-9
final = arms[PRIMARY] if ADOPT else arms[REF20C]
final_name = PRIMARY if ADOPT else REF20C
upload = ADOPT and metrics[PRIMARY]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["recall_gain_vs_20c"], metrics["adopt_new_evidence"], metrics["upload"] = gain, bool(ADOPT), bool(upload)
print(f"規則一：Evidence Recall@5 相對 20c {gain:+.4f}（門檻 +{MIN_RECALL_GAIN}）→ {'採用新證據' if ADOPT else '不採用，保留 submission 20c 的證據'}")
print(f"規則二（strict ≥ {UPLOAD_MIN_STRICT}）：", f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標，保留 submission 20e")
primary_hits, ref_hits = evidence_hits(arms[PRIMARY]["dev"], dev_df), evidence_hits(arms[REF20C]["dev"], dev_df)
metrics["vs_20c"] = {"fixed": sum(a and not b for a, b in zip(primary_hits, ref_hits)), "broken": sum(b and not a for a, b in zip(primary_hits, ref_hits))}
print("相對 submission 20e：證據變完整", metrics["vs_20c"]["fixed"], "題、變不完整", metrics["vs_20c"]["broken"], "題")
'''

CSV_CELL = CSV_CELL.replace("_vs_sub20_", "_vs_sub20e_").replace("與 submission 20 不同的證據欄", "與 submission 20e 不同的證據欄")
CSV_CODE = swap(CSV_CELL, '"source": f"sub20c: {final_name}", "llm_reranker": LLM_RERANKER, "conditional_adapter": str(ADAPTER_DIR),',
                '"source": f"sub21: {final_name}", "llm_reranker": LLM_RERANKER, "pairwise_adapter": str(PAIR_ADAPTER_DIR), '
                '"conditional_adapter": str(ADAPTER_DIR),')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 21 — 第一輪 LLM re-ranker 改用 pairwise（RankNet）loss

Submission 20b／20c 的 LLM re-ranker（LoRA fine-tune 的 `Qwen/Qwen3-Reranker-0.6B`）是 **pointwise** 訓練：
每一個（claim, 句子）配對各自做 no／yes 的分類。Seetharaman et al.（*Scaling Laws for Cross-Encoder Reranking*, arXiv:2603.04816）
比較 pointwise、pairwise、listwise 三種訓練目標：**pairwise 最好**（1B 模型 NDCG@10 比 pointwise 高約 4–5 點），
而且 pointwise 在訓練中最早停止進步。

本次只改 loss：

1. **訓練配對與 submission 20b 逐筆相同**（同一個 seed 抽出的 8 個 hard negatives；程式會核對），只是依 claim 分組。
   每一步放一個 claim 的所有句子（標準句最多 8 句＋8 個 hard negatives），loss 是 RankNet：
   對每一對（標準句, hard negative），`log(1 + exp(-(s_標準 − s_負例)))`，s 是 yes 與 no 的 logit 差（與評分時相同）。
   LoRA、learning rate、epoch、seed 都與 20b 相同；每 2 個 claim 更新一次參數（約 20 句，20b 是 16 句）。
2. 其餘沿用 **submission 20c 的流程**：兩個 encoder re-ranker＋LLM re-ranker 的第一輪、20c 存下的第二輪條件式 adapter、前 3＋2 的選句。
   第一輪第 1 句與 20c 相同的 claim 直接沿用 20c 的第二輪分數，不同的才重新打分。
3. 標籤用 **submission 20e**（A＋B＋L＋M＋N，十四個成員；M、N 在 20c 的證據上推論），所以 **20e 是逐筆的對照**（strict 2330）；
   程式核對 pointwise 版本能重現 20c 的證據、標籤能重現 `submission-20e.csv`。標籤不在新證據上重新推論。

**事先固定的規則**：dev Evidence Recall@5 至少比 20c（0.9225）高 0.005 才採用新證據；strict dev ≥ 2345（submission 20e 的 2330＋15）才上傳。
另外列出論文主張的直接比較：只用 LLM re-ranker 時，pointwise 與 pairwise 的 Recall@1、Recall@5、MRR。
""")

md("""
## 1. 套件與參數

單張 24 GB GPU（預設第二張）。pairwise 訓練約 1.5 小時、為候選句打分約 30 分鐘、第二輪重新打分約 10–20 分鐘。
**Checkpoint**：每 2,000 個 claim 存一次（`models/sub21_pairwise_ckpt_*`）；中斷後重新執行會接續。adapter 存在 `models/sub21_pairwise_lora_*`。
`SUB21_SMOKE=1` 是快速測試（60 個 claim 訓練、只為前 50 題打分）。
""")
code(PARAM_CELL)

md("""
## 2. 資料與 encoder re-ranker 的分數（讀取快取；與 submission 20b／20c 相同）
""")
code(DATA_CELL)

md("""
## 3. 第一輪：submission 20b 的 pointwise LLM re-ranker（讀取快取）
""")
code(FIRST_PASS_CELL)

md("""
## 4. submission 20c 的第一輪合併與第二輪分數（讀取快取）
""")
code(COMBINE_CELL)
code(COND_CELL)

md("""
## 5. pairwise（RankNet）LLM re-ranker（本次新訓練）
""")
code(PAIR_CELL)

md("""
## 6. pairwise 第一輪的合併、第二輪分數
""")
code(FIRST_PAIR_CELL)

md("""
## 7. 選句、對照組與事先固定的規則

| 選句方式 | 說明 |
|---|---|
| submission 20e（對照） | pointwise 第一輪＋第二輪，前 3＋2（= 20c 的證據）＋20e 的標籤；Recall@5 0.9225、strict 2330 |
| **pairwise 第一輪＋第二輪，前 3＋2（本次，事先固定）** | 只換第一輪的 LLM re-ranker |
| 只用 LLM re-ranker，pointwise／pairwise | 論文主張的直接比較 |
| 三個 re-ranker，pointwise（= 20b）／pairwise | 16b 的選句規則 |
| pairwise，前 3＋2 只用第一輪 | 結構對照 |
| 四個 re-ranker＋第二輪 | 兩個 LLM re-ranker 都用（參考） |
""")
code(SELECT_CODE)

md("""
## 8. 產生 submission.csv

標籤與 submission 20e 相同；證據依規則一決定（未採用時與 20e 相同）。
""")
code(CSV_CODE)

md("""
# Report — Submission 21

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：與 submission 20c 相同，只是第一輪的 LLM re-ranker（LoRA fine-tune 的 `Qwen/Qwen3-Reranker-0.6B`）改用 pairwise（RankNet）loss 訓練，
訓練配對與 20b 相同。標籤沿用 submission 20e。

**結果**：見第 7 節的輸出與 `bert_student_output/submission-21-dev-diagnostics.json`；摘要記錄在 `EXPERIMENT_LOG.md`。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- Seetharaman, Bansal, Zamani & Dhole, *Scaling Laws for Cross-Encoder Reranking*, arXiv:2603.04816, 2026（pointwise／pairwise／listwise 的比較）。
- Burges et al., *Learning to Rank using Gradient Descent*, ICML 2005（RankNet）。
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
