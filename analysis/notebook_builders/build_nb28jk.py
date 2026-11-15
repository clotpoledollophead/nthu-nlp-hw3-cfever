# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build submission 28j or 28k: 28b's gate and 0.5 mix (base = 24e) with a fine-tuned LLM REFUTES-vs-NEI specialist.

  --variant j : LABEL WORDS. Qwen3.5-0.8B + LoRA, prompt asks to answer 「反駁」 or 「不足」; the score is the softmax over the
                LM-head logits of those two words' first tokens (反 / 不足), so the answer tokens keep their pretrained meaning
                (24e's LLMs answer arbitrary letters A/B/C).
  --variant k : REASON, THEN LABEL. Same model; the target is 「差異：盜賊↔知縣\\n答案：反駁」 — the CKIP word/POS mismatch
                (27d's diff hint, 「無」 when there is none) and then the label word. Trained with LM loss on the target only.
                At inference the model writes its own reason (greedy, up to 48 tokens, stops at a newline), then 「答案：」 is
                appended and the score is P(反) / (P(反) + P(不足)).
Data = 28b's (27b data, REFUTES and NEI rows). LoRA r16, lr 2e-4, 2 epochs, batch 4 x accum 4 (the LLM groups' settings).
Run from the project root:  python analysis/notebook_builders/build_nb28jk.py --variant j|k [--force] [--out PATH]
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

V = sys.argv[sys.argv.index("--variant") + 1]
assert V in ("j", "k")
NAME = "28" + V
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(f"NLP_HW3_NTHU_115065538_submission{NAME}.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb28b.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb28b.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
HINT_CELL = re.search(r"HINT_CELL = r'''(.*?)'''", Path("analysis/notebook_builders/build_nb27d.py").read_text(encoding="utf-8"),
                      re.S).group(1)


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def code_with(marker):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hits) == 1, (marker, hits)
    return hits[0]


param = code_with('EXPERIMENT_TAG = "submission-28b"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-28b"', f'EXPERIMENT_TAG = "submission-{NAME}"')
text = swap(text, 'SPEC_PREFIX = "sub28bS"            # refutes／NEI 專家（本次）\n'
                  'SPEC_MODELS = [("IDEA-CCNL/Erlangshen-Roberta-330M-NLI", 2e-5), ("hfl/chinese-roberta-wwm-ext-large", 2e-5)]\n',
            f'SPEC_PREFIX = "sub{NAME}S"            # refutes／NEI 專家（本次，微調的 LLM）\n'
            f'SPEC_VARIANT = "{V}"                 # j：直接回答標籤詞；k：先寫差異、再回答標籤詞\n'
            'SPEC_LLM, SPEC_LR, SPEC_GEN_TOKENS = "Qwen/Qwen3.5-0.8B", 2e-4, 48   # 事先固定\n')
text = swap(text, 'SMOKE = os.environ.get("SUB28B_SMOKE") == "1"', f'SMOKE = os.environ.get("SUB{NAME.upper()}_SMOKE") == "1"')
text = swap(text, '"submission-28b-smoke"', f'"submission-{NAME}-smoke"')
text = swap(text, 'SPEC_PREFIX = "sub28bsmokeS"', f'SPEC_PREFIX = "sub{NAME}smokeS"')
cells[param]["source"] = text.splitlines(keepends=True)

LLM_SPEC_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# refutes／NEI 專家：以 LoRA 微調的 Qwen3.5-0.8B，回答「反駁」或「不足」這兩個詞（j），或先寫出差異再回答（k）。
# 訓練資料＝27b 的資料中標籤為 refutes 或 NEI 的部分（與 28b 相同）。結果依 fingerprint 存成快取。
R_ID, N_ID = label_to_id["REFUTES"], label_to_id["NOT ENOUGH INFO"]
spec_rows = [i for i, t in enumerate(x_targets) if t in (R_ID, N_ID)]
s_claims = [x_claims[i] for i in spec_rows]
s_contexts = [x_contexts[i] for i in spec_rows]
s_targets = [1 if x_targets[i] == R_ID else 0 for i in spec_rows]
s_reasons = []   # k：u_contexts＝差異提示＋證據，取出提示部分當作理由
for i in spec_rows:
    hint = u_contexts[i][:len(u_contexts[i]) - len(x_contexts[i])]
    s_reasons.append("差異：" + (hint[len("【差異】"):].rstrip("　") if hint else "無"))
print(f"專家訓練筆數：{len(s_targets)}（refutes {sum(s_targets)}、NEI {len(s_targets) - sum(s_targets)}）；"
      f"有差異的比例 refutes {np.mean([r != '差異：無' for r, t in zip(s_reasons, s_targets) if t]):.1%}、"
      f"NEI {np.mean([r != '差異：無' for r, t in zip(s_reasons, s_targets) if not t]):.1%}")
SPEC_SPLITS = {"dev": (list(dev_df["claim"]), dev_contexts_20c), "test": (list(test_df["claim"]), test_contexts_20c)}
SPEC_ASK = {"j": "\n只回答「反駁」或「不足」。",
            "k": "\n先寫出敘述與證據不同的詞（「差異：甲↔乙」，沒有就寫「差異：無」），換行後寫「答案：反駁」或「答案：不足」。"}[SPEC_VARIANT]
SPEC_PREFIX_TEXT = "<|im_start|>user\n請判斷證據是反駁敘述，還是不足以判斷敘述。\n證據："
SPEC_SUFFIX_TEXT = SPEC_ASK + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

def spec_prompts(tok, claims, contexts):
    ids = lambda text: tok.encode(text, add_special_tokens=False)
    prefix, middle, suffix = ids(SPEC_PREFIX_TEXT), ids(PROMPT_MIDDLE), ids(SPEC_SUFFIX_TEXT)
    context_ids = tok(list(contexts), add_special_tokens=False, truncation=True, max_length=MAX_CONTEXT_TOKENS)["input_ids"]
    claim_ids = tok(list(claims), add_special_tokens=False, truncation=True, max_length=MAX_CLAIM_TOKENS)["input_ids"]
    return [prefix + c + middle + q + suffix for c, q in zip(context_ids, claim_ids)]

def last_logits(model, input_ids, attention, word_ids):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=input_ids, attention_mask=attention).last_hidden_state[:, -1]
    return base.lm_head(hidden)[:, word_ids]

def train_reason(model, tok, prompts, target_ids, seed):
    """k：只在目標（理由＋答案）的 token 上計算 LM loss。右側 padding。"""
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=SPEC_LR, weight_decay=0.01)
    bs, ga = LLM_BATCH_SIZE, LLM_GRAD_ACCUM
    batches = math.ceil(len(prompts) / bs)
    total = LLM_EPOCHS * math.ceil(batches / ga)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)
    base = model.get_base_model()
    order, rng = list(range(len(prompts))), random.Random(seed)
    for epoch in range(LLM_EPOCHS):
        model.train()
        rng.shuffle(order)
        running = 0.0
        for step, s in enumerate(range(0, len(order), bs), start=1):
            idx = order[s:s + bs]
            seqs = [prompts[i] + target_ids[i] for i in idx]
            width = max(len(x) for x in seqs)
            input_ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
            attention = torch.zeros((len(idx), width), dtype=torch.long)
            for r, x in enumerate(seqs):
                input_ids[r, :len(x)] = torch.tensor(x)
                attention[r, :len(x)] = 1
            input_ids, attention = input_ids.to(device), attention.to(device)
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                hidden = base.model(input_ids=input_ids, attention_mask=attention).last_hidden_state
            rows, cols, gold = [], [], []
            for r, i in enumerate(idx):
                start = len(prompts[i])
                for k, t in enumerate(target_ids[i]):   # 位置 start-1+k 預測第 k 個目標 token
                    rows.append(r); cols.append(start - 1 + k); gold.append(t)
            logits = base.lm_head(hidden[rows, cols].float())
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(gold, device=device))
            (loss / ga).backward()
            if step % ga == 0 or step == batches:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad()
            running += loss.item()
            if step % 1000 == 0:
                print(f"    epoch {epoch + 1} step {step}/{batches}  loss {running / step:.4f}", flush=True)
        print(f"  epoch {epoch + 1} 完成，loss {running / max(step, 1):.4f}", flush=True)

def reason_scores(model, tok, prompts, word_ids, newline_id, answer_ids, end_ids):
    """k：模型自己寫理由（greedy，最多 SPEC_GEN_TOKENS 個 token，遇到換行停止），再接「答案：」讀出反／不足的機率。"""
    model.eval()
    out, samples = torch.zeros(len(prompts)), []
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        for s in range(0, len(order), LLM_INFER_BATCH):
            idx = order[s:s + LLM_INFER_BATCH]
            input_ids, attention = collate([prompts[i] for i in idx], tok.pad_token_id)
            gen = model.generate(input_ids=input_ids, attention_mask=attention, max_new_tokens=SPEC_GEN_TOKENS, do_sample=False,
                                 eos_token_id=[newline_id] + end_ids, pad_token_id=tok.pad_token_id)[:, input_ids.shape[1]:].tolist()
            seqs = []
            for i, g in zip(idx, gen):
                reason = []
                for t in g:
                    if t == newline_id or t in end_ids or t == tok.pad_token_id:
                        break
                    reason.append(t)
                seqs.append(prompts[i] + reason + [newline_id] + answer_ids)
                if len(samples) < 8:
                    samples.append(tok.decode(reason))
            ids2, att2 = collate(seqs, tok.pad_token_id)
            out[idx] = last_logits(model, ids2, att2, word_ids).float().softmax(-1)[:, 1].cpu()
    print("  理由範例：", samples)
    return out

fp = fingerprint(SPEC_PREFIX, SPEC_VARIANT, SPEC_LLM, SPEC_LR, LLM_EPOCHS, LLM_BATCH_SIZE, LLM_GRAD_ACCUM, SPEC_GEN_TOKENS,
                 "lora", LORA_RANK, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS, SPEC_PREFIX_TEXT, SPEC_SUFFIX_TEXT,
                 CLS_SEED, s_claims, s_contexts, s_targets, s_reasons if SPEC_VARIANT == "k" else None,
                 SPEC_SPLITS["dev"], SPEC_SPLITS["test"])
path = PROBS_DIR / f"cls_probs_{SPEC_PREFIX}_{SPEC_LLM.split('/')[-1]}_{fp}.pt"
if path.exists():
    spec_r = torch.load(path, map_location="cpu", weights_only=True)
    print("讀取專家的預測機率：", path.name)
else:
    started = time.time()
    torch.manual_seed(CLS_SEED)
    tok = AutoTokenizer.from_pretrained(SPEC_LLM)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(SPEC_LLM, dtype=torch.float32).to(device)
    assert sum(p.numel() for p in model.parameters()) < MAX_PARAMETERS
    model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                             target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
    enc = lambda text: tok.encode(text, add_special_tokens=False)
    word_ids = [enc("不足")[0], enc("反駁")[0]]   # index 1 = refutes
    assert word_ids[0] != word_ids[1] and len(enc("不足")) == 1
    newline_id, end_ids = enc("\n")[0], [tok.convert_tokens_to_ids("<|im_end|>")]
    answer_ids = enc("答案：")
    train_prompts = spec_prompts(tok, s_claims, s_contexts)
    print(f"  訓練 prompt 長度 平均 {np.mean([len(x) for x in train_prompts]):.0f} tokens", flush=True)
    if SPEC_VARIANT == "j":
        train_llm(model, tok, train_prompts, s_targets, torch.tensor(word_ids, device=device), SPEC_LR, CLS_SEED)
        model.eval()
        spec_r = {}
        with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            for split, (claims, contexts) in SPEC_SPLITS.items():
                prompts = spec_prompts(tok, claims, contexts)
                probs = torch.zeros(len(prompts))
                order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
                for s in range(0, len(order), LLM_INFER_BATCH):
                    idx = order[s:s + LLM_INFER_BATCH]
                    ids, att = collate([prompts[i] for i in idx], tok.pad_token_id)
                    probs[idx] = last_logits(model, ids, att, word_ids).float().softmax(-1)[:, 1].cpu()
                spec_r[split] = probs
    else:
        targets = [enc(r) + [newline_id] + answer_ids + [word_ids[t]] + end_ids for r, t in zip(s_reasons, s_targets)]   # 與推論時的格式相同
        train_reason(model, tok, train_prompts, targets, CLS_SEED)
        spec_r = {split: reason_scores(model, tok, spec_prompts(tok, claims, contexts), word_ids, newline_id, answer_ids, end_ids)
                  for split, (claims, contexts) in SPEC_SPLITS.items()}
    torch.save(spec_r, path)
    del model
    torch.cuda.empty_cache()
    print(f"LLM 專家：{(time.time() - started) / 60:.1f} 分鐘", flush=True)
rn = (gold_ids == R_ID) | (gold_ids == N_ID)
print(f"  專家：dev 中 refutes／NEI 題目的二分類正確率 {((spec_r['dev'][rn] > 0.5) == (gold_ids[rn] == R_ID)).float().mean().item():.4f}")
'''
spec = code_with("refutes／NEI 專家：只回答")
cells[spec]["source"] = LLM_SPEC_CELL.strip("\n").splitlines(keepends=True)
cells.insert(spec, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                    "source": HINT_CELL.strip("\n").splitlines(keepends=True)})

DESC = {"j": "微調的 LLM 專家（回答標籤詞）", "k": "微調的 LLM 專家（先寫差異、再回答）"}[V]
ev = code_with('PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"')
text = "".join(cells[ev]["source"])
text = swap(text, 'PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"', f'PRIMARY = f"submission {NAME}（本次，24e＋{DESC}）"')
text = text.replace("未通過（28b＝24e）", f"未通過（{NAME}＝24e）")
cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


METHOD = {"j": "以 LoRA 微調 Qwen3.5-0.8B，請它回答「反駁」或「不足」，分數＝這兩個詞（第一個 token）在輸出層上的 softmax；"
               "答案 token 保留預訓練的詞義（24e 的 LLM 回答的是沒有意義的字母 A／B／C）。",
          "k": "以 LoRA 微調 Qwen3.5-0.8B，請它**先寫出敘述與證據不同的詞**，再回答：訓練目標為「差異：盜賊↔知縣\\n答案：反駁」"
               "（差異來自 27d 的 CKIP 斷詞與詞性比對，沒有就是「無」），只在目標上算 LM loss。推論時模型自己寫理由（greedy，最多 48 tokens），"
               "再接上「答案：」讀出 P(反)／(P(反)＋P(不足))。"}[V]
set_md(0, f"""
# CFEVER：Submission {NAME} — 24e＋{DESC}

與 28b 相同（資料、gate、0.5 混合；base＝24e），只把專家換成微調的 mini LLM：{METHOD}
LoRA r16、lr 2e-4、2 epochs、batch 4 × accumulation 4（與 LLM 組相同）。

**事先固定**：gate 與混合同 28b（AUC 必須高於 24e，通過才以 0.5 比例重新分配 refutes／NEI；否則 {NAME}＝24e）。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
set_md(1, f"## 1. 套件與參數\n\nLLM 專家訓練約 2–3 小時；其餘全部讀取快取。`SUB{NAME.upper()}_SMOKE=1` 是快速測試。")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 28b", f"# Report — Submission {NAME}", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + f"**方法**：submission 24e 的組合；另以 {METHOD}在 24e 前兩名為 refutes／NEI 的題目上，以事先固定的 gate 與 0.5 比例重新分配這兩類的機率；證據沿用 submission 20c。" + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
