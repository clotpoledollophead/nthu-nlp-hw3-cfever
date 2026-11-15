# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission28b.ipynb: 24e + a REFUTES-vs-NEI specialist (gated).

Every three-way model trades REFUTES -> NEI against NEI -> REFUTES: their sum stays at ~295-330 on dev whatever we changed,
so the fixes shifted the line between the two labels instead of separating them better. A specialist answers only
"does the evidence contradict the claim, or just not cover it?", with encoders pretrained differently from the Qwen readers:
  IDEA-CCNL/Erlangshen-Roberta-330M-NLI (Chinese NLI fine-tuned) and hfl/chinese-roberta-wwm-ext-large, averaged.
Training data: 27b's data (REFUTES-derived synthetic NEI dropped) restricted to REFUTES vs NEI, 2 classes;
(claim, evidence) pairs, 512 tokens, 2 epochs, lr 2e-5, batch 4 x 4, seed 2030. Inference on 20c evidence.
Predeclared use (base = 24e = a + L + M + H + P + W):
  GATE: on dev claims whose gold label is REFUTES or NEI and whose 24e top-2 labels are {REFUTES, NEI}, the specialist's
        P(REFUTES) must separate the two better than 24e's P(REFUTES) / (P(REFUTES) + P(NEI)) (higher AUC: ranking only,
        so a mere shift of the line cannot pass).
  MIX (only if the gate passes): on claims whose top-2 labels are {REFUTES, NEI}, the REFUTES share of that pair's
        probability = 0.5 x 24e's share + 0.5 x specialist; other claims and all evidence unchanged. Gate fails -> 28b = 24e.
References: 24e, 27, 27b. Upload rule: dynamic (current_best.json + 15).
Run from the project root:  python analysis/notebook_builders/build_nb28b.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission28b.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb27b.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb27b.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
code_idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
src = ["".join(cells[i]["source"]) for i in code_idx]
PARAM, LLM, M, EVAL = 0, 7, 8, 9


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


src[PARAM] = swap(src[PARAM], 'EXPERIMENT_TAG = "submission-27b"', 'EXPERIMENT_TAG = "submission-28b"')
src[PARAM] = swap(src[PARAM], 'X_PREFIX, Y_PREFIX = "sub27bX", "sub27bY"',
                  'SPEC_PREFIX = "sub28bS"            # refutes／NEI 專家（本次）\n'
                  'SPEC_MODELS = [("IDEA-CCNL/Erlangshen-Roberta-330M-NLI", 2e-5), ("hfl/chinese-roberta-wwm-ext-large", 2e-5)]\n'
                  'SPEC_EPOCHS, SPEC_BATCH, SPEC_ACCUM, SPEC_MAX_LEN, SPEC_MIX = 2, 4, 4, 512, 0.5   # 事先固定\n'
                  'X_PREFIX, Y_PREFIX = "sub27bX", "sub27bY"')
src[PARAM] = swap(src[PARAM], 'SMOKE = os.environ.get("SUB27B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB28B_SMOKE") == "1"')
src[PARAM] = swap(src[PARAM], '240, "submission-27b-smoke", "sub27bsmokeN", "sub27bsmokeP", "sub27bsmokeW", "sub27bsmokeK", "sub27bsmokeX", "sub27bsmokeY")',
                  '240, "submission-28b-smoke", "sub28bsmokeN", "sub28bsmokeP", "sub28bsmokeW", "sub28bsmokeK", "sub28bsmokeX", "sub28bsmokeY")\n'
                  '    SPEC_PREFIX = "sub28bsmokeS"')
src[LLM] = swap(src[LLM], 'assert SMOKE or run_group in ("X", "Y")', 'assert SMOKE')

SPEC_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# refutes／NEI 專家：只回答「證據反駁 claim，還是只是沒有提到？」兩類。訓練資料＝27b 的資料（去掉由 refutes claim 產生的合成 NEI）中
# 標籤為 refutes 或 NEI 的部分；輸入（claim, 證據）；兩個 encoder 各訓練一次，dev／test 的 P(refutes) 取平均。結果依 fingerprint 存成快取。
from transformers import AutoModelForSequenceClassification
R_ID, N_ID = label_to_id["REFUTES"], label_to_id["NOT ENOUGH INFO"]
spec_rows = [i for i, t in enumerate(x_targets) if t in (R_ID, N_ID)]
s_claims = [x_claims[i] for i in spec_rows]
s_contexts = [x_contexts[i] for i in spec_rows]
s_targets = [1 if x_targets[i] == R_ID else 0 for i in spec_rows]
print(f"專家訓練筆數：{len(s_targets)}（refutes {sum(s_targets)}、NEI {len(s_targets) - sum(s_targets)}）")
SPEC_SPLITS = {"dev": (list(dev_df["claim"]), dev_contexts_20c), "test": (list(test_df["claim"]), test_contexts_20c)}

def spec_batches(tok, claims, contexts, order, size):
    for s in range(0, len(order), size):
        idx = order[s:s + size]
        enc = tok([claims[i] for i in idx], [contexts[i] for i in idx], truncation="only_second", max_length=SPEC_MAX_LEN,
                  padding=True, return_tensors="pt")
        yield idx, {k: v.to(device) for k, v in enc.items()}

def train_specialist(model_name, lr, seed):
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2, ignore_mismatched_sizes=True).to(device)
    assert sum(p.numel() for p in model.parameters()) < MAX_PARAMETERS
    steps = SPEC_EPOCHS * math.ceil(len(s_targets) / (SPEC_BATCH * SPEC_ACCUM))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=USE_AMP and AMP_DTYPE == torch.float16)
    targets = torch.tensor(s_targets)
    rng = random.Random(seed)
    model.train()
    for epoch in range(SPEC_EPOCHS):
        order = list(range(len(s_targets)))
        rng.shuffle(order)
        for k, (idx, enc) in enumerate(spec_batches(tok, s_claims, s_contexts, order, SPEC_BATCH), 1):
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                logits = model(**enc).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), targets[idx].to(device)) / SPEC_ACCUM
            scaler.scale(loss).backward()
            if k % SPEC_ACCUM == 0 or k * SPEC_BATCH >= len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if k % 1000 == 0:
                print(f"    epoch {epoch + 1} step {k}  loss {loss.item() * SPEC_ACCUM:.4f}", flush=True)
    model.eval()
    out = {}
    with torch.no_grad():
        for split, (claims, contexts) in SPEC_SPLITS.items():
            probs = torch.zeros(len(claims))
            for idx, enc in spec_batches(tok, claims, contexts, list(range(len(claims))), 32):
                with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                    probs[idx] = model(**enc).logits.float().softmax(-1)[:, 1].cpu()
            out[split] = probs
    del model
    torch.cuda.empty_cache()
    return out

spec_probs = {}
for model_name, lr in SPEC_MODELS:
    short = model_name.split("/")[-1]
    fp = fingerprint(SPEC_PREFIX, model_name, lr, CLS_SEED, SPEC_EPOCHS, SPEC_BATCH, SPEC_ACCUM, SPEC_MAX_LEN,
                     s_claims, s_contexts, s_targets, SPEC_SPLITS["dev"], SPEC_SPLITS["test"])
    path = PROBS_DIR / f"cls_probs_{SPEC_PREFIX}_{short}_{fp}.pt"
    if path.exists():
        spec_probs[model_name] = torch.load(path, map_location="cpu", weights_only=True)
        print("讀取專家的預測機率：", path.name)
    else:
        print(f"========== 訓練專家 {model_name} ==========", flush=True)
        started = time.time()
        spec_probs[model_name] = train_specialist(model_name, lr, CLS_SEED)
        torch.save(spec_probs[model_name], path)
        print(f"  完成，{(time.time() - started) / 60:.1f} 分鐘", flush=True)
spec_r = {split: torch.stack([p[split] for p in spec_probs.values()]).mean(0) for split in ("dev", "test")}
for model_name, p in spec_probs.items():
    rn = (gold_ids == R_ID) | (gold_ids == N_ID)
    acc = ((p["dev"][rn] > 0.5) == (gold_ids[rn] == R_ID)).float().mean().item()
    print(f"  專家 {model_name.split('/')[-1]}：dev 中 refutes／NEI 題目的二分類正確率 {acc:.4f}")
'''

src[EVAL] = swap(src[EVAL], 'PRIMARY = f"submission 27b（本次，{ENCODER}＋L＋M＋X＋Y）"',
                 'SUB27B = f"submission 27b（{ENCODER}＋L＋M＋X＋Y）"\n'
                 'PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"')
src[EVAL] = swap(src[EVAL], 'PRIMARY: ENCODER + "LMXY", "X 單獨": "X", "Y 單獨": "Y", "W 單獨": "W", "K 單獨": "K"}',
                 'SUB27B: ENCODER + "LMXY", PRIMARY: "MIX"}')
src[EVAL] = swap(src[EVAL], 'for g in ("X", "Y", "W", "K"):', 'for g in ("W", "X"):')
src[EVAL] = swap(src[EVAL], "hits = {}\n", r'''# 專家的 gate 與混合（事先固定）：base＝24e
BASE_24E = ENCODER + "LM" + V + "PW"
_plain_group_mean = group_mean

def _auc(score, positive):
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return ((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean()).item()

def _rn_pair(p):
    top2 = p.topk(2, dim=1).indices
    return (top2 == R_ID).any(1) & (top2 == N_ID).any(1)

base_dev = _plain_group_mean(BASE_24E, "dev")
hard = _rn_pair(base_dev) & ((gold_ids == R_ID) | (gold_ids == N_ID))
ens_share = base_dev[:, R_ID] / (base_dev[:, R_ID] + base_dev[:, N_ID])
gate = {"hard_claims": int(hard.sum()), "hard_refutes": int((gold_ids[hard] == R_ID).sum()),
        "ensemble_auc": _auc(ens_share[hard], gold_ids[hard] == R_ID),
        "specialist_auc": _auc(spec_r["dev"][hard], gold_ids[hard] == R_ID)}
gate["passed"] = bool(gate["specialist_auc"] > gate["ensemble_auc"])
metrics["specialist_gate"] = gate
print(f"專家 gate：24e 前兩名為 refutes／NEI、標準答案為 refutes 或 NEI 的 dev 題目 {gate['hard_claims']} 題（refutes {gate['hard_refutes']}）；"
      f"AUC 24e {gate['ensemble_auc']:.4f} 對 專家 {gate['specialist_auc']:.4f} →", "通過" if gate["passed"] else "未通過（28b＝24e）")

def group_mean(groups, split):
    if groups != "MIX":
        return _plain_group_mean(groups, split)
    p = _plain_group_mean(BASE_24E, split).clone()
    if not gate["passed"]:
        return p
    rn = _rn_pair(p)
    mass = p[:, R_ID] + p[:, N_ID]
    share = (1 - SPEC_MIX) * p[:, R_ID] / mass + SPEC_MIX * spec_r[split]
    p[rn, R_ID], p[rn, N_ID] = (mass * share)[rn], (mass * (1 - share))[rn]
    return p

hits = {}
''')
src[EVAL] = swap(src[EVAL], '    for name in (SUB27, PRIMARY, "X 單獨", "W 單獨"):',
                 '    sub27b_diag = json.loads(find_output("submission-27b-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub27b_key = next(k for k in sub27b_diag if k.startswith("submission 27b（本次"))\n'
                 '    assert sub27b_diag[sub27b_key]["strict_hits"] == metrics[SUB27B]["strict_hits"], "無法重現 submission 27b 的結果"\n'
                 '    for name in (SUB24E, SUB27B, PRIMARY):')
src[EVAL] = swap(src[EVAL], '        metrics[name]["refutes_to_nei"] = int(((gold_ids == ref_i) & (pred == nei_i)).sum())\n',
                 '        metrics[name]["refutes_to_nei"] = int(((gold_ids == ref_i) & (pred == nei_i)).sum())\n'
                 '        metrics[name]["nei_to_refutes"] = int(((gold_ids == nei_i) & (pred == ref_i)).sum())\n')
src[EVAL] = src[EVAL].replace("print(f\"  {name}: refutes→NEI {metrics[name]['refutes_to_nei']}\")",
                              "print(f\"  {name}: refutes→NEI {metrics[name]['refutes_to_nei']}，NEI→refutes {metrics[name]['nei_to_refutes']}\")")
for i, text in zip(code_idx, src):
    cells[i]["source"] = text.splitlines(keepends=True)
cells.insert(code_idx[M] + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": SPEC_CELL.strip("\n").splitlines(keepends=True)})


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 28b — 24e＋refutes／NEI 專家（有 gate）

所有三類模型都在「refutes 判成 NEI」與「NEI 判成 refutes」之間取捨：兩者相加在 dev 上一直約 295–330 題，
之前的改變只是移動兩類之間的界線，沒有把兩類分得更清楚。本次加一個**只回答「證據反駁 claim，還是只是沒有提到？」**的專家，
用與 Qwen 不同方式預訓練的 encoder：`IDEA-CCNL/Erlangshen-Roberta-330M-NLI`（中文 NLI 微調過）與 `hfl/chinese-roberta-wwm-ext-large`，兩者平均。
訓練資料：27b 的資料（去掉由 refutes claim 產生的合成 NEI）中 refutes 與 NEI 的部分；輸入（claim, 證據），512 tokens、2 epochs、lr 2e-5。

**事先固定**（base＝24e＝a＋L＋M＋H＋P＋W）：
1. **Gate**：在標準答案為 refutes 或 NEI、且 24e 前兩名為 refutes／NEI 的 dev 題目上，專家的 P(refutes) 必須比 24e 的
   P(refutes)／(P(refutes)＋P(NEI)) 把兩類分得更好（AUC 較高；只看排序，單純移動界線無法通過）。
2. **混合**（只有通過 gate 時）：前兩名為 refutes／NEI 的題目，這兩類機率中 refutes 的比例＝0.5×24e＋0.5×專家；其餘題目與證據不變。
   未通過 → 28b＝24e。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
set_md(1, "## 1. 套件與參數\n\n兩個專家 encoder 依序訓練（各約 30–45 分鐘）；其餘全部讀取快取。`SUB28B_SMOKE=1` 是快速測試。")
llm_md = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 5."))
set_md(llm_md, "## 5. Mini LLM 分類器（全部讀取快取）與 refutes／NEI 專家（新訓練）")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 27b", "# Report — Submission 28b", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + ("**方法**：submission 24e 的組合；另以 Erlangshen-Roberta-330M-NLI 與 chinese-roberta-wwm-ext-large 訓練只分 refutes／NEI 的專家，"
                       "在 24e 前兩名為 refutes／NEI 的題目上，以事先固定的 gate 與 0.5 比例重新分配這兩類的機率；證據沿用 submission 20c。") + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
