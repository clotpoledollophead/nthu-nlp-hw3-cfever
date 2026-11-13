# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission22.ipynb.

Submission 22: one more LoRA mini-LLM seed group (P) on 20c's evidence, in a light ensemble (one encoder group).
Motivation: LoRA ensembles (Wang, Aitchison & Rudolph, arXiv:2310.00035) improve accuracy and calibration over a
single adapter; on our dev the LLM members carry the most weight, and fewer encoders relative to LLMs helped.
Predeclared choices, all computed in the notebook from earlier diagnostics:
  - LLM recipe: plain N (20e), R-Drop R (21b) or trainable head H (21c), whichever scored highest in its paired
    comparison (20e's A+B+L+M+N / 21b's A+B+L+M+R / 21c's A+B+L+M+H); ties -> plain N; missing runs are skipped.
  - P = that recipe, N's data, new seed 2034, predicting on 20c's evidence.
  - Encoders: 20f's retrained group if 20f's own comparison favoured it (new A+L+M+N >= old A+L+M+N), else old A.
  - Final: encoder group + L + M + chosen variant group + P. Upload rule: dynamic (current_best.json + 15).
Code cells 0-5 come from the 20e builder's output (built to a temp file) with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb22.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission22.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    e_path = Path(tmp) / "nb20e.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb20e.py", "--force", "--out", str(e_path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(e_path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, LLM_CELL, M_CELL = src[:6]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")   # 預設用第二張 GPU（submission 20d 用第一張）',
                  'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # 預設用第一張 GPU；排程會依空出來的 GPU 設定')
PARAM_CELL = swap(PARAM_CELL, 'UPLOAD_MIN_STRICT = 2329    # 事先固定：strict dev ≥ 2329／3000（submission 20c 的 2314＋15）才上傳',
                  'UPLOAD_MARGIN = 15          # 事先固定：strict dev ≥ 目前最佳提交（current_best.json）＋15 才上傳（動態門檻）')
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-20e"', 'EXPERIMENT_TAG = "submission-22"')
PARAM_CELL = swap(PARAM_CELL, 'PARTIAL_CACHE_PREFIX = "sub20e"   # N 組（本次）：與 L 組相同的 seed，只有 NEI 資料增強不同',
                  'PARTIAL_CACHE_PREFIX = "sub20e"   # N 組（submission 20e）：讀取快取\n'
                  'P_PREFIX, P_SEED = "sub22", 2034  # P 組（本次）：選出的訓練方式＋新的 seed\n'
                  'RDROP_ALPHA, RDROP_BATCH, RDROP_ACCUM = 1.0, 2, 8   # 與 submission 21b 相同（R 組的快取 fingerprint 與 P 組若用 R-Drop 時的設定）\n'
                  'RECIPE_FP = {"plain": (), "R": (RDROP_ALPHA, RDROP_BATCH, RDROP_ACCUM), "H": ("cls_head", "init=ABC rows", "exclude from LoRA")}')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB20E_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB22_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX = 240, "submission-20e-smoke", "sub20esmoke"   # L 組仍讀取完整的快取',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX = 240, "submission-22-smoke", "sub22smokeN", "sub22smoke"   # L、M 組仍讀取完整的快取')
PARAM_CELL = swap(PARAM_CELL, 'SUB20C_EVIDENCE = next(',
                  'def find_output(name):   # 在 bert_student_output/ 或 past_submissions/ 找輸出檔；找不到回傳 None\n'
                  '    stem = name.split("-dev-")[0].replace(".csv", "")\n'
                  '    return next((p for p in (OUTPUT_DIR / name, OUTPUT_DIR / "past_submissions" / stem / name) if p.exists()), None)\n'
                  'CURRENT_BEST = OUTPUT_DIR / "current_best.json"   # 目前最佳提交與其 dev strict（動態上傳門檻）\n'
                  'SUB20C_EVIDENCE = next(')

# ---- LLM cell: recipes plain / R-Drop / trainable head; runs L, N (cache), R, H (cache, if run), P (new) ----
LLM_CELL = swap(LLM_CELL, "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None):",
                "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None):")
start, end = LLM_CELL.index("def train_llm("), LLM_CELL.index("def predict_llm(")
body = LLM_CELL[start:end].replace("LLM_BATCH_SIZE", "bs").replace("LLM_GRAD_ACCUM", "ga")
body = swap(body, "    trainable = [p for p in model.parameters() if p.requires_grad]\n",
            "    bs, ga = batch_size or LLM_BATCH_SIZE, grad_accum or LLM_GRAD_ACCUM\n"
            "    trainable = [p for p in model.parameters() if p.requires_grad]\n")
body = swap(body,
            "            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):\n"
            "                logits = answer_logits(model, input_ids, attention, answer_ids)\n"
            "            loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)\n",
            "            if rdrop_alpha:   # R-Drop：同一個 batch 跑兩次（兩個不同的 dropout mask）\n"
            "                input_ids, attention = torch.cat([input_ids, input_ids]), torch.cat([attention, attention])\n"
            "            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):\n"
            "                logits = answer_logits(model, input_ids, attention, answer_ids)\n"
            "            if rdrop_alpha:\n"
            "                lp1, lp2 = logits.float().log_softmax(-1).chunk(2)\n"
            "                ce = 0.5 * (torch.nn.functional.nll_loss(lp1, batch_targets) + torch.nn.functional.nll_loss(lp2, batch_targets))\n"
            "                kl = 0.5 * (torch.nn.functional.kl_div(lp1, lp2, log_target=True, reduction=\"batchmean\")\n"
            "                            + torch.nn.functional.kl_div(lp2, lp1, log_target=True, reduction=\"batchmean\"))\n"
            "                loss = ce + rdrop_alpha * kl\n"
            "            else:\n"
            "                loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)\n")
LLM_CELL = LLM_CELL[:start] + body + LLM_CELL[end:]
LLM_CELL = swap(LLM_CELL, """    hidden = base.model(input_ids=input_ids, attention_mask=attention).last_hidden_state[:, -1]
    return base.lm_head(hidden)[:, answer_ids]""",
                """    hidden = base.model(input_ids=input_ids, attention_mask=attention).last_hidden_state[:, -1]
    head = getattr(base, "cls_head", None)   # H 方式：可訓練的三類分類層
    return head(hidden) if head is not None else base.lm_head(hidden)[:, answer_ids]""")
LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS = [("L", CACHE_PREFIX, CLS_SEED, cls_claims, cls_contexts, cls_targets, inference_fingerprint, L_INPUTS),\n'
                '            ("N", PARTIAL_CACHE_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS)]\n'
                'for run_group, run_prefix, run_seed, run_claims, run_contexts, run_targets, run_inference_fp, run_inputs in LLM_RUNS:',
                'LLM_RUNS = [("L", "plain", CACHE_PREFIX, CLS_SEED, cls_claims, cls_contexts, cls_targets, inference_fingerprint, L_INPUTS),\n'
                '            ("N", "plain", PARTIAL_CACHE_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS)]\n'
                'if not SMOKE:   # 21b／21c 的 R、H 組（讀取快取）；smoke 時資料是抽樣的，快取對不上，所以不載入\n'
                '    LLM_RUNS += [(g, g, prefix, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS)\n'
                '                 for g, prefix in (("R", "sub21b"), ("H", "sub21c")) if g in variant_strict]\n'
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # 本次\n'
                'for run_group, run_recipe, run_prefix, run_seed, run_claims, run_contexts, run_targets, run_inference_fp, run_inputs in LLM_RUNS:')
LLM_CELL = swap(LLM_CELL, "fingerprint(run_prefix, model_name", "fingerprint(run_prefix, *RECIPE_FP[run_recipe], model_name")
marker = 'assert parameters < MAX_PARAMETERS, f"{model_name} 有 {parameters:,} 個參數，超過 1B"'
pos = LLM_CELL.index(marker)
indent = LLM_CELL[LLM_CELL.rindex("\n", 0, pos) + 1:pos]
LLM_CELL = swap(LLM_CELL, indent + marker,
                indent + marker + "\n"
                + indent + 'if run_recipe == "H":   # 可訓練的三類分類層，以輸出層中 A／B／C 三個 token 的權重初始化（與 submission 21c 相同）\n'
                + indent + '    letter_ids = [tok.encode(letter, add_special_tokens=False)[0] for letter in "ABC"]\n'
                + indent + '    model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False).to(device)\n'
                + indent + '    with torch.no_grad():\n'
                + indent + '        model.cls_head.weight.copy_(model.lm_head.weight[letter_ids])')
LLM_CELL = swap(LLM_CELL, 'target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))',
                'target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM",\n'
                '                                                         **({"modules_to_save": ["cls_head"], "exclude_modules": ["cls_head"]} if run_recipe == "H" else {})))')
LLM_CELL = swap(LLM_CELL, "model = train_llm(model, tok, train_encoded, run_targets, answer_ids, learning_rate, run_seed, ckpt_dir)",
                'model = train_llm(model, tok, train_encoded, run_targets, answer_ids, learning_rate, run_seed, ckpt_dir,\n'
                '                                  **({"rdrop_alpha": RDROP_ALPHA, "batch_size": RDROP_BATCH, "grad_accum": RDROP_ACCUM} if run_recipe == "R" else {}))')
marker = 'print(f"========== 訓練 {run_group} 組 {model_name} ==========", flush=True)'
pos = LLM_CELL.index(marker)
indent = LLM_CELL[LLM_CELL.rindex("\n", 0, pos) + 1:pos]
LLM_CELL = swap(LLM_CELL, indent + marker,
                indent + 'assert SMOKE or run_group == "P", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c"\n' + indent + marker)

CHOICE_CELL = '''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 事先固定的選擇（在看到本次結果之前，由先前實驗的 diagnostics 決定）。
def primary_strict(tag):
    """回傳某次實驗事先固定的最終組合的 dev strict；檔案不存在時回傳 None。"""
    path = find_output(f"submission-{tag}-dev-diagnostics.json")
    if path is None:
        return None
    diag = json.loads(path.read_text(encoding="utf-8"))
    key = next((k for k, v in diag.items() if "本次" in k and isinstance(v, dict) and "strict_hits" in v), None)
    return None if key is None else diag[key]["strict_hits"]

# 1) LLM 的訓練方式：N（20e，一般）、R（21b，R-Drop）、H（21c，可訓練分類層）中，成對比較 strict 最高者；同分時用 N。
variant_strict = {"N": primary_strict("20e")}
assert variant_strict["N"] is not None, "找不到 submission 20e 的 diagnostics"
for tag, group in (("21b", "R"), ("21c", "H")):
    value = primary_strict(tag)
    if value is not None:
        variant_strict[group] = value
CHOSEN = max(variant_strict, key=lambda g: (variant_strict[g], g == "N"))
CHOSEN_RECIPE = {"N": "plain", "R": "R", "H": "H"}[CHOSEN]
print("各訓練方式的成對比較 strict：", variant_strict, "→ 選擇", CHOSEN)

# 2) encoder：20f 重新訓練的 A 組（在 20c 證據上推論）若在 20f 自己的比較中不輸舊 A 組，就用新的；否則用舊 A 組。
ENCODER = "A"
path_20f = find_output("submission-20f-dev-diagnostics.json")
if path_20f is not None:
    diag = json.loads(path_20f.read_text(encoding="utf-8"))
    new_key = next(k for k in diag if k.startswith("submission 20f（本次"))
    old_key = next(k for k in diag if k.startswith("A＋L＋M＋N（舊 A"))
    print("20f：新 A 組", diag[new_key]["strict_hits"], "／舊 A 組", diag[old_key]["strict_hits"])
    if diag[new_key]["strict_hits"] >= diag[old_key]["strict_hits"]:
        ENCODER = "a"
print("encoder 組：", "20f 重新訓練的 A 組（20c 證據）" if ENCODER == "a" else "原本的 A 組")
'''

EVAL_CELL = '''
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

group_probs = {"A": reconstructed("sub15", "sub16b"), "B": reconstructed("sub15r", "sub17b"), "M": m_probs, **run_probs}
if ENCODER == "a":   # 20f 重新訓練的 A 組（在 20c 證據上推論）
    group_probs["a"] = {}
    for model_name, _ in REF_MODELS:
        files = glob.glob(str(PROBS_DIR / f"cls_probs_sub20fA_{model_name.split('/')[-1]}_*.pt"))
        assert len(files) == 1, files
        group_probs["a"][model_name] = load_probs(files[0])
def group_mean(groups, split):
    return torch.stack([probs[split] for g in groups for probs in group_probs[g].values()]).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]

sub20e_csv = pd.read_csv(find_output("submission-20e.csv"))
if not SMOKE:
    assert to_labels(group_mean("ABLMN", "test")) == sub20e_csv["predicted_label"].tolist(), "A＋B＋L＋M＋N 無法重現 submission-20e.csv"
    print("A＋B＋L＋M＋N 重現 submission-20e.csv 的全部 6,000 個標籤。")
evidence_found = torch.tensor([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence_20c[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])

def summary(dev_p):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & evidence_found
    return hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()), "cfever": hit.float().mean().item(),
                 "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)}}

V = CHOSEN if CHOSEN in group_probs else "N"   # smoke 時不載入 R、H 組，彙整改用 N
metrics = {"chosen_variant": CHOSEN, "variant_strict": variant_strict, "encoder_group": ENCODER, "members_dev_accuracy": {}}
for g in ("P", V):
    for model_name, probs in group_probs[g].items():
        metrics["members_dev_accuracy"][f"{g}:{model_name}"] = accuracy = (probs["dev"].argmax(1) == gold_ids).float().mean().item()
        print(f"  {g} 組 {model_name:28s} dev Accuracy {accuracy:.4f}")

PRIMARY = f"submission 22（本次，{ENCODER}＋L＋M＋{V}＋P）"
REF20E = "submission 20e（A＋B＋L＋M＋N）"
arms = {REF20E: "ABLMN", f"{ENCODER}＋L＋M＋{V}（不含 P）": ENCODER + "LM" + V, PRIMARY: ENCODER + "LM" + V + "P",
        f"A＋B＋L＋M＋{V}＋P（兩組 encoder，參考）": "ABLM" + V + "P", "P 單獨": "P", f"{V} 單獨": V}
hits = {}
for name, groups in arms.items():
    hits[name], metrics[name] = summary(group_mean(groups, "dev"))
    m, r = metrics[name], metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {m['accuracy']:.4f}  CFEVER {m['cfever']:.4f} ({m['strict_hits']}/3000)  recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}")
if not SMOKE:
    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"
for name in arms:
    if name != REF20E:
        metrics[name]["strict_fixed_vs_20e"] = int((hits[name] & ~hits[REF20E]).sum())
        metrics[name]["strict_broken_vs_20e"] = int((hits[REF20E] & ~hits[name]).sum())

# 上傳門檻（動態，事先固定）：目前最佳提交的 dev strict＋UPLOAD_MARGIN（讀取 current_best.json）。
# 達標時本次成為新的目前最佳（寫回 current_best.json），之後的實驗門檻跟著提高。
current_best = json.loads(CURRENT_BEST.read_text(encoding="utf-8"))
threshold = current_best["dev_strict"] + UPLOAD_MARGIN
print(f"目前最佳：{current_best['submission']}（dev strict {current_best['dev_strict']}）→ 門檻 {threshold}")
upload = metrics[PRIMARY]["strict_hits"] >= threshold
metrics["current_best"], metrics["upload_threshold"], metrics["upload"] = current_best, threshold, bool(upload)
print(f"提交規則（{PRIMARY} strict ≥ {threshold}）：", f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標")
if upload and not SMOKE:
    CURRENT_BEST.write_text(json.dumps({"submission": EXPERIMENT_TAG, "dev_strict": metrics[PRIMARY]["strict_hits"], "public_lb": None,
                                        "margin": UPLOAD_MARGIN, "note": current_best.get("note", ""),
                                        "updated": f"{time.strftime('%Y-%m-%d %H:%M')} by {EXPERIMENT_TAG} (passed {threshold})"},
                                       ensure_ascii=False, indent=2), encoding="utf-8")
    print("本次成為新的目前最佳，已更新", CURRENT_BEST.name)
dev_probs, test_probs = group_mean(arms[PRIMARY], "dev"), group_mean(arms[PRIMARY], "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
'''

CSV_CELL = '''
# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv("sample_submission.csv")
synthetic = (test_df["id"] >= 32000).to_numpy()
submission = pd.DataFrame({
    "id": test_df["id"],
    "predicted_label": test_predictions,
    "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                           for label, evidence in zip(test_predictions, test_evidence_20c)],
})
assert list(submission.columns) == list(sample_submission.columns)
assert submission["id"].tolist() == sample_submission["id"].tolist() == sub20e_csv["id"].tolist()
output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"
submission.to_csv(output, index=False, encoding="utf-8")
different = (submission["predicted_label"] != sub20e_csv["predicted_label"]).to_numpy()
metrics["test"] = {"file": output.name, "labels_changed_vs_sub20e_real": int(different[~synthetic].sum()),
                   "labels_changed_vs_sub20e_synthetic": int(different[synthetic].sum())}
print(output, "｜與 submission 20e 不同的標籤：真實題", metrics["test"]["labels_changed_vs_sub20e_real"], "、樣板題", metrics["test"]["labels_changed_vs_sub20e_synthetic"])
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print("已儲存", f"{EXPERIMENT_TAG}-dev-diagnostics.json")
'''

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 22 — 多一組 LoRA mini LLM（新的 seed）＋較輕的 ensemble

*LoRA ensembles for large language model fine-tuning*（Wang, Aitchison & Rudolph, arXiv:2310.00035）：在同一個凍結的基礎模型上訓練多個 LoRA adapter，
準確率與 calibration 都穩定優於單一 adapter，成本很低。我們的 dev 也指向同一方向：留一法中 LLM 成員最重要；
去掉一組 encoder seed（讓 encoder 與 LLM 的數量相當）反而更好（A＋L＋M 2331、B＋L＋M 2334，對 A＋B＋L＋M 的 2324；隨機分半 40 次中 30／35 次較好）。

**事先固定的選擇**（在看到本次結果之前，由先前實驗的 diagnostics 決定）：

1. **LLM 的訓練方式**：N（20e，一般）、R（21b，R-Drop）、H（21c，可訓練分類層）中，成對比較（20e 的 A＋B＋L＋M＋N／21b 的 A＋B＋L＋M＋R／21c 的 A＋B＋L＋M＋H）strict 最高者；同分時用 N；沒跑完的略過。
2. **P 組（本次新訓練）**：選出的訓練方式、N 組的資料（「部分證據 → NEI」）、**新的 seed 2034**，在 20c 的證據上推論。
3. **encoder**：只用一組。20f 重新訓練的 A 組若在 20f 自己的比較中不輸舊 A 組（新A＋L＋M＋N ≥ 舊A＋L＋M＋N）就用它，否則用原本的 A 組。
4. **最終預測**：encoder 組＋L＋M＋選出的組＋P，證據用 submission 20c 的。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。達標時本次成為新的目前最佳。
""")

md("""
## 1. 套件與參數

**必須先完成 submission 20e、21b、21c**（讀取它們的 diagnostics 與快取）。單張 24 GB GPU；P 組兩個 LLM 依序訓練，約 2.5 小時（若選出 R-Drop 約 5 小時）。
Checkpoint 與 20e 相同。`SUB22_SMOKE=1` 是快速測試（N、P 組只用 240 筆訓練資料；不載入 R、H 組）。
""")
code(PARAM_CELL)
md("""
## 2. 資料、排序與證據（讀取快取；另外讀取 submission 20c 的證據）
""")
code(DATA_CELL)
md("""
## 3. 訓練資料（與 submission 20e 相同）
""")
code(RECIPE_CELL)
code(PARTIAL_CELL)
md("""
## 4. 事先固定的選擇：LLM 訓練方式與 encoder 組
""")
code(CHOICE_CELL)
md("""
## 5. Mini LLM 分類器：L、N、R、H 讀取快取；P 組新訓練
""")
code(LLM_CELL)
code(M_CELL)
md("""
## 6. 彙整與驗證
""")
code(EVAL_CELL)
md("""
## 7. 產生 submission.csv

證據與 submission 20c／20e 相同；NEI 的證據欄為空。
""")
code(CSV_CELL)
md("""
# Report — Submission 22

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：證據沿用 submission 20c。分類器為一組 encoder（20f 的重新訓練版本或原本的 A 組）、submission 20 的 L 組、20d 的 M 組（20c 證據）、
20e／21b／21c 中最好的 LLM 組，以及本次以同一訓練方式、新 seed 訓練的 P 組（LoRA ensemble）。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- Wang, Aitchison & Rudolph, *LoRA ensembles for large language model fine-tuning*, arXiv:2310.00035, 2023。
- Liang et al., *R-Drop*, NeurIPS 2021；*Fine-Tuning Causal LLMs for Text Classification: Embedding-Based vs. Instruction-Based Approaches*, arXiv:2512.12677（可能選用的訓練方式）。
- Hu et al., *LoRA*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388（`Qwen/Qwen3-0.6B`、`Qwen/Qwen3.5-0.8B`）。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
