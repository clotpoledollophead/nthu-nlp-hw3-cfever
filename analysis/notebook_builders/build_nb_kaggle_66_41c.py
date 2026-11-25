# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build the Kaggle notebook for submission-66-41c: the Kaggle 41c notebook (labels: 29e + 41c's conservative last check),
then the evidence steps of the 66-49 notebook applied to 41c's labels, unchanged: 57 classifier-guided completion,
63b sibling-consensus swap, 66 de-duplication. Labels never change in those steps.

Order everywhere: saved results (caches) first; when a cache is missing, the uploaded weights; training only when neither exists.
USE_SAVED_WEIGHTS = True (or env USE_SAVED_WEIGHTS=1): group a's 4 encoders are recomputed from the uploaded weights. They
pick 41c's candidate claims, so its verifier (fine-tuned from the uploaded group-a weights), CKIP features and XGBoost step are
recomputed through their own fallbacks (GPU; Internet for CKIP and the Qwen base models). 29e's labels stay the stored ones
(this notebook reads them, as 41c's does). Output then goes to submission-66-41c-weights.csv.
Usage (project root): nlp-hw3/bin/python analysis/notebook_builders/build_nb_kaggle_66_41c.py [--force]
Output: NLP_HW3_NTHU_115065538_kaggle_66-41c.ipynb"""
import copy
import json
import sys
from pathlib import Path

SRC41, SRC66 = Path("past_notebooks/NLP_HW3_NTHU_115065538_kaggle_41c.ipynb"), Path("NLP_HW3_NTHU_115065538_kaggle_66-49.ipynb")
OUT = Path("NLP_HW3_NTHU_115065538_kaggle_66-41c.ipynb")
nb = json.loads(SRC41.read_text(encoding="utf-8"))
nb66 = json.loads(SRC66.read_text(encoding="utf-8"))
cells, cells66 = nb["cells"], nb66["cells"]
src = lambda c: "".join(c["source"])
def setsrc(c, text):
    c["source"] = text.splitlines(keepends=True)
def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}
def replace_once(c, old, new):
    text = src(c)
    assert text.count(old) == 1, (old[:60], text.count(old))
    setsrc(c, text.replace(old, new))
def find(cs, pred):
    hits = [i for i, c in enumerate(cs) if pred(c)]
    assert len(hits) == 1, hits
    return hits[0]
codecell = lambda cs, key: find(cs, lambda c: c["cell_type"] == "code" and key in src(c))

# --- title, parameters, switch
intro = find(cells, lambda c: c["cell_type"] == "markdown" and src(c).startswith("# CFEVER"))
replace_once(cells[intro], "**本次提交**：甲乙合併＋替換偵測，再加上保守的最後檢查（交叉擬合的驗證器＋規則特徵；非常有把握時才改判）。",
             "**本次提交**：甲乙合併＋替換偵測，再加上保守的最後檢查（交叉擬合的驗證器＋規則特徵；非常有把握時才改判）；"
             "最後補全證據（LLM 分類器挑第 5 句、兄弟陳述句共識換第 5 句、去除重複；標籤不變）。")
replace_once(cells[intro], "→ 寫出 CSV", "→ 證據補全 → 寫出 CSV")
params = codecell(cells, 'EXPERIMENT_TAG = "submission-41c"')
replace_once(cells[params], 'EXPERIMENT_TAG = "submission-41c"\n',
             'EXPERIMENT_TAG = "submission-66-41c"\n'
             "# 順序：已存的結果（快取）優先；沒有快取時用上傳的權重；兩者都沒有才重新訓練。\n"
             "# USE_SAVED_WEIGHTS＝False（預設）：讀取已存的結果，重現已提交的 CSV（約 30 秒，不需要 GPU）。\n"
             "# True：a 組 4 個 encoder 改用上傳的權重（2026-11-24 用相同設定與資料重新訓練）在 GPU 上推論。a 組決定最後檢查要看哪些題目，\n"
             "#   所以驗證器（從上傳的 a 組權重再訓練）、規則特徵（CKIP）與最後一步都會經由各自的備援重新計算（需要 GPU；CKIP 與 Qwen\n"
             "#   原始模型需要開啟 Internet）。29e 的標籤仍讀取已存的檔案。結果與已提交的 CSV 略有不同；輸出檔名加上 -weights。\n"
             'USE_SAVED_WEIGHTS = os.environ.get("USE_SAVED_WEIGHTS", "0") == "1"   # 也可以直接改成 True\n'
             "if USE_SAVED_WEIGHTS:\n"
             '    EXPERIMENT_TAG += "-weights"\n'
             'print("USE_SAVED_WEIGHTS =", USE_SAVED_WEIGHTS)\n')

# --- group a: cache first, uploaded weights as fallback (or when USE_SAVED_WEIGHTS)
load_cell = codecell(cells, "members = {g: load(p) for g, p in GROUPS.items()}")
replace_once(cells[load_cell], "members = {g: load(p) for g, p in GROUPS.items()}\n",
             "def saved_encoder_probs(model_name):\n"
             "    \"\"\"a 組：載入上傳的 encoder 權重（models/classifiers/cls_model_sub20fA_<模型>_*），在 dev、test（20c 的證據）上推論。\"\"\"\n"
             "    from transformers import AutoModelForSequenceClassification\n"
             "    to_simplified = opencc.OpenCC(\"t2s\").convert\n"
             "    dirs = sorted(glob.glob(str(CLASSIFIER_DIR / f\"cls_model_sub20fA_{model_name.split('/')[-1]}_*\")))\n"
             "    assert len(dirs) == 1, dirs\n"
             "    tok = AutoTokenizer.from_pretrained(dirs[0])\n"
             "    model = AutoModelForSequenceClassification.from_pretrained(dirs[0], dtype=torch.float32).to(device).eval()\n"
             "    out = {}\n"
             "    for split, data, contexts in ((\"dev\", dev_df, dev_contexts_20c), (\"test\", test_df, test_contexts_20c)):\n"
             "        claims, ctx = list(data[\"claim\"]), list(contexts)\n"
             "        if model_name in T2S:\n"
             "            claims, ctx = [to_simplified(x) for x in claims], [to_simplified(x) for x in ctx]\n"
             "        firsts, seconds = (ctx, claims) if model_name in EVIDENCE_FIRST else (claims, ctx)\n"
             "        order = sorted(range(len(firsts)), key=lambda i: len(firsts[i]) + len(seconds[i]))\n"
             "        logits = torch.empty(len(firsts), 3)\n"
             "        with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):\n"
             "            for start in range(0, len(order), BATCH_SIZE * 8):\n"
             "                ids = order[start:start + BATCH_SIZE * 8]\n"
             "                enc = tok([firsts[i] for i in ids], [seconds[i] for i in ids], truncation=True, padding=True,\n"
             "                          max_length=MAX_LENGTH, return_tensors=\"pt\").to(device)\n"
             "                logits[ids] = model(**enc).logits.float().cpu()\n"
             "        out[split] = logits.softmax(dim=1)\n"
             "    print(f\"  上傳的權重 {Path(dirs[0]).name}：dev Accuracy {(out['dev'].argmax(1) == gold).float().mean().item():.4f}\", flush=True)\n"
             "    del model\n"
             "    if device.type == \"cuda\":\n"
             "        torch.cuda.empty_cache()\n"
             "    return out\n\n"
             "members = {}\n"
             "for g, p in GROUPS.items():\n"
             "    has_cache = bool(glob.glob(str(PROBS_DIR / f\"cls_probs_{p}_*.pt\")))\n"
             "    if g == \"a\" and (USE_SAVED_WEIGHTS or not has_cache):   # 快取 → 上傳的權重\n"
             "        members[g] = [saved_encoder_probs(m) for m in sorted((m for m, _ in REF_MODELS), key=lambda m: m.split('/')[-1])]\n"
             "    else:\n"
             "        members[g] = load(p)\n")
for key in ('assert strict(rule_28o("dev").argmax(1)) == 2348', ):
    replace_once(cells[load_cell], key, key.replace("assert ", "assert USE_SAVED_WEIGHTS or "))

# --- 41c's final cell writes the label-step CSV under its own name (the final CSV comes later)
step = codecell(cells, "tpred = apply_rule(\"test\", test_prob, HARD_MARGIN, RULE_SHARE)")
replace_once(cells[step], 'with (OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv").open("w", encoding="utf-8", newline="") as f:',
             'with (OUTPUT_DIR / f"{EXPERIMENT_TAG}-labels.csv").open("w", encoding="utf-8", newline="") as f:   # 41c 的標籤（證據補全之前）')
replace_once(cells[step], '(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json")', '(OUTPUT_DIR / f"{EXPERIMENT_TAG}-labels-dev-diagnostics.json")')
replace_once(cells[step], 'print("已寫出", OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv")', 'print("已寫出", OUTPUT_DIR / f"{EXPERIMENT_TAG}-labels.csv")')

# --- bridge: 41c's labels -> the variables the 66-49 evidence sections use
BRIDGE = [md("""
## 10. 證據補全（標籤不變）

以下三個步驟與 66-49 的 notebook 完全相同，只是套用在上面 41c 的標籤：先用 LLM 分類器挑第 5 句，再用兄弟陳述句的共識換第 5 句，最後去除重複的證據句。
dev 的標籤用最後檢查第 1 個 seed 的交叉驗證結果（只影響 dev 的評估數字）。
"""), code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 41c 的標籤 → 證據補全需要的變數
test_predictions = [labels[int(x)] for x in tpred]
dev_predictions = [labels[int(x)] for x in apply_rule("dev", cv_probs[0], HARD_MARGIN, RULE_SHARE)]
gold_ids = gold
metrics = {"41c_last_check": {k: v for k, v in diag.items() if k != "test_changes"}}
run_probs = {}   # W、X、Y 組在 20c 證據上的機率（證據補全核對第 0 組用）
for group, prefix in (("W", W_PREFIX), ("X", X_PREFIX), ("Y", Y_PREFIX)):
    run_probs[group] = {}
    for model_name, _ in LLM_MEMBERS:
        files = glob.glob(str(PROBS_DIR / f"cls_probs_{prefix}_{model_name.split('/')[-1]}_*.pt"))
        assert len(files) == 1, files
        run_probs[group][model_name] = torch.load(files[0], map_location="cpu", weights_only=True)
print("41c 的 test 標籤：", collections.Counter(test_predictions))
''')]
src_cells = [copy.deepcopy(cells66[i]) for i in range(find(cells66, lambda c: c["cell_type"] == "markdown" and src(c).startswith("## 8. 證據補全")),
                                                     find(cells66, lambda c: c["cell_type"] == "markdown" and src(c).startswith("## 10. 產生")))]
for c in src_cells:   # renumber the 66-49 sections (8 -> 10.1, 9 -> 10.2)
    if c["cell_type"] == "markdown":
        t = src(c)
        t = t.replace("## 8. 證據補全：用分類器挑第 5 句", "### 10.1 用分類器挑第 5 句").replace("### 候選的 5 句組合", "#### 候選的 5 句組合")
        t = t.replace("### 6 個 LLM 分類器的機率", "#### 6 個 LLM 分類器的機率").replace("### 套用規則並評估", "#### 套用規則並評估")
        t = t.replace("## 9. 兄弟陳述句共識換第 5 句，並去除重複", "### 10.2 兄弟陳述句共識換第 5 句，並去除重複")
        setsrc(c, t)
WRITE = [md("""
## 11. 產生 submission.csv
"""), code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv("sample_submission.csv")
submission = pd.DataFrame({
    "id": test_df["id"],
    "predicted_label": test_predictions,
    "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                           for label, evidence in zip(test_predictions, test_evidence_final)],
})
assert list(submission.columns) == list(sample_submission.columns)
assert submission["id"].tolist() == sample_submission["id"].tolist()
output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"
submission.to_csv(output, index=False, encoding="utf-8")
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print("已寫出", output, "｜dev strict（41c 第 1 個 seed 的標籤＋證據補全）：", metrics["deduplicate"]["dev_strict_after"])
''')]
kaggle_md = find(cells, lambda c: c["cell_type"] == "markdown" and "寫出 /kaggle/working/submission.csv" in src(c))
cells[kaggle_md:kaggle_md] = BRIDGE + src_cells + WRITE

# --- report header
report = find(cells, lambda c: c["cell_type"] == "markdown" and src(c).startswith("# Report"))
replace_once(cells[report], "**本 notebook 的提交**：甲乙合併＋替換偵測＋保守的最後檢查。",
             "**本 notebook 的提交**：甲乙合併＋替換偵測＋保守的最後檢查（41c 的標籤），再加上 66-49 的證據補全"
             "（LLM 分類器挑第 5 句、兄弟陳述句共識換第 5 句、去除重複；標籤不變）。")
kag = find(cells, lambda c: c["cell_type"] == "markdown" and src(c).startswith("## 0. Kaggle 設定"))
setsrc(cells[kag], src(cells[kag]).rstrip("\n") + "\n\n"
       "**使用上傳的模型權重（選用）**：預設 `USE_SAVED_WEIGHTS = False`，讀取已存的結果、重現已提交的 CSV。改成 `True`（在「1. 套件與參數」）"
       "會用 dataset 中 a 組 4 個 encoder 的權重在 GPU 上推論，並重新計算最後檢查（請選 GPU accelerator，並開啟 Internet），結果與已提交的 CSV 略有不同。\n")

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
