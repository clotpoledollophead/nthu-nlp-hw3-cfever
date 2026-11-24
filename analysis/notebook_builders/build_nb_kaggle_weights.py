# Written with help from Claude (Anthropic), a generative AI assistant.
"""Add the USE_SAVED_WEIGHTS switch to a Kaggle 66 notebook (in place; run after build_nb_kaggle_66.py).

Order for the 8 encoders of groups n and a: saved probabilities (cache) first; uploaded weights when the cache is missing (or
USE_SAVED_WEIGHTS = True); training from scratch only when neither exists. All other models keep their cache-first fallbacks.
USE_SAVED_WEIGHTS = False (default): every model's probabilities are read from the saved caches, so the notebook reproduces
  the submitted CSV exactly (about 30 s, no GPU).
USE_SAVED_WEIGHTS = True (or environment variable USE_SAVED_WEIGHTS=1): the 8 encoders of groups n (49) and a (20f) are loaded
  from the uploaded weights (models/classifiers/cls_model_sub49n_* / cls_model_sub20fA_*, retrained 2026-11-24 with the same
  recipe and data) and run on dev / test on the GPU. The retrained weights are close to, not identical with, the ones behind
  the cached probabilities (GPU training is not bit-reproducible), so labels move a little (dev strict 2368 vs 2371 in the CPU
  preview). Steps after the labels follow: 57's completion re-scores candidate sets it has no cache for with the 6 uploaded
  LoRA adapters (needs the Qwen base models: turn on Internet in the Kaggle notebook settings). Checks that compare against
  earlier cached results are skipped, and the output is written as <tag>-weights.csv.
Usage: nlp-hw3/bin/python analysis/notebook_builders/build_nb_kaggle_weights.py NLP_HW3_NTHU_115065538_kaggle_66-49.ipynb"""
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
nb = json.loads(path.read_text(encoding="utf-8"))
cells = nb["cells"]
src = lambda c: "".join(c["source"])
if any("USE_SAVED_WEIGHTS" in src(c) for c in cells):
    raise SystemExit(f"{path} already has USE_SAVED_WEIGHTS")
def find(pred):
    hits = [i for i, c in enumerate(cells) if pred(c)]
    assert len(hits) == 1, hits
    return hits[0]
def patch(i, old, new, count=1):
    text = src(cells[i])
    assert text.count(old) == count, (old, text.count(old))
    cells[i]["source"] = text.replace(old, new).splitlines(keepends=True)
code = lambda key: find(lambda c: c["cell_type"] == "code" and key in src(c))

# 1. parameters
i = code('EXPERIMENT_TAG = "submission-66-')
tag_line = next(l for l in src(cells[i]).splitlines() if l.startswith('EXPERIMENT_TAG = "submission-66-'))
patch(i, tag_line + "\n", tag_line + "\n"
      "# 上傳的 encoder 權重。順序：已存的機率（快取）優先；沒有快取時用上傳的權重；兩者都沒有才重新訓練。\n"
      "# False（預設）：所有模型都讀取已存的機率，重現已提交的 CSV（約 30 秒，不需要 GPU）。\n"
      "# True：n 組（49）與 a 組（20f）的 8 個 encoder 載入上傳的權重（2026-11-24 用相同設定與資料重新訓練），在 GPU 上推論。\n"
      "#   GPU 訓練無法逐位元重現，重新訓練的權重與快取背後的權重略有不同，標籤會小幅改變（CPU 預覽：dev strict 2368，原本 2371）。\n"
      "#   之後的步驟照常執行；57 的證據補全遇到沒有快取的候選組合時，用上傳的 6 個 LoRA adapter 推論（需要 Qwen 原始模型：\n"
      "#   請在 Kaggle notebook 設定中開啟 Internet）。與先前快取結果比對的檢查會略過，輸出檔名加上 -weights。\n"
      "USE_SAVED_WEIGHTS = os.environ.get(\"USE_SAVED_WEIGHTS\", \"0\") == \"1\"   # 也可以直接改成 True\n"
      "if USE_SAVED_WEIGHTS:\n"
      "    EXPERIMENT_TAG += \"-weights\"\n"
      "print(\"USE_SAVED_WEIGHTS =\", USE_SAVED_WEIGHTS)\n")

# 2. inference helper next to the encoder functions
i = code("def member_inputs(model_name, claims, contexts):")
cells[i]["source"] = (src(cells[i]).rstrip("\n") + "\n\n"
    "def has_saved_encoder(prefix, model_name):\n"
    "    return bool(glob.glob(str(CLASSIFIER_DIR / f\"cls_model_{prefix}_{model_name.split('/')[-1]}_*\" / \"model.safetensors\")))\n\n"
    "def saved_encoder_probs(prefix, model_name, inputs):\n"
    "    \"\"\"USE_SAVED_WEIGHTS：載入上傳的 encoder（models/classifiers/cls_model_<prefix>_<模型>_<fingerprint>/），在 dev、test 上推論。\"\"\"\n"
    "    short_name = model_name.split(\"/\")[-1]\n"
    "    dirs = sorted(glob.glob(str(CLASSIFIER_DIR / f\"cls_model_{prefix}_{short_name}_*\")))\n"
    "    assert len(dirs) == 1, (prefix, short_name, dirs)\n"
    "    started = time.time()\n"
    "    tok = AutoTokenizer.from_pretrained(dirs[0])\n"
    "    model = AutoModelForSequenceClassification.from_pretrained(dirs[0], dtype=torch.float32).to(device)\n"
    "    assert sum(p.numel() for p in model.parameters()) < MAX_PARAMETERS, model_name\n"
    "    probs = {split: pair_logits(model, tok, *member_inputs(model_name, data[\"claim\"], ctx), MAX_LENGTH, BATCH_SIZE * 8).softmax(dim=1)\n"
    "             for split, data, ctx in inputs}\n"
    "    accuracy = (probs[\"dev\"].argmax(1) == gold_ids).float().mean().item()\n"
    "    print(f\"  上傳的權重 {Path(dirs[0]).name}：dev Accuracy {accuracy:.4f}；{(time.time() - started) / 60:.1f} 分鐘\", flush=True)\n"
    "    del model\n"
    "    if device.type == \"cuda\":\n"
    "        torch.cuda.empty_cache()\n"
    "    return probs\n").splitlines(keepends=True)

# 3. group n
i = code("new_probs = {}")
patch(i, "    if cache_path.exists():\n",
      "    # 順序：已存的機率（快取）→ 上傳的權重（沒有快取，或 USE_SAVED_WEIGHTS）→ 重新訓練（兩者都沒有）\n"
      "    if (USE_SAVED_WEIGHTS or not cache_path.exists()) and has_saved_encoder(NEW_PREFIX, model_name):\n"
      "        new_probs[model_name] = saved_encoder_probs(NEW_PREFIX, model_name, NEW_INPUTS)\n"
      "        continue\n"
      "    if cache_path.exists():\n")

# 4. group a
i = code('group_probs["a"] = {}')
patch(i, "        files = glob.glob(str(PROBS_DIR / f\"cls_probs_sub20fA_{model_name.split('/')[-1]}_*.pt\"))\n",
      "        files = glob.glob(str(PROBS_DIR / f\"cls_probs_sub20fA_{model_name.split('/')[-1]}_*.pt\"))\n"
      "        # 順序：快取 → 上傳的權重（沒有快取，或 USE_SAVED_WEIGHTS）\n"
      "        if (USE_SAVED_WEIGHTS or not files) and has_saved_encoder(\"sub20fA\", model_name):\n"
      "            group_probs[\"a\"][model_name] = saved_encoder_probs(\"sub20fA\", model_name, [(\"dev\", dev_df, dev_contexts_20c), (\"test\", test_df, test_contexts_20c)])\n"
      "            continue\n")

# 5. checks against earlier cached results (they used the original a group)
i = code("無法重現組合甲的結果")
for key in ('assert sub22_diag', 'assert sub24e_diag', 'assert sub27_diag', 'assert sub27b_diag', 'assert metrics[SUB29E]["strict_hits"] == 2350'):
    patch(i, key, key.replace("assert ", "assert USE_SAVED_WEIGHTS or "))
i = code("無法重現已存的「甲乙合併＋替換偵測」CSV")
patch(i, "assert to_labels(group_mean(arms[SUB29E], \"test\"))", "assert USE_SAVED_WEIGHTS or to_labels(group_mean(arms[SUB29E], \"test\"))")

# 6. Kaggle settings text
i = find(lambda c: c["cell_type"] == "markdown" and src(c).startswith("## 0. Kaggle 設定"))
cells[i]["source"] = (src(cells[i]).rstrip("\n") + "\n\n"
    "**使用上傳的模型權重（選用）**：預設 `USE_SAVED_WEIGHTS = False`，讀取已存的機率、重現已提交的 CSV。改成 `True`（在「1. 套件與參數」）"
    "會載入 dataset 中 8 個 encoder 的權重在 GPU 上推論（請選 GPU accelerator，並開啟 Internet 以下載 Qwen 原始模型），"
    "結果與已提交的 CSV 略有不同。\n").splitlines(keepends=True)
path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("patched", path)
