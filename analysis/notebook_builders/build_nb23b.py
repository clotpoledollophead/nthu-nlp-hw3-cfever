# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission23b.ipynb.

Submission 23b: claim-only bias test, then debiased training if the bias is real.
Papers: Schuster et al. 2019 (claim-only models do well on FEVER), Clark et al. 2019 ("Don't Take the Easy Way Out"),
Utama et al. ACL 2020 (example reweighting / confidence regularisation).
  1. Claim-only model: Qwen/Qwen3-0.6B, LoRA, same prompt with empty evidence, N's training data. 2-fold within the
     train set (folds by claim text, so a claim and its augmented copies stay together) -> out-of-fold probabilities
     for every training example; dev = mean of the two fold models.
  2. Predeclared gate: claim-only dev accuracy >= 0.50 (chance 0.333) -> the bias is real -> train group D.
  3. Group D = 22's recipe (H), N's data, seed 2030 (same as H), each example weighted by 1 - p_bias(gold label),
     normalised to mean 1 (examples a claim-only model already gets right count less). D vs H isolates the reweighting.
Final (predeclared): 22's final + D if D was trained; otherwise 22 (nothing new to upload). Upload rule: dynamic.
Code cells come from the 22 builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb23b.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission23b.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb22.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb22.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-22"', 'EXPERIMENT_TAG = "submission-23b"')
PARAM_CELL = swap(PARAM_CELL, 'P_PREFIX, P_SEED = "sub22", 2034  # P 組（本次）：選出的訓練方式＋新的 seed',
                  'P_PREFIX, P_SEED = "sub22", 2034  # P 組（submission 22）：讀取快取\n'
                  'D_PREFIX = "sub23b"                # D 組（本次）：H 方式＋依 claim-only 模型重新加權、N 組的資料、seed 2030（與 H 組相同）\n'
                  'BIAS_PREFIX = "sub23bias"          # claim-only 模型（只看 claim、不看證據）\n'
                  'BIAS_MODEL = ("Qwen/Qwen3-0.6B", 2e-4)\n'
                  'BIAS_MIN_DEV_ACC = 0.50            # 事先固定：claim-only 的 dev Accuracy ≥ 0.50（隨機猜為 0.333）才算有偏差、才訓練 D 組')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB22_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB23B_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX = 240, "submission-22-smoke", "sub22smokeN", "sub22smoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, D_PREFIX, BIAS_PREFIX = (\n'
                  '        240, "submission-23b-smoke", "sub23bsmokeN", "sub23bsmokeP", "sub23bsmoke", "sub23bsmokebias")\n'
                  '    BIAS_MIN_DEV_ACC = 0.0   # smoke：一律訓練 D 組，測試整條流程')

# ---- LLM cell: weighted loss; recipe "HW"; D run ----
LLM_CELL = swap(LLM_CELL, "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None):",
                "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None, weights=None):")
LLM_CELL = swap(LLM_CELL, "                loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)\n",
                "                if weights is None:\n"
                "                    loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)\n"
                "                else:   # D 組：每筆的權重＝1 − claim-only 模型給正確標籤的機率（平均為 1）\n"
                "                    batch_weights = torch.tensor([weights[i] for i in batch_ids], device=device)\n"
                "                    loss = (torch.nn.functional.cross_entropy(logits.float(), batch_targets, reduction=\"none\") * batch_weights).mean()\n")
LLM_CELL = swap(LLM_CELL, 'run_recipe == "H"', 'run_recipe in ("H", "HW")', count=2)
LLM_CELL = swap(LLM_CELL, ' if run_recipe == "R" else {}))',
                ' if run_recipe == "R" else {}),\n'
                '                                  **({"weights": d_weights} if run_recipe == "HW" else {}))')
LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # 本次',
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # submission 22（讀取快取）\n'
                'if USE_DEBIAS:   # 本次：只有 claim-only 模型通過門檻時才訓練\n'
                '    LLM_RUNS.append(("D", "HW", D_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "P", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c"',
                'assert SMOKE or run_group == "D", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c／22"')
split_at = LLM_CELL.index("gold_ids = torch.tensor(")
HELPERS, RUNS = LLM_CELL[:split_at], LLM_CELL[split_at:]

BIAS_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# claim-only 模型（Schuster et al. 2019）：同樣的題目，但證據是空的。只用 train 的資料：依 claim 文字分成兩半，
# 每一半由另一半訓練的模型預測（同一個 claim 與它的資料增強版本在同一半），得到每筆訓練資料「不看證據」的機率。
# dev：兩個模型的平均。
gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
assert CHOSEN_RECIPE == "H", "D 組以 H 方式為基礎"
folds = [int(hashlib.sha256(c.encode("utf-8")).hexdigest(), 16) % 2 for c in nei_claims]
bias_name, bias_lr = BIAS_MODEL
bias_fp = fingerprint("claim-only", bias_name, bias_lr, LLM_EPOCHS, LLM_BATCH_SIZE, LLM_GRAD_ACCUM, "lora", LORA_RANK, LORA_ALPHA,
                      LORA_DROPOUT, LORA_TARGETS, MAX_CLAIM_TOKENS, PROMPT_PREFIX, PROMPT_MIDDLE, PROMPT_SUFFIX, SEED, CLS_SEED,
                      nei_claims, nei_targets, folds, list(dev_df["claim"]))
bias_cache = PROBS_DIR / f"cls_probs_{BIAS_PREFIX}_{bias_name.split('/')[-1]}_{bias_fp}.pt"
if bias_cache.exists():
    bias = torch.load(bias_cache, map_location="cpu", weights_only=True)
    print("讀取 fingerprint 相同的 claim-only 機率：", bias_cache.name)
else:
    started = time.time()
    bias = {"oof": torch.zeros(len(nei_claims), 3), "dev": torch.zeros(len(dev_df), 3)}
    for k in (0, 1):
        torch.manual_seed(CLS_SEED + k)
        tok = AutoTokenizer.from_pretrained(bias_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(bias_name, dtype=torch.float32).to(device)
        assert sum(p.numel() for p in model.parameters()) < MAX_PARAMETERS
        model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                                 target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
        answer_ids = torch.tensor([tok.encode(letter, add_special_tokens=False)[0] for letter in "ABC"], device=device)
        train_idx = [i for i, f in enumerate(folds) if f != k]
        pred_idx = [i for i, f in enumerate(folds) if f == k]
        model = train_llm(model, tok, encode_prompts(tok, [nei_claims[i] for i in train_idx], [""] * len(train_idx)),
                          [nei_targets[i] for i in train_idx], answer_ids, bias_lr, CLS_SEED + k)
        bias["oof"][pred_idx] = predict_llm(model, tok, encode_prompts(tok, [nei_claims[i] for i in pred_idx], [""] * len(pred_idx)), answer_ids)
        bias["dev"] += predict_llm(model, tok, encode_prompts(tok, dev_df["claim"], [""] * len(dev_df)), answer_ids) / 2
        print(f"  claim-only 第 {k + 1} 半：訓練 {len(train_idx)} 筆、預測 {len(pred_idx)} 筆；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    temporary = bias_cache.with_suffix(".tmp")
    torch.save(bias, temporary)
    os.replace(temporary, bias_cache)

bias_pred = bias["dev"].argmax(1)
bias_acc = (bias_pred == gold_ids).float().mean().item()
targets_t = torch.tensor(nei_targets)
oof_acc = (bias["oof"].argmax(1) == targets_t).float().mean().item()
print(f"claim-only 模型：dev Accuracy {bias_acc:.4f}（隨機 0.333）；訓練資料 out-of-fold Accuracy {oof_acc:.4f}")
for i, label in enumerate(labels):
    print(f"  {label:16s} dev recall {((bias_pred == i) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item():.3f}"
          f"；out-of-fold recall {((bias['oof'].argmax(1) == i) & (targets_t == i)).sum().item() / (targets_t == i).sum().item():.3f}")
USE_DEBIAS = bias_acc >= BIAS_MIN_DEV_ACC
p_gold = bias["oof"][torch.arange(len(nei_targets)), targets_t]
weights_t = 1 - p_gold
weights_t = weights_t / weights_t.mean()
d_weights = [round(w, 6) for w in weights_t.tolist()]
RECIPE_FP["HW"] = RECIPE_FP["H"] + ("reweight 1-p_bias(gold), mean 1", fingerprint(d_weights))
print(f"門檻 {BIAS_MIN_DEV_ACC:.2f} → {'有偏差：訓練 D 組' if USE_DEBIAS else '偏差不明顯：不訓練 D 組（本次＝submission 22）'}；"
      f"權重 最小 {weights_t.min():.3f}、中位數 {weights_t.median():.3f}、最大 {weights_t.max():.3f}")
'''

# ---- evaluation: 22's final + D (if trained) ----
EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 22（本次，{ENCODER}＋L＋M＋{V}＋P）"',
                 'SUB22 = f"submission 22（{ENCODER}＋L＋M＋{V}＋P）"\n'
                 'HAS_D = "D" in group_probs\n'
                 'PRIMARY = f"submission 23b（本次，{ENCODER}＋L＋M＋{V}＋P{\'＋D\' if HAS_D else \'；D 組未訓練＝22\'}）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", PRIMARY: ENCODER + "LM" + V + "P" + ("D" if HAS_D else "")}
if HAS_D:
    arms.update({f"D 取代 {V}（參考）": ENCODER + "LMDP", "D 單獨": "D", f"{V} 單獨": V})
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("P", V):', 'for g in [x for x in ("D", V) if x in group_probs]:')
EVAL_CELL = swap(EVAL_CELL, '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"',
                 '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"\n'
                 '    sub22_diag = json.loads(find_output("submission-22-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub22_key = next(k for k in sub22_diag if k.startswith("submission 22（本次"))\n'
                 '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"')
EVAL_CELL = swap(EVAL_CELL, 'metrics = {"chosen_variant": CHOSEN,',
                 'metrics = {"claim_only": {"dev_accuracy": bias_acc, "oof_accuracy": oof_acc, "gate": BIAS_MIN_DEV_ACC, "debias": bool(USE_DEBIAS)},\n'
                 '           "chosen_variant": CHOSEN,')
EVAL_CELL = swap(EVAL_CELL, 'upload = metrics[PRIMARY]["strict_hits"] >= threshold', 'upload = HAS_D and metrics[PRIMARY]["strict_hits"] >= threshold')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 23b — claim-only 偏差檢查＋重新加權訓練（D 組）

FEVER 的研究發現：只看 claim、不看證據的模型就能猜對不少標籤（Schuster et al., 2019），例如看到否定詞就猜 refutes；
完整的模型也會學到這種捷徑，而不是比對證據。我們約三分之一的 refutes 訓練資料是合成的（改數字、反義詞），可能留下這類線索。

**事先固定**：

1. **claim-only 模型**：`Qwen/Qwen3-0.6B`（LoRA），同樣的題目但證據是空的，N 組的訓練資料。只用 train：依 claim 文字分成兩半，
   每一半由另一半訓練的模型預測（out-of-fold）；dev 為兩個模型的平均。
2. **門檻**：claim-only 的 dev Accuracy ≥ 0.50（隨機猜為 0.333）才算有明顯偏差，才訓練 D 組；否則本次與 submission 22 相同。
3. **D 組**：H 方式、N 組的資料、seed 2030（與 H 組相同），每筆的 loss 乘上 1 − claim-only 模型給正確標籤的機率（平均為 1；
   Utama et al., ACL 2020 的 example reweighting）：只看 claim 就能答對的資料權重較低。D 與 H 只差在權重。
4. **最終預測**：submission 22 的最終預測＋D 組（若有訓練）。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md("## 1. 套件與參數\n\n單張 24 GB GPU；claim-only 模型約 30 分鐘，D 組兩個模型約 2.5 小時。`SUB23B_SMOKE=1` 是快速測試（240 筆訓練資料，一律訓練 D 組）。")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）")
code(RECIPE_CELL)
code(PARTIAL_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. claim-only 偏差檢查")
code(HELPERS)
code(BIAS_CELL)
md("## 6. Mini LLM 分類器：D 組（若通過門檻）新訓練；L、N、R、H、P 讀取快取")
code(RUNS)
code(M_CELL)
md("## 7. 彙整與驗證")
code(EVAL_CELL)
md("## 8. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 23b

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：先訓練只看 claim 的模型檢查資料偏差；若偏差明顯，以「1 − claim-only 模型的正確機率」重新加權訓練一組 LoRA mini LLM（D 組），加入 submission 22 的組合。

## References

- Schuster et al., *Towards Debiasing Fact Verification Models*, EMNLP 2019。
- Clark, Yatskar & Zettlemoyer, *Don't Take the Easy Way Out: Ensemble Based Methods for Avoiding Known Dataset Biases*, EMNLP 2019。
- Utama, Moosavi & Gurevych, *Mind the Trade-off: Debiasing NLU Models without Degrading the In-distribution Performance*, ACL 2020。
- Lin et al., *CFEVER*, AAAI 2024；Hu et al., *LoRA*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
