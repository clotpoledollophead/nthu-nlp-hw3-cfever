# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission25b.ipynb (no synthetic NEI, synthetic refutes kept; derived from build_nb23d.py).

Submission 23d: does our synthetic training data help? Group K = 22's best recipe (H), seed 2030 (same as H), trained on
the provided training claims only: no synthetic NEI (evidence removed / partial evidence) and no synthetic REFUTES
(number / antonym / negation edits). Classes are balanced by repeating real examples (the last step of the usual recipe),
so K differs from H only in the synthetic examples. Contexts are built exactly as for H (gold sentences first, then
reranker top sentences; NEI claims: reranker top 5).
Final (predeclared): 22's final with H replaced by K. Reference: 22 + K, K alone, H alone. Upload rule: dynamic.
Code cells come from the 22 builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb23d.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission25b.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb22.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb22.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-22"', 'EXPERIMENT_TAG = "submission-25b"')
PARAM_CELL = swap(PARAM_CELL, 'P_PREFIX, P_SEED = "sub22", 2034  # P 組（本次）：選出的訓練方式＋新的 seed',
                  'P_PREFIX, P_SEED = "sub22", 2034  # P 組（submission 22）：讀取快取\n'
                  'K_PREFIX = "sub25b"                # J 組（本次）：H 方式、seed 2030（與 H 組相同），不用合成 NEI（保留合成 refutes）\n'
                  'SYN_NEI_KEEP = 0.0                 # 事先固定：合成 NEI 全部換成原始 NEI 的重複（合成 refutes 保留）')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB22_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB25B_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX = 240, "submission-22-smoke", "sub22smokeN", "sub22smoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, K_PREFIX = 240, "submission-25b-smoke", "sub25bsmokeN", "sub25bsmokeP", "sub25bsmoke"')

KDATA_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# J 組的訓練資料：N 組的資料，但「合成的 NEI」（移除證據、部分證據）只保留一半（固定 seed），
# 另一半換成原始 NEI 資料的重複（三類筆數不變，只減少合成 NEI 的內容）。
full_claims, full_contexts, full_targets = build_training(train_df, train_ranked, partial_nei=True)
originals = [row.claim for row in train_df.reset_index(drop=True).itertuples()
             if row.label.upper() == "NOT ENOUGH INFO" or find_gold_group(row) is not None]
n_original = len(originals)
assert full_claims[:n_original] == originals, "原始資料應排在最前面、順序與 train.jsonl 相同"
nei_id = label_to_id["NOT ENOUGH INFO"]
synthetic_nei = [j for j in range(n_original, len(full_claims)) if full_targets[j] == nei_id]
original_nei = [j for j in range(n_original) if full_targets[j] == nei_id]
jrng = random.Random(SEED + 5)
dropped = set(jrng.sample(synthetic_nei, int(len(synthetic_nei) * (1 - SYN_NEI_KEEP))))
k_claims, k_contexts, k_targets = [], [], []
for j in range(len(full_claims)):
    src = jrng.choice(original_nei) if j in dropped else j
    k_claims.append(full_claims[src]); k_contexts.append(full_contexts[src]); k_targets.append(full_targets[src])
assert collections.Counter(k_targets) == collections.Counter(full_targets)
print(f"J 組：合成 NEI {len(synthetic_nei)} 筆 → 保留 {len(synthetic_nei) - len(dropped)} 筆，其餘 {len(dropped)} 筆換成原始 NEI 的重複；"
      f"總筆數 {len(k_claims)}", {labels[k]: v for k, v in sorted(collections.Counter(k_targets).items())})
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(k_claims)), TRAIN_LIMIT)
    k_claims, k_contexts, k_targets = ([column[j] for j in picked] for column in (k_claims, k_contexts, k_targets))
'''

LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # 本次',
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # submission 22（讀取快取）\n'
                'LLM_RUNS.append(("J", CHOSEN_RECIPE, K_PREFIX, CLS_SEED, k_claims, k_contexts, k_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次（只用原始資料）')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "P", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c"',
                'assert SMOKE or run_group == "J", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c／22"')

EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 22（本次，{ENCODER}＋L＋M＋{V}＋P）"',
                 'SUB22 = f"submission 22（{ENCODER}＋L＋M＋{V}＋P）"\n'
                 'PRIMARY = f"submission 25b（本次，{ENCODER}＋L＋M＋J＋P；{V} 換成沒有合成 NEI 的 J）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", PRIMARY: ENCODER + "LMJP",
        "22＋J（參考）": ENCODER + "LM" + V + "PJ", "J 單獨": "J", f"{V} 單獨": V}
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("P", V):', 'for g in ("J", V):')
EVAL_CELL = swap(EVAL_CELL, '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"',
                 '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"\n'
                 '    sub22_diag = json.loads(find_output("submission-22-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub22_key = next(k for k in sub22_diag if k.startswith("submission 22（本次"))\n'
                 '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 25b — 不用合成 NEI、保留合成 refutes（J 組）

submission 23d 的發現：完全不用合成資料（K 組）時，refutes 判成 NEI 的錯誤由 172 降到 123，但 NEI 的 recall 由 0.81 降到 0.71：
合成 NEI 把模型推向 NEI，原始資料把它拉離 NEI。23d 同時拿掉了合成 NEI 與合成 refutes；本次**只拿掉合成 NEI**（全部換成原始 NEI 資料的重複，筆數不變），合成 refutes 保留，分開兩者的效果。

**事先固定**：J 組＝H 方式、seed 2030（與 H 組相同）、N 組的資料但合成 NEI（移除證據、部分證據）全部換成原始 NEI 的重複。
最終預測＝submission 22 的組合中 H 組換成 J 組（與 23d 相同的設計，H／25 的 J／本次／23d 的 K：合成 NEI 100%／50%／0%／0%（K 也沒有合成 refutes））。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md("## 1. 套件與參數\n\n單張 24 GB GPU；J 組兩個模型依序訓練，約 2.5 小時。`SUB25B_SMOKE=1` 是快速測試。")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料：原本的（L、N 組，讀取快取用）＋J 組（合成 NEI 減半）")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(KDATA_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：J 組新訓練；L、N、R、H、P 讀取快取")
code(LLM_CELL)
code(M_CELL)
md("## 6. 彙整與驗證")
code(EVAL_CELL)
md("## 7. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 25b

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22 的組合中，H 組換成只用作業提供的訓練資料（沒有合成資料）訓練的 K 組，證據沿用 submission 20c。

## References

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
