# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission23.ipynb.

Submission 23: train an LLM group on evidence in shuffled page order.
22f showed the LLM members depend on the proof coming first: reversing the evidence page order changed about 1,000 of
~2,600 changeable dev predictions per model, mostly to NEI. The training recipe always puts gold sentences first
(gold_first_evidence). Re-ordering training evidence by reranker rank would change only 4.8% of training contexts
(the train rerankers put gold first for 87% of claims), so instead each training context's pages are put in a random
(seeded) order; sentences inside a page keep their order. The model must find the proof wherever it is.
Group O = 22's chosen recipe (H), N's data with shuffled page order, seed 2030 (same as H): O vs H isolates the order.
Test-time evidence is unchanged (rank order).
Final (predeclared): 22's final + O. Upload rule: dynamic (current_best.json + 15).
Code cells come from the 22 builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb23.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission23.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb22.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb22.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-22"', 'EXPERIMENT_TAG = "submission-23"')
PARAM_CELL = swap(PARAM_CELL, 'P_PREFIX, P_SEED = "sub22", 2034  # P 組（本次）：選出的訓練方式＋新的 seed',
                  'P_PREFIX, P_SEED = "sub22", 2034  # P 組（submission 22）：讀取快取\n'
                  'O_PREFIX = "sub23"                 # O 組（本次）：選出的訓練方式、N 組的資料但證據頁面順序打亂、seed 2030（與 H 組相同）')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB22_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB23_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX = 240, "submission-22-smoke", "sub22smokeN", "sub22smoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, O_PREFIX = 240, "submission-23-smoke", "sub23smokeN", "sub23smokeP", "sub23smoke"')

# ---- O group's training data (new cell after the partial-NEI cell) ----
ODATA_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# O 組的訓練資料：與 N 組逐筆相同（同樣的 claim、證據句、標籤），只把每筆證據的「頁面順序」打亂（固定 seed；同一頁內的句子順序不變）。
# 22f 顯示模型很依賴「證據在最前面」：原本的訓練資料總是把標準證據放在第一個（gold_first_evidence）。
_plain_build_context = build_context
def shuffled_build_context(evidence):
    pages = list(dict.fromkeys(page for page, _ in evidence))
    random.Random(f"{SEED}-order-" + json.dumps(evidence, ensure_ascii=False)).shuffle(pages)
    return _plain_build_context([e for page in pages for e in evidence if e[0] == page])

build_context = shuffled_build_context   # build_training 內部用全域的 build_context
try:
    o_claims, o_contexts, o_targets = build_training(train_df, train_ranked, partial_nei=True)
finally:
    build_context = _plain_build_context
if TRAIN_LIMIT:   # 與 N 組相同的抽樣
    picked = random.Random(SEED).sample(range(len(o_claims)), TRAIN_LIMIT)
    o_claims, o_contexts, o_targets = ([column[j] for j in picked] for column in (o_claims, o_contexts, o_targets))
assert o_claims == nei_claims and o_targets == nei_targets, "O 組的 claim／標籤必須與 N 組逐筆相同"
assert all(sorted(a.split(" ")) == sorted(b.split(" ")) for a, b in zip(o_contexts, nei_contexts)), "O 組只能改變順序"
changed = sum(a != b for a, b in zip(o_contexts, nei_contexts))
print(f"O 組訓練筆數：{len(o_claims)}；證據順序與 N 組不同：{changed} 筆（{changed / len(o_claims):.1%}）")
'''

# ---- LLM cell: P from cache, O new ----
LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # 本次',
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # submission 22（讀取快取）\n'
                'LLM_RUNS.append(("O", CHOSEN_RECIPE, O_PREFIX, CLS_SEED, o_claims, o_contexts, o_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次（只在 20c 證據上推論）')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "P", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c"',
                'assert SMOKE or run_group == "O", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c／22"')

# ---- evaluation: 22's final + O ----
EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 22（本次，{ENCODER}＋L＋M＋{V}＋P）"',
                 'SUB22 = f"submission 22（{ENCODER}＋L＋M＋{V}＋P）"\n'
                 'PRIMARY = f"submission 23（本次，{ENCODER}＋L＋M＋{V}＋P＋O）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", PRIMARY: ENCODER + "LM" + V + "PO",
        f"O 取代 {V}（參考）": ENCODER + "LMOP", "O 單獨": "O", f"{V} 單獨": V}
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("P", V):', 'for g in ("O", V):')
EVAL_CELL = swap(EVAL_CELL, '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"',
                 '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"\n'
                 '    sub22_diag = json.loads(find_output("submission-22-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub22_key = next(k for k in sub22_diag if k.startswith("submission 22（本次"))\n'
                 '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"')
# 順序敏感度（診斷）：O 組與 H 組在「頁面反轉」的 dev 證據上的預測改變幾題，需另外推論，這裡不做；只比較兩組在一般順序上的表現。

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 23 — 證據頁面順序打亂後訓練（O 組）

**動機**：submission 22f 把證據的頁面順序反轉後，每個 LLM 成員約有 1,000 題（約 2,600 題可改變的題目中）預測改變，多半改成 NEI：
模型學會了「證明在最前面」。原因是訓練資料總是把標準證據放在第一個（`gold_first_evidence`）。
改用 re-ranker 的名次排序只會改變 4.8% 的訓練資料（訓練集上 re-ranker 把標準證據排第一的比例是 87%），
因此本次把每筆訓練資料的**頁面順序隨機打亂**（固定 seed；同一頁內的句子順序不變），讓模型必須讀完全部的證據。

**事先固定**：

1. **O 組**：submission 22 選出的訓練方式（H）、N 組的資料（只改順序，claim／證據句／標籤逐筆相同）、seed 2030（與 H 組相同），
   因此 O 與 H 只差在訓練證據的順序。測試時的證據順序不變（re-ranker 的名次）。
2. **最終預測**：submission 22 的最終預測＋O 組。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md("""
## 1. 套件與參數

單張 24 GB GPU；O 組兩個模型依序訓練，約 2.5 小時。`SUB23_SMOKE=1` 是快速測試（N、P、O 組只用 240 筆訓練資料）。
""")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）＋O 組（頁面順序打亂）")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(ODATA_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：O 組新訓練；L、N、R、H、P 讀取快取")
code(LLM_CELL)
code(M_CELL)
md("## 6. 彙整與驗證")
code(EVAL_CELL)
md("## 7. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 23

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22 的組合，加上以「證據頁面順序打亂」的訓練資料訓練的 LoRA mini LLM（O 組），證據沿用 submission 20c。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- Tang et al., *Found in the Middle: Permutation Self-Consistency*, NAACL 2024（順序偏差；submission 22f 的測試時平均失敗，本次改在訓練時處理）。
- Wang, Aitchison & Rudolph, *LoRA ensembles for large language model fine-tuning*, arXiv:2310.00035；Hu et al., *LoRA*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
