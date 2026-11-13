# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission23c.ipynb.

Submission 23c: an LLM ensemble that is order-robust throughout ("Lost in the Middle", Liu et al., TACL 2024: LLMs
use information at the start of the context best; 22f showed our members rely on the proof coming first).
Sub 23 trains O = H's recipe/data/seed with shuffled page order. 23c adds Y = the same for P (seed 2034), so both
H-recipe groups have a shuffled-order twin.
Final (predeclared): encoder + L + M + O + Y, i.e. 22's final with H -> O and P -> Y. Upload rule: dynamic.
23c trains Y first, then waits for sub 23 and reads O's cache (asserting it reproduces 23's reported score).
Code cells come from the 23 builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb23c.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission23c.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb23.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb23.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, ODATA_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-23"', 'EXPERIMENT_TAG = "submission-23c"')
PARAM_CELL = swap(PARAM_CELL, 'O_PREFIX = "sub23"                 # O 組（本次）：選出的訓練方式、N 組的資料但證據頁面順序打亂、seed 2030（與 H 組相同）',
                  'O_PREFIX = "sub23"                 # O 組（submission 23）：H 的順序打亂版本；讀取快取\n'
                  'Y_PREFIX = "sub23c"                # Y 組（本次）：P 的順序打亂版本（選出的訓練方式、順序打亂的資料、seed 2034）')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB23_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB23C_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, O_PREFIX = 240, "submission-23-smoke", "sub23smokeN", "sub23smokeP", "sub23smoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, O_PREFIX, Y_PREFIX = (\n'
                  '        240, "submission-23c-smoke", "sub23csmokeN", "sub23csmokeP", "sub23csmokeO", "sub23csmoke")')

# ---- LLM cell: Y new (first), then O from 23's cache ----
LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("O", CHOSEN_RECIPE, O_PREFIX, CLS_SEED, o_claims, o_contexts, o_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次（只在 20c 證據上推論）',
                'LLM_RUNS.append(("Y", CHOSEN_RECIPE, Y_PREFIX, P_SEED, o_claims, o_contexts, o_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次：P 的順序打亂版本\n'
                'LLM_RUNS.append(("O", CHOSEN_RECIPE, O_PREFIX, CLS_SEED, o_claims, o_contexts, o_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # submission 23（讀取快取）')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "O", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c／22"',
                'assert SMOKE or run_group == "Y", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c／22／23"')
LLM_CELL = swap(LLM_CELL,
                "    llm_probs = run_probs.setdefault(run_group, {})\n",
                "    llm_probs = run_probs.setdefault(run_group, {})\n"
                "    if run_group == \"O\" and not SMOKE:   # submission 23 的 O 組：等 23 跑完後讀取它的快取\n"
                "        while find_output(\"submission-23-dev-diagnostics.json\") is None:\n"
                "            print(\"等待 submission 23 完成…\", flush=True)\n"
                "            time.sleep(300)\n")

# ---- evaluation: H -> O, P -> Y ----
EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 23（本次，{ENCODER}＋L＋M＋{V}＋P＋O）"',
                 'SUB23 = f"submission 23（{ENCODER}＋L＋M＋{V}＋P＋O）"\n'
                 'PRIMARY = f"submission 23c（本次，{ENCODER}＋L＋M＋O＋Y；H、P 換成順序打亂的版本）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", SUB23: ENCODER + "LM" + V + "PO", PRIMARY: ENCODER + "LMOY",
        "22＋O＋Y（參考）": ENCODER + "LM" + V + "POY", "O＋Y 單獨": "OY", f"{V}＋P 單獨": V + "P", "Y 單獨": "Y", "P 單獨": "P"}
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("O", V):', 'for g in ("Y", "O", "P", V):')
EVAL_CELL = swap(EVAL_CELL, '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"',
                 '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"\n'
                 '    sub23_diag = json.loads(find_output("submission-23-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub23_key = next(k for k in sub23_diag if k.startswith("submission 23（本次"))\n'
                 '    assert sub23_diag[sub23_key]["strict_hits"] == metrics[SUB23]["strict_hits"], "無法重現 submission 23 的結果"')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 23c — 全部換成「證據順序打亂」訓練的 LLM 組

*Lost in the Middle*（Liu et al., TACL 2024）：LLM 最能利用放在最前面的資訊。submission 22f 顯示我們的模型也一樣依賴
「證明在最前面」，原因是訓練資料總是把標準證據放在第一個。submission 23 以打亂頁面順序的資料重新訓練 H 組（O 組）；
本次對 P 組做同樣的事（Y 組：同樣的訓練方式與資料、seed 2034，只差在順序打亂），讓兩組 H 方式的 LLM 都換成順序打亂的版本。

**事先固定**：最終預測＝encoder 組＋L＋M＋O＋Y（submission 22 的組合中 H 換成 O、P 換成 Y）。
23c 先訓練 Y 組，再等 submission 23 完成、讀取 O 組的快取（並核對能重現 23 的分數）。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md("## 1. 套件與參數\n\n單張 24 GB GPU；Y 組兩個模型依序訓練，約 2.5 小時。`SUB23C_SMOKE=1` 是快速測試。")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）＋頁面順序打亂的版本")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(ODATA_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：Y 組新訓練；O 組讀取 submission 23 的快取；L、N、R、H、P 讀取快取")
code(LLM_CELL)
code(M_CELL)
md("## 6. 彙整與驗證")
code(EVAL_CELL)
md("## 7. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 23c

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22 的組合中，兩組 H 方式的 LoRA mini LLM（H、P）換成以「證據頁面順序打亂」的資料訓練的版本（O、Y），證據沿用 submission 20c。

## References

- Liu et al., *Lost in the Middle: How Language Models Use Long Contexts*, TACL 2024。
- Lin et al., *CFEVER*, AAAI 2024；Wang, Aitchison & Rudolph, *LoRA ensembles*, arXiv:2310.00035；Hu et al., *LoRA*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
