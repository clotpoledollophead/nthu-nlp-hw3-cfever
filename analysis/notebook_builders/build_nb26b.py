# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission26b.ipynb.

Submission 26b: a second seed of 24e's recipe. 24e (22 + W, W = H recipe + OCNLI warm-up on entailment/contradiction
only) scored 2341 dev strict, the first run above 22 (2337); W alone 2305 vs H alone 2302. Adding another seed of a good
recipe has been our most reliable small gain (P, a second seed of H, added +3 in sub 22).
Group K = exactly W's recipe and data, seed 2034 (P's seed). W is read from 24e's cache.
Final (predeclared): 22 + W + K. References: 24e (22 + W), both H-recipe groups replaced (H -> W, P -> K), K alone.
Upload rule: dynamic (current_best.json + 15).
Code cells come from the 24e builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb26b.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission26b.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb24e.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb24e.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    cells_src = json.loads(path.read_text(encoding="utf-8"))["cells"]
src = ["".join(c["source"]) for c in cells_src if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, OCNLI_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-24e"', 'EXPERIMENT_TAG = "submission-26b"')
PARAM_CELL = swap(PARAM_CELL, 'WARMUP_LABELS = {"entailment", "contradiction"}',
                  'K_PREFIX = "sub26b"                # K 組（本次）：W 組的方式（24e）、seed 2034（與 P 組相同）\n'
                  'WARMUP_LABELS = {"entailment", "contradiction"}')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB24E_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB26B_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, W_PREFIX = 240, "submission-24e-smoke", "sub24esmokeN", "sub24esmokeP", "sub24esmoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, W_PREFIX, K_PREFIX = (\n'
                  '        240, "submission-26b-smoke", "sub26bsmokeN", "sub26bsmokeP", "sub26bsmokeW", "sub26bsmoke")')

LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("W", "HN", W_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次',
                'LLM_RUNS.append(("W", "HN", W_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # submission 24e（讀取快取）\n'
                'LLM_RUNS.append(("K", "HN", K_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次：同樣方式、seed 2034')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "W"', 'assert SMOKE or run_group == "K"')

EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 24e（本次，{ENCODER}＋L＋M＋{V}＋P＋W）"',
                 'SUB24E = f"submission 24e（{ENCODER}＋L＋M＋{V}＋P＋W）"\n'
                 'PRIMARY = f"submission 26b（本次，{ENCODER}＋L＋M＋{V}＋P＋W＋K）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", SUB24E: ENCODER + "LM" + V + "PW", PRIMARY: ENCODER + "LM" + V + "PWK",
        f"{V}→W、P→K（參考）": ENCODER + "LMWK", "K 單獨": "K", "W 單獨": "W", f"{V} 單獨": V}
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("W", V):', 'for g in ("K", "W", V):')
EVAL_CELL = swap(EVAL_CELL, '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"',
                 '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"\n'
                 '    sub24e_diag = json.loads(find_output("submission-24e-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub24e_key = next(k for k in sub24e_diag if k.startswith("submission 24e（本次"))\n'
                 '    assert sub24e_diag[sub24e_key]["strict_hits"] == metrics[SUB24E]["strict_hits"], "無法重現 submission 24e 的結果"')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 26b — 24e 的方式再加一個 seed（K 組）

submission 24e（22＋W；W＝H 方式＋只用 entailment／contradiction 的 OCNLI warm-up）dev strict 2341，是第一個高於 22（2337）的結果；
W 單獨 2305 也高於 H 單獨 2302。同一個好方式再加一個 seed 是我們最穩定的小幅進步（submission 22 的 P 組＋3）。

**事先固定**：K 組＝與 W 組完全相同的方式與資料、seed 2034（與 P 組相同）；W 組讀取 24e 的快取。
最終預測＝submission 22＋W＋K。參考：24e（22＋W）、兩組 H 方式都換成 W 方式（H→W、P→K）、K 單獨。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md("## 1. 套件與參數\n\n單張 24 GB GPU；K 組兩個模型依序訓練（各含 OCNLI warm-up），約 3.5 小時。`SUB26B_SMOKE=1` 是快速測試。")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）＋OCNLI（不含 neutral）")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(OCNLI_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：K 組新訓練；W 組讀取 24e 的快取；L、N、R、H、P 讀取快取")
code(LLM_CELL)
code(M_CELL)
md("## 6. 彙整與驗證")
code(EVAL_CELL)
md("## 7. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 26b

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22 的組合，加上兩組以「只用 entailment／contradiction 的 OCNLI warm-up」再訓練的 LoRA mini LLM（W：seed 2030，submission 24e；K：seed 2034），證據沿用 submission 20c。

## References

- Hu et al., *OCNLI*, Findings of EMNLP 2020；Wang, Aitchison & Rudolph, *LoRA ensembles*, arXiv:2310.00035。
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
