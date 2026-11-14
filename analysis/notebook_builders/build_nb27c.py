# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission27c.ipynb: 27's layout, with W/K retrained with a heavier REFUTES loss.

REFUTES -> NEI is the largest error (~165-170 on dev) and REFUTES recall has stayed at 0.745-0.746 since sub 22. Moving the
REFUTES/NEI boundary at prediction time overfits dev (claim-only subtraction: -2.9 held-out), so it is moved at training time
instead, with a predeclared class weight: cross-entropy weight 1.3 on REFUTES, 1.0 on SUPPORTS / NEI (CFEVER training only;
the OCNLI warm-up is unweighted). Data are N's data, unchanged (27b tests the data change separately).
Groups E (seed 2030) and F (seed 2034): W's recipe + the class weight. Final (predeclared): a + L + M + E + F.
References: 27 (a + L + M + W + K), 24e, E alone, W alone; REFUTES -> NEI reported for each.
Upload rule: dynamic (current_best.json + 15).
--train-only F builds a helper notebook that trains only group F on a second GPU; the main notebook then runs with
SUB27C_WAIT_FOR=F and waits for F's cache.
Run from the project root:  python analysis/notebook_builders/build_nb27c.py [--force] [--out PATH] [--train-only F]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

TRAIN_ONLY = sys.argv[sys.argv.index("--train-only") + 1] if "--train-only" in sys.argv else None
default = f"_train27c_{TRAIN_ONLY}.ipynb" if TRAIN_ONLY else "NLP_HW3_NTHU_115065538_submission27c.ipynb"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(default)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb26b.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb26b.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    cells_src = json.loads(path.read_text(encoding="utf-8"))["cells"]
src = ["".join(c["source"]) for c in cells_src if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, OCNLI_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-26b"', 'EXPERIMENT_TAG = "submission-27c"')
PARAM_CELL = swap(PARAM_CELL, 'WARMUP_LABELS = {"entailment", "contradiction"}',
                  'E_PREFIX, F_PREFIX = "sub27cE", "sub27cF"   # E、F 組（本次）：W 方式＋refutes 類別加權、seed 2030／2034\n'
                  'REFUTES_WEIGHT = 1.3               # 事先固定：CFEVER 訓練時 refutes 類別的 loss 權重（supports、NEI 為 1.0）\n'
                  'WARMUP_LABELS = {"entailment", "contradiction"}')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB26B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB27C_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, W_PREFIX, K_PREFIX = (\n'
                  '        240, "submission-26b-smoke", "sub26bsmokeN", "sub26bsmokeP", "sub26bsmokeW", "sub26bsmoke")',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, W_PREFIX, K_PREFIX, E_PREFIX, F_PREFIX = (\n'
                  '        240, "submission-27c-smoke", "sub27csmokeN", "sub27csmokeP", "sub27csmokeW", "sub27csmokeK", "sub27csmokeE", "sub27csmokeF")')

WEIGHT_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# E、F 組：W 方式（HN）＋CFEVER 訓練時 refutes 類別加權（OCNLI warm-up 不加權）。
CLASS_WEIGHTS = [1.0] * len(label_to_id)
CLASS_WEIGHTS[label_to_id["REFUTES"]] = REFUTES_WEIGHT
RECIPE_FP["HNW"] = RECIPE_FP["HN"] + ("class weights", tuple(CLASS_WEIGHTS))
print("E、F 組的類別權重：", dict(zip(label_to_id, CLASS_WEIGHTS)))
'''

LLM_CELL = swap(LLM_CELL, "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None, epochs=None):",
                "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None, epochs=None, class_weights=None):")
LLM_CELL = swap(LLM_CELL, "                loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)\n",
                "                loss = torch.nn.functional.cross_entropy(   # E、F 組：refutes 類別加權\n"
                "                    logits.float(), batch_targets,\n"
                "                    weight=None if class_weights is None else torch.tensor(class_weights, device=logits.device))\n")
LLM_CELL = swap(LLM_CELL, 'if run_recipe in ("H", "HN"):', 'if run_recipe in ("H", "HN", "HNW"):')
LLM_CELL = swap(LLM_CELL, 'if run_recipe in ("H", "HN") else {}', 'if run_recipe in ("H", "HN", "HNW") else {}')
LLM_CELL = swap(LLM_CELL, 'if run_recipe == "HN" and not', 'if run_recipe in ("HN", "HNW") and not')
LLM_CELL = swap(LLM_CELL, ' if run_recipe == "R" else {}))',
                ' if run_recipe == "R" else {}),\n'
                '                                  **({"class_weights": CLASS_WEIGHTS} if run_recipe == "HNW" else {}))')
LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("K", "HN", K_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次：同樣方式、seed 2034',
                'LLM_RUNS.append(("K", "HN", K_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # submission 26b（讀取快取）\n'
                'LLM_RUNS.append(("E", "HNW", E_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
                'LLM_RUNS.append(("F", "HNW", F_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次'
                + (f'\nLLM_RUNS = [r for r in LLM_RUNS if r[0] not in ("E", "F") or r[0] == "{TRAIN_ONLY}"]   # 只訓練 {TRAIN_ONLY} 組（第二張 GPU）'
                   if TRAIN_ONLY else ''))
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "K"', 'assert SMOKE or run_group in ("E", "F")')
LLM_CELL = swap(LLM_CELL, "        if cache_path.exists():\n",
                "        if os.environ.get(\"SUB27C_WAIT_FOR\") == run_group:   # 這一組由另一張 GPU 訓練：等它的快取\n"
                "            while not cache_path.exists():\n"
                "                time.sleep(60)\n"
                "            time.sleep(30)\n"
                "        if cache_path.exists():\n")

EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 26b（本次，{ENCODER}＋L＋M＋{V}＋P＋W＋K）"',
                 'SUB27 = f"submission 27（{ENCODER}＋L＋M＋W＋K）"\n'
                 'PRIMARY = f"submission 27c（本次，{ENCODER}＋L＋M＋E＋F）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", SUB24E: ENCODER + "LM" + V + "PW", SUB27: ENCODER + "LMWK",
        PRIMARY: ENCODER + "LMEF", "E 單獨": "E", "F 單獨": "F", "W 單獨": "W", "K 單獨": "K"}
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("K", "W", V):', 'for g in ("E", "F", "W", "K"):')
EVAL_CELL = swap(EVAL_CELL, '    assert sub24e_diag[sub24e_key]["strict_hits"] == metrics[SUB24E]["strict_hits"], "無法重現 submission 24e 的結果"',
                 '    assert sub24e_diag[sub24e_key]["strict_hits"] == metrics[SUB24E]["strict_hits"], "無法重現 submission 24e 的結果"\n'
                 '    sub27_diag = json.loads(find_output("submission-27-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub27_key = next(k for k in sub27_diag if k.startswith("submission 27（本次"))\n'
                 '    assert sub27_diag[sub27_key]["strict_hits"] == metrics[SUB27]["strict_hits"], "無法重現 submission 27 的結果"\n'
                 'nei_i, ref_i = label_to_id["NOT ENOUGH INFO"], label_to_id["REFUTES"]\n'
                 'for name in (SUB27, PRIMARY, "E 單獨", "W 單獨"):\n'
                 '    pred = group_mean(arms[name], "dev").argmax(1)\n'
                 '    metrics[name]["refutes_to_nei"] = int(((gold_ids == ref_i) & (pred == nei_i)).sum())\n'
                 '    metrics[name]["nei_to_refutes"] = int(((gold_ids == nei_i) & (pred == ref_i)).sum())\n'
                 '    print(f"  {name}: refutes→NEI {metrics[name][\'refutes_to_nei\']}，NEI→refutes {metrics[name][\'nei_to_refutes\']}")')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 27c — refutes 類別加權（E、F 組）

refutes 判成 NEI 是最大的錯誤（dev 約 165–170），refutes 的 recall 自 submission 22 起一直是 0.745–0.746。
在預測時調整 refutes／NEI 的界線會過度配合 dev（claim-only 相減：留出的一半平均 −2.9），所以改在訓練時調整，且事先固定：
CFEVER 訓練的 cross-entropy 中 refutes 類別權重 1.3（supports、NEI 為 1.0；OCNLI warm-up 不加權）。資料與 N 組相同（27b 另外測試資料的改變）。

**事先固定**：E、F 組＝W 方式（H＋只用 entailment／contradiction 的 OCNLI warm-up）＋上述類別權重、seed 2030／2034。
最終預測＝a＋L＋M＋E＋F（與 submission 27 相同的組合，W、K 換成 E、F）。參考：27、24e、E 單獨、W 單獨；各自的 refutes→NEI。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md("## 1. 套件與參數\n\nE、F 組各兩個模型（各含 OCNLI warm-up）；兩張 GPU 平行約 3.5 小時。`SUB27C_SMOKE=1` 是快速測試。")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）＋OCNLI（不含 neutral）＋E、F 組的類別權重")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(OCNLI_CELL)
code(WEIGHT_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：E、F 組新訓練；其餘讀取快取")
code(LLM_CELL)
if not TRAIN_ONLY:
    code(M_CELL)
    md("## 6. 彙整與驗證")
    code(EVAL_CELL)
    md("## 7. 產生 submission.csv")
    code(CSV_CELL)
    md("""
# Report — Submission 27c

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：20f 的 encoder＋L＋M，加上兩組以「只用 entailment／contradiction 的 OCNLI warm-up」訓練、且 CFEVER 訓練時 refutes 類別 loss 權重 1.3 的 LoRA mini LLM（E：seed 2030；F：seed 2034），證據沿用 submission 20c。

## References

- Cui et al., *Class-Balanced Loss Based on Effective Number of Samples*, CVPR 2019（類別加權的 cross-entropy）。
- Hu et al., *OCNLI*, Findings of EMNLP 2020；Lin et al., *CFEVER*, AAAI 2024；Hu et al., *LoRA*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
