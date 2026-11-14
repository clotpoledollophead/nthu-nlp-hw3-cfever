# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission27b.ipynb: 27's layout, with W/K retrained without REFUTES-derived synthetic NEI.

Synthetic NEI (evidence removed / partial evidence) built from a REFUTES claim keeps a claim that disagrees with the page and
labels it NEI, which is the REFUTES -> NEI confusion itself (Qiu, Han & Huang, arXiv:2605.26663: how NEI is built decides what
is learned). Sub 25/25b cut ALL synthetic NEI and lost NEI recall one-for-one; here only the REFUTES-derived ones are dropped,
with no replacement (the NEI count shrinks by that amount).
Groups X (seed 2030) and Y (seed 2034): W's recipe (H + no-neutral OCNLI warm-up), N's data minus REFUTES-derived synthetic NEI.
Final (predeclared): a + L + M + X + Y. References: 27 (a + L + M + W + K), 24e, X alone, W alone.
Upload rule: dynamic (current_best.json + 15).
--train-only Y builds a helper notebook that trains only group Y (cells up to the LLM cell), for a second GPU; the queue then
runs the main notebook with SUB27B_WAIT_FOR=Y so it waits for Y's cache instead of training Y itself.
Run from the project root:  python analysis/notebook_builders/build_nb27b.py [--force] [--out PATH] [--train-only Y]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

TRAIN_ONLY = sys.argv[sys.argv.index("--train-only") + 1] if "--train-only" in sys.argv else None
default = f"_train27b_{TRAIN_ONLY}.ipynb" if TRAIN_ONLY else "NLP_HW3_NTHU_115065538_submission27b.ipynb"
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


PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-26b"', 'EXPERIMENT_TAG = "submission-27b"')
PARAM_CELL = swap(PARAM_CELL, 'WARMUP_LABELS = {"entailment", "contradiction"}',
                  'X_PREFIX, Y_PREFIX = "sub27bX", "sub27bY"   # X、Y 組（本次）：W 方式、seed 2030／2034，去掉由 refutes claim 產生的合成 NEI\n'
                  'WARMUP_LABELS = {"entailment", "contradiction"}')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB26B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB27B_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, W_PREFIX, K_PREFIX = (\n'
                  '        240, "submission-26b-smoke", "sub26bsmokeN", "sub26bsmokeP", "sub26bsmokeW", "sub26bsmoke")',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, W_PREFIX, K_PREFIX, X_PREFIX, Y_PREFIX = (\n'
                  '        240, "submission-27b-smoke", "sub27bsmokeN", "sub27bsmokeP", "sub27bsmokeW", "sub27bsmokeK", "sub27bsmokeX", "sub27bsmokeY")')

XDATA_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# X、Y 組的訓練資料：N 組的資料，但「由 refutes claim 產生的合成 NEI」（移除證據、部分證據後標成 NEI）全部去掉，
# 直接去掉、不補（NEI 筆數因此減少）。由 supports claim 產生的合成 NEI 保留。
full_claims, full_contexts, full_targets = build_training(train_df, train_ranked, partial_nei=True)
originals = [row.claim for row in train_df.reset_index(drop=True).itertuples()
             if row.label.upper() == "NOT ENOUGH INFO" or find_gold_group(row) is not None]
n_original = len(originals)
assert full_claims[:n_original] == originals, "原始資料應排在最前面、順序與 train.jsonl 相同"
nei_id = label_to_id["NOT ENOUGH INFO"]
source_labels = collections.defaultdict(set)
for row in train_df.itertuples():
    source_labels[row.claim].add(row.label.upper())
synthetic_nei = [j for j in range(n_original, len(full_claims)) if full_targets[j] == nei_id]
source_kind = collections.Counter("/".join(sorted(source_labels.get(full_claims[j], {"?"}))) for j in synthetic_nei)
print("合成 NEI 的來源 claim 標籤：", dict(source_kind))
assert "?" not in source_kind, "每一筆合成 NEI 的 claim 應來自 train"
from_refutes = {j for j in synthetic_nei if "REFUTES" in source_labels[full_claims[j]]}
kept = [j for j in range(len(full_claims)) if j not in from_refutes]
x_claims, x_contexts, x_targets = ([column[j] for j in kept] for column in (full_claims, full_contexts, full_targets))
print(f"X、Y 組：合成 NEI {len(synthetic_nei)} 筆，其中由 refutes claim 產生的 {len(from_refutes)} 筆直接去掉（不補）；"
      f"總筆數 {len(full_claims)} → {len(x_claims)}", {labels[k]: v for k, v in sorted(collections.Counter(x_targets).items())})
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(x_claims)), TRAIN_LIMIT)
    x_claims, x_contexts, x_targets = ([column[j] for j in picked] for column in (x_claims, x_contexts, x_targets))
'''

LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("K", "HN", K_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次：同樣方式、seed 2034',
                'LLM_RUNS.append(("K", "HN", K_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # submission 26b（讀取快取）\n'
                'LLM_RUNS.append(("X", "HN", X_PREFIX, CLS_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
                'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次'
                + (f'\nLLM_RUNS = [r for r in LLM_RUNS if r[0] not in ("X", "Y") or r[0] == "{TRAIN_ONLY}"]   # 只訓練 {TRAIN_ONLY} 組（第二張 GPU）'
                   if TRAIN_ONLY else ''))
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "K"', 'assert SMOKE or run_group in ("X", "Y")')
LLM_CELL = swap(LLM_CELL, "        if cache_path.exists():\n",
                "        if os.environ.get(\"SUB27B_WAIT_FOR\") == run_group:   # 這一組由另一張 GPU 訓練：等它的快取\n"
                "            while not cache_path.exists():\n"
                "                time.sleep(60)\n"
                "            time.sleep(30)\n"
                "        if cache_path.exists():\n")

EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 26b（本次，{ENCODER}＋L＋M＋{V}＋P＋W＋K）"',
                 'SUB27 = f"submission 27（{ENCODER}＋L＋M＋W＋K）"\n'
                 'PRIMARY = f"submission 27b（本次，{ENCODER}＋L＋M＋X＋Y）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", SUB24E: ENCODER + "LM" + V + "PW", SUB27: ENCODER + "LMWK",
        PRIMARY: ENCODER + "LMXY", "X 單獨": "X", "Y 單獨": "Y", "W 單獨": "W", "K 單獨": "K"}
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("K", "W", V):', 'for g in ("X", "Y", "W", "K"):')
EVAL_CELL = swap(EVAL_CELL, '    assert sub24e_diag[sub24e_key]["strict_hits"] == metrics[SUB24E]["strict_hits"], "無法重現 submission 24e 的結果"',
                 '    assert sub24e_diag[sub24e_key]["strict_hits"] == metrics[SUB24E]["strict_hits"], "無法重現 submission 24e 的結果"\n'
                 '    sub27_diag = json.loads(find_output("submission-27-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub27_key = next(k for k in sub27_diag if k.startswith("submission 27（本次"))\n'
                 '    assert sub27_diag[sub27_key]["strict_hits"] == metrics[SUB27]["strict_hits"], "無法重現 submission 27 的結果"\n'
                 '    nei_i, ref_i = label_to_id["NOT ENOUGH INFO"], label_to_id["REFUTES"]\n'
                 '    for name in (SUB27, PRIMARY, "X 單獨", "W 單獨"):\n'
                 '        pred = group_mean(arms[name], "dev").argmax(1)\n'
                 '        metrics[name]["refutes_to_nei"] = int(((gold_ids == ref_i) & (pred == nei_i)).sum())\n'
                 '        print(f"  {name}: refutes→NEI {metrics[name][\'refutes_to_nei\']}")')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 27b — 去掉由 refutes claim 產生的合成 NEI（X、Y 組）

合成 NEI（移除證明句後標成 NEI）若來自 refutes claim，等於教模型「與頁面不一致、但沒有證明句 → NEI」，正是 refutes 判成 NEI 的錯誤
（Qiu, Han & Huang：NEI 的建構方式決定模型學到什麼）。25／25b 減少全部合成 NEI，NEI recall 等量下降；本次只去掉由 refutes claim 產生的，
直接去掉、不補（NEI 筆數因此減少），由 supports claim 產生的合成 NEI 保留。

**事先固定**：X、Y 組＝W 方式（H＋只用 entailment／contradiction 的 OCNLI warm-up）、seed 2030／2034、上述資料。
最終預測＝a＋L＋M＋X＋Y（與 submission 27 相同的組合，W、K 換成 X、Y）。參考：27、24e、X 單獨、W 單獨。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md("## 1. 套件與參數\n\nX、Y 組各兩個模型（各含 OCNLI warm-up）；兩張 GPU 平行約 3.5 小時。`SUB27B_SMOKE=1` 是快速測試。")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）＋OCNLI（不含 neutral）＋X、Y 組的資料")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(OCNLI_CELL)
code(XDATA_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：X、Y 組新訓練；其餘讀取快取")
code(LLM_CELL)
if not TRAIN_ONLY:
    code(M_CELL)
    md("## 6. 彙整與驗證")
    code(EVAL_CELL)
    md("## 7. 產生 submission.csv")
    code(CSV_CELL)
    md("""
# Report — Submission 27b

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：20f 的 encoder＋L＋M，加上兩組以「只用 entailment／contradiction 的 OCNLI warm-up」訓練、且訓練資料不含由 refutes claim 產生之合成 NEI 的 LoRA mini LLM（X：seed 2030；Y：seed 2034），證據沿用 submission 20c。

## References

- Qiu, Han & Huang, *Evidence Absence Is Not Evidence Insufficiency: Diagnosing NEI Construction Artifacts in Fact Verification*, Findings of EMNLP 2026。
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
