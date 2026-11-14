# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission26e.ipynb: a second seed of 26d's recipe.

Submission 26d = 22 + Q (Q = 24e's no-neutral OCNLI warm-up + numbered evidence + pointer head, seed 2030).
Group G = exactly Q's recipe and data, seed 2034 (P's seed). Q is read from 26d's cache.
Final (predeclared): 22 + Q + G. References: 26d (22 + Q), both H-recipe groups replaced (H -> Q, P -> G), G alone.
Queue only if 26d beats 24e. Upload rule: dynamic (current_best.json + 15).
Code and markdown cells come from the 26d builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb26e.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission26e.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb26d.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb26d.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
code_idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
src = ["".join(cells[i]["source"]) for i in code_idx]
PARAM, LLM, EVAL = 0, 7, 9


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


src[PARAM] = swap(src[PARAM], 'EXPERIMENT_TAG = "submission-26d"', 'EXPERIMENT_TAG = "submission-26e"')
src[PARAM] = swap(src[PARAM], 'POINTER_WEIGHT = 0.5',
                  'G_PREFIX = "sub26e"                # G 組（本次）：與 Q 組（26d）完全相同的方式、seed 2034（與 P 組相同）\n'
                  'POINTER_WEIGHT = 0.5')
src[PARAM] = swap(src[PARAM], 'SMOKE = os.environ.get("SUB26D_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB26E_SMOKE") == "1"')
src[PARAM] = swap(src[PARAM],
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, V_PREFIX = 240, "submission-26d-smoke", "sub26dsmokeN", "sub26dsmokeP", "sub26dsmoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, V_PREFIX, G_PREFIX = (\n'
                  '        240, "submission-26e-smoke", "sub26esmokeN", "sub26esmokeP", "sub26esmokeQ", "sub26esmoke")')

src[LLM] = swap(src[LLM],
                'LLM_RUNS.append(("Q", "HNP", V_PREFIX, CLS_SEED, v_claims, v_contexts, v_targets, inference_fingerprint_v, V_INPUTS))   # 本次',
                'LLM_RUNS.append(("Q", "HNP", V_PREFIX, CLS_SEED, v_claims, v_contexts, v_targets, inference_fingerprint_v, V_INPUTS))   # submission 26d（讀取快取）\n'
                'LLM_RUNS.append(("G", "HNP", G_PREFIX, P_SEED, v_claims, v_contexts, v_targets, inference_fingerprint_v, V_INPUTS))   # 本次：同樣方式、seed 2034')
src[LLM] = swap(src[LLM], 'assert SMOKE or run_group == "Q"', 'assert SMOKE or run_group == "G"')

src[EVAL] = swap(src[EVAL], 'PRIMARY = f"submission 26d（本次，{ENCODER}＋L＋M＋{V}＋P＋Q）"',
                 'SUB26D = f"submission 26d（{ENCODER}＋L＋M＋{V}＋P＋Q）"\n'
                 'PRIMARY = f"submission 26e（本次，{ENCODER}＋L＋M＋{V}＋P＋Q＋G）"')
start, end = src[EVAL].index("arms = {REF20E:"), src[EVAL].index("hits = {}")
src[EVAL] = src[EVAL][:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", SUB26D: ENCODER + "LM" + V + "PQ", PRIMARY: ENCODER + "LM" + V + "PQG",
        f"{V}→Q、P→G（參考）": ENCODER + "LMQG", "G 組單獨": "G", "Q 組單獨": "Q", f"{V} 單獨": V}
''' + src[EVAL][end:]
src[EVAL] = swap(src[EVAL], 'for g in ("Q", V):', 'for g in ("G", "Q", V):')
src[EVAL] = swap(src[EVAL], '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"',
                 '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"\n'
                 '    sub26d_diag = json.loads(find_output("submission-26d-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub26d_key = next(k for k in sub26d_diag if k.startswith("submission 26d（本次"))\n'
                 '    assert sub26d_diag[sub26d_key]["strict_hits"] == metrics[SUB26D]["strict_hits"], "無法重現 submission 26d 的結果"')
for i, text in zip(code_idx, src):
    cells[i]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 26e — 26d 的方式再加一個 seed（G 組）

submission 26d＝22＋Q（Q＝24e 不含 neutral 的 OCNLI warm-up＋證據句編號＋「指出證明句」輸出層、seed 2030）。
同一個好方式再加一個 seed 是我們最穩定的小幅進步（submission 22 的 P 組＋3、26b）。

**事先固定**：G 組＝與 Q 組完全相同的方式與資料、seed 2034（與 P 組相同）；Q 組讀取 26d 的快取。
最終預測＝submission 22＋Q＋G。參考：26d（22＋Q）、兩組 H 方式都換成 Q 方式（H→Q、P→G）、G 單獨。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
set_md(1, "## 1. 套件與參數\n\n單張 24 GB GPU；G 組兩個模型依序訓練（各含 OCNLI warm-up），約 3.5 小時。`SUB26E_SMOKE=1` 是快速測試。")
llm_md = code_idx[LLM] - 1
set_md(llm_md, "## 5. Mini LLM 分類器：G 組新訓練（先 OCNLI、再 CFEVER＋指出證明句）；Q 組讀取 26d 的快取；L、N、R、H、P 讀取快取")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"])
text = swap(text, "# Report — Submission 26d", "# Report — Submission 26e")
text = swap(text, "加上一組先在 OCNLI 上 warm-up、再在 CFEVER 上同時學「指出證明句」與標籤的 LoRA mini LLM（Q 組）",
            "加上兩組先在 OCNLI 上 warm-up、再在 CFEVER 上同時學「指出證明句」與標籤的 LoRA mini LLM（Q：seed 2030，submission 26d；G：seed 2034）")
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
