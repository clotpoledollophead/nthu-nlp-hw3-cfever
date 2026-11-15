# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission28.ipynb: a larger predeclared ensemble (24e + every other warm-up group).

Since 24e, single changes have moved dev by about +/-7 claims and public by about +/-0.002: seed noise. More voters reduce
that noise. Predeclared (fixed before scoring this combination): a + L + M + H + P + W + K + X + Y = 24e's 14 models plus the
other OCNLI-warm-up groups trained since (K: 26b, seed 2034; X, Y: 27b, REFUTES-derived synthetic NEI dropped). The diff-hint
groups (27d/27e) and the REFUTES-weight groups (27c) are separate experiments and stay out. No training: all from caches (CPU).
References: 24e, 27, 27b. Upload rule: dynamic (current_best.json + 15).
Run from the project root:  python analysis/notebook_builders/build_nb28.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission28.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb27b.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb27b.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
code_idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
src = ["".join(cells[i]["source"]) for i in code_idx]
PARAM, LLM, EVAL = 0, 7, 9


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


src[PARAM] = swap(src[PARAM], 'EXPERIMENT_TAG = "submission-27b"', 'EXPERIMENT_TAG = "submission-28"')
src[PARAM] = swap(src[PARAM], 'SMOKE = os.environ.get("SUB27B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB28_SMOKE") == "1"')
src[LLM] = swap(src[LLM], 'assert SMOKE or run_group in ("X", "Y")', 'assert SMOKE')
src[EVAL] = swap(src[EVAL], 'PRIMARY = f"submission 27b（本次，{ENCODER}＋L＋M＋X＋Y）"',
                 'SUB27B = f"submission 27b（{ENCODER}＋L＋M＋X＋Y）"\n'
                 'PRIMARY = f"submission 28（本次，{ENCODER}＋L＋M＋{V}＋P＋W＋K＋X＋Y）"')
src[EVAL] = swap(src[EVAL], 'PRIMARY: ENCODER + "LMXY", "X 單獨": "X", "Y 單獨": "Y", "W 單獨": "W", "K 單獨": "K"}',
                 'SUB27B: ENCODER + "LMXY", PRIMARY: ENCODER + "LM" + V + "PWKXY"}')
src[EVAL] = swap(src[EVAL], 'for g in ("X", "Y", "W", "K"):', 'for g in ("W", "K", "X", "Y"):')
src[EVAL] = swap(src[EVAL], '    for name in (SUB27, PRIMARY, "X 單獨", "W 單獨"):',
                 '    sub27b_diag = json.loads(find_output("submission-27b-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub27b_key = next(k for k in sub27b_diag if k.startswith("submission 27b（本次"))\n'
                 '    assert sub27b_diag[sub27b_key]["strict_hits"] == metrics[SUB27B]["strict_hits"], "無法重現 submission 27b 的結果"\n'
                 '    for name in (SUB24E, SUB27, SUB27B, PRIMARY):')
for i, text in zip(code_idx, src):
    cells[i]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 28 — 較大的事先固定組合（24e＋其餘所有 warm-up 組）

自 24e 以來，單一改變讓 dev 變動約 ±7 題、public 約 ±0.002，大多是 seed 的雜訊。投票者越多，雜訊越小。

**事先固定**（在看到這個組合的分數之前）：最終預測＝a＋L＋M＋H＋P＋W＋K＋X＋Y，即 24e 的 14 個模型，
加上之後訓練的其餘 OCNLI warm-up 組（K：26b，seed 2034；X、Y：27b，去掉由 refutes claim 產生的合成 NEI）。
差異提示組（27d／27e）與 refutes 加權組（27c）是另外的實驗，不納入。不需要訓練：全部讀取快取（CPU）。
參考：24e、27、27b。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
set_md(1, "## 1. 套件與參數\n\n不需要 GPU 訓練：所有模型的機率都讀取快取。")
llm_md = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 5."))
set_md(llm_md, "## 5. Mini LLM 分類器：全部讀取快取")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"])
text = text.replace("# Report — Submission 27b", "# Report — Submission 28", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + ("**方法**：submission 24e 的組合（20f 的 encoder＋L＋M＋H＋P＋W），加上其餘以 OCNLI warm-up 訓練的 LoRA mini LLM 組："
                       "K（seed 2034）與 X、Y（訓練資料不含由 refutes claim 產生的合成 NEI），共 18 個模型平均；證據沿用 submission 20c。") + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
