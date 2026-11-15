# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission27f.ipynb: 24e with its W group replaced by the diff-hinted W (27e's U).

24e = a + L + M + H + P + W (dev 2341, public 0.902: the final pick). 27e's group U is exactly W's recipe, data and seed (2030)
plus the CKIP word/POS diff hint (【差異】盜賊↔知縣　) in training and at inference. So 27f = a + L + M + H + P + U changes only
the hint on 24e's one warm-up group. No training: every group is read from its cache (run after 27e).
Final (predeclared): a + L + M + H + P + U. References: 24e, 27e, U alone, W alone. Upload rule: dynamic (current_best.json + 15).
Run from the project root:  python analysis/notebook_builders/build_nb27f.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission27f.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb27e.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb27e.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
code_idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
src = ["".join(cells[i]["source"]) for i in code_idx]
PARAM, LLM, EVAL = 0, 8, 10


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


src[PARAM] = swap(src[PARAM], 'EXPERIMENT_TAG = "submission-27e"', 'EXPERIMENT_TAG = "submission-27f"')
src[PARAM] = swap(src[PARAM], 'SMOKE = os.environ.get("SUB27E_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB27F_SMOKE") == "1"')
src[LLM] = swap(src[LLM], 'assert SMOKE or run_group in ("U", "Z")', 'assert SMOKE')
src[EVAL] = swap(src[EVAL], 'PRIMARY = f"submission 27e（本次，{ENCODER}＋L＋M＋U＋Z）"',
                 'SUB27E = f"submission 27e（{ENCODER}＋L＋M＋U＋Z）"\n'
                 'PRIMARY = f"submission 27f（本次，{ENCODER}＋L＋M＋{V}＋P＋U；24e 的 W 換成加差異提示的 U）"')
src[EVAL] = swap(src[EVAL], 'PRIMARY: ENCODER + "LMUZ", "U 單獨": "U", "Z 單獨": "Z", "W 單獨": "W", "K 單獨": "K"}',
                 'SUB27E: ENCODER + "LMUZ", PRIMARY: ENCODER + "LM" + V + "PU", "U 單獨": "U", "W 單獨": "W"}')
src[EVAL] = swap(src[EVAL], 'for g in ("U", "Z", "W", "K"):', 'for g in ("U", "W"):')
src[EVAL] = swap(src[EVAL], '    for name in (SUB27, PRIMARY, "U 單獨", "W 單獨"):',
                 '    sub27e_diag = json.loads(find_output("submission-27e-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub27e_key = next(k for k in sub27e_diag if k.startswith("submission 27e（本次"))\n'
                 '    assert sub27e_diag[sub27e_key]["strict_hits"] == metrics[SUB27E]["strict_hits"], "無法重現 submission 27e 的結果"\n'
                 '    for name in (SUB24E, PRIMARY, "U 單獨", "W 單獨"):')
for i, text in zip(code_idx, src):
    cells[i]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 27f — 24e 的 W 組換成加了「差異」提示的 U 組

submission 24e＝a＋L＋M＋H＋P＋W（dev 2341、public 0.902，目前的最終提交）。submission 27e 的 U 組與 W 組的方式、資料、seed（2030）完全相同，
只多了證據前的「差異」提示（CKIP 斷詞與詞性標記；claim 與證據以詞對齊，例如 `【差異】盜賊↔知縣　`）。
所以 27f 與 24e 的差別只有這個提示。不需要訓練：所有組都讀取快取（在 27e 之後執行）。

**事先固定**：最終預測＝a＋L＋M＋H＋P＋U。參考：24e、27e、U 單獨、W 單獨。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
set_md(1, "## 1. 套件與參數\n\n不需要 GPU 訓練：所有模型的機率都讀取快取（U 組來自 submission 27e）。")
llm_md = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 5."))
set_md(llm_md, "## 5. Mini LLM 分類器：全部讀取快取（U、Z 組來自 submission 27e）")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
set_md(report, "".join(cells[report]["source"]).replace("# Report — Submission 27e", "# Report — Submission 27f", 1))

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
