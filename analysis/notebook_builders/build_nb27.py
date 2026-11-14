# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission27.ipynb: 22's ensemble with both H-recipe groups replaced by W-recipe seeds.

Final = a + L + M + W + K (W: 24e's no-neutral OCNLI warm-up, seed 2030; K: same recipe, seed 2034, from 26b).
No training: every group is read from its cache (CPU is enough).
NOTE: this combination was seen in 26b's references (2346 dev strict) before it was chosen, so its dev score is not a fair
test. It is a public-leaderboard probe only: the notebook never updates current_best.json, and it becomes the final pick only
if its public score beats 24e's (0.902).
Code cells come from the 26b builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb27.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission27.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb26b.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb26b.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
code_idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
src = ["".join(cells[i]["source"]) for i in code_idx]
PARAM, LLM, EVAL = 0, 6, 8


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


src[PARAM] = swap(src[PARAM], 'EXPERIMENT_TAG = "submission-26b"', 'EXPERIMENT_TAG = "submission-27"')
src[PARAM] = swap(src[PARAM], 'SMOKE = os.environ.get("SUB26B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB27_SMOKE") == "1"')
src[LLM] = swap(src[LLM], 'assert SMOKE or run_group == "K"', 'assert SMOKE')
src[EVAL] = swap(src[EVAL], 'PRIMARY = f"submission 26b（本次，{ENCODER}＋L＋M＋{V}＋P＋W＋K）"',
                 'SUB26B = f"submission 26b（{ENCODER}＋L＋M＋{V}＋P＋W＋K）"\n'
                 'PRIMARY = f"submission 27（本次，{ENCODER}＋L＋M＋W＋K）"')
start, end = src[EVAL].index("arms = {REF20E:"), src[EVAL].index("hits = {}")
src[EVAL] = src[EVAL][:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", SUB24E: ENCODER + "LM" + V + "PW", SUB26B: ENCODER + "LM" + V + "PWK",
        PRIMARY: ENCODER + "LMWK", "K 單獨": "K", "W 單獨": "W", f"{V} 單獨": V}
''' + src[EVAL][end:]
src[EVAL] = swap(src[EVAL], '    assert sub24e_diag[sub24e_key]["strict_hits"] == metrics[SUB24E]["strict_hits"], "無法重現 submission 24e 的結果"',
                 '    assert sub24e_diag[sub24e_key]["strict_hits"] == metrics[SUB24E]["strict_hits"], "無法重現 submission 24e 的結果"\n'
                 '    sub26b_diag = json.loads(find_output("submission-26b-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    assert sub26b_diag["H→W、P→K（參考）"]["strict_hits"] == metrics[PRIMARY]["strict_hits"], "無法重現 26b 的參考組合"\n'
                 '    sub26b_key = next(k for k in sub26b_diag if k.startswith("submission 26b（本次"))\n'
                 '    assert sub26b_diag[sub26b_key]["strict_hits"] == metrics[SUB26B]["strict_hits"], "無法重現 submission 26b 的結果"')
src[EVAL] = swap(src[EVAL], 'upload = metrics[PRIMARY]["strict_hits"] >= threshold',
                 'upload = False   # 此組合在 26b 的參考中已看過 dev 分數，dev 不是公平的測試：只作為 public 測試，不更新 current_best.json\n'
                 'print("submission 27 只作為 public 測試（dev 分數事先已看過），不套用 dev 上傳規則")')
for i, text in zip(code_idx, src):
    cells[i]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 27 — 兩組 H 方式都換成 W 方式（W＋K）

submission 26b 的參考組合中，把 H、P 兩組換成以「只用 entailment／contradiction 的 OCNLI warm-up」訓練的 W（seed 2030）與 K（seed 2034），
dev strict 2346，高於 24e（2341）。本次的最終預測＝a＋L＋M＋W＋K，不需要重新訓練：所有組都讀取快取。

**注意**：這個組合是在看過 dev 分數之後才選的，所以 dev 分數不是公平的測試。本次只作為 public leaderboard 的測試：
不套用 dev 上傳規則、不更新 `current_best.json`；只有 public 分數高於 24e（0.902）時才改為最終提交。
""")
set_md(1, "## 1. 套件與參數\n\n不需要 GPU 訓練：所有模型的機率都讀取快取。")
set_md(code_idx[LLM] - 1, "## 5. Mini LLM 分類器：W（24e）、K（26b）與 L、N、R、H、P 都讀取快取")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"])
text = swap(text, "# Report — Submission 26b", "# Report — Submission 27")
text = swap(text, "submission 22 的組合，加上兩組", "submission 22 的組合，但把 H、P 兩組換成兩組")
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
