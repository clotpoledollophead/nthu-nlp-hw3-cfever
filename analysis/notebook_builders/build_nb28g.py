# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission28g.ipynb: 28b's specialist as a LAST-STEP re-check (cascade) instead of a mix.

24e predicts first. Then, only for claims 24e labels NEI with REFUTES as runner-up, 28b's REFUTES-vs-NEI specialist
(same models and cache, sub28bS) re-checks: if its P(REFUTES) > 0.5, the label flips to REFUTES (24e's REFUTES and NEI
probabilities are swapped). Every other claim keeps 24e's label. It only targets REFUTES->NEI.
Gate (predeclared, threshold fixed at 0.5): on dev, the flips must fix more claims than they break
(gold REFUTES among flipped > gold not-REFUTES among flipped); otherwise 28g = 24e.
Run from the project root:  python analysis/notebook_builders/build_nb28g.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission28g.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb28b.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb28b.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def code_with(marker):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hits) == 1, (marker, hits)
    return hits[0]


param = code_with('EXPERIMENT_TAG = "submission-28b"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-28b"', 'EXPERIMENT_TAG = "submission-28g"')
text = swap(text, 'SMOKE = os.environ.get("SUB28B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB28G_SMOKE") == "1"')
text = swap(text, '"submission-28b-smoke"', '"submission-28g-smoke"')
text += '\nSPEC_FLIP = 0.5   # 事先固定：專家 P(refutes) 超過此值才把 24e 的 NEI 改成 refutes\n'
cells[param]["source"] = text.splitlines(keepends=True)

ev = code_with("def group_mean(groups, split):\n    if groups != \"MIX\"")
text = "".join(cells[ev]["source"])
start = text.index("base_dev = _plain_group_mean(BASE_24E, \"dev\")")
end = text.index("hits = {}\n")
text = text[:start] + r'''def _flip_rows(p, split):
    top2 = p.topk(2, dim=1).indices
    return (top2[:, 0] == N_ID) & (top2[:, 1] == R_ID) & (spec_r[split] > SPEC_FLIP)

base_dev = _plain_group_mean(BASE_24E, "dev")
flip_dev = _flip_rows(base_dev, "dev")
gate = {"flipped": int(flip_dev.sum()), "fixed": int((gold_ids[flip_dev] == R_ID).sum()),
        "broken": int((gold_ids[flip_dev] != R_ID).sum()),
        "candidates": int(((base_dev.topk(2, dim=1).indices[:, 0] == N_ID) & (base_dev.topk(2, dim=1).indices[:, 1] == R_ID)).sum())}
gate["passed"] = bool(gate["fixed"] > gate["broken"])
metrics["specialist_gate"] = gate
print(f"最後一步的專家複查：24e 判 NEI、第二名 refutes 的 dev 題目 {gate['candidates']} 題；專家改判 {gate['flipped']} 題，"
      f"改對 {gate['fixed']}、改錯 {gate['broken']} →", "通過" if gate["passed"] else "未通過（28g＝24e）")

def group_mean(groups, split):
    if groups != "MIX":
        return _plain_group_mean(groups, split)
    p = _plain_group_mean(BASE_24E, split).clone()
    if not gate["passed"]:
        return p
    rows = _flip_rows(p, split)
    p[rows, R_ID], p[rows, N_ID] = p[rows, N_ID].clone(), p[rows, R_ID].clone()
    return p

''' + text[end:]
text = swap(text, 'PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"', 'PRIMARY = f"submission 28g（本次，24e＋專家最後複查 NEI）"')
cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 28g — 24e 先判，refutes／NEI 專家最後複查

28b 的專家（同樣的模型與快取）不再與 24e 混合機率，而是**最後一步**：24e 先做出判斷；只有 24e 判 NEI、且第二名是 refutes 的題目，
由專家複查——專家的 P(refutes) > 0.5 就改判 refutes（交換 24e 這兩類的機率）。其餘題目維持 24e 的判斷。只針對 refutes→NEI。

**事先固定**：門檻 0.5；gate＝在 dev 上改判的題目中，改對（標準答案 refutes）必須多於改錯，否則 28g＝24e。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 28b", "# Report — Submission 28g", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + ("**方法**：submission 24e 的組合先判斷；24e 判 NEI 且第二名為 refutes 的題目，由 refutes／NEI 專家（Erlangshen-Roberta-330M-NLI 與 "
                       "chinese-roberta-wwm-ext-large）最後複查，P(refutes) > 0.5 即改判 refutes（事先固定的 gate）；證據沿用 submission 20c。") + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
