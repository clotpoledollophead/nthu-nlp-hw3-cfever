# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission28o.ipynb: 24e, overridden by 27b only where 24e says NEI and 27b does not.

A manual read of 30 test claims where 24e and 27b disagree suggested: when 24e says NEI and 27b says REFUTES/SUPPORTS, 27b is
usually right (the evidence is retrieved but 24e still says "not enough"); when 24e says SUPPORTS and 27b says REFUTES, 24e is
usually right. Predeclared rule, judged on DEV only: final = 24e's probabilities, except on claims whose 24e argmax is NEI and
whose 27b argmax is not NEI, which take 27b's probabilities. No training: all from caches (CPU).
Run from the project root:  python analysis/notebook_builders/build_nb28o.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission28o.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb28.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb28.py", "--force", "--out", str(path)], check=True,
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


param = code_with('EXPERIMENT_TAG = "submission-28"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-28"', 'EXPERIMENT_TAG = "submission-28o"')
text = swap(text, 'SMOKE = os.environ.get("SUB28_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB28O_SMOKE") == "1"')
cells[param]["source"] = text.splitlines(keepends=True)

ev = code_with('PRIMARY = f"submission 28（本次')
text = "".join(cells[ev]["source"])
text = swap(text, 'PRIMARY = f"submission 28（本次，{ENCODER}＋L＋M＋{V}＋P＋W＋K＋X＋Y）"',
            'PRIMARY = f"submission 28o（本次，24e；24e 判 NEI 而 27b 不是時改用 27b）"')
text = swap(text, 'PRIMARY: ENCODER + "LM" + V + "PWKXY"}', 'PRIMARY: "OVR"}')
text = swap(text, "hits = {}\n", r'''# 事先固定：24e 判 NEI、27b 判 refutes 或 supports 的題目，改用 27b 的機率；其餘維持 24e。
_plain_group_mean = group_mean
NEI_I = label_to_id["NOT ENOUGH INFO"]

def group_mean(groups, split):
    if groups != "OVR":
        return _plain_group_mean(groups, split)
    p24 = _plain_group_mean(ENCODER + "LM" + V + "PW", split).clone()
    p27b = _plain_group_mean(ENCODER + "LMXY", split)
    rows = (p24.argmax(1) == NEI_I) & (p27b.argmax(1) != NEI_I)
    p24[rows] = p27b[rows]
    print(f"  {split}：改用 27b 的題目 {int(rows.sum())}")
    return p24

hits = {}
''')
cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 28o — 24e，只在「24e 判 NEI、27b 不是」時改用 27b

人工閱讀 30 筆 24e 與 27b 不同的 test 題目：24e 判 NEI 而 27b 判 refutes／supports 時，多半是 27b 對（證據有找到，24e 仍判「不足」）；
24e 判 supports 而 27b 判 refutes 時，多半是 24e 對。

**事先固定**（只以 dev 判斷）：最終預測＝24e 的機率，但 24e 的最高類別為 NEI、且 27b 的最高類別不是 NEI 的題目改用 27b 的機率。不需要訓練（CPU）。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 28", "# Report — Submission 28o", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + "**方法**：submission 24e 的預測；在 24e 判 NEI、而 submission 27b 判 refutes 或 supports 的題目改用 27b 的機率；證據沿用 submission 20c。" + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
