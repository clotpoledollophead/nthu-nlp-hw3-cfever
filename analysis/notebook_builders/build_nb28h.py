# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission28h.ipynb: 28b's REFUTES-vs-NEI specialist, with 27d's CKIP word/POS diff hint.

Same as 28b (models, data, epochs, gate, 0.5 mix; base = 24e), except every specialist input (train, dev, test) gets the
diff hint in front of the evidence, e.g. 【差異】盜賊↔知縣　 (CKIP ws + pos, word-level alignment; the hint cell is copied
verbatim from build_nb27d.py and reads its cache). The hint points the specialist at the exact swapped word, the main
REFUTES->NEI error type (word/entity swaps 55%, numbers 20%).
Run from the project root:  python analysis/notebook_builders/build_nb28h.py [--force] [--out PATH]
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission28h.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb28b.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb28b.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
HINT_CELL = re.search(r"HINT_CELL = r'''(.*?)'''", Path("analysis/notebook_builders/build_nb27d.py").read_text(encoding="utf-8"),
                      re.S).group(1)


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def code_with(marker):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hits) == 1, (marker, hits)
    return hits[0]


param = code_with('EXPERIMENT_TAG = "submission-28b"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-28b"', 'EXPERIMENT_TAG = "submission-28h"')
text = swap(text, 'SPEC_PREFIX = "sub28bS"            # refutes／NEI 專家（本次）',
            'SPEC_PREFIX = "sub28hS"            # refutes／NEI 專家（本次，加差異提示）')
text = swap(text, 'SMOKE = os.environ.get("SUB28B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB28H_SMOKE") == "1"')
text = swap(text, '"submission-28b-smoke"', '"submission-28h-smoke"')
text = swap(text, 'SPEC_PREFIX = "sub28bsmokeS"', 'SPEC_PREFIX = "sub28hsmokeS"')
cells[param]["source"] = text.splitlines(keepends=True)

spec = code_with("refutes／NEI 專家：只回答")
text = "".join(cells[spec]["source"])
text = swap(text, "s_contexts = [x_contexts[i] for i in spec_rows]", "s_contexts = [u_contexts[i] for i in spec_rows]   # 加差異提示")
text = swap(text, 'SPEC_SPLITS = {"dev": (list(dev_df["claim"]), dev_contexts_20c), "test": (list(test_df["claim"]), test_contexts_20c)}',
            'SPEC_SPLITS = {"dev": (list(dev_df["claim"]), u_dev_contexts), "test": (list(test_df["claim"]), u_test_contexts)}')
cells[spec]["source"] = text.splitlines(keepends=True)
cells.insert(spec, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                    "source": HINT_CELL.strip("\n").splitlines(keepends=True)})

ev = code_with('PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"')
text = "".join(cells[ev]["source"])
text = swap(text, 'PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"', 'PRIMARY = f"submission 28h（本次，24e＋加差異提示的 refutes／NEI 專家）"')
text = text.replace("未通過（28b＝24e）", "未通過（28h＝24e）")
cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 28h — 28b 的 refutes／NEI 專家＋詞性「差異」提示

與 28b 完全相同（模型、資料、epochs、gate、0.5 混合；base＝24e），只是專家的每一筆輸入（訓練、dev、test）都在證據前加上
27d 的「差異」提示（CKIP 斷詞與詞性標記，以詞對齊，例如 `【差異】盜賊↔知縣　`）。refutes 判成 NEI 的錯誤中，詞／實體替換佔 55%、
數字佔 20%；提示直接指出被替換的詞。

**事先固定**：gate 與混合同 28b（AUC 必須高於 24e，通過才以 0.5 比例重新分配 refutes／NEI；否則 28h＝24e）。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
set_md(1, "## 1. 套件與參數\n\n兩個專家 encoder 依序訓練（各約 30–45 分鐘）；差異提示讀取 27d 的快取；其餘全部讀取快取。`SUB28H_SMOKE=1` 是快速測試。")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 28b", "# Report — Submission 28h", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + ("**方法**：submission 24e 的組合；另以 Erlangshen-Roberta-330M-NLI 與 chinese-roberta-wwm-ext-large 訓練只分 refutes／NEI 的專家，"
                       "輸入的證據前加上 CKIP 斷詞與詞性標記得到的「差異」提示；在 24e 前兩名為 refutes／NEI 的題目上，以事先固定的 gate 與 0.5 比例"
                       "重新分配這兩類的機率；證據沿用 submission 20c。") + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
