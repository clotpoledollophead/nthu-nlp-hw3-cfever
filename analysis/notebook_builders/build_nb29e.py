# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission29e.ipynb: 29d with per-pair paraphrase handling.

In 29d one paraphrase pair vetoed the whole claim, so 變形金剛…分爲控制宇宙派 (pairs 是來自↔起源於 = paraphrase,
控制宇宙派↔博派 = real swap; gold REFUTES) was not flipped. 29e drops the paraphrase pairs and flips if at least one
real swap remains. Everything else as 29d.
Run from the project root:  python analysis/notebook_builders/build_nb29e.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission29e.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb29d.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb29d.py", "--force", "--out", str(path)], check=True,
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


param = code_with('EXPERIMENT_TAG = "submission-29d"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-29d"', 'EXPERIMENT_TAG = "submission-29e"')
text = swap(text, 'SMOKE = os.environ.get("SUB29D_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB29E_SMOKE") == "1"')
cells[param]["source"] = text.splitlines(keepends=True)

ev = code_with("def is_paraphrase(a, b, evidence):")
text = "".join(cells[ev]["source"])
text = swap(text, "        if any(is_paraphrase(a, b, evidence[i]) for a, b in pairs):",
            "        real = [(a, b) for a, b in pairs if not is_paraphrase(a, b, evidence[i])]   # 29e：只去掉同義改寫的那一組\n"
            "        if not real:")
text = swap(text, '''        examples.append((claims[i], "；".join("↔".join(p) for p in pairs))''',
            '''        examples.append((claims[i], "；".join("↔".join(p) for p in real))''')
text = text.replace("29d 改判", "29e 改判")
text = swap(text, 'PRIMARY = f"submission 29d（本次，29c＋去掉虛詞後的同義改寫過濾）"',
            'PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"')
cells[ev]["source"] = text.splitlines(keepends=True)

cells[0]["source"] = """# CFEVER：Submission 29e — 29d＋逐組排除同義改寫

29d 中只要有一組是同義改寫就整題不改判，所以「變形金剛…分爲控制宇宙派」（是來自↔起源於＝同義改寫，控制宇宙派↔博派＝真的替換；
標準答案 refutes）沒有被改判。29e 只去掉同義改寫的那幾組，剩下至少一組真的替換就改判 refutes。其餘同 29d。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""".splitlines(keepends=True)
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
cells[report]["source"] = "".join(cells[report]["source"]).replace("# Report — Submission 29d", "# Report — Submission 29e", 1).splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
