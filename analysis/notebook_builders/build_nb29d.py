# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission29d.ipynb: 29c with a better paraphrase filter (function words stripped).

29c missed 是來自↔起源於 (a paraphrase): CKIP attached 是 / 於 to the content words, and 是来自 / 起源于 are not 詞林 entries.
29d strips copulas / function words from both ends step by step (是 爲 乃 係 即 被 由 在 於 的 … ; 於 的 了 之 者 著 過 …) and checks
EVERY intermediate form (so 位於 is tried before 位), for equality / containment (length >= 2) and a shared 詞林 synonym code.
Offline check on 18 pairs: 是來自/起源於, 位於/坐落於, 建立/成立, 擔任/出任, 出生於/生於, 創辦/創立, 死於/逝世於 -> paraphrase;
喜劇/悲劇, 反對/支持, 增加/減少, 主流/獨立, 冷戰/冰河時期, 商人/政治人物, 最大/最早 -> swap. Everything else as 29c.
Run from the project root:  python analysis/notebook_builders/build_nb29d.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission29d.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb29c.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb29c.py", "--force", "--out", str(path)], check=True,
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


param = code_with('EXPERIMENT_TAG = "submission-29c"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-29c"', 'EXPERIMENT_TAG = "submission-29d"')
text = swap(text, 'SMOKE = os.environ.get("SUB29C_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB29D_SMOKE") == "1"')
cells[param]["source"] = text.splitlines(keepends=True)

ev = code_with("def is_paraphrase(a, b, evidence):")
text = "".join(cells[ev]["source"])
text = swap(text, '''def is_paraphrase(a, b, evidence):
    if a in b or b in a or _t2s(a) == _t2s(b):
        return True
    na, nb = to_number(a), to_number(b)
    if na is not None and na == nb:
        return True
    if cilin_syn.get(_t2s(a), set()) & cilin_syn.get(_t2s(b), set()):
        return True''', '''# 29d：從兩端逐步去掉繫詞與虛詞，並檢查每一個中間形式（位於 先於 位 被檢查）。
_HEAD = sorted({_t2s(x) for x in ("是", "爲", "為", "乃", "係", "即", "就是", "都是", "也是", "被", "由", "在", "於", "于", "的")}, key=len, reverse=True)
_TAIL = [_t2s(x) for x in ("於", "于", "的", "了", "之", "者", "著", "着", "過", "是")]

def word_forms(w):
    w = _t2s(w)
    out = [w]
    while len(w) > 1:
        nxt = next((w[len(h):] for h in _HEAD if w.startswith(h) and len(w) > len(h)), None) \\
            or next((w[:-len(t)] for t in _TAIL if w.endswith(t) and len(w) > len(t)), None)
        if not nxt:
            break
        w = nxt
        out.append(w)
    return out

def is_paraphrase(a, b, evidence):
    if a in b or b in a:
        return True
    na, nb = to_number(a), to_number(b)
    if na is not None and na == nb:
        return True
    for x in word_forms(a):
        for y in word_forms(b):
            if x == y or (len(x) > 1 and len(y) > 1 and (x in y or y in x)):
                return True
            if cilin_syn.get(x, set()) & cilin_syn.get(y, set()):
                return True''')
text = text.replace("29c 改判", "29d 改判")
text = swap(text, 'PRIMARY = f"submission 29c（本次，28o＋詞層級替換、排除同義改寫時改判 refutes）"',
            'PRIMARY = f"submission 29d（本次，29c＋去掉虛詞後的同義改寫過濾）"')
cells[ev]["source"] = text.splitlines(keepends=True)

cells[0]["source"] = """# CFEVER：Submission 29d — 29c＋更好的同義改寫過濾

29c 沒有擋下「是來自↔起源於」：CKIP 把「是」「於」連在實詞上，而「是来自」「起源于」不在詞林中。
29d 從兩端逐步去掉繫詞與虛詞（是、爲、乃、係、即、被、由、在、於、的…；於、的、了、之、者、著、過…），並檢查**每一個中間形式**
（位於 先於 位 被檢查）是否相同、互相包含（≥ 2 字）或在詞林中有相同的同義詞代碼。其餘同 29c。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""".splitlines(keepends=True)
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
cells[report]["source"] = "".join(cells[report]["source"]).replace("# Report — Submission 29c", "# Report — Submission 29d", 1).splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
