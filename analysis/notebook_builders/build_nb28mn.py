# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build submission 28m or 28n: MiniCheck-style contrast pairs added to training.

The pairs (analysis/minicheck_pairs/pairs_verified.json) are made from TRAIN SUPPORTS claims only: for each claim + its gold
evidence, a minimal edit the evidence contradicts (REFUTES) and an on-topic added detail the evidence never mentions (NEI),
both kept on the same evidence. Written by an LLM (Claude) and filtered by a second strict LLM check plus an automatic filter
(NEI additions already in the evidence). Same page, same wording: the only cue is "contradicted vs not mentioned".
  --variant m : 28b's REFUTES-vs-NEI specialist (same models, gate, 0.5 mix; base = 24e) with the pairs added to its data.
  --variant n : 27b (a + L + M + X + Y) with groups X, Y retrained on 27b's data + the pairs (new groups sub28nX / sub28nY).
Run from the project root:  python analysis/notebook_builders/build_nb28mn.py --variant m|n [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

V = sys.argv[sys.argv.index("--variant") + 1]
assert V in ("m", "n")
NAME = "28" + V
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(f"NLP_HW3_NTHU_115065538_submission{NAME}.ipynb")
SOURCE = {"m": "build_nb28b.py", "n": "build_nb27b.py"}[V]
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "base.ipynb"
    subprocess.run([sys.executable, f"analysis/notebook_builders/{SOURCE}", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
OLD = {"m": "28b", "n": "27b"}[V]


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def code_with(marker):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hits) == 1, (marker, hits)
    return hits[0]


PAIRS_CODE = r'''
# MiniCheck 式的對照資料：由 train 的 supports claim 改寫（只用 train），同一份證據配一筆 refutes（證據直接矛盾的最小修改）
# 與一筆 NEI（加上證據沒有提到的同主題細節）。由 LLM（Claude）撰寫、再經第二次嚴格檢查與自動過濾。
PAIRS_FILE = Path("analysis/minicheck_pairs/pairs_verified.json")
pairs = json.loads(PAIRS_FILE.read_text(encoding="utf-8"))
if SMOKE:
    pairs = pairs[:20]
pair_claims = [p["refutes"] for p in pairs] + [p["nei"] for p in pairs]
pair_contexts = [p["evidence"] for p in pairs] * 2
pair_targets = [label_to_id["REFUTES"]] * len(pairs) + [label_to_id["NOT ENOUGH INFO"]] * len(pairs)
print(f"對照資料：{len(pairs)} 組（refutes {len(pairs)}、NEI {len(pairs)}）")
'''

param = code_with(f'EXPERIMENT_TAG = "submission-{OLD}"')
text = "".join(cells[param]["source"])
text = swap(text, f'EXPERIMENT_TAG = "submission-{OLD}"', f'EXPERIMENT_TAG = "submission-{NAME}"')
text = swap(text, f'SMOKE = os.environ.get("SUB{OLD.upper()}_SMOKE") == "1"', f'SMOKE = os.environ.get("SUB{NAME.upper()}_SMOKE") == "1"')
text = swap(text, f'"submission-{OLD}-smoke"', f'"submission-{NAME}-smoke"')
if V == "m":
    text = swap(text, 'SPEC_PREFIX = "sub28bS"            # refutes／NEI 專家（本次）',
                'SPEC_PREFIX = "sub28mS"            # refutes／NEI 專家（本次，加對照資料）')
    text = swap(text, 'SPEC_PREFIX = "sub28bsmokeS"', 'SPEC_PREFIX = "sub28msmokeS"')
else:
    text = swap(text, 'X_PREFIX, Y_PREFIX = "sub27bX", "sub27bY"', 'X_PREFIX, Y_PREFIX = "sub28nX", "sub28nY"')
    text = text.replace('"sub27bsmoke', '"sub28nsmoke')
cells[param]["source"] = text.splitlines(keepends=True)

if V == "m":
    spec = code_with("refutes／NEI 專家：只回答")
    text = "".join(cells[spec]["source"])
    text = swap(text, "s_targets = [1 if x_targets[i] == R_ID else 0 for i in spec_rows]\n",
                "s_targets = [1 if x_targets[i] == R_ID else 0 for i in spec_rows]\n" + PAIRS_CODE.strip("\n") + "\n"
                "s_claims, s_contexts = s_claims + pair_claims, s_contexts + pair_contexts\n"
                "s_targets = s_targets + [1 if t == R_ID else 0 for t in pair_targets]\n")
    cells[spec]["source"] = text.splitlines(keepends=True)
    ev = code_with('PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"')
    text = "".join(cells[ev]["source"])
    text = swap(text, 'PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"', 'PRIMARY = f"submission 28m（本次，24e＋加對照資料的 refutes／NEI 專家）"')
    text = text.replace("未通過（28b＝24e）", "未通過（28m＝24e）")
    cells[ev]["source"] = text.splitlines(keepends=True)
else:
    xd = code_with("x_claims, x_contexts, x_targets = (")
    text = "".join(cells[xd]["source"])
    text += "\n" + PAIRS_CODE.strip("\n") + "\n" + (
        "x_claims, x_contexts, x_targets = x_claims + pair_claims, x_contexts + pair_contexts, x_targets + pair_targets\n"
        'print("加上對照資料後：", {labels[k]: v for k, v in sorted(collections.Counter(x_targets).items())})\n')
    cells[xd]["source"] = text.splitlines(keepends=True)
    ev = code_with('PRIMARY = f"submission 27b（本次，{ENCODER}＋L＋M＋X＋Y）"')
    text = "".join(cells[ev]["source"])
    text = swap(text, 'PRIMARY = f"submission 27b（本次，{ENCODER}＋L＋M＋X＋Y）"',
                'PRIMARY = f"submission 28n（本次，{ENCODER}＋L＋M＋X＋Y；X、Y 加對照資料）"')
    cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


METHOD = {"m": "28b 的 refutes／NEI 專家（同樣的模型、gate、0.5 混合；base＝24e），訓練資料加上對照資料。",
          "n": "27b（a＋L＋M＋X＋Y），X、Y 兩組以 27b 的資料＋對照資料重新訓練（新的 sub28nX／sub28nY）。"}[V]
set_md(0, f"""
# CFEVER：Submission {NAME} — MiniCheck 式對照資料

**對照資料**（`analysis/minicheck_pairs/pairs_verified.json`）只由 **train** 的 supports claim 產生：對每一筆 claim 與其標準證據，
寫一筆證據直接矛盾的最小修改（refutes）與一筆加上證據沒有提到之同主題細節的版本（NEI），兩者都配同一份證據。
同一頁、幾乎相同的字句，唯一的線索是「被矛盾」還是「沒有提到」。由 LLM（Claude）撰寫，再以第二次嚴格檢查與自動過濾去除錯誤的例子。

本次：{METHOD}

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace(f"# Report — Submission {OLD}", f"# Report — Submission {NAME}", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + f"**方法**：{METHOD}對照資料由 train 的 supports claim 以 LLM 改寫成 refutes／NEI 的成對例子並經檢查；證據沿用 submission 20c。" + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
