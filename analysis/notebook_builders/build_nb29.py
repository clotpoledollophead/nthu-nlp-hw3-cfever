# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission29.ipynb: 28o + a swap detector on its NEI predictions (CPU only).

A manual read of test claims that 28o calls NEI but whose top evidence sentence nearly matches the claim: about half are
missed REFUTES where the claim copies the sentence and SWAPS one slot (西門站是城鎮 / 捷運車站; 世界最大 / 東南亞最大), while
true NEI claims usually ADD something the sentence does not say. CFEVER's annotators wrote REFUTES by substitution and NEI
by addition; the models miss this structural signal.
Rule (predeclared, judged on dev): for a claim whose 28o label is NEI, align it (characters, punctuation and spaces removed)
with each of its 5 evidence sentences (difflib). It is a SWAP if for some sentence:
  - the matched characters cover >= 70% of the claim,
  - there is exactly one claim-side difference, a replacement of 1-6 claim characters by 1-10 evidence characters,
    with matched text on both sides of it (not at the claim's start or end),
  - claim characters missing from the sentence elsewhere total <= 1 (no added content).
Swaps become REFUTES (that pair's REFUTES and NEI probabilities are exchanged); everything else stays 28o.
Run from the project root:  python analysis/notebook_builders/build_nb29.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission29.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb28o.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb28o.py", "--force", "--out", str(path)], check=True,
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


param = code_with('EXPERIMENT_TAG = "submission-28o"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-28o"', 'EXPERIMENT_TAG = "submission-29"')
text = swap(text, 'SMOKE = os.environ.get("SUB28O_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB29_SMOKE") == "1"')
text += ("\nSWAP_COVER, SWAP_CLAIM_MAX, SWAP_EVID_MAX, SWAP_EXTRA_MAX = 0.7, 6, 10, 1   # 事先固定：替換偵測的門檻\n")
cells[param]["source"] = text.splitlines(keepends=True)

ev = code_with('PRIMARY = f"submission 28o（本次')
text = "".join(cells[ev]["source"])
text = swap(text, 'PRIMARY = f"submission 28o（本次，24e；24e 判 NEI 而 27b 不是時改用 27b）"',
            'SUB28O = "submission 28o（24e；24e 判 NEI 而 27b 不是時改用 27b）"\n'
            'PRIMARY = f"submission 29（本次，28o＋NEI 預測的替換偵測）"')
text = swap(text, 'PRIMARY: "OVR"}', 'SUB28O: "OVR", PRIMARY: "SWAP"}')
text = swap(text, "\nhits = {}\n", r'''
# 事先固定：28o 判 NEI 的題目中，claim 與某一句證據只差「一處替換」（其餘幾乎逐字相同、沒有多出的內容）→ 改判 refutes。
import difflib
_PUNCT = set(" ，。、,.()（）「」《》〈〉：:；;！!？?“”\"'·-－—　")
_norm = lambda s: "".join(ch for ch in s if ch not in _PUNCT)

def is_swap(claim, sentence):
    c, t = _norm(claim), _norm(sentence)
    if not c or not t:
        return False
    ops = difflib.SequenceMatcher(None, c, t, autojunk=False).get_opcodes()
    matched = sum(i2 - i1 for tag, i1, i2, _, _ in ops if tag == "equal")
    if matched / len(c) < SWAP_COVER:
        return False
    replaces = [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in ops if tag == "replace"]
    extra = sum(i2 - i1 for tag, i1, i2, _, _ in ops if tag == "delete")   # claim 中證據沒有的字
    if len(replaces) != 1 or extra > SWAP_EXTRA_MAX:
        return False
    i1, i2, j1, j2 = replaces[0]
    return 1 <= i2 - i1 <= SWAP_CLAIM_MAX and 1 <= j2 - j1 <= SWAP_EVID_MAX and 0 < i1 and i2 < len(c)

SWAP_SPLITS = {"dev": (list(dev_df["claim"]), dev_evidence_20c), "test": (list(test_df["claim"]), test_evidence_20c)}
swap_examples = []

def group_mean_swap(split):
    p = group_mean("OVR", split).clone()
    claims, evidence = SWAP_SPLITS[split]
    flipped = []
    for i in (p.argmax(1) == NEI_I).nonzero().flatten().tolist():
        for page, sid in [tuple(e) for e in evidence[i][:EVIDENCE_TOP_K]]:
            sentence = page_sentences.get(page, {}).get(sid)
            if sentence and is_swap(claims[i], sentence):
                flipped.append(i)
                if len(swap_examples) < 12 and split == "dev":
                    swap_examples.append((claims[i], sentence[:80], labels[int(gold_ids[i])]))
                break
    R_I = label_to_id["REFUTES"]
    for i in flipped:
        p[i, R_I], p[i, NEI_I] = p[i, NEI_I].item(), p[i, R_I].item()
    if split == "dev":
        g = gold_ids[flipped] if flipped else torch.tensor([], dtype=torch.long)
        metrics["swap_detector"] = {"flipped": len(flipped), "gold_refutes": int((g == R_I).sum()),
                                    "gold_nei": int((g == NEI_I).sum()), "gold_supports": len(flipped) - int((g == R_I).sum()) - int((g == NEI_I).sum())}
        print("替換偵測（dev）：", metrics["swap_detector"])
        for ex in swap_examples:
            print("  ", ex)
    else:
        print(f"替換偵測（{split}）：改判 {len(flipped)} 題")
    return p

_ovr_group_mean = group_mean
def group_mean(groups, split):
    if groups == "SWAP":
        return group_mean_swap(split)
    return _ovr_group_mean(groups, split)

hits = {}
''')
cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 29 — 28o＋NEI 預測的替換偵測

人工閱讀 test 中 28o 判 NEI、但最相近的證據句與 claim 幾乎相同的題目：約一半其實是 refutes——claim 抄了證據句，只**替換**其中一處
（西門站是城鎮／捷運車站；世界最大／東南亞最大）；真正的 NEI 則通常是**多加**了證據沒說的內容。

**事先固定**（只以 dev 判斷）：28o 判 NEI 的題目，把 claim 與 5 句證據逐句對齊（去掉標點與空白後以字比對）。若某一句：
相同的字涵蓋 claim 的 ≥ 70%、claim 這邊只有**一處**替換（claim 1–6 字換成證據 1–10 字，前後都有相同的文字）、
且 claim 中證據沒有的其他字 ≤ 1 個 → 改判 refutes（交換這兩類的機率）。其餘維持 28o。不需要 GPU。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 28o", "# Report — Submission 29", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + "**方法**：submission 28o 的預測；28o 判 NEI 的題目若與某一句證據只差一處替換（其餘幾乎逐字相同），改判 refutes；證據沿用 submission 20c。" + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
