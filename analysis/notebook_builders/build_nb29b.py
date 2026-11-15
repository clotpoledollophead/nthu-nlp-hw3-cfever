# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission29b.ipynb: 28o + (model doubt AND a CKIP word-level swap) on its NEI predictions.

29's character-level swap rule changed 1 dev claim: punctuation / 爲-是 / particle differences broke "exactly one swap".
29b combines two weak signals (predeclared after 29, judged on dev, one version only). A claim 28o labels NEI becomes REFUTES if
  1. model doubt: its top-2 are NEI then REFUTES, and REFUTES share P(R)/(P(R)+P(N)) >= 0.3;
  2. a word-level swap: 27d's CKIP word/POS diff hint (cached) lists exactly ONE same-kind content-word pair a↔b;
  3. no added content: after replacing a with b in the claim, >= 85% of the claim's characters (punctuation removed) are
     matched by one of its 5 evidence sentences.
Then that pair's REFUTES and NEI probabilities are exchanged. Everything else stays 28o. CPU only.
Run from the project root:  python analysis/notebook_builders/build_nb29b.py [--force] [--out PATH]
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission29b.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb28o.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb28o.py", "--force", "--out", str(path)], check=True,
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


param = code_with('EXPERIMENT_TAG = "submission-28o"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-28o"', 'EXPERIMENT_TAG = "submission-29b"')
text = swap(text, 'SMOKE = os.environ.get("SUB28O_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB29B_SMOKE") == "1"')
text += "\nSWAP_SHARE, SWAP_COVER = 0.3, 0.85   # 事先固定：模型的 refutes 比例下限、替換後 claim 被證據涵蓋的比例下限\n"
cells[param]["source"] = text.splitlines(keepends=True)

ev = code_with('PRIMARY = f"submission 28o（本次')
cells.insert(ev, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": HINT_CELL.strip("\n").splitlines(keepends=True)})
ev += 1
text = "".join(cells[ev]["source"])
text = swap(text, 'PRIMARY = f"submission 28o（本次，24e；24e 判 NEI 而 27b 不是時改用 27b）"',
            'SUB28O = "submission 28o（24e；24e 判 NEI 而 27b 不是時改用 27b）"\n'
            'PRIMARY = f"submission 29b（本次，28o＋模型猶豫且有詞層級替換時改判 refutes）"')
text = swap(text, 'PRIMARY: "OVR"}', 'SUB28O: "OVR", PRIMARY: "SWAPB"}')
text = swap(text, "\nhits = {}\n", r'''
# 事先固定（29b）：28o 判 NEI 的題目，若 (1) 前兩名為 NEI、refutes 且 refutes 比例 ≥ SWAP_SHARE，(2) 差異提示剛好列出一組同類實詞替換 a↔b，
# (3) claim 中把 a 換成 b 後，有一句證據涵蓋其 ≥ SWAP_COVER 的字（沒有多出的內容）→ 改判 refutes。
import difflib
_PUNCT = set(" ，。、,.()（）「」《》〈〉：:；;！!？?“”\"'·-－—　")
_norm = lambda s: "".join(ch for ch in s if ch not in _PUNCT)
SWAP_INPUT = {"dev": (list(dev_df["claim"]), dev_evidence_20c, u_dev_contexts, dev_contexts_20c),
              "test": (list(test_df["claim"]), test_evidence_20c, u_test_contexts, test_contexts_20c)}

def one_pair(hinted, plain):
    hint = hinted[:len(hinted) - len(plain)]
    if not hint.startswith("【差異】"):
        return None
    pairs = hint[len("【差異】"):].rstrip("　").split("；")
    return tuple(pairs[0].split("↔")) if len(pairs) == 1 and pairs[0].count("↔") == 1 else None

def covered(claim, evidence):
    c = _norm(claim)
    best = 0.0
    for page, sid in [tuple(e) for e in evidence[:EVIDENCE_TOP_K]]:
        t = _norm(page_sentences.get(page, {}).get(sid, ""))
        if c and t:
            m = sum(b.size for b in difflib.SequenceMatcher(None, c, t, autojunk=False).get_matching_blocks())
            best = max(best, m / len(c))
    return best

def group_mean_swapb(split):
    p = group_mean("OVR", split).clone()
    claims, evidence, hinted, plain = SWAP_INPUT[split]
    R_I = label_to_id["REFUTES"]
    top2 = p.topk(2, dim=1).indices
    share = p[:, R_I] / (p[:, R_I] + p[:, NEI_I])
    flipped, examples = [], []
    for i in ((top2[:, 0] == NEI_I) & (top2[:, 1] == R_I) & (share >= SWAP_SHARE)).nonzero().flatten().tolist():
        pair = one_pair(hinted[i], plain[i])
        if pair and pair[0] in claims[i] and covered(claims[i].replace(pair[0], pair[1], 1), evidence[i]) >= SWAP_COVER:
            flipped.append(i)
            examples.append((claims[i], "↔".join(pair)) + ((labels[int(gold_ids[i])],) if split == "dev" else ()))
    for i in flipped:
        p[i, R_I], p[i, NEI_I] = p[i, NEI_I].item(), p[i, R_I].item()
    if split == "dev":
        g = gold_ids[flipped] if flipped else torch.tensor([], dtype=torch.long)
        metrics["swap_detector"] = {"flipped": len(flipped), "gold_refutes": int((g == R_I).sum()), "gold_nei": int((g == NEI_I).sum()),
                                    "gold_supports": len(flipped) - int((g == R_I).sum()) - int((g == NEI_I).sum())}
        print("29b 改判（dev）：", metrics["swap_detector"])
    else:
        print(f"29b 改判（{split}）：{len(flipped)} 題")
    for ex in examples:
        print("  ", ex)
    return p

_ovr_group_mean = group_mean
def group_mean(groups, split):
    if groups == "SWAPB":
        return group_mean_swapb(split)
    return _ovr_group_mean(groups, split)

hits = {}
''')
cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 29b — 28o＋「模型猶豫」且「詞層級替換」時改判 refutes

29 以字比對的替換偵測在 dev 只改了 1 題（標點、爲／是、虛詞的差異讓「剛好一處替換」不成立）。29b 結合兩個較弱的訊號（在 29 之後事先固定，只試這一版）。
28o 判 NEI 的題目，若同時：
1. **模型猶豫**：前兩名為 NEI、refutes，且 refutes 比例 P(R)／(P(R)＋P(N)) ≥ 0.3；
2. **詞層級替換**：27d 的 CKIP 斷詞與詞性差異提示（快取）剛好列出**一組**同類實詞替換 a↔b；
3. **沒有多出的內容**：claim 中把 a 換成 b 後，有一句證據涵蓋其 ≥ 85% 的字；

→ 改判 refutes（交換這兩類的機率）。其餘維持 28o。不需要 GPU。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 28o", "# Report — Submission 29b", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + "**方法**：submission 28o 的預測；28o 判 NEI 的題目若模型的 refutes 比例 ≥ 0.3、CKIP 差異提示剛好一組同類實詞替換、且替換後 claim 幾乎被某一句證據涵蓋，改判 refutes；證據沿用 submission 20c。" + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
