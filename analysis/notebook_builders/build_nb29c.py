# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission29c.ipynb: 29b with a LOOSER swap detector plus a PARAPHRASE filter (CPU only).

29b changed 1 dev claim (wrong: 是來自↔起源於, a paraphrase) and 2 test claims (商人↔政治人物 right; 臺南↔臺南市 wrong: same
place). 29c (predeclared after 29b, one version only, judged on dev). A claim 28o labels NEI becomes REFUTES if
  1. its top-2 are NEI then REFUTES (no minimum REFUTES share: looser than 29b);
  2. 27d's CKIP word/POS diff hint lists 1 or 2 same-kind content-word pairs a↔b;
  3. after replacing every a with b, >= 85% of the claim's characters are matched by one of its 5 evidence sentences;
  4. NO pair is a paraphrase. A pair is a paraphrase if
     - one side contains the other (臺南 / 臺南市), or they are equal after OpenCC t2s (spelling variants);
     - they are the same number after normalization (民國93年 = 2004年; Chinese numerals; commas);
     - they share a synonym code ('=') in HIT 同義詞詞林（擴展版） (downloaded in code; words converted with OpenCC t2s);
     - the claim's evidence page names them as aliases (又稱 / 簡稱 / 別名 / 原名 / 舊稱 / 亦稱 / 通稱 / 俗稱 near both).
Then that pair's REFUTES and NEI probabilities are exchanged. Everything else stays 28o.
Run from the project root:  python analysis/notebook_builders/build_nb29c.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission29c.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb29b.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb29b.py", "--force", "--out", str(path)], check=True,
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


param = code_with('EXPERIMENT_TAG = "submission-29b"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-29b"', 'EXPERIMENT_TAG = "submission-29c"')
text = swap(text, 'SMOKE = os.environ.get("SUB29B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB29C_SMOKE") == "1"')
text = swap(text, "SWAP_SHARE, SWAP_COVER = 0.3, 0.85", "SWAP_SHARE, SWAP_COVER, SWAP_MAX_PAIRS = 0.0, 0.85, 2")
text += ('CILIN_URL = "https://raw.githubusercontent.com/JoeWoo/tyccl/master/lib/cilin.txt"   # 哈工大同義詞詞林（擴展版），MIT（tyccl）\n')
cells[param]["source"] = text.splitlines(keepends=True)

ev = code_with("def group_mean_swapb(split):")
text = "".join(cells[ev]["source"])
text = swap(text, "def group_mean_swapb(split):", r'''# 29c：同義改寫過濾。詞林以簡體標記，查詢前用 OpenCC t2s 轉換。
import urllib.request
import opencc
_t2s = opencc.OpenCC("t2s").convert
CILIN_PATH = OUTPUT_DIR / "data" / "cilin.txt"
if not CILIN_PATH.exists():
    CILIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(CILIN_URL, CILIN_PATH)
cilin_syn = collections.defaultdict(set)   # 詞 → 同義詞（=）代碼
for line in CILIN_PATH.read_text(encoding="utf-8").splitlines():
    parts = line.split()
    if parts and len(parts[0]) == 8 and parts[0][7] == "=":
        for w in parts[1:]:
            cilin_syn[w].add(parts[0][:7])
print("詞林同義詞組：", len({c for v in cilin_syn.values() for c in v}), "詞：", len(cilin_syn))
_CN_DIGIT = dict(zip("〇零一二兩三四五六七八九", "001223456789"))
ALIAS = re.compile("又稱|簡稱|別名|原名|舊稱|亦稱|通稱|俗稱|又名|簡寫")

def to_number(s):
    s = s.replace(",", "").replace("，", "")
    m = re.fullmatch(r"民國(\d+)年?", s)
    if m:
        return str(int(m.group(1)) + 1911)
    m = re.fullmatch(r"(\d+)年?", s)
    if m:
        return m.group(1)
    if s and all(ch in _CN_DIGIT or ch == "十" for ch in s.rstrip("年")):
        t = s.rstrip("年")
        if "十" in t:
            a, _, b = t.partition("十")
            return str((int(_CN_DIGIT[a]) if a else 1) * 10 + (int(_CN_DIGIT[b]) if b else 0))
        return "".join(_CN_DIGIT[ch] for ch in t)
    return None

def is_paraphrase(a, b, evidence):
    if a in b or b in a or _t2s(a) == _t2s(b):
        return True
    na, nb = to_number(a), to_number(b)
    if na is not None and na == nb:
        return True
    if cilin_syn.get(_t2s(a), set()) & cilin_syn.get(_t2s(b), set()):
        return True
    for page in dict.fromkeys(p for p, _ in [tuple(e) for e in evidence[:EVIDENCE_TOP_K]]):
        for sentence in page_sentences.get(page, {}).values():
            if a in sentence and b in sentence and ALIAS.search(sentence):
                return True
    return False

def hint_pairs(hinted, plain):
    hint = hinted[:len(hinted) - len(plain)]
    if not hint.startswith("【差異】"):
        return []
    return [tuple(p.split("↔")) for p in hint[len("【差異】"):].rstrip("　").split("；") if p.count("↔") == 1]

paraphrase_blocked = collections.Counter()

def group_mean_swapb(split):''')
text = swap(text, '''        pair = one_pair(hinted[i], plain[i])
        if pair and pair[0] in claims[i] and covered(claims[i].replace(pair[0], pair[1], 1), evidence[i]) >= SWAP_COVER:
            flipped.append(i)
            examples.append((claims[i], "↔".join(pair)) + ((labels[int(gold_ids[i])],) if split == "dev" else ()))''',
            '''        pairs = hint_pairs(hinted[i], plain[i])
        if not (1 <= len(pairs) <= SWAP_MAX_PAIRS) or not all(a in claims[i] for a, _ in pairs):
            continue
        swapped = claims[i]
        for a, b in pairs:
            swapped = swapped.replace(a, b, 1)
        if covered(swapped, evidence[i]) < SWAP_COVER:
            continue
        if any(is_paraphrase(a, b, evidence[i]) for a, b in pairs):
            paraphrase_blocked[split] += 1
            if split == "test" or len(examples) < 40:
                print("   同義改寫（不改判）：", claims[i][:40], "；".join("↔".join(p) for p in pairs),
                      labels[int(gold_ids[i])] if split == "dev" else "")
            continue
        flipped.append(i)
        examples.append((claims[i], "；".join("↔".join(p) for p in pairs)) + ((labels[int(gold_ids[i])],) if split == "dev" else ()))''')
text = swap(text, '''        print("29b 改判（dev）：", metrics["swap_detector"])''',
            '''        metrics["swap_detector"]["paraphrase_blocked"] = paraphrase_blocked["dev"]
        print("29c 改判（dev）：", metrics["swap_detector"])''')
text = swap(text, '''        print(f"29b 改判（{split}）：{len(flipped)} 題")''',
            '''        print(f"29c 改判（{split}）：{len(flipped)} 題；同義改寫擋下 {paraphrase_blocked[split]} 題")''')
text = swap(text, 'PRIMARY = f"submission 29b（本次，28o＋模型猶豫且有詞層級替換時改判 refutes）"',
            'PRIMARY = f"submission 29c（本次，28o＋詞層級替換、排除同義改寫時改判 refutes）"')
cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 29c — 較寬的詞層級替換偵測＋同義改寫過濾

29b 在 dev 只改了 1 題（錯：是來自↔起源於，是同義改寫），test 2 題（商人↔政治人物 對；臺南↔臺南市 錯：同一個地方）。
29c（在 29b 之後事先固定，只試這一版）：28o 判 NEI 的題目，若
1. 前兩名為 NEI、refutes（不設 refutes 比例下限，比 29b 寬）；
2. CKIP 差異提示列出 1–2 組同類實詞替換 a↔b；
3. 把所有 a 換成 b 後，有一句證據涵蓋 claim 的 ≥ 85% 的字；
4. **沒有任何一組是同義改寫**：一邊包含另一邊（臺南／臺南市）或繁簡轉換後相同；數字正規化後相同（民國93年＝2004年）；
   在哈工大《同義詞詞林（擴展版）》中有相同的同義詞代碼（＝；於程式中下載，以 OpenCC 轉成簡體查詢）；
   或證據頁面以「又稱、簡稱、別名、原名、舊稱…」把兩者列為別名；

→ 改判 refutes。其餘維持 28o。不需要 GPU。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 29b", "# Report — Submission 29c", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + "**方法**：submission 28o 的預測；28o 判 NEI（第二名 refutes）的題目若 CKIP 差異提示有 1–2 組同類實詞替換、替換後 claim 幾乎被某一句證據涵蓋、且沒有一組是同義改寫（包含關係、數字相同、同義詞詞林、頁面別名），改判 refutes；證據沿用 submission 20c。" + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
