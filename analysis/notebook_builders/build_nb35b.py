# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission35b.ipynb: number and negation consistency checks on 29e (CPU only).

29e's remaining REFUTES->NEI errors include numbers / dates (13%) and negation (14%) where the proof sentence is retrieved
and differs from the claim only in that number or negation. 35b re-checks 29e's NEI predictions against each retrieved
evidence sentence (with its page title in front), with rules fixed before the first dev run:
  1. numbers: numbers are normalized (民國 year -> AD, Chinese numerals -> digits, commas, 萬 / 億) and aligned with the
     sentence (difflib, every number = one token). If >= NUM_COVER of the claim's other characters are matched and an
     aligned number differs -> REFUTES; if every claim number is aligned and equal and >= NUM_SUPPORT_COVER is matched
     -> SUPPORTS.
  2. negation (only if 1 did not fire): character alignment; exactly one difference is a negation flip (不 / 未 / 沒 /
     無 / 非 / 從未<->曾 / 尚未<->已 ...; 非常, 不同, 南非 ... excluded) and the claim's other unmatched characters are
     <= NEG_OTHER of its length -> REFUTES.
Applied to real test claims (id < 32000) only; template claims keep 29e's labels. Evidence of changed claims = 20c's.
Run from the project root:  python analysis/notebook_builders/build_nb35b.py [--force] [--out PATH]
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission35b.ipynb")

SETUP = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
import collections, csv, difflib, json, re
from pathlib import Path
import pandas as pd

OUTPUT_DIR = Path("bert_student_output")
NUM_COVER, NUM_SUPPORT_COVER, NEG_OTHER, MIN_CLAIM = 0.8, 0.9, 0.1, 6   # 事先固定
labels = ["supports", "refutes", "NOT ENOUGH INFO"]
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]
dev, test = read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")
gold = [r["label"].lower() if r["label"].upper() != "NOT ENOUGH INFO" else "NOT ENOUGH INFO" for r in dev]
ev20c = json.loads((OUTPUT_DIR / "past_submissions/submission-20c/submission-20c-evidence.json").read_text(encoding="utf-8"))
dev_ev = [[tuple(e) for e in x[:5]] for x in ev20c["dev_evidence"]]
test_ev = [[tuple(e) for e in x[:5]] for x in ev20c["test_evidence"]]
found = [r["label"].upper() == "NOT ENOUGH INFO" or any({(a[2], a[3]) for a in g} <= set(dev_ev[n]) for g in r["evidence"])
         for n, r in enumerate(dev)]
strict = lambda pred: sum(p == g and f for p, g, f in zip(pred, gold, found))

p29e_dev = json.loads((OUTPUT_DIR / "data/dev_predictions_29e.json").read_text(encoding="utf-8"))["pred"]
sub29e = pd.read_csv(OUTPUT_DIR / "past_submissions/submission-29e/submission-29e.csv")
assert sub29e["id"].tolist() == [r["id"] for r in test]
p29e_test = sub29e["predicted_label"].tolist()
print("29e dev strict：", strict(p29e_dev))
assert strict(p29e_dev) == 2350, "無法重現 29e 的 2350"

needed = {p for evs in (dev_ev, test_ev) for x in evs for p, _ in x}
page_sentences = {}
with Path("wiki_pages.jsonl").open(encoding="utf-8") as f:
    for line in f:
        page = json.loads(line)
        if page["id"] in needed:
            page_sentences[page["id"]] = {int(p[0]): p[1].strip() for p in (r.split("\t") for r in page["lines"].split("\n"))
                                          if len(p) >= 2 and p[0].isdigit() and p[1].strip()}
base_title = lambda pid: re.sub(r"_\(.*\)$", "", pid).replace("_", "")
print("頁面：", len(page_sentences))
'''

RULES = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
PUNCT = set(" ，。、,.()（）「」《》〈〉：:；;！!？?“”\"'·-－—　『』【】")
norm = lambda s: "".join(ch for ch in s if ch not in PUNCT)
CN_D = {"〇": 0, "零": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_U = {"十": 10, "百": 100, "千": 1000}
UNITS = "個次名位座部屆人家條本種所場首張項間支隻歲任季集年月日號"

def parse_cn(s):
    total, section, digit = 0, 0, None
    for ch in s:
        if ch in CN_D:
            digit = CN_D[ch]
        elif ch in CN_U:
            section += (1 if digit is None else digit) * CN_U[ch]
            digit = None
        elif ch == "萬":
            total += (section + (digit or 0)) * 10000
            section, digit = 0, None
    return total + section + (digit or 0)

NUM_RE = re.compile(r"民國(\d+|[〇零一二兩三四五六七八九十百]+)(?=年)"
                    r"|(\d[\d,]*(?:\.\d+)?)(萬|億)?"
                    rf"|([〇零一二兩三四五六七八九十百千萬]+)(?=[{UNITS}])")

def tokens(s):
    """字元串 → [字元或 ("#", 數值)]；標點去掉。"""
    s, out, k = s.replace(" ", ""), [], 0
    for m in NUM_RE.finditer(s):
        out += [c for c in s[k:m.start()] if c not in PUNCT]
        if m.group(1):
            g = m.group(1)
            out.append(("#", float((int(g) if g.isdigit() else parse_cn(g)) + 1911)))
        elif m.group(2):
            v = float(m.group(2).replace(",", ""))
            out.append(("#", v * {"萬": 1e4, "億": 1e8}.get(m.group(3), 1)))
        else:
            if m.group(4) in ("萬", "千", "百"):   # 單獨的「萬」等不是數字
                out += list(m.group(4))
            else:
                out.append(("#", float(parse_cn(m.group(4)))))
        k = m.end()
    out += [c for c in s[k:] if c not in PUNCT]
    return out

NUM_KEY = "\x00"   # 數字的對齊鍵（不會與文字中的「#」相同）
key = lambda t: NUM_KEY if isinstance(t, tuple) else t

def number_check(claim, text):
    """回傳 (覆蓋率, 對齊的數字對, claim 的數字個數)。"""
    a, b = tokens(claim), tokens(text)
    ka, kb = [key(t) for t in a], [key(t) for t in b]
    chars = sum(k != NUM_KEY for k in ka)
    if not chars:
        return 0.0, [], 0
    sm = difflib.SequenceMatcher(None, ka, kb, autojunk=False)
    matched, pairs = 0, []
    for blk in sm.get_matching_blocks():
        for d in range(blk.size):
            ta, tb = a[blk.a + d], b[blk.b + d]
            if isinstance(ta, tuple):
                pairs.append((ta[1], tb[1]))
            else:
                matched += 1
    return matched / chars, pairs, ka.count(NUM_KEY)

NEG_CHARS, CORE_DROP = set("不未沒無非"), set("不未沒無非並從尚曾經已")
EXCL = {"非常", "非洲", "南非", "是非", "非凡", "不同", "不斷", "不久", "不少", "不過", "不僅", "不但", "不論", "不管", "無論",
        "無線", "不足", "不如", "無數", "不錯", "不再", "不得", "不只", "未來", "無敵", "無限", "無名", "不朽", "除非", "莫非", "非法"}

def neg_positions(s, i1, i2):
    return [p for p in range(i1, i2) if s[p] in NEG_CHARS and s[max(0, p - 1):p + 1] not in EXCL and s[p:p + 2] not in EXCL]

def is_flip(a_str, i1, i2, b_str, j1, j2):
    a, b = a_str[i1:i2], b_str[j1:j2]
    if len(a) > 3 or len(b) > 3:
        return False
    na, nb = bool(neg_positions(a_str, i1, i2)), bool(neg_positions(b_str, j1, j2))
    core = lambda x: "".join(c for c in x if c not in CORE_DROP)
    return na != nb and core(a) == core(b)

def negation_check(claim, text):
    """claim 與句子只差一個否定：回傳 True。"""
    a, b = norm(claim), norm(text)
    if len(a) < MIN_CLAIM:
        return False
    flips, other = 0, 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if is_flip(a, i1, i2, b, j1, j2):
            flips += 1
        else:
            other += i2 - i1   # 句子多出的內容不算
    return flips == 1 and other <= NEG_OTHER * len(a)

def check(claim, evidence):
    """回傳 (新標籤, 規則, 句子) 或 None。先數字、再否定。"""
    texts = [base_title(p) + page_sentences.get(p, {}).get(s, "") for p, s in evidence]
    best = None
    for t in texts:
        cover, pairs, n = number_check(claim, t)
        if n and cover >= NUM_COVER and pairs:
            if any(abs(x - y) > 1e-9 for x, y in pairs):
                cand = ("refutes", "數字不同", t, cover)
            elif len(pairs) == n and cover >= NUM_SUPPORT_COVER:
                cand = ("supports", "數字相同", t, cover)
            else:
                continue
            if best is None or cover > best[3]:
                best = cand
    if best:
        return best[:3]
    for t in texts:
        if negation_check(claim, t):
            return ("refutes", "否定不同", t)
    return None

assert tokens("民國95年2次") == [("#", 2006.0), "年", ("#", 2.0), "次"]
assert number_check("他在2006年出生", "他於民國95年出生")[1] == [(2006.0, 2006.0)]
assert negation_check("廖文毅一生未踏足民主運動", "廖文毅一生踏足民主運動")
assert not negation_check("他非常喜歡音樂", "他喜歡音樂")
print("規則自我測試通過")
'''

APPLY = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
def apply(preds, claims, evs, only=None, target="NOT ENOUGH INFO"):
    out, changes = list(preds), []
    for n, (p, c, ev) in enumerate(zip(preds, claims, evs)):
        if p != target or (only is not None and not only[n]):
            continue
        r = check(c, ev)
        if r and r[0] != p:
            out[n] = r[0]
            changes.append((n, r[1], r[0], r[2]))
    return out, changes

dev_claims = [r["claim"] for r in dev]
pred35b, ch = apply(p29e_dev, dev_claims, dev_ev)
by_rule = collections.defaultdict(collections.Counter)
for n, rule, new, _ in ch:
    by_rule[rule][("對" if new == gold[n] else f"錯（gold {gold[n]}）")] += 1
print("dev 改判（29e 判 NEI 的題目）：", len(ch), {k: dict(v) for k, v in by_rule.items()})
for n, rule, new, t in ch:
    print(f"  [{rule}] {'✓' if new == gold[n] else '✗ gold=' + gold[n]}  {dev_claims[n][:50]}  ｜  {t[:70]}")
s35b = strict(pred35b)
r2n = lambda p: sum(a == "refutes" and b == "NOT ENOUGH INFO" for a, b in zip(gold, p))
print(f"dev strict：29e 2350 → 35b {s35b}（門檻 2363）｜refutes→NEI {r2n(p29e_dev)} → {r2n(pred35b)}")

# 診斷（不採用）：同樣的規則套在 29e 判 supports 的題目上。
_, ch_s = apply(p29e_dev, dev_claims, dev_ev, target="supports")
print("診斷：若也套用在 29e 判 supports 的題目（不採用）：", len(ch_s), "題，其中對的",
      sum(new == gold[n] for n, _, new, _ in ch_s))
'''

FINAL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
test_claims = [r["claim"] for r in test]
real = [r["id"] < 32000 for r in test]
final, ch_t = apply(p29e_test, test_claims, test_ev, only=real)
_, ch_tmpl = apply(p29e_test, test_claims, test_ev, only=[not x for x in real])
print("test 改判（真實題）：", len(ch_t), dict(collections.Counter(r for _, r, _, _ in ch_t)), "｜樣板題若也套用會再改", len(ch_tmpl))
for n, rule, new, t in ch_t:
    print(f"  [{rule}] → {new}  {test_claims[n][:50]}  ｜  {t[:70]}")
with (OUTPUT_DIR / "submission-35b.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "predicted_label", "predicted_evidence"])
    for n, r in enumerate(test):
        if final[n] == p29e_test[n]:
            ev = sub29e.at[n, "predicted_evidence"]
        else:
            ev = json.dumps([] if final[n] == "NOT ENOUGH INFO" else [list(e) for e in test_ev[n]], ensure_ascii=False)
        w.writerow([r["id"], final[n], ev])
passed = s35b >= 2363
(OUTPUT_DIR / "submission-35b-dev-diagnostics.json").write_text(json.dumps({
    "dev_strict_29e": 2350, "dev_strict_35b": s35b, "passed": passed,
    "dev_changes": [{"claim": dev_claims[n], "rule": r, "new": new, "gold": gold[n], "sentence": t} for n, r, new, t in ch],
    "test_changes": [{"id": test[n]["id"], "claim": test_claims[n], "rule": r, "new": new, "sentence": t} for n, r, new, t in ch_t]},
    ensure_ascii=False, indent=1), encoding="utf-8")
print("提交規則（dev strict ≥ 2363）：", "達標" if passed else "未達標", "｜寫出 submission-35b.csv")
'''


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


cells = [{"cell_type": "markdown", "metadata": {}, "source": """# CFEVER：Submission 35b — 29e 加數字與否定的一致性檢查（只用 CPU）

29e 判 NEI 的題目，逐句與檢索到的證據（前面加頁面標題）比較，規則在第一次跑 dev 之前固定：
1. **數字**：數字正規化（民國→西元、中文數字→阿拉伯數字、逗號、萬／億）後對齊；claim 其餘字元有 ≥ 80% 對上、對齊的數字不同 → refutes；所有數字都對齊且相同、≥ 90% 對上 → supports。
2. **否定**（1 沒有改判時）：逐字對齊，剛好一處是否定的差異（不／未／沒／無／非、從未↔曾、尚未↔已…；排除 非常、不同、南非…），claim 其餘沒對上的字 ≤ 10% → refutes。

只套用在真實 test 題（id < 32000）；樣板題維持 29e。
""".splitlines(keepends=True)}, code(SETUP), code(RULES), code(APPLY), code(FINAL)]
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "nlp-hw3", "language": "python", "name": "nlp-hw3"}}, "nbformat": 4, "nbformat_minor": 5}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
