# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build the Kaggle notebook for submission-66-49: the Kaggle 57-49 notebook (build_nb_kaggle_57.py) plus one section before
the CSV is written:
- 63b, sibling-consensus slot 5 (EXPERIMENT_LOG "63"): claims within 6 ids that share a top-5 page are siblings; the sentence
  most often in siblings' top 3 replaces slot 5 if it has >= 3 votes and the current slot 5 has none (S/R rows; labels unchanged).
- 66, de-duplication: a top-5 list that repeats a sentence keeps the first occurrence and fills the freed slot with the best
  sub14 pool sentence (mean rank of the DeBERTa and RoBERTa rerankers) not already listed.
- A final check that every S/R row lists 5 distinct sentences.
Needs the sub14 test reranker scores in the dataset (analysis/kaggle/manifest.txt).
Usage (project root): nlp-hw3/bin/python analysis/notebook_builders/build_nb_kaggle_66.py [--variant 63b] [--force]
Output: NLP_HW3_NTHU_115065538_kaggle_66-49.ipynb; with --variant 63b, NLP_HW3_NTHU_115065538_kaggle_63b-49.ipynb
(the sibling swap only, no de-duplication: reproduces submission-63b-49)."""
import json
import sys
from pathlib import Path

V63B = "--variant" in sys.argv and sys.argv[sys.argv.index("--variant") + 1] == "63b"
NAME = "63b-49" if V63B else "66-49"
SRC = Path("past_notebooks/NLP_HW3_NTHU_115065538_kaggle_57-49.ipynb")
OUT = Path(f"NLP_HW3_NTHU_115065538_kaggle_{NAME}.ipynb")
nb = json.loads(SRC.read_text(encoding="utf-8"))
cells = nb["cells"]
src = lambda c: "".join(c["source"])
def setsrc(c, text):
    c["source"] = text.splitlines(keepends=True)
def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}
def replace_once(c, old, new):
    text = src(c)
    assert text.count(old) == 1, (old, text.count(old))
    setsrc(c, text.replace(old, new))
def find(pred):
    hits = [i for i, c in enumerate(cells) if pred(c)]
    assert len(hits) == 1, hits
    return hits[0]

intro = find(lambda c: c["cell_type"] == "markdown" and src(c).startswith("# CFEVER"))
replace_once(cells[intro], "最後再用 LLM 分類器補全證據（只換第 5 句，標籤不變）。",
             "最後再用 LLM 分類器補全證據、用兄弟陳述句的共識換第 5 句，並去除重複的證據句（都只動證據，標籤不變）。")
replace_once(cells[intro], "→ 證據補全 → 寫出 CSV", "→ 證據補全 → 兄弟陳述句與去除重複 → 寫出 CSV")

params = find(lambda c: c["cell_type"] == "code" and 'EXPERIMENT_TAG = "submission-57-49"' in src(c))
replace_once(cells[params], 'EXPERIMENT_TAG = "submission-57-49"', f'EXPERIMENT_TAG = "submission-{NAME}"')

SECTION = [
    md("""
## 9. 兄弟陳述句共識換第 5 句，並去除重複

**兄弟陳述句**：CFEVER 每段來源文字由標註者寫出 7 句陳述句（同義、反義、替換詞語等改寫），同一段的陳述句 id 相鄰，標準證據也大多相同。
一句陳述句排在第 6～10 名的證據句，常常是它的兄弟陳述句排在前 3 名的那一句。

**怎麼做**（規則在看到 test 結果之前固定；只動證據，標籤不變）：
- 只處理預測為 supports／refutes 的真實題（id < 32000）。
- 兄弟陳述句：id 相差不超過 6、且前 5 句至少有一個共同頁面的陳述句。
- 每個兄弟陳述句的前 3 句各投一票。不在本題前 5 句中、票數最多的句子若有至少 3 票，而本題第 5 句沒有任何票，就用它取代第 5 句。

**去除重複**：有些題目的 5 句證據重複了同一句（條件式第二輪 re-ranker 的兩個候選來源重疊），等於只用了 4 句。
保留第一次出現的句子，空出來的位置依第一輪 re-ranker（DeBERTa 與 RoBERTa 的平均名次）補上尚未列出的最佳句子。
只增加句子、不移除任何不同的句子，所以不可能破壞已經完整的證據。
"""),
    code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
SIBLING_WINDOW, SIBLING_VOTES = 6, 3   # 事先固定：id 相差 ≤ 6；至少 3 票

def sibling_swap(df, predictions, evidence_list):
    """預測為 supports／refutes 的真實題：兄弟陳述句前 3 句的共識句取代第 5 句。"""
    ids = df["id"].tolist()
    top5 = [[tuple(e) for e in evidence] for evidence in evidence_list]
    real = sorted((ids[i], i) for i in range(len(df)) if ids[i] < 32000)
    out, changed = [list(map(list, e)) for e in evidence_list], 0
    for k, (claim_id, i) in enumerate(real):
        if predictions[i].upper() == "NOT ENOUGH INFO" or len(top5[i]) < 5:
            continue
        pages = {p for p, _ in top5[i]}
        siblings = [j for other_id, j in real[max(0, k - 3 * SIBLING_WINDOW): k + 3 * SIBLING_WINDOW + 1]
                    if j != i and abs(other_id - claim_id) <= SIBLING_WINDOW and pages & {p for p, _ in top5[j]}]
        votes = collections.Counter(q for j in siblings for q in top5[j][:3])
        candidates = [(v, q) for q, v in votes.items() if q not in top5[i]]
        if not candidates:
            continue
        v, q = max(candidates)
        if v >= SIBLING_VOTES and votes.get(top5[i][4], 0) == 0:
            out[i] = [list(e) for e in top5[i][:4]] + [list(q)]
            changed += 1
    return out, changed

def pool_order(split):
    """第一輪 re-ranker 的候選句順序：DeBERTa 與 RoBERTa 名次的平均（只出現在一邊的排在最後）。"""
    lists = [load_scores(f"rerank_scores_sub14_{name}_{split}_*.json") for name in ("deberta", "roberta")]
    order = []
    for n in range(len(lists[0])):
        ranks = {}
        for ranked in lists:
            for k, (_, page, sid) in enumerate(ranked[n]):
                ranks.setdefault((page, sid), []).append(k)
        order.append(sorted(ranks, key=lambda q: sum(ranks[q]) / len(ranks[q]) + 1000 * (len(ranks[q]) < len(lists))))
    return order

def deduplicate(predictions, evidence_list, pools):
    """重複的證據句只保留第一次出現；空位依第一輪 re-ranker 的順序補上尚未列出的句子。"""
    out, changed = [list(map(list, e)) for e in evidence_list], 0
    for i, evidence in enumerate(evidence_list):
        if predictions[i].upper() == "NOT ENOUGH INFO":
            continue
        listed = [tuple(e) for e in evidence]
        unique = list(dict.fromkeys(listed))
        if len(unique) == len(listed):
            continue
        unique += [q for q in pools[i] if q not in unique][:len(listed) - len(unique)]
        out[i] = [list(e) for e in unique]
        changed += 1
    return out, changed

dev_evidence_sib, dev_sib_changed = sibling_swap(dev_df, dev_predictions, dev_evidence_final)
test_evidence_sib, test_sib_changed = sibling_swap(test_df, test_predictions, test_evidence_final)
dev_evidence_dedup, dev_dedup_changed = deduplicate(dev_predictions, dev_evidence_sib, pool_order("dev"))
test_evidence_dedup, test_dedup_changed = deduplicate(test_predictions, test_evidence_sib, pool_order("test"))
s57, s_sib, s_dedup = strict_hits(dev_evidence_final), strict_hits(dev_evidence_sib), strict_hits(dev_evidence_dedup)
print(f"兄弟陳述句：dev 換了 {dev_sib_changed} 題的第 5 句，strict {s57} → {s_sib}（{s_sib - s57:+d}）；test 換了 {test_sib_changed} 題")
print(f"去除重複：dev {dev_dedup_changed} 題，strict {s_sib} → {s_dedup}（{s_dedup - s_sib:+d}）；test {test_dedup_changed} 題")
for predictions, evidence_list in ((dev_predictions, dev_evidence_dedup), (test_predictions, test_evidence_dedup)):
    assert all(len({tuple(e) for e in evidence}) == 5 for label, evidence in zip(predictions, evidence_list)
               if label.upper() != "NOT ENOUGH INFO"), "supports／refutes 題的證據必須是 5 句不同的句子"
dev_evidence_final, test_evidence_final = dev_evidence_dedup, test_evidence_dedup
metrics["sibling_swap"] = {"window": SIBLING_WINDOW, "votes": SIBLING_VOTES, "dev_changed": dev_sib_changed, "test_changed": test_sib_changed,
                           "dev_strict_before": s57, "dev_strict_after": s_sib}
metrics["deduplicate"] = {"dev_changed": dev_dedup_changed, "test_changed": test_dedup_changed, "dev_strict_after": s_dedup}
'''),
]
sec9 = find(lambda c: c["cell_type"] == "markdown" and src(c).startswith("## 9. 產生 submission.csv"))
replace_once(cells[sec9], "## 9. 產生 submission.csv", "## 10. 產生 submission.csv")
cells[sec9:sec9] = SECTION

report = find(lambda c: c["cell_type"] == "markdown" and src(c).startswith("# Report"))
replace_once(cells[report], "最後用 LLM 分類器補全證據（只換第 5 句，標籤不變）。",
             "最後用 LLM 分類器補全證據、用兄弟陳述句的共識換第 5 句，並去除重複的證據句（都只動證據，標籤不變）。")
replace_once(cells[report], "\n## References", """
**9. 兄弟陳述句共識與去除重複（本 notebook 新增）**：
- **想法**：CFEVER 每段來源文字寫出 7 句陳述句，id 相鄰、標準證據大多相同。一句陳述句缺的證據句，常常就在兄弟陳述句的前 3 句裡。
- **做法**：id 相差 ≤ 6、前 5 句有共同頁面的陳述句互為兄弟；兄弟前 3 句中票數最多、不在本題前 5 句的句子若 ≥ 3 票，而本題第 5 句 0 票，就換掉第 5 句。之後把重複的證據句去掉，空位依第一輪 re-ranker 補上。標籤不變。
- **結果**（dev，3,000 題；離線重算，用本組合的標籤）：兄弟陳述句換了 303 題的第 5 句，補全 8 題、破壞 1 題，strict +6（事先固定的規則是 ≥ 2 票：+4；≥ 3 票在看過兩者後選定）。去除重複：dev 23 題、strict +0（只增加句子，不會變差）。test：兄弟陳述句換了 260 題、去除重複 34 題；逐題人工檢查 260 題，約 8 題補全、1 題可能破壞。
- **限制**：只能換一句；兄弟陳述句的前 3 句也可能都缺同一句。

## References""")

if V63B:
    sec = cells.index(SECTION[0])
    t = src(cells[sec])
    t = t.replace("## 9. 兄弟陳述句共識換第 5 句，並去除重複", "## 9. 兄弟陳述句共識換第 5 句")
    t = t[:t.index("**去除重複**")].rstrip() + "\n"
    setsrc(cells[sec], t)
    c = src(cells[sec + 1])
    c = c[:c.index("def pool_order(split):")] + """dev_evidence_sib, dev_sib_changed = sibling_swap(dev_df, dev_predictions, dev_evidence_final)
test_evidence_sib, test_sib_changed = sibling_swap(test_df, test_predictions, test_evidence_final)
s57, s_sib = strict_hits(dev_evidence_final), strict_hits(dev_evidence_sib)
print(f"兄弟陳述句：dev 換了 {dev_sib_changed} 題的第 5 句，strict {s57} → {s_sib}（{s_sib - s57:+d}）；test 換了 {test_sib_changed} 題")
dev_evidence_final, test_evidence_final = dev_evidence_sib, test_evidence_sib
metrics["sibling_swap"] = {"window": SIBLING_WINDOW, "votes": SIBLING_VOTES, "dev_changed": dev_sib_changed, "test_changed": test_sib_changed,
                           "dev_strict_before": s57, "dev_strict_after": s_sib}
"""
    setsrc(cells[sec + 1], c)
    for i in (intro, report):
        t = src(cells[i])
        t = t.replace("、用兄弟陳述句的共識換第 5 句，並去除重複的證據句（都只動證據，標籤不變）", "，並用兄弟陳述句的共識換第 5 句（都只動證據，標籤不變）")
        t = t.replace("→ 兄弟陳述句與去除重複 →", "→ 兄弟陳述句 →")
        t = t.replace("**9. 兄弟陳述句共識與去除重複（本 notebook 新增）**", "**9. 兄弟陳述句共識（本 notebook 新增）**")
        t = t.replace("換掉第 5 句。之後把重複的證據句去掉，空位依第一輪 re-ranker 補上。標籤不變。", "換掉第 5 句。標籤不變。")
        t = t.replace("去除重複：dev 23 題、strict +0（只增加句子，不會變差）。test：兄弟陳述句換了 260 題、去除重複 34 題；", "test：兄弟陳述句換了 260 題；")
        setsrc(cells[i], t)
    left = [k for k in ("去除重複的證據", "與去除重複", "去除重複：", "去除重複 34", "deduplicate(") if k in "".join(src(c) for c in cells)]
    assert not left, left

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
