# Written with help from Claude (Anthropic), a generative AI assistant.
"""Rebuild NLP_HW3_NTHU_115065538_kaggle_63b-49.ipynb from the finished 66-49 notebook (weights fallback + full report),
without the 66 de-duplication step: cells 53-54 (sibling swap) come from the original 63b-49 notebook at commit 029d0c7.
63b-49 and 66-49 have identical labels; on dev the de-duplication changed 23 rows and +0 strict, and every dev Recall@N is
identical (checked with recall68's code), so the report numbers stay and only the de-duplication text is removed.
Usage: nlp-hw3/bin/python analysis/notebook_builders/build_nb_kaggle_63b_final.py"""
import json, subprocess
from pathlib import Path

SRC = Path("NLP_HW3_NTHU_115065538_kaggle_66-49.ipynb")
OUT = Path("NLP_HW3_NTHU_115065538_kaggle_63b-49.ipynb")
old = json.loads(subprocess.run(["git", "show", "029d0c7:past_notebooks/NLP_HW3_NTHU_115065538_kaggle_63b-49.ipynb"],
                                check=True, capture_output=True, text=True).stdout)["cells"]
nb = json.loads(SRC.read_text(encoding="utf-8"))
cells = nb["cells"]
src = lambda c: "".join(c["source"])
assert len(cells) == len(old) == 62 and src(cells[53]).startswith("## 9. 兄弟陳述句共識換第 5 句，並去除重複")

def sub(text, pairs, where):
    for a, b in pairs:
        assert text.count(a) == 1, (where, a[:50], text.count(a))
        text = text.replace(a, b)
    return text

def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)

# sibling step without de-duplication (original 63b-49 cells)
cells[53], cells[54] = old[53], old[54]
assert "deduplicate" not in src(cells[54])

put(0, sub(src(cells[0]), [
    ("LLM 分類器補全證據、用兄弟陳述句的共識換第 5 句，並去除重複的證據句（都只動證據，標籤不變）",
     "LLM 分類器補全證據，並用兄弟陳述句的共識換第 5 句（都只動證據，標籤不變）"),
    ("兄弟陳述句與去除重複 → 寫出 CSV", "兄弟陳述句 → 寫出 CSV"),
], "cell 0"))
put(4, sub(src(cells[4]), [('EXPERIMENT_TAG = "submission-66-49"', 'EXPERIMENT_TAG = "submission-63b-49"')], "cell 4"))

R = [
    # overview flowchart
    ("LLM 挑第 5 句 -> 兄弟陳述句共識 -> 去除重複\n", "LLM 挑第 5 句 -> 兄弟陳述句共識\n"),
    # Q1
    ("證據補全、兄弟陳述句共識、去除重複之後（最終）0.9615", "證據補全與兄弟陳述句共識之後（最終）0.9615"),
    # Q2
    ("  |    兄弟陳述句共識換第 5 句 .... 0.9310\n  |    去除重複的證據句 .......... 0.9310\n",
     "  |    兄弟陳述句共識換第 5 句 .... 0.9310\n"),
    ("\n   - **去除重複**：5 句中重複出現的句子只留一次，空位依第一輪 re-ranker 的順序補上；只增加句子，不會破壞已經完整的證據。", ""),
    ("（上面第 5 步的三個證據補全步驟；只換第 5 句或補上重複的空位，標籤不變）", "（上面第 5 步的兩個證據補全步驟；只換第 5 句，標籤不變）"),
    ("| ＋兄弟陳述句共識換第 5 句 | 0.9310 | 0.9851 | 0.8363 | 0.9353 |\n| **＋去除重複（最終）** | **0.9310** | **0.9851** | **0.8363** | **0.9353** |",
     "| **＋兄弟陳述句共識換第 5 句（最終）** | **0.9310** | **0.9851** | **0.8363** | **0.9353** |"),
    # Q3
    ("＋證據補全、兄弟陳述句共識、去除重複（只換證據的第 5 句", "＋證據補全、兄弟陳述句共識（只換證據的第 5 句"),
    ("public 0.887（66-49 為 0.901", "public 0.887（本提交為 0.901"),
    # Q4
    ("9. 兄弟陳述句共識與去除重複　10. 兩個最終提交", "9. 兄弟陳述句共識　10. 與其他版本的比較"),
    ("（LLM 分類器挑第 5 句、兄弟陳述句共識、去除重複），標籤不變", "（LLM 分類器挑第 5 句、兄弟陳述句共識），標籤不變"),
    ("| ＋兄弟陳述句共識換第 5 句 | 0.7897 | 0.901 |\n| **＋去除重複的證據句（本次提交 66-49）** | **0.7897** | **0.901** |",
     "| **＋兄弟陳述句共識換第 5 句（本次提交 63b-49）** | **0.7897** | **0.901** |"),
    ("| 合併兩個最終提交：66-49 判 NEI、66-41c 判 supports／refutes 時用後者 |",
     "| 合併兩組標籤：本提交判 NEI、41c 版本（a 組 encoder＋最後檢查）判 supports／refutes 時用後者 |"),
    ("**剩下的錯誤**（66-49，dev 3,000 題）", "**剩下的錯誤**（本提交，dev 3,000 題）"),
    ("**9. 兄弟陳述句共識與去除重複（本 notebook 新增）**", "**9. 兄弟陳述句共識（本 notebook 新增）**"),
    ("就換掉第 5 句。之後把重複的證據句去掉，空位依第一輪 re-ranker 補上。標籤不變。", "就換掉第 5 句。標籤不變。"),
    ("strict +6（事先固定的規則是 ≥ 2 票：+4；≥ 3 票在看過兩者後選定）。去除重複：dev 23 題、strict +0（只增加句子，不會變差）。test：兄弟陳述句換了 260 題、去除重複 34 題；",
     "strict +6（事先固定的規則是 ≥ 2 票：+4；≥ 3 票在看過兩者後選定）。test：換了 260 題；"),
]
TEN_OLD_START, TEN_OLD_END = "**10. 兩個最終提交**：\n", "\n\n**11. 上傳的模型權重與執行模式**："
TEN_NEW = """**10. 與其他版本的比較**：
- 本提交 **63b-49**（dev strict 2369，public 0.901）之後還做了兩個版本：**66-49**（dev strict 2369，public 0.901）與 **66-41c**（dev strict 2366，public 0.901）。
- **66-49 = 本提交＋去除重複的證據句**，標籤完全相同。有些題目的 5 句證據重複了同一句（條件式第二輪 re-ranker 的兩個候選來源重疊），等於只用了 4 句；66-49 把重複的句子只留一次，空位依第一輪 re-ranker 的順序補上新句子。dev 上改了 23 題、strict +0，所有 dev Recall@N 都與本提交相同；test 上改了 34 題 supports／refutes 的證據，其餘 5,966 列完全相同。
- **66-41c** 用 a 組 encoder（沒有 OCNLI warm-up）並加上 41c 的最後檢查（驗證器＋規則特徵），證據步驟與 66-49 相同。與本提交在 test 上有 51 題真實題的標籤不同（46 題來自 encoder 的 OCNLI warm-up，5 題來自 41c 的最後檢查）。
- 我逐題閱讀這 51 題的證據並自行判斷（不是官方答案）：本提交（與 66-49 相同的標籤）答對 21 題（另 1 題傾向），66-41c 答對 20 題（另 5 題傾向），4 題無法判斷，大致打平，與相同的 public 分數一致。public 約 1,000 題、一題約 0.001，無法分辨這三個版本。"""
WEIGHTS = [
    ("- 已在模擬 Kaggle 的環境（24 GB GPU、沒有網路與 OpenCC）完整執行一次：68 分鐘，dev strict 2366（預設 2369），test 有 35 題真實題的標籤不同；這個 CSV 上傳後 public 同樣是 0.901。提交的 CSV 用預設模式。",
     "- 已在模擬 Kaggle 的環境（24 GB GPU、沒有網路與 OpenCC）完整執行一次（用 66-49 版本，程式與本 notebook 只差最後的「去除重複」一步）：68 分鐘，dev strict 2366（預設 2369），test 有 35 題真實題的標籤不同；這個 CSV 上傳後 public 同樣是 0.901。提交的 CSV 用預設模式。"),
    ("- **在 Kaggle 上實際執行驗證**：本 notebook 以預設模式在 Kaggle 上執行，產生的 submission.csv 上傳後 public 同樣是 0.901。",
     "- **執行驗證**：本 notebook 以預設模式在模擬 Kaggle 的環境（只有上傳的 dataset，沒有 GPU 與網路）執行，逐列重現已提交的 submission-63b-49.csv（public 0.901）。"),
]
t = sub(src(cells[61]), R + WEIGHTS, "report")
a, b = t.index(TEN_OLD_START), t.index(TEN_OLD_END)
t = t[:a] + TEN_NEW + t[b:]
put(61, t)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT)
for i, c in enumerate(cells):   # every remaining mention, for review
    for line in src(c).splitlines():
        if "去除重複" in line or "66-49" in line:
            print(f"  cell {i}: {line[:150]}")
