# Written with help from Claude (Anthropic), a generative AI assistant.
"""Bring the Report cells of the two final Kaggle notebooks (66-49, 66-41c) up to date (in place; run after the builders).
Numbers are the notebooks' own printouts (cached mode) and analysis/recall68 (Recall@N); later experiments 58-75 from EXPERIMENT_LOG.
Usage: nlp-hw3/bin/python analysis/notebook_builders/update_reports_final.py"""
import json
from pathlib import Path

def load(tag):
    p = Path(f"NLP_HW3_NTHU_115065538_kaggle_{tag}.ipynb"); nb = json.loads(p.read_text(encoding="utf-8"))
    i = next(k for k, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
    return p, nb, i, "".join(nb["cells"][i]["source"])
def once(t, old, new):
    assert t.count(old) == 1, (old[:50], t.count(old)); return t.replace(old, new)
def line_after(t, start, new_line, unbold=None):
    """Replace the line starting with `start` (optionally un-bolded via unbold=(old,new)) and add new_line after it."""
    lines = t.split("\n"); k = [j for j, l in enumerate(lines) if l.startswith(start)]
    assert len(k) == 1, (start, k)
    if unbold: lines[k[0]] = lines[k[0]].replace(*unbold)
    lines.insert(k[0] + 1, new_line); return "\n".join(lines)

# ---------- shared retrieval updates (Q1, Q2) and later experiments
DOC = ("| Document Recall@N | 0.8585 | 0.9310 | 0.9505 | **0.9580** |",
       "| Document Recall@N（條件式第二輪 re-ranker 之後） | 0.8585 | 0.9310 | 0.9505 | 0.9580 |\n"
       "| **Document Recall@N（最終 5 句，本次提交）** | 0.8585 | 0.9315 | 0.9520 | **0.9615** |")
DOC_BULLET = ("- 頁面 Recall@5 的演進：只有第一輪 re-ranker 時 0.9395 → 加超連結第二跳 0.9535 → 加條件式第二輪 re-ranker 0.9580。",
              "- 頁面 Recall@5 的演進：只有第一輪 re-ranker 時 0.9395 → 加超連結第二跳 0.9535 → 加條件式第二輪 re-ranker 0.9580 → "
              "證據補全、兄弟陳述句共識、去除重複之後（最終）0.9615。")
EVID = ("- 單句層級的 Recall@5（每一句標準證據分開算）是 0.9565。",
        "- 單句層級的 Recall@5（每一句標準證據分開算）是 0.9565。\n\n"
        "**第一輪排序的 Recall@N**（RoBERTa 與 DeBERTa re-ranker 的名次平均；每題約 100 個候選句；5 句的上限即候選池的 0.938）：\n\n"
        "| N | 1 | 2 | 3 | 5 | 10 | 20 | 50 | 100 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        "| Evidence Recall@N | 0.5040 | 0.7545 | 0.8365 | 0.8950 | 0.9210 | 0.9315 | 0.9375 | 0.9380 |\n"
        "| 標準證據句 Recall@N | 0.5510 | 0.7869 | 0.8605 | 0.9072 | 0.9271 | 0.9376 | 0.9422 | 0.9425 |\n\n"
        "**最終 5 句**（之後的三個步驟只換第 5 句或補上重複的空位，標籤不變；見第 4 題）：\n\n"
        "| 步驟 | Evidence Recall@5 | 單句證據的 claim（1,273 題） | 多句證據的 claim（727 題） | 標準證據句 Recall@5 |\n"
        "|---|---:|---:|---:|---:|\n"
        "| 條件式第二輪 re-ranker（上表最後一列） | 0.9225 | 0.9811 | 0.8198 | 0.9294 |\n"
        "| ＋LLM 分類器挑第 5 句 | 0.9275 | 0.9827 | 0.8308 | 0.9330 |\n"
        "| ＋兄弟陳述句共識換第 5 句 | 0.9310 | 0.9851 | 0.8363 | 0.9353 |\n"
        "| **＋去除重複（最終）** | **0.9310** | **0.9851** | **0.8363** | **0.9353** |\n\n"
        "- 「多句證據的 claim」是每一組標準證據都需要 ≥ 2 句的題目；剩下的證據錯誤幾乎都在這裡（0.836 對 0.985）。")
LATER = ("\n**共同的教訓**",
"""
**證據補全之後又試過、但沒有採用的方法**（門檻都事先固定為 dev strict 比目前最佳多 3 題以上）：

| 方法 | 結果 | 為什麼沒用 |
|---|---|---|
| 擴大證據補全的候選句 | dev 不變 | 多出的候選很少正好是缺的那一句。 |
| NEI 救援：判 NEI 的題目若換一句證據後 6 個 LLM 很有把握，就改判 supports／refutes | dev +9，但 public 0.894（−7 題） | 改判的題目常靠 infobox 列（「鍵 = 值」）：標註者幾乎不引用 infobox（只佔標準證據句的 0.44%），這類 claim 多半標成 NEI。 |
| 用學習的模型挑第 5 句（包括用 4-fold 交叉擬合的 re-ranker 在 train 上產生真實的漏句再訓練） | dev −3 | 容易補全的題目前面的步驟已處理；剩下的換句破壞多於補全。 |
| 證據改變後讓分類器重新判斷 | dev −1 | 換進來的句子多半是中性內容，改變標籤時偏向 NEI。 |
| 每個類別各訓練一個 one-vs-rest LoRA | refutes／NEI 難題上 AUC 0.889，低於 3 類模型的 0.903／0.904 | 拆成二元任務，失去類別之間的比較。 |
| 橋接搜尋、擴大第一輪候選 | 上限：只差一句的 53 題中最多 11 題可補，候選卻多出數百句 | 缺的頁面通常不在 claim 裡。 |
| 用真實的檢索雜訊訓練 encoder：train 改用交叉擬合 re-ranker 的前 5 句，缺標準證據者標 NEI（RetRobust 的想法） | dev −12 | encoder 更常把 supports／refutes 判成 NEI（refutes→NEI 146 → 163）。 |
| 別名索引：從每頁前 3 句的「又稱／簡稱／別名…」建 13.8 萬個別名，找回沒檢索到的頁面；6 個 LLM 選句 | 34 題缺頁中只有 6 題可達；dev −1 | 缺的頁面多是國家、省市、類別等「背景頁」，claim 中沒有線索。 |
| 兄弟陳述句的改寫偵測：兩句幾乎相同、都判 supports 時，差異詞不在證據中的那句改判 | 改 207 題，對 44、錯 135 | supports claim 本身常是改寫，用詞也不在證據中。 |
| 依賴 infobox 的 supports／refutes 改判 NEI | dev −2（只有 2 題符合） | re-ranker 已很少把 infobox 列排進前 5。 |
| 合併兩個最終提交：66-49 判 NEI、66-41c 判 supports／refutes 時用後者 | dev −4 到 −6（5 個 seed） | 被改的題目多數標準答案是 NEI。 |

**剩下的錯誤**（66-49，dev 3,000 題）：標籤錯 564 題（REFUTES↔NEI 268、SUPPORTS↔NEI 148、SUPPORTS↔REFUTES 148）；標籤對但證據不完整只有 65 題，其中 59 題是多句證據，34 題缺的是沒檢索到的頁面、23 題缺的句子在候選中但沒排進前 5、8 題的句子不在候選中。所以後期的證據方法每一個最多只能多幾題。

**共同的教訓**""")

def weights_section(n, tag, tested):
    return (f"\n**{n}. 上傳的模型權重與執行模式**：\n"
            "- 已存結果的 dataset 另外包含 n、a 兩組 8 個 encoder 的權重（2026-11-24 用完全相同的設定與資料重新訓練，訓練資料的 fingerprint 與原本相同），"
            "以及 W、X、Y 三組的 6 個 LoRA adapter。\n"
            "- 每一步的順序都是：已存的機率（快取）→ 上傳的權重 → 重新訓練。預設 `USE_SAVED_WEIGHTS = False`，逐列重現已提交的 CSV（約 30 秒，不需要 GPU）。\n"
            "- `USE_SAVED_WEIGHTS = True` 時改用上傳的權重在 GPU 上推論（需要 GPU 與網路，以下載 Qwen 原始模型）。GPU 訓練無法逐位元重現："
            "重新訓練的 encoder 與原本的預測一致率在 dev 是 91–95%、test 是 96–98%，因此結果會略有不同。\n"
            + ("- 已在模擬 Kaggle 的環境（24 GB GPU、沒有網路與 OpenCC）完整執行一次：68 分鐘，dev strict 2366（預設 2369），test 有 35 題真實題的標籤不同。"
               "提交的 CSV 用預設模式。\n" if tested else
               "- 這個模式會連帶重新計算最後檢查（驗證器從上傳的 a 組權重再訓練、CKIP 特徵、XGBoost），需要數小時的 GPU；我沒有完整執行過。提交的 CSV 用預設模式。\n"))

PICKS = """
**10. 兩個最終提交**：
- **66-49**（dev strict 2369，public 0.901）與 **66-41c**（dev strict 2366，public 0.901）。兩者的證據步驟完全相同，只差在標籤：test 上 51 題真實題不同（46 題來自 encoder 的 OCNLI warm-up，5 題來自 41c 的最後檢查），其餘 5,949 列（包括證據）完全相同。
- 我逐題閱讀這 51 題的證據並自行判斷（不是官方答案）：66-49 答對 21 題（另 1 題傾向），66-41c 答對 20 題（另 5 題傾向），4 題無法判斷，大致打平，與兩者相同的 public 分數一致。
- 兩者錯在不同的題目，所以同時選兩個可以分散風險；public 約 1,000 題、一題約 0.001，無法分辨兩者，所以不用 public 決定。
"""

# ---------- 66-49
p, nb, i, t = load("66-49")
t = once(t, *DOC); t = once(t, *DOC_BULLET); t = once(t, *EVID); t = once(t, *LATER)
t = line_after(t, "| **同上，a 組換成 n 組（本次）** |",
               "| **＋證據補全、兄弟陳述句、去除重複（本次最終；標籤不變）** | **0.8113** | **0.7897（2369）** | 0.868／0.764／0.802 |",
               unbold=("| **同上，a 組換成 n 組（本次）** | **0.8113** | **0.7843（2353）** |", "| 同上，a 組換成 n 組 | 0.8113 | 0.7843（2353） |"))
t = line_after(t, "| **4 個 encoder 先在 OCNLI 上 warm-up：a 組換成 n 組（本次提交）** |",
               "| ＋LLM 分類器挑第 5 句（證據補全） | 0.7877 | 0.901 |\n| ＋兄弟陳述句共識換第 5 句 | 0.7897 | 0.901 |\n"
               "| **＋去除重複的證據句（本次提交 66-49）** | **0.7897** | **0.901** |",
               unbold=("| **4 個 encoder 先在 OCNLI 上 warm-up：a 組換成 n 組（本次提交）** |", "| 4 個 encoder 先在 OCNLI 上 warm-up：a 組換成 n 組 |"))
t = once(t, "- n 組的 4 個 encoder 的機率也存成快取，Kaggle 上直接讀取；沒有快取時重新 warm-up 與訓練約需 4 小時（單張 24 GB GPU）。",
         "- n 組的 4 個 encoder 的機率也存成快取，Kaggle 上直接讀取；沒有快取時改用上傳的權重（見第 11 點），兩者都沒有才重新 warm-up 與訓練（約 4 小時，單張 24 GB GPU）。\n"
         "- dev strict 以 notebook 印出的數字為準（2369）；離線用同一套步驟重算是 2371，差的 2 題來自證據補全一步在離線版與 notebook 中的實作細節。")
t = once(t, "\n## References", PICKS + weights_section(11, "66-49", True) + "\n## References")
t = once(t, "4 個 encoder 在訓練前先在 OCNLI 的 entailment／contradiction 上 warm-up 1 個 epoch（n 組）。",
         "4 個 encoder 在訓練前先在 OCNLI 的 entailment／contradiction 上 warm-up 1 個 epoch（n 組）。最後只動證據：LLM 分類器挑第 5 句、兄弟陳述句共識換第 5 句、去除重複（dev strict 2353 → 2369）。")
nb["cells"][i]["source"] = t.splitlines(keepends=True); p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8"); print("updated", p)

# ---------- 66-41c
p, nb, i, t = load("66-41c")
p49, nb49, i49, t49 = load("66-49")
sec8 = t49[t49.index("**8. 證據補全（本 notebook 新增）**"):t49.index("**9. 兄弟陳述句共識與去除重複")]
sec8 = once(sec8, "（dev，3,000 題；用本組合的標籤）", "（dev，3,000 題；用 41c 第 1 個 seed 的標籤）")
sec8 = once(sec8, "test 上換了 128 題的第 5 句", "test 上換了 125 題的第 5 句")
sec8 = once(sec8, "用另一個提交（41c）的標籤，5 個 seed 都是 +10。", "用另一個提交（49）的標籤也是 +10。")
sec9 = t49[t49.index("**9. 兄弟陳述句共識與去除重複"):t49.index("\n**10. 兩個最終提交**")]
start = sec9.index("- **結果**"); end = sec9.index("- **限制**")
sec9 = sec9[:start] + ("- **結果**（dev，3,000 題；用 41c 第 1 個 seed 的標籤）：兄弟陳述句換了 301 題的第 5 句，strict 2360 → 2366（+6；事先固定的規則是 ≥ 2 票，"
                       "≥ 3 票在看過兩者後選定）。去除重複：dev 23 題、strict +0（只增加句子，不會變差）。test：兄弟陳述句換了 267 題、去除重複 34 題。\n") + sec9[end:]
t = once(t, *DOC); t = once(t, *DOC_BULLET); t = once(t, *EVID); t = once(t, *LATER)
t = line_after(t, "| **＋最後檢查（本次；5 個 seed 的 cross-validation）** |",
               "| **＋證據補全、兄弟陳述句、去除重複（本次最終；第 1 個 seed 的標籤；標籤不變）** | 0.8103 | **0.7887（2366）** | 0.868／0.763／0.800 |",
               unbold=("| **＋最後檢查（本次；5 個 seed 的 cross-validation）** | — | **0.7836（2349–2352，平均 2350.8）** |",
                       "| ＋最後檢查（5 個 seed 的 cross-validation） | — | 0.7836（2349–2352，平均 2350.8） |"))
t = line_after(t, "| **＋保守的最後檢查（驗證器＋規則特徵）（本次提交）** |",
               "| ＋LLM 分類器挑第 5 句（證據補全） | 0.7867 | 0.901 |\n| ＋兄弟陳述句共識換第 5 句 | 0.7887 | 0.901 |\n"
               "| **＋去除重複的證據句（本次提交 66-41c）** | **0.7887** | **0.901** |",
               unbold=("| **＋保守的最後檢查（驗證器＋規則特徵）（本次提交）** | 0.7836 | 0.901 |", "| ＋保守的最後檢查（驗證器＋規則特徵） | 0.7836 | 0.901 |"))
t = once(t, "（test 上改 6 題）。", "（test 上改 6 題）。最後只動證據：LLM 分類器挑第 5 句、兄弟陳述句共識換第 5 句、去除重複（dev strict 2350 → 2366）。")
t = once(t, "\n## References", "\n" + sec8 + sec9 + PICKS + weights_section(11, "66-41c", False) + "\n## References")
nb["cells"][i]["source"] = t.splitlines(keepends=True); p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8"); print("updated", p)
