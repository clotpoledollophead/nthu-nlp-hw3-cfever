# Written with help from Claude (Anthropic), a generative AI assistant.
"""Make each answer of the two final reports readable on its own (TAs score per question). In place; run after add_flowcharts.py.
- one-sentence answer with the headline number at the start of Q1-Q3; metric definitions before the Q3 table
- plain explanations of 超連結第二跳 and 兄弟陳述句 (with examples); evidence-completion steps described inside Q2
- cross-references between questions removed; a section list and glossary at the start of Q4
Usage: nlp-hw3/bin/python analysis/notebook_builders/clarify_reports.py"""
import json
from pathlib import Path

HOP = ("**超連結第二跳**是什麼：Wikipedia 句子裡的詞常連到另一個頁面，例如〈吳汝俊〉頁面的「生於江蘇南京」連到〈南京市〉。"
       "很多 claim 的證據需要兩個頁面：一個是 claim 的主角，另一個是句子中提到的地點、人物或作品。"
       "所以先找出最相關的前 3 句證據，再把這些句子連到的頁面也當成候選頁面、從中找證據句。"
       "從第一個頁面沿著連結「再跳一次」到第二個頁面，所以叫第二跳。")
SIB = ("**兄弟陳述句**是什麼：CFEVER 的標註者會對同一段 Wikipedia 文字寫出約 7 句陳述句（改寫、換詞、否定、加入沒提到的資訊等），"
       "這些陳述句的 id 相鄰，標準證據也大多相同；我們把它們稱為彼此的「兄弟陳述句」。"
       "例如 test 中 id 23953「1997年開始興建的臺北市立天母棒球場內有大型螢幕與數位告示牌」與 id 23955「臺北市立天母棒球場於民國86年開始興建，內設有大型螢幕與電子看板」"
       "就是同一段文字寫出的兄弟，證據都是〈臺北市立天母棒球場〉的同兩句。"
       "因此一句陳述句的第 5 句證據不確定時，可以參考兄弟們排在前 3 名的句子。")

LEAD = {
 "Q1": ("1. Describe your method for retrieving Wikipedia documents (5%) and report Recall@N on development set (5%).\n\nAnswer:\n\n",
        "**一句話回答**：用兩種互補的方法找候選頁面——claim 中直接出現的頁面標題（字串比對），以及語意相近的頁面（在 train 上 fine-tune 的 bge-m3）；"
        "再沿著證據句中的超連結補上第二個頁面。頁面的最終排序由選出的 5 句證據決定。dev 上的 Document Recall@5 是 **0.9615**（2,000 題可驗證的 claim）。\n\n"),
 "Q2": ("2. Describe your method for retrieving evidence (5%) and report Recall@N on development set (5%).\n\nAnswer:\n\n",
        "**一句話回答**：先用字元 bigram 從候選頁面中篩出 100 句，再用三個 cross-encoder re-ranker 逐句排序；接著用超連結第二跳與「條件式第二輪 re-ranker」"
        "（把已找到的第 1 句一起放進查詢）找出需要兩句以上才成立的證據；最後只對判為 supports／refutes 的題目換掉第 5 句來補全證據。"
        "dev 上的 Evidence Recall@5 是 **0.931**（2,000 題可驗證的 claim；單句證據 0.985、多句證據 0.836）。\n\n"),
}
Q3_LEAD = {
 "66-49": ("**一句話回答**：18 個參數量都小於 1B 的分類器（4 個 encoder 與 7 組各 2 個 LoRA mini LLM）讀「claim＋5 句證據」，"
           "以兩種機率平均（組合甲、組合乙）、一條保守的合併規則與一個「同類詞替換」偵測器決定標籤。dev 的 Label Accuracy 是 **0.8113**（3,000 題）。\n\n"),
 "66-41c": ("**一句話回答**：18 個參數量都小於 1B 的分類器（4 個 encoder 與 7 組各 2 個 LoRA mini LLM）讀「claim＋5 句證據」，"
            "以兩種機率平均（組合甲、組合乙）、一條保守的合併規則與一個「同類詞替換」偵測器決定標籤；"
            "最後對 ensemble 最拿不定的題目，用另外訓練的驗證器與規則特徵重新判斷，只改非常有把握的題目。dev 的 Label Accuracy 約 **0.81**（3,000 題）。\n\n"),
}
Q3_ANCHOR = "3. Describe your classification method (5%) and report Accuracy on development set (5%).\n\nAnswer:\n\n"
METRICS = ("**評估指標**：Label Accuracy＝標籤正確的比例；Strict CFEVER＝標籤正確，而且（supports／refutes）5 句證據完整包含一組標準證據的比例"
           "（括號內是 3,000 題中的題數）；Recall S／R／NEI＝各類別中預測正確的比例。\n\n**Dev 結果（3,000 題）**：")

COMMON = [
 # Q1
 ("4. **超連結第二跳**：前 3 句證據中的超連結目標，若不在前 5 個頁面中，就加入成為候選頁面（見下一題）。",
  "4. **超連結第二跳**：句子層級的 re-ranker 選出前 3 句證據後，這些句子中的超連結目標若不在前 5 個頁面中，就加入成為候選頁面。\n   - " + HOP),
 ("5. **最終頁面排序**：依最終 5 句證據的順序排出頁面。換句話說，頁面最後由句子層級的 re-ranker 決定。",
  "5. **最終頁面排序**：依最終 5 句證據的順序排出頁面。換句話說，頁面最後由句子層級的步驟決定：兩輪 re-ranker 選出 5 句，"
  "再對判為 supports／refutes 的題目換掉第 5 句以補全證據（下表兩列分別是補全前與補全後）。"),
 ("| Document Recall@N（條件式第二輪 re-ranker 之後） |", "| Document Recall@N（re-ranker 選出的 5 句，補全前） |"),
 # Q2
 ("\n\n**Recall@5（dev，2,000 題 supports／refutes",
  "\n5. **證據補全**（只對判為 supports／refutes 的題目；標籤不變，只換第 5 句）：\n"
  "   - **LLM 分類器挑第 5 句**：候選是已在前 5 句中的頁面上的第 0 句，以及與前 5 句相距 3 句以內的句子；每個候選取代第 5 句形成一組新的 5 句，"
  "用 6 個 LoRA 分類器（分類一題中的 W、X、Y 組，不重新訓練）計算它支持「預測標籤」的機率，平均提高 ≥ 0.10 才換。\n"
  "   - **兄弟陳述句共識**：" + SIB + "做法：id 相差 ≤ 6、而且前 5 句有共同頁面的陳述句各以前 3 句投票；"
  "不在本題前 5 句中的句子若有 ≥ 3 票，而本題的第 5 句沒有任何票，就換成它。\n"
  "   - **去除重複**：5 句中重複出現的句子只留一次，空位依第一輪 re-ranker 的順序補上；只增加句子，不會破壞已經完整的證據。\n"
  "\n**Recall@5（dev，2,000 題 supports／refutes"),
 ("3. **超連結第二跳**：前 3 句證據中連到的頁面，各用 bigram 預選 20 句，交給 re-ranker 打分數。這一步主要救回需要兩個頁面的 claim。",
  "3. **超連結第二跳**：前 3 句證據中連到的頁面，各用 bigram 預選 20 句，交給 re-ranker 打分數。這一步主要救回需要兩個頁面的 claim。\n   - " + HOP),
 ("- 候選池的上限是 0.955。",
  "- 「需要兩頁的 claim」是標準證據跨兩個頁面的 244 題；「完整」表示前 5 句包含其中一組標準證據。\n"
  "- 上限：候選池（第一輪的 100 句＋第二跳的候選）中至少有一組完整標準證據的比例是 0.955；只看第一輪的 100 句時是 0.938（見下表）。"),
 ("（之後的三個步驟只換第 5 句或補上重複的空位，標籤不變；見第 4 題）", "（上面第 5 步的三個證據補全步驟；只換第 5 句或補上重複的空位，標籤不變）"),
 ("| 條件式第二輪 re-ranker（上表最後一列） |", "| 條件式第二輪 re-ranker（補全前） |"),
 # Q3
 ("**Dev 結果（3,000 題）**：", METRICS),
 ("Strict CFEVER 的定義：標籤正確，而且（supports／refutes）5 句證據完整包含一組標準證據。", ""),
 ("**輸入**：每題的 5 句證據（以「【標題】句子」串接）與 claim。",
  "**輸入**：claim 與 5 句證據。證據依頁面分組，同一頁的句子依原文順序排列，每組前面加上頁面標題與「：」，例如「鳥山明：血型A型。 身高173公分。」（頁面 id 中的消歧義括號會去掉，例如 `大同區_(臺灣)` 寫成「大同區」）。\n- **為什麼要加標題**：Wikipedia 的證據句常省略主語，例如〈鳥山明〉頁面的「身高173公分。」本身沒有說是誰；加上標題後，模型才知道這句話在說哪個人或哪個東西，也能分辨來自不同頁面的句子。"),
 # Q4
 ("見錯誤分析", "見本題第 3 點「錯誤分析」"),
]
PER = {
 "66-49": [
  ("- **消融（public）**：66-49 的標籤只配第一輪排序的前 5 句",
   "- **消融（public）**：本提交的標籤只配第一輪排序的前 5 句"),
  ("dev strict 2309（完整流程離線重算為 2371，−62 題）",
   "dev strict（3,000 題中標籤正確且證據完整的題數）2309（完整流程在相同的離線計算下是 2371，−62 題）"),
  ("| **＋證據補全、兄弟陳述句、去除重複（本次最終；標籤不變）** |", "| **＋證據補全、兄弟陳述句共識、去除重複（只換證據的第 5 句，標籤不變；本次最終）** |"),
  ("dev strict 2299（66-49 離線重算為 2371，−72 題）", "dev strict 2299（本提交在相同的離線計算下是 2371，−72 題；表中 2369 是 notebook 的計算，差 2 題來自證據補全一步的實作細節）"),
 ],
 "66-41c": [
  ("- **消融（public）**：66-49 的標籤只配第一輪排序的前 5 句",
   "- **消融（public）**：另一個最終提交（66-49）的標籤只配第一輪排序的前 5 句"),
  ("dev strict 2309（完整流程離線重算為 2371，−62 題）",
   "dev strict（3,000 題中標籤正確且證據完整的題數）2309（完整流程在相同的離線計算下是 2371，−62 題）"),
  ("（本次最終；第 1 個 seed 的標籤；標籤不變）", "（只換證據的第 5 句，標籤不變；本次最終，最後檢查用第 1 個 seed）"),
  ("最好的單一模型（Y 組 Qwen3.5-0.8B）配同樣的最終證據", "最好的單一模型（Y 組 Qwen3.5-0.8B）配另一個最終提交（66-49）的最終證據"),
 ],
}
Q4_ANCHOR = "4. … Anything that can strengthen your report. (10%)\n\nAnswer:\n\n"
Q4_TOC = ("**本題內容**：1. 每一步的貢獻（dev／public）　2. 測試集的結構　3. 錯誤分析　4. 試過但沒有用的方法　5. 各組模型的貢獻　"
          "6. 各種組合在 test 上的差異　7. 可重現性　8. 證據補全　9. 兄弟陳述句共識與去除重複　10. 兩個最終提交　11. 上傳的模型權重\n\n"
          "**本題用到的名詞**：\n"
          "- **dev strict**：dev 3,000 題中「標籤正確，而且 supports／refutes 題的 5 句證據完整包含一組標準證據」的題數（即比賽的評分方式）。public 約 1,000 題，一題約 0.001。\n"
          "- **組合甲／組合乙**：兩種模型機率的平均。組合甲＝4 個 encoder＋L、M、H、P、W 五組 mini LLM；組合乙＝4 個 encoder＋L、M、X、Y 四組（X、Y 去掉了「由 refutes claim 產生的合成 NEI」，較少把 refutes 判成 NEI）。\n"
          "- **甲乙合併**：以組合甲為主，只在甲判 NEI、乙判 supports／refutes 時改用乙。\n"
          "- **替換偵測**：claim 與證據只差一組同類實詞（例如人名換人名、數字換數字）時，把 NEI 改判 refutes。\n"
          "- " + HOP + "\n"
          "- " + SIB + "\n"
          "- **證據補全**：只對判為 supports／refutes 的題目換掉第 5 句證據（LLM 分類器挑第 5 句、兄弟陳述句共識、去除重複），標籤不變。\n\n")

for tag in ("66-49", "66-41c"):
    p = Path(f"NLP_HW3_NTHU_115065538_kaggle_{tag}.ipynb"); nb = json.loads(p.read_text(encoding="utf-8"))
    i = next(k for k, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
    t = "".join(nb["cells"][i]["source"])
    assert "一句話回答" not in t, f"{tag} already clarified"
    for anchor, lead in LEAD.values():
        assert t.count(anchor) == 1; t = t.replace(anchor, anchor + lead)
    assert t.count(Q3_ANCHOR) == 1; t = t.replace(Q3_ANCHOR, Q3_ANCHOR + Q3_LEAD[tag])
    assert t.count(Q4_ANCHOR) == 1; t = t.replace(Q4_ANCHOR, Q4_ANCHOR + Q4_TOC)
    for old, new in COMMON + PER[tag]:
        assert t.count(old) == 1, (tag, old[:40], t.count(old)); t = t.replace(old, new)
    if tag == "66-49":
        t = t.replace("本組合", "本提交")   # occurs twice in Q4
    t = t.replace("\n\n\n", "\n\n")
    nb["cells"][i]["source"] = t.splitlines(keepends=True); p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("clarified", p)
