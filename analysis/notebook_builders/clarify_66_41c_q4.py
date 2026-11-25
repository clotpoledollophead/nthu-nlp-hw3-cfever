# Written with help from Claude (Anthropic), a generative AI assistant.
"""Make Q4 of the 66-41c report readable on its own (in place; same glossary as clarify_66_49_q4.py, adapted:
this submission uses encoder group a and 41c's final check; the other final submission is 66-49).
Usage: nlp-hw3/bin/python analysis/notebook_builders/clarify_66_41c_q4.py"""
import json
from pathlib import Path

P = Path("NLP_HW3_NTHU_115065538_kaggle_66-41c.ipynb")
GLOSS_OLD = "- **證據補全**：只對判為 supports／refutes 的題目換掉第 5 句證據（LLM 分類器挑第 5 句、兄弟陳述句共識、去除重複），標籤不變。\n"
GLOSS_NEW = """- **證據補全**：只對判為 supports／refutes 的題目換掉第 5 句證據（LLM 分類器挑第 5 句、兄弟陳述句共識），再去除重複的證據句（5 句中重複的句子只留一次，空位依第一輪 re-ranker 的順序補上），標籤不變。
- **版本名稱**：本提交叫 **66-41c**（名稱只是實驗編號）：標籤來自 41c 版本（見下），證據步驟與另一個最終提交 **66-49** 完全相同。66-49 的標籤（也稱「49」）用 n 組 encoder、沒有最後檢查。見第 10 點。
- **encoder 的 a 組／n 組**：4 個 encoder 分類器（RoBERTa-wwm-ext-large、MacBERT-large、Erlangshen-Roberta-330M-NLI、Erlangshen-DeBERTa-v2-710M），讀「claim＋5 句證據」輸出三類。a 組直接在 CFEVER 上訓練；n 組是相同的模型、資料與設定，只是先做 OCNLI warm-up（見下）。本提交用 a 組；66-49 用 n 組。
- **mini LLM 組（L、M、H、P、W、X、Y）**：每組是兩個用 LoRA 訓練的小型 LLM（Qwen3.5-0.8B、Qwen3-0.6B），同樣讀「claim＋5 句證據」分成三類。各組只差在訓練資料或方式：L 是基本做法；M 加入實體替換的 refutes 資料增強；H、P 加入「部分證據」的合成 NEI，並用可訓練的分類層（兩個 seed）；W＝H＋OCNLI warm-up；X、Y＝W，但去掉由 refutes claim 產生的合成 NEI（兩個 seed）。第 1、4 點的 T 組是用 self-training 取代 W 組的實驗版本，沒有採用。
- **OCNLI warm-up**：OCNLI 是約 5 萬對人工標註的中文自然語言推論資料（前提＋假設 → 蘊含／矛盾／中立），和「證據＋claim → supports／refutes／NEI」是同一種判斷。warm-up 指訓練 CFEVER 之前，先用其中蘊含與矛盾的 33,255 對訓練 1 個 epoch（資料在程式中下載）。
- **合成 NEI**：用固定規則從 train 產生的 NEI 訓練例子：把一題 supports／refutes claim 的標準證據句全部拿掉（或在跨頁證據中只拿掉一頁的，稱為「部分證據」），用 re-ranker 找到的其他句子補滿 5 句，標成 NEI。沒有使用生成式模型。
- **條件式第二輪 re-ranker**：證據檢索的一步。把第一輪排第 1 的句子放進查詢（claim＋已找到的句子），再為其餘候選句打分數，用來找「需要兩句合起來才成立」的證據中的第二句。
- **41c 版本與「最後檢查」**：41c 的標籤＝甲乙合併＋替換偵測（用 a 組 encoder），再加上保守的最後檢查：只看模型拿不定的題目（前兩名機率差 < 0.2），用驗證器（a 組 encoder 只在兩個候選標籤之間再訓練）與 21 個規則特徵（字元 bigram 覆蓋率、缺少的詞的詞性、數字與否定詞），由 XGBoost 在 dev 上學習，另一個標籤的機率 ≥ 0.8 才改判；test 只改了 6 題。細節見第 4 點的「關於本次的最後檢查」。
"""
R = [
    (GLOSS_OLD, GLOSS_NEW),
    ("**8. 證據補全（本 notebook 新增）**：", "**8. 證據補全：LLM 分類器挑第 5 句**："),
    ("**9. 兄弟陳述句共識與去除重複（本 notebook 新增）**：", "**9. 兄弟陳述句共識換第 5 句，並去除重複**："),
    ("用另一個提交（49）的標籤也是 +10。", "改用 66-49 的標籤（見本題的名詞說明）也是 +10。"),
]
nb = json.loads(P.read_text(encoding="utf-8"))
i = next(k for k, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
t = "".join(nb["cells"][i]["source"])
assert "**版本名稱**" not in t, "already clarified"
for a, b in R:
    assert t.count(a) == 1, a[:40]
    t = t.replace(a, b)
assert "本 notebook 新增" not in t
nb["cells"][i]["source"] = t.splitlines(keepends=True)
P.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("clarified Q4 of", P)
