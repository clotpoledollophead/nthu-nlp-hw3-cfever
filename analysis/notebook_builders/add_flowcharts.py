# Written with help from Claude (Anthropic), a generative AI assistant.
"""Add ASCII flowcharts to the Report cells of the two final notebooks (in place; run after update_reports_final.py):
an overview after the reading note, and one chart at the start of the answers to questions 1, 2 and 3.
Only ASCII connectors (| v +-- -->) and no right-hand borders, so the charts stay aligned with double-width Chinese text.
Usage: nlp-hw3/bin/python analysis/notebook_builders/add_flowcharts.py"""
import json
from pathlib import Path

def block(title, body):
    return f"**{title}**\n\n```text\n{body.strip(chr(10))}\n```\n\n"

OVERVIEW = {
"66-49": """
claim
  |
  v
[1] 頁面檢索 ........ 標題比對（前 30 頁）＋ fine-tune 的 bge-m3（前 20 頁）
  |
  v
[2] 證據檢索 ........ 100 句候選 -> 第一輪 re-ranker -> 超連結第二跳 -> 條件式第二輪 re-ranker
  |                   => 5 句證據（Evidence Recall@5 0.9225）
  v
[3] 分類 ............ 18 個 < 1B 的模型：組合甲、組合乙 -> 甲乙合併 -> 替換偵測
  |                   => 標籤（dev strict 2353）
  v
[4] 證據補全 ........ 只換第 5 句、標籤不變：LLM 挑第 5 句 -> 兄弟陳述句共識 -> 去除重複
  |                   => 最終 5 句（Recall@5 0.931；dev strict 2369）
  v
submission.csv（public 0.901）
""",
"66-41c": """
claim
  |
  v
[1] 頁面檢索 ........ 標題比對（前 30 頁）＋ fine-tune 的 bge-m3（前 20 頁）
  |
  v
[2] 證據檢索 ........ 100 句候選 -> 第一輪 re-ranker -> 超連結第二跳 -> 條件式第二輪 re-ranker
  |                   => 5 句證據（Evidence Recall@5 0.9225）
  v
[3] 分類 ............ 18 個 < 1B 的模型：組合甲、組合乙 -> 甲乙合併 -> 替換偵測（dev strict 2350）
  |                   -> 最後檢查：驗證器＋規則特徵，非常有把握時才改判（test 改 6 題）
  v
[4] 證據補全 ........ 只換第 5 句、標籤不變：LLM 挑第 5 句 -> 兄弟陳述句共識 -> 去除重複
  |                   => 最終 5 句（Recall@5 0.931；dev strict 2366）
  v
submission.csv（public 0.901）
"""}

Q1 = """
claim
  |
  +-- 標題比對：claim 的所有子字串（2-40 字）對照約 119 萬個頁面標題 ----> 前 30 頁
  +-- bge-m3（在 train 上 fine-tune）：claim 對照「標題＋前兩句」 -------> 前 20 頁
  |
  v
合併、去除重複 = 候選頁面（第一輪排序的頁面 Recall@5 0.9395）
  |
  v
（證據檢索時）前 3 句證據中的超連結 ----> 第二跳頁面（0.9535）
  |
  v
條件式第二輪 re-ranker 選出 5 句（0.9580）-> 證據補全（最終 0.9615）
  |
  v
頁面順序 = 最終 5 句的頁面順序
"""

Q2 = """
候選頁面的所有句子
  |
  v  字元 bigram 篩選：claim 與「標題＋句子」共有的 bigram 數
每題 100 句候選
  |
  v  第一輪 re-ranker（逐句打分數；z-score 相加）
  |    RoBERTa-wwm-ext-large ＋ Erlangshen-DeBERTa-710M（簡體輸入）＋ Qwen3-Reranker-0.6B（LoRA）
排序（Evidence Recall@5 0.895；候選池上限 0.938）
  |
  v  超連結第二跳：前 3 句的連結頁面，各取 20 句再打分數
  |
  v  條件式第二輪 re-ranker：query = claim ＋「已找到的第 1 名」
第一輪前 3 名 ＋ 兩輪分數合併的前 2 名 = 5 句（0.9225）
  |
  v  只對判 supports／refutes 的題目（標籤不變）：
  |    LLM 分類器挑第 5 句 ........ 0.9275
  |    兄弟陳述句共識換第 5 句 .... 0.9310
  |    去除重複的證據句 .......... 0.9310
  v
最終 5 句（單句證據的 claim 0.985、多句證據的 claim 0.836）
"""

Q3 = {
"66-49": """
claim ＋ 5 句證據
  |
  +-- 共用：n 組 4 個 encoder（先在 OCNLI 上 warm-up）＋ L、M 兩組 LLM
  +-- 組合甲 = 共用 ＋ H、P、W 三組 LLM（14 個模型的機率平均）
  +-- 組合乙 = 共用 ＋ X、Y 兩組 LLM（14 個模型的機率平均）
  |
  v
甲乙合併：甲判 NEI、乙判 supports／refutes -> 用乙；其餘用甲
  |
  v
替換偵測：判 NEI、第二名是 refutes，且 claim 與證據只差一組同類實詞 -> refutes
  |                                            （同義詞、相同數字、別名不算）
  v
標籤（dev accuracy 0.8113；dev strict 2353 -> 證據補全後 2369）
""",
"66-41c": """
claim ＋ 5 句證據
  |
  +-- 共用：a 組 4 個 encoder ＋ L、M 兩組 LLM
  +-- 組合甲 = 共用 ＋ H、P、W 三組 LLM（14 個模型的機率平均）
  +-- 組合乙 = 共用 ＋ X、Y 兩組 LLM（14 個模型的機率平均）
  |
  v
甲乙合併：甲判 NEI、乙判 supports／refutes -> 用乙；其餘用甲
  |
  v
替換偵測：判 NEI、第二名是 refutes，且 claim 與證據只差一組同類實詞 -> refutes
  |
  v  只有前兩名差距 < 0.2 的真實題（test 310 題）
最後檢查
  +-- 交叉擬合的 Qwen3.5-0.8B（train 分 4 份）-> 真實錯誤的訓練資料
  +-- 驗證器：a 組 4 個 encoder 只在兩個候選標籤之間再訓練 1 個 epoch
  +-- 21 個規則特徵（bigram 覆蓋率、缺少的詞的詞性、數字與否定詞）
  |
  v  XGBoost（在 dev 上學「兩個候選中哪個正確」）；另一個標籤 >= 0.8 才改判
標籤（test 改 6 題；dev strict 平均 2350.8 -> 證據補全後 2366）
"""}

ANCHORS = [("1. Describe your method for retrieving Wikipedia documents (5%) and report Recall@N on development set (5%).\n\nAnswer:\n\n", "流程圖：頁面檢索", Q1),
           ("2. Describe your method for retrieving evidence (5%) and report Recall@N on development set (5%).\n\nAnswer:\n\n", "流程圖：證據檢索", Q2),
           ("3. Describe your classification method (5%) and report Accuracy on development set (5%).\n\nAnswer:\n\n", "流程圖：分類", None)]
for tag in ("66-49", "66-41c"):
    p = Path(f"NLP_HW3_NTHU_115065538_kaggle_{tag}.ipynb"); nb = json.loads(p.read_text(encoding="utf-8"))
    i = next(k for k, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
    t = "".join(nb["cells"][i]["source"])
    assert "流程圖" not in t, f"{tag} already has flowcharts"
    note = "那只是已存結果的檔案名稱。\n\n---\n\n"
    assert t.count(note) == 1
    t = t.replace(note, "那只是已存結果的檔案名稱。\n\n" + block("整體流程圖", OVERVIEW[tag]) + "---\n\n")
    for anchor, title, chart in ANCHORS:
        assert t.count(anchor) == 1, (tag, anchor[:40])
        t = t.replace(anchor, anchor + block(title, chart or Q3[tag]))
    nb["cells"][i]["source"] = t.splitlines(keepends=True); p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("added 4 flowcharts to", p)
