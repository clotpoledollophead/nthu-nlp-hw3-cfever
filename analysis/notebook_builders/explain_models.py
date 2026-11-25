# Written with help from Claude (Anthropic), a generative AI assistant.
"""Add plain explanations of the models' characteristics and of OCNLI to the two final reports (in place; after clarify_reports.py).
Q1: bge-m3; Q2: the three re-rankers; Q3: a table of the six classifier models + what OCNLI is and how it is used.
Usage: nlp-hw3/bin/python analysis/notebook_builders/explain_models.py"""
import json
from pathlib import Path

BGE = ("2. **Dense retriever**：`BAAI/bge-m3`（568M）。",
       "2. **Dense retriever**：`BAAI/bge-m3`（568M）。它是多語言的句子向量模型（支援中文），把文字轉成一個向量，語意相近的文字向量也相近；"
       "因此能找到 claim 沒有直接寫出標題、但內容相關的頁面，補足字串比對。")
RERANK = ("2. **第一輪 re-ranker（逐句打分數）**：三個 cross-encoder，都只用 train 訓練。",
          "2. **第一輪 re-ranker（逐句打分數）**：三個 cross-encoder，都只用 train 訓練。"
          "cross-encoder 把「claim＋一句候選句」一起輸入、直接輸出相關分數；比分別編碼再比較向量的方法慢，但看得到兩段文字之間的對應，排序更準。"
          "三個模型的架構不同（BERT 類 encoder、DeBERTa、LLM），錯誤不完全重疊，所以分數相加比單一模型好。")

MODELS = """**模型的特性**（全部小於 1B 參數）：

| 模型 | 參數量 | 類型 | 特性與使用方式 |
|---|---:|---|---|
| `hfl/chinese-roberta-wwm-ext-large` | 約 3.3 億 | encoder（BERT 架構） | 中文 RoBERTa。預訓練時以「整個詞」為單位遮蔽（whole word masking），比逐字遮蔽更能學到詞的意思。輸入「claim＋證據」，輸出三類。 |
| `hfl/chinese-macbert-large` | 約 3.3 億 | encoder（BERT 架構） | 預訓練時用相近的詞取代被遮蔽的詞，而不是 `[MASK]` 符號，縮小預訓練與實際使用的差距。與 RoBERTa 的錯誤不完全相同。 |
| `IDEA-CCNL/Erlangshen-Roberta-330M-NLI` | 約 3.3 億 | encoder，已在中文 NLI 上訓練 | 已在多個中文自然語言推論（NLI）資料集上 fine-tune，原本就會判斷「前提是否蘊含／矛盾於假設」。我們把它原有的三個輸出（蘊含／中立／矛盾）對應成 supports／NEI／refutes，並依它的訓練方式把證據放在前面。 |
| `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese` | 約 7.1 億 | encoder（DeBERTa-v2） | DeBERTa 把「字的內容」與「字的位置」分開計算注意力，理解句子結構較好；四個 encoder 中最準。它以簡體中文預訓練，所以輸入先用 OpenCC 轉成簡體（否則約 20% 的字變成未知字元）。 |
| `Qwen/Qwen3.5-0.8B` | 約 7.5 億（文字部分） | decoder（生成式小型 LLM） | 讀得懂指令與較長的文字。以提示「請根據證據判斷敘述……只回答一個字母」輸入，用 A／B／C 三個答案的分數分類；只用 LoRA 訓練少量額外參數（原模型不動）。 |
| `Qwen/Qwen3-0.6B` | 約 6 億 | decoder（生成式小型 LLM） | 較小的前一代 Qwen，用法相同。與 Qwen3.5 一起放在每一組，讓同一組有兩種不同的模型。 |

- **為什麼混合兩類模型**：encoder 擅長比對兩段文字的細節（例如數字、名稱是否一致）；小型 LLM 讀較長的證據與語意較好。兩類模型的意見差異最大（標籤一致率只有約 88%，LLM 之間是 90–94%），平均起來能互相修正。

**OCNLI 是什麼**：OCNLI（Original Chinese Natural Language Inference，Hu et al., 2020）是約 5 萬對人工標註的中文「自然語言推論」資料。
每一對是「前提句＋假設句」，標註假設相對於前提是**蘊含**（entailment，前提成立則假設成立）、**矛盾**（contradiction）或**中立**（neutral，無法判斷）。
它由中文母語者根據中文原文撰寫，不是翻譯資料。這和事實查核是同一種判斷：「證據＋claim」對應「前提＋假設」，蘊含≈supports、矛盾≈refutes。
- **怎麼用**：W、X、Y 組的 LLM 與 n 組的 4 個 encoder，在訓練 CFEVER 之前先在 OCNLI 上訓練 1 個 epoch（warm-up），先學會一般的蘊含／矛盾判斷。資料在程式中從 OCNLI 的 GitHub 下載。
- **只用蘊含與矛盾（33,255 對）**：中立的例子大多是「假設講了前提沒提到的事」，先學這些會讓模型更常回答 NEI；實驗中含中立的 warm-up 沒有幫助，去掉中立後才有效。

**組合**："""

for tag in ("66-49", "66-41c"):
    p = Path(f"NLP_HW3_NTHU_115065538_kaggle_{tag}.ipynb"); nb = json.loads(p.read_text(encoding="utf-8"))
    i = next(k for k, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
    t = "".join(nb["cells"][i]["source"])
    assert "OCNLI 是什麼" not in t, f"{tag} already has model notes"
    models = MODELS if tag == "66-49" else MODELS.replace("W、X、Y 組的 LLM 與 n 組的 4 個 encoder，在訓練 CFEVER 之前", "W、X、Y 組的 LLM 在訓練 CFEVER 之前")
    assert tag == "66-49" or models != MODELS
    for old, new in (BGE, RERANK, ("\n**組合**：", "\n" + models)):
        assert t.count(old) == 1, (tag, old[:30]); t = t.replace(old, new)
    nb["cells"][i]["source"] = t.splitlines(keepends=True); p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("explained", p)
