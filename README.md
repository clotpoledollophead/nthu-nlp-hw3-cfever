# 清大 NLP 作業三 — CFEVER

## 一段話說明任務

每一筆資料是一句中文敘述（**claim**），例如「日本海次要的海盆爲日本海盆。」。
系統必須回答三個標籤之一：

| 標籤 | 意思 |
|---|---|
| **supports** | 維基百科顯示這句話是對的 |
| **refutes** | 維基百科顯示這句話是錯的 |
| **NOT ENOUGH INFO**（NEI） | 維基百科沒有足夠資訊判斷 |

若答 supports 或 refutes，還必須列出**最多 5 句維基百科句子**作為證明（**證據**）。

**怎麼計分（strict 分數）。** 一題只有在以下兩點都成立時才算對：

1. 標籤正確，**而且**
2. 若是 supports／refutes，列出的 5 句中包含證明所需的**全部**句子
   （有些 claim 需要兩句以上，有時來自不同頁面）。

NEI 的 claim 只需要標籤正確。

## 最終提交：submission 41c 與 submission 49

兩個都建立在 **29e**（下面說明：兩種 14 個模型的平均以保守的規則合併，再加上替換偵測）之上，只在最後一步不同。

| | 41c | 49 |
|---|---|---|
| 與 29e 的差別 | 加一個保守的最後檢查：ensemble 最拿不定的題目由驗證器＋規則特徵重新判斷，非常有把握才改判（test 改 6 題） | 4 個 BERT 類分類器（a 組）訓練前先在 OCNLI 的 entailment／contradiction 上暖身 1 個 epoch（n 組） |
| Dev strict | 2350.8（5 個 seed 平均，29e 是 2350） | **2353** |
| Kaggle public | 0.901 | 0.901 |
| 與 29e 不同的 test 標籤（真實題） | 6 | 47 |

- **49 的暖身換一個 seed 也成立**：另一個 seed 下，有暖身 2341、沒有 2331（+10）。
- **人工檢查 test**（自行閱讀證據判斷，不是官方答案）：49 與 41c 不同的 51 題中，49 對 26 題、41c 對 23 題；49 與 29e 不同的 46 題可判斷題中，49 對 25 題、29e 對 21 題。
- **為什麼兩個都選**：兩者在 test 上有 51 題不同，錯在不同的題目；dev、public 與人工檢查都沒有明顯偏向任何一個。49 取代原本的 37e（以 test 虛擬標籤做 self-training，有是否符合規定的疑慮）。
- **試過但沒有採用**（詳見 `EXPERIMENT_LOG.md`）：LLM 的訓練設定（epoch、learning rate、LoRA rank、full fine-tuning、early stopping）、其他外部資料（VitaminC、CHEF、更多 CMNLI）、提高 encoder 的權重（dev 2362，但 public 0.895）。
- Notebook：`past_notebooks/submission41/NLP_HW3_NTHU_115065538_submission41c.ipynb`、`past_notebooks/submission49/NLP_HW3_NTHU_115065538_submission49.ipynb`
- 上傳的檔案：`bert_student_output/past_submissions/submission-41c/submission-41c.csv`、`bert_student_output/past_submissions/submission-49/submission-49.csv`
- Kaggle notebook：`NLP_HW3_NTHU_115065538_kaggle_41c.ipynb`、`NLP_HW3_NTHU_115065538_kaggle_49.ipynb`（見「執行」）

## 早期的最終提交：submission 24e（public 最高）

| 指標 | 分數 |
|---|---|
| Kaggle public leaderboard | **0.90200** |
| Dev，strict 分數 | **0.7803**（3000 題中 2341 題完全正確） |
| Dev，只看標籤 | 0.8053 |
| Dev，證據完整（需要證明的題目） | 0.9225 |

- Notebook：`past_notebooks/submission24/NLP_HW3_NTHU_115065538_submission24e.ipynb`
- 上傳的檔案：`bert_student_output/past_submissions/submission-24e/submission-24e.csv`

**為什麼 public 分數比 dev 高。** test 中大約一半的 claim（id ≥ 32000）是用樣板產生的，幾乎都會答對。
所以 public ≈ 0.5 + 0.5 ×（真實 claim 上的分數）。dev 只有真實的 claim。

## 41c 與 49 的基礎：submission 29e（28o＋替換偵測）

之前的兩個最終提交是 **24e** 與 **29e**；現在的 41c 與 49 都建立在 29e 之上。29e 不訓練任何新模型：它是 **28o**（下面說明），再加上一個「替換偵測」規則。

| | 24e | 28o | **29e** |
|---|---|---|---|
| Dev strict | 2341 | 2348 | **2350**（所有最終候選中最高） |
| Dev refutes→NEI 錯誤 | 169 | 154 | **151** |
| 與 24e 不同的 test 標籤 | — | 29 | 31 |
| Kaggle public | **0.90200** | 0.90100 | 0.90100 |

**替換偵測（29e 加在 28o 上的部分）。** 28o 判 NEI、但第二名是 refutes 的題目，用 CKIP 斷詞把 claim 與證據句逐詞對齊。
若只有 1–2 處同類實詞被換掉（例如「科學家↔科研機構」），把替換後的 claim 放回去幾乎被某一句證據完整涵蓋，
而且這個替換不是同義改寫（包含關係、相同數字、哈工大同義詞詞林、頁面別名都會擋下），就改判 refutes。
dev 改判 4 題（3 題對），test 改判 2 題（人工閱讀兩題都對）。public 與 28o 相同（0.901）。

選 29e 而不是 28o：public 相同，dev 較高，多改的兩題看起來都對。
選 29e 作為第二個、而不是取代 24e：public 上 24e 高 0.001（幾題的差距，在雜訊範圍內），兩者互補。

- Notebook：`past_notebooks/submission29/NLP_HW3_NTHU_115065538_submission29e.ipynb`
- 上傳的檔案：`bert_student_output/past_submissions/submission-29e/submission-29e.csv`

## 29e 的基礎：submission 28o（與 24e 比較）

28o 不訓練任何新模型：它是 24e，只在一種情況下改用 submission 27b 的答案。

### 想解決的問題：「refutes 被判成 NEI」

24e 最常見的錯誤是把 **refutes 判成 NEI**（dev 上 169 題）。分析這些錯誤後發現，大多數題目的證明句**其實已經找到了**，
只是 claim 和證明句只差一個詞（例如「藍領階層默許」對「美軍默許」），模型卻判「證據不足」而不是「被反駁」。

submission 27b 的 LLM 組（X、Y）在訓練時，去掉了「由 refutes claim 產生的假 NEI」——這種假資料會教模型
「claim 和頁面不一致 → NEI」。所以 27b 比較敢判 refutes（dev 上 refutes→NEI 只有 159 題），
但它也會把一些 supports 誤判成 refutes，public 分數反而較低（0.900）。

### 28o 的規則

```text
24e 的答案是 NEI，而 27b 的答案是 refutes 或 supports？
   ├─ 是 → 改用 27b 的答案（與 27b 的 5 句證據）
   └─ 否 → 維持 24e 的答案
```

只在 24e「放棄」（判 NEI）時才聽 27b 的，所以 27b 把 supports 誤判成 refutes 的錯誤不會帶進來。
規則在 dev 上評估；全部由已存的預測組合，不需要 GPU。

| | 24e | 28o |
|---|---|---|
| 組成 | 14 個模型平均（a＋L＋M＋H＋P＋W） | 24e；24e 判 NEI 而 27b（a＋L＋M＋X＋Y）不是時用 27b |
| 改變的題目 | — | dev 39 題、test 29 題 |
| Dev strict | 2341（0.7803） | **2348**（0.7827） |
| Dev 標籤正確率 | 0.8053 | **0.8090** |
| Dev refutes→NEI 錯誤 | 169 | **154**（所有版本中最少） |
| Kaggle public | **0.90200** | 0.90100 |

### 例子（test 中被 28o 改變的題目）

| Claim | 證據中的關鍵句 | 24e | 28o |
|---|---|---|---|
| 宋皇臺位於香港，是港鐵屯馬線的**電話亭**。 | 宋皇臺站…是港鐵屯馬線的**鐵路車站** | NEI | refutes |
| 新臺幣的**代表人物**爲NT$或NTD… | **符號**爲NT$或NTD | NEI | refutes |
| 至今恐龍總目中屬名最短的是敏迷龍屬。 | 敏迷龍**曾**擁有恐龍中最短的屬名，**之後由**寐龍… | NEI | refutes |
| 清代人李紹芬是殿試錄取出身的政治人物。 | 進士出身；通過殿試錄取的就是進士 | NEI | supports |

人工閱讀 test 中全部 29 題被改變的題目：約 23 題 28o 看起來是對的、3 題錯（例如「民國93年」其實就是 2004 年，應為 supports）、3 題不確定。

### 為什麼 public 沒有變好

- **strict 分數要求證據。** 24e 判 NEI 時不需要證據；改成 refutes／supports 後，5 句證據必須涵蓋標準證明才算對，所以部分改對的標籤不一定得分。
- **差距在雜訊範圍內。** public 只用部分 test，0.001 只相當於幾題。自 24e 以來的版本（27、27b、28o）都落在 0.901 ± 0.001。
- **規則是看過 test 後才想出的。** 28o 的規則來自人工比較 24e 與 27b 在 test 上不同的題目，所以它的證據力比事先固定的實驗弱。

因此 24e 仍是主要的最終提交；28o 曾是第二個提交，之後由在它之上加了替換偵測的 29e 取代。

- Notebook：`past_notebooks/submission28/NLP_HW3_NTHU_115065538_submission28o.ipynb`
- 上傳的檔案：`bert_student_output/past_submissions/submission-28o/submission-28o.csv`

---

## 整個系統一覽

```text
 claim
   │
   ▼
 步驟 1  找頁面          標題比對（≤30 頁）＋語意搜尋（20 頁）
   │
   ▼
 步驟 2  找句子          快速篩選（100 句）
   │                     → 第一輪：3 個評分模型＋超連結跳轉 → 留下前 3 句
   │                     → 第二輪：「還缺什麼？」→ 再加 2 句
   ▼                     ＝ 5 句證據
 步驟 3  決定標籤        14 個模型讀 claim＋5 句 → 平均它們的投票
   │
   ▼
 標籤＋5 句證據（NEI → 不附句子）
```

可以把它想成學生寫開書考：先翻到對的頁面，再找到對的那幾行，最後下判斷。以下逐步說明。

---

## 步驟 1 — 找頁面

中文維基百科約有 119 萬頁。我們先留下一份候選清單：

1. **標題比對。** 若某個維基頁面的名稱出現在 claim 中（例如「日本海」），該頁就是候選。最多 30 頁。
2. **語意搜尋。** 搜尋模型（`BAAI/bge-m3`）把 claim 和每一頁都轉成一串數字（**向量**），意思相近的文字向量也相近。
   取與 claim 最接近的 20 頁。即使 claim 中沒有出現標題文字也能找到頁面。
   這個模型用訓練資料微調過：學會把 claim 放在正確頁面附近，並遠離看起來相似但錯誤的頁面（hard negatives）。

## 步驟 2 — 找句子（證據）

1. **快速篩選。** 從候選頁面中，留下與 claim 共用最多「兩字片段」的 100 句。速度快，可去掉明顯無關的句子。

2. **第一輪 — 三個模型為每一句評分。** 每個模型同時讀（claim, 句子），輸出「這句是不是有用的證明？」的分數：

   | 模型 | 類型 |
   |---|---|
   | `hfl/chinese-roberta-wwm-ext-large` | BERT 類，為此任務微調 |
   | `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese` | BERT 類，微調（讀簡體中文） |
   | `Qwen/Qwen3-Reranker-0.6B` ＋ LoRA | 專門做排序的小型 LLM，微調 |

   各模型的分數先換成相同尺度（減平均、除以標準差）再相加。
   **超連結跳轉：** 最好的句子所連到的頁面也會一起搜尋，因為證明的後半段常常在被連結的頁面上。

3. **第二輪 — 「根據已找到的，還缺什麼？」** 把第一輪最好的句子和 claim 一起給 LLM reranker 看，
   讓它重新為其餘候選句評分。這能找到只有「搭配第一句」才有用的句子
   （例如 claim 同時提到一個人和一座城市，兩件事分別在不同頁面上）。

4. **最終 5 句** ＝ 第一輪前 3 句 ＋ 依（第一輪分數 ÷ 3 ＋ 第二輪分數）再選 2 句。

**第二輪帶來的效果：** 證據完整率 0.9030 → **0.9225**；需要多個頁面的 claim 中，證據完整的由 244 題中的 119 題增加到 142 題；
dev strict 多對 18 題。

## 步驟 3 — 決定標籤（14 個模型投票）

每個模型讀 claim 與 5 句證據，輸出三個機率（supports／refutes／NEI）。
最終答案是 **14 個模型的簡單平均**，平均最高的標籤勝出。
平均有幫助，因為不同模型犯不同的錯，錯誤會部分互相抵消。

### 14 位投票者，分成 6 組

| 組 | 模型 | Seed | 這一組的特別之處 |
|---|---|---|---|
| **a** | 4 個 BERT 類分類器：`hfl/chinese-roberta-wwm-ext-large`、`hfl/chinese-macbert-large`、`IDEA-CCNL/Erlangshen-Roberta-330M-NLI`、`IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese` | 2026 | 直接讀 claim 與證據並輸出三類；在 submission 20f 重新訓練，並在步驟 2 的最終證據上推論 |
| **L** | 2 個小型 LLM：`Qwen/Qwen3.5-0.8B`、`Qwen/Qwen3-0.6B` | 2030 | 以一個字母（A／B／C）回答選擇題 |
| **M** | 同樣 2 個 LLM，重新訓練 | 2033 | 額外加入把實體換成同類連結實體所做的假 refutes |
| **H** | 同樣 2 個 LLM，重新訓練 | 2030 | 用一個可訓練的三類輸出層取代讀字母；額外加入移除一半證明的假 NEI |
| **P** | 同樣 2 個 LLM，訓練方式同 H | 2034 | 只有隨機 seed 不同：便宜地多一位獨立投票者 |
| **W** | 同樣 2 個 LLM，訓練方式同 H | 2030 | 先在中文 NLI 上做**閱讀暖身**（見下文），再做一般訓練 |

### 怎麼問 LLM

每個 LLM 看到以下 prompt（Qwen 對話格式，關閉「思考」）：

```text
請根據證據判斷敘述。
證據：<頁面標題>：<句子> <句子> … <頁面標題>：<句子> …
敘述：<claim>
選項：A 證據支持敘述　B 證據反駁敘述　C 證據不足以判斷
只回答一個字母。
```

- L、M 組讀模型在回答位置上對字母 **A**、**B**、**C** 的分數。
- H、P、W 組加上一個三輸出的小型新輸出層，以 A／B／C 字母的權重初始化，並與其餘部分一起訓練。

### W 組的閱讀暖身（NLI）

**NLI**（自然語言推論）問的是：句子 A **蘊含**句子 B、與它**矛盾**，還是兩者皆非？
這正是閱讀證據的核心能力。W 組在一般的 CFEVER 訓練之前，先在 **OCNLI**（Hu et al., 2020）上訓練一輪。
OCNLI 是人工撰寫的中文 NLI 句對，在 notebook 程式中下載；使用相同的 prompt：句子 A 當證據、句子 B 當敘述，
蘊含 → A，矛盾 → B。

只使用**蘊含與矛盾**的句對。若連「中立」（neutral）句對也一起用（sub 24），模型會把更多錯誤的 claim 判成「證據不足」；
不用中立句對（sub 24e）後，W 組成為第一個單獨表現就勝過 H 組的新組別（dev strict 2305 對 2302）。

### LoRA：便宜地訓練大模型

LoRA 不改動 LLM 內約 0.8B 個參數，而是凍結原模型，在每一層旁邊訓練小型附加矩陣（約原大小的 1–2%）。
速度較快、記憶體較少，也能保留許多訓練好的版本（每個只是一個小檔案）。系統中每個模型的參數都**少於 1B**（課程規定）。

---

## 訓練資料

訓練集有 24,012 個 claim。訓練前，每個 claim 都配上一段上下文：

- **supports／refutes：** 先放標準證明句，再放步驟 2 中其他最好的句子（共 5 句）。
- **NEI：** 步驟 2 的前 5 句（沒有標準證明）。

**用假資料平衡類別。** 真實訓練資料不平衡（可用的有 11,085 筆 supports、7,113 筆 refutes、5,814 筆 NEI）。
加入假資料，直到每個標籤都有 **11,085** 筆：

| 假資料 | 製作方式 | 例子 | 數量 |
|---|---|---|---|
| NEI | 拿一個真實 claim，**藏起它的證明**：只用非證明句 | — | 5,271（a、L、M 組） |
| NEI，一半證明（H、P） | 對需要兩個頁面的 claim，**拿掉證明的其中一頁** | — | 1,523 ＋ 3,748 筆藏起證明 |
| refutes | 拿一個 supports claim，**改一個數字** | 1989年 → 1995年 | 3,365 |
| refutes | 把一個詞換成**反義詞** | 增加 → 減少 | 607 |

M 組另外加入把實體換成另一個同類連結實體所做的 refutes。

## 設定

| | BERT 類分類器（a 組） | 使用 LoRA 的 LLM（L、M、H、P、W 組） |
|---|---|---|
| Epochs | 2 | 2 |
| Batch size | 4 × 4 累積 ＝ 16 | 4 × 4 累積 ＝ 16 |
| Learning rate | 2e-5（DeBERTa 1e-5） | 2e-4 |
| 輸入長度 | 512 tokens | 證據 ≤ 512 tokens，claim ≤ 128 tokens |
| LoRA | — | rank 16、alpha 32、dropout 0.05、所有線性層 |
| 暖身 | — | 只有 W 組：在 OCNLI 的蘊含／矛盾句對上訓練一輪 |

---

## 實際例子（dev claim #14）

**Claim：** 日本海次要的海盆爲日本海盆。
**正確答案：** refutes，證明 ＝ 日本海第 1 句。

**步驟 1–2** 找到以下 5 句（證明句排第一）：

1. 日本海 (1)：位於日本海的北部和西北部有日本海盆，是**最主要的海盆**…
2. 海盆 (1)：以下所稱的海盆，皆指地質學上的海盆。
3. 日本海 (0)：日本海，古稱鯨海…是西北太平洋最大的邊緣海…
4. 海盆 (0)：海盆在海洋學上可以指被海水覆蓋的所有地方…
5. 日本海 (9)：而自從東亞經濟發展起飛，日本海的重要性就日益顯著。

模型讀到的順序是依頁面分組、頁面內依維基百科原本的順序：
「日本海：(0) (1) (9) 海盆：(0) (1)」。

**步驟 3** — 各組的平均機率：

| 組 | supports | refutes | NEI |
|---|---|---|---|
| a | 0.007 | **0.989** | 0.004 |
| L | 0.013 | **0.977** | 0.009 |
| M | 0.234 | **0.733** | 0.033 |
| H | 0.018 | **0.976** | 0.006 |
| P | 0.020 | **0.968** | 0.013 |
| W | 0.010 | **0.983** | 0.007 |
| **14 個模型平均** | 0.044 | **0.945** | 0.011 |

證據說日本海盆是**最主要**的海盆，所以 claim（「次要」）被反駁。
M 組比較不確定（0.73），但投票結果很明確。輸出：`refutes` 加上 5 句證據 → strict 正確，因為證明句就在其中。

---

## 一路走來（dev strict，滿分 3000）

| 版本 | 改變 | Dev strict | Public |
|---|---|---|---|
| 17b | 8 個 BERT 類分類器，第一版證據流程 | 2277 | 0.888 |
| 20 | ＋2 個小型 LLM（L 組） | 2296 | 0.891 |
| 20c | ＋第二輪證據搜尋（「還缺什麼？」） | 2314 | 0.891 |
| 20e | ＋在新證據上訓練的 LLM 組、一半證明的 NEI 假資料 | 2330 | 0.895 |
| 22 | BERT 類組在新證據上重新訓練、可訓練輸出層（H）、多一個 seed（P） | 2337 | 0.901 |
| **24e** | ＋做過 NLI 閱讀暖身的 W 組 | **2341** | **0.902** |
| 27b | LLM 組不用「由 refutes claim 產生的假 NEI」（X、Y 組） | 2348 | 0.900 |
| 28b–28k | 各種只分 refutes／NEI 的專家模型（都沒有通過事先固定的 gate） | ＝24e | — |
| 28o | 24e；24e 判 NEI 而 27b 不是時用 27b | 2348 | 0.901 |
| 29e | 28o＋替換偵測（同義改寫過濾） | 2350 | 0.901 |
| **41c** | 29e＋保守的最後檢查（驗證器＋規則特徵，test 改 6 題） | **2350.8**（5 個 seed 平均） | 0.901 |
| 41–48 | LLM 訓練設定、新 encoder 架構、外部資料（VitaminC、CHEF）、seed 平均等約 25 個實驗（都沒有超過 29e） | ≤ 2352 | 0.900–0.901 |
| **49** | 29e，但 4 個 BERT 類分類器先在 OCNLI 上暖身（n 組） | **2353** | 0.901 |

完整歷程（包括許多**沒有**幫助的想法）在 `EXPERIMENT_LOG.md`。
所有 public 分數在 `bert_student_output/past_submissions/record`。

**我們怎麼決定要上傳什麼。** 在看到新實驗的結果之前，就先固定它的規則：只有當它的 dev strict 分數比目前最佳多至少 15 題時才上傳
（`bert_student_output/current_best.json`）。這是為了避免選到只是運氣好、看起來比較好的版本。
沒有達到門檻的實驗仍可作為測試上傳；只有在 dev 與 public **都**認為它比較好時，才會成為最終選擇（例如 22 勝過 20e、24e 勝過 22）。

---

## 執行

需要 Python 3.11 與 CUDA GPU（使用的是 RTX 3090，24 GB）。在專案根目錄執行：

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt ipykernel
python -m jupyter notebook past_notebooks/submission24/NLP_HW3_NTHU_115065538_submission24e.ipynb
```

- 執行 notebook 時，**工作目錄要是專案根目錄**。
- 把課程檔案（`train.jsonl`、`dev.jsonl`、`test.jsonl`、`wiki_pages.jsonl`、`sample_submission.csv`）放在專案根目錄。
- 模型在第一次使用時從 Hugging Face 下載。

notebook 會重複使用 `bert_student_output/` 中先前步驟存下的結果（證據清單、模型預測、LoRA adapter）。
每個存檔都以產生它的所有東西（資料、設定、模型）的 **fingerprint** 命名，所以設定一改就不會誤用舊檔。
notebook 會檢查它能完全重現先前的結果，然後寫出 `submission-24e.csv`。
建立各部分的 notebook 都在 `past_notebooks/`。

**在 Kaggle 上執行。** `NLP_HW3_NTHU_115065538_kaggle_24e.ipynb`（24e）、`NLP_HW3_NTHU_115065538_kaggle_29e.ipynb`（29e）與
`NLP_HW3_NTHU_115065538_kaggle_37e.ipynb`（37e：29e 的規則，W 組換成加入 test 虛擬標籤的 T 組）、
`NLP_HW3_NTHU_115065538_kaggle_41c.ipynb`（41c：29e＋驗證器與規則特徵的保守最後檢查，test 改 6 題）、
`NLP_HW3_NTHU_115065538_kaggle_49.ipynb`（49：29e，4 個 BERT 類分類器先在 OCNLI 上暖身）共用同一個已存結果的 dataset（`kaggle_upload/cfever-saved-results.zip`）。加入競賽資料與該 dataset 作為 Input 即可，
不需要 GPU、不需要網路（29e 用到的 CKIP 斷詞結果、同義詞詞林與 OpenCC 轉換都已存在 dataset 中）；最後一格寫出
`/kaggle/working/submission.csv`。五個 notebook 都已在模擬 Kaggle 的環境中（不裝 OpenCC、不連 Hugging Face）確認能逐位元重現各自的 CSV
（`bash analysis/kaggle/test_kaggle_layout.sh 49 /tmp/klayout` 重跑這個檢查）。最終提交是 41c 與 49。
28o 的 Kaggle notebook 已移到 `past_notebooks/submission28/`。

## 檔案

```text
train.jsonl dev.jsonl test.jsonl wiki_pages.jsonl   課程資料（不在 git 中）
README.md                    本檔案：目前最佳的方法
EXPERIMENT_LOG.md            每一個實驗：改了什麼、分數、什麼有幫助、什麼沒有
past_notebooks/              所有完成的 notebook，依 submission 編號分組
analysis/notebook_builders/  產生 notebook 的程式
bert_student_output/
  models/                    搜尋模型、reranker、分類器、LoRA adapter
  cache/                     存下的分數與預測
  past_submissions/          每個 submission 一個資料夾；record ＝ 所有 public 分數
  current_best.json          新實驗必須勝過的版本
```

## AI 協助

Claude（Anthropic，透過 Claude Code）協助撰寫與修改流程程式、分析各次提交、設定環境，並撰寫報告與 `EXPERIMENT_LOG.md`。
Codex（OpenAI）協助審查程式並準備 submission 4 的報告。以 AI 協助撰寫或修改的程式格，開頭都有標示。
詳見各 notebook 的 Generative AI Usage Statement。
