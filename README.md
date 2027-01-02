# 清大 NLP 作業三 — CFEVER 中文事實查核

從中文維基百科找出證據，判斷一句中文敘述是對、錯，還是資訊不足。最終提交的兩個檔案在 Kaggle public leaderboard 都是 **0.901**。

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

## 最終提交：63b-49 與 66-49

兩個檔案的**標籤完全相同**（submission 49 的標籤），只有證據不同。兩者都在 49 的 5 句證據上換掉第 5 句，讓證據更完整；標籤不變。

| | 63b-49 | 66-49 |
|---|---|---|
| 標籤 | 49：組合甲、乙合併＋替換偵測，4 個 encoder 先在 OCNLI 上暖身（n 組） | 相同 |
| 證據 | 57：LLM 分類器挑第 5 句 → 63b：兄弟陳述句共識換第 5 句 | 63b-49 再去除重複的證據句 |
| Dev strict（3000 題，notebook 印出的數字） | 2369 | 2369 |
| Dev 證據 Recall@5 | 0.931 | 0.931 |
| Kaggle public | 0.901 | 0.901 |
| 兩者的差別 | — | 34 列 test 的證據不同（原本有重複句子的列補上 5 句不同的句子） |

- **CSV**：[`submissions/final/`](submissions/final/)（也在 `bert_student_output/past_submissions/submission-63b-49/` 與 `submission-66-49/`，notebook 從那裡讀取）。
- **Notebook**（含完整報告）：`NLP_HW3_NTHU_115065538_kaggle_63b-49.ipynb`、`NLP_HW3_NTHU_115065538_kaggle_66-49.ipynb`。
- **另一個候選**：`NLP_HW3_NTHU_115065538_kaggle_66-41c.ipynb`（66-41c，public 0.901，dev 2366）。它的證據步驟和 66-49 相同，標籤改用 41c（a 組 encoder，加上驗證器與規則特徵的保守最後檢查）。和 66-49 只在 51 題真實 claim 的標籤上不同，人工閱讀兩者大致平手。
- 所有提交與分數：[`submissions/README.md`](submissions/README.md)。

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
 步驟 3  決定標籤        組合甲（14 個模型）與組合乙（10 個模型）各自平均投票
   │                     → 甲判 NEI 而乙不是時用乙 → 替換偵測（NEI → refutes）
   ▼
 步驟 4  補全證據        只換第 5 句、標籤不變：LLM 挑第 5 句 → 兄弟陳述句共識
   │                     （66-49 另外去除重複的句子）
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

## 步驟 3 — 決定標籤

每個模型讀 claim 與 5 句證據，輸出三個機率（supports／refutes／NEI）。一個**組合**的答案是其中所有模型的簡單平均，平均最高的標籤勝出。平均有幫助，因為不同模型犯不同的錯，錯誤會部分互相抵消。

### 組合甲：14 個模型（a＋L＋M＋H＋P＋W）

#### 14 位投票者，分成 6 組

| 組 | 模型 | Seed | 這一組的特別之處 |
|---|---|---|---|
| **a** | 4 個 BERT 類分類器：`hfl/chinese-roberta-wwm-ext-large`、`hfl/chinese-macbert-large`、`IDEA-CCNL/Erlangshen-Roberta-330M-NLI`、`IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese` | 2026 | 直接讀 claim 與證據並輸出三類；在 submission 20f 重新訓練，並在步驟 2 的最終證據上推論 |
| **L** | 2 個小型 LLM：`Qwen/Qwen3.5-0.8B`、`Qwen/Qwen3-0.6B` | 2030 | 以一個字母（A／B／C）回答選擇題 |
| **M** | 同樣 2 個 LLM，重新訓練 | 2033 | 額外加入把實體換成同類連結實體所做的假 refutes |
| **H** | 同樣 2 個 LLM，重新訓練 | 2030 | 用一個可訓練的三類輸出層取代讀字母；額外加入移除一半證明的假 NEI |
| **P** | 同樣 2 個 LLM，訓練方式同 H | 2034 | 只有隨機 seed 不同：便宜地多一位獨立投票者 |
| **W** | 同樣 2 個 LLM，訓練方式同 H | 2030 | 先在中文 NLI 上做**閱讀暖身**（見下文），再做一般訓練 |

#### 怎麼問 LLM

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

#### W 組的閱讀暖身（NLI）

**NLI**（自然語言推論）問的是：句子 A **蘊含**句子 B、與它**矛盾**，還是兩者皆非？
這正是閱讀證據的核心能力。W 組在一般的 CFEVER 訓練之前，先在 **OCNLI**（Hu et al., 2020）上訓練一輪。
OCNLI 是人工撰寫的中文 NLI 句對，在 notebook 程式中下載；使用相同的 prompt：句子 A 當證據、句子 B 當敘述，
蘊含 → A，矛盾 → B。

只使用**蘊含與矛盾**的句對。若連「中立」（neutral）句對也一起用（sub 24），模型會把更多錯誤的 claim 判成「證據不足」；
不用中立句對（sub 24e）後，W 組成為第一個單獨表現就勝過 H 組的新組別（dev strict 2305 對 2302）。

#### LoRA：便宜地訓練大模型

LoRA 不改動 LLM 內約 0.8B 個參數，而是凍結原模型，在每一層旁邊訓練小型附加矩陣（約原大小的 1–2%）。
速度較快、記憶體較少，也能保留許多訓練好的版本（每個只是一個小檔案）。系統中每個模型的參數都**少於 1B**（課程規定）。

---

### 組合乙與合併

- **組合乙**（a＋L＋M＋X＋Y，10 個模型）：X、Y 組用 W 組的訓練方式，但去掉「由 refutes claim 產生的假 NEI」。這種假資料會教模型「claim 和頁面不一致 → NEI」，所以組合乙比較敢判 refutes，但也會把一些 supports 誤判成 refutes。
- **合併**：組合甲判 NEI，而組合乙判 supports 或 refutes 時，改用組合乙的答案與證據；其他情況維持組合甲。只在甲「放棄」時才聽乙的，所以乙把 supports 判成 refutes 的錯誤不會帶進來（dev refutes→NEI 錯誤 169 → 154）。
- **替換偵測**：合併後判 NEI、但第二名是 refutes 的題目，用 CKIP 斷詞把 claim 與證據句逐詞對齊。若只有 1–2 處同類實詞被換掉（例如「科學家↔科研機構」），把替換後的 claim 放回去幾乎被某一句證據完整涵蓋，而且這個替換不是同義改寫（包含關係、相同數字、哈工大同義詞詞林、頁面別名都會擋下），就改判 refutes。
- **n 組**：最終版本中，a 組的 4 個 BERT 類分類器換成 n 組：同樣的 4 個模型，訓練前先在 OCNLI 的蘊含／矛盾句對上暖身 1 個 epoch（和 W 組的暖身相同）。換一個 seed 也成立（有暖身 2341、沒有 2331）。

## 步驟 4 — 補全證據（只換第 5 句）

strict 分數要求 5 句證據完整包含一組標準證明。很多題已經找到正確的頁面與大部分句子，只差一句，標籤對了也不得分。所以對判為 supports／refutes 的題目，最多換掉排名最後的第 5 句；標籤完全不變。規則都在看到結果之前固定，63b 的門檻除外（見下）。

1. **LLM 挑第 5 句（57）。** 候選句：已在前 5 句中的頁面上，第 0 句，或與前 5 句中的句子相距 3 句以內。每個候選句取代第 5 句形成一組新證據，由已存的 6 個 LLM 分類器（W、X、Y 組）讀取。若預測標籤的平均機率至少提高 0.10，就換成最好的那一句。Dev strict 2353 → 2363（+10），test 改變 128 列。
2. **兄弟陳述句共識（63b）。** CFEVER 每段原文寫出約 7 個 claim，而且它們的 id 相鄰。兄弟陳述句 ＝ id 相差 ±6 以內、且前 5 句共用一個頁面的 claim。一句話若出現在至少 3 個兄弟的前 3 句中，而且不在自己的前 5 句裡、而自己的第 5 句沒有任何兄弟的票，就換掉第 5 句。只用真實 claim（id < 32000）。Dev 2363 → 2369（+6），test 改變 260 列。事先固定的版本（63）用「至少 2 票」，dev +4；63b 的「至少 3 票」是看過診斷結果之後才選的。
3. **去除重複（66，只有 66-49）。** 有些證據清單重複列出同一句。保留第一次出現的，空出來的位置補上第一輪排序中最好、尚未列出的句子。不移除任何列出的句子，所以不會讓已完整的證據變不完整。Dev +0，test 34 列。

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

## 實際例子（dev claim #14，組合甲的投票）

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
| 24e | ＋做過 NLI 閱讀暖身的 W 組（＝組合甲） | 2341 | **0.902** |
| 27b | LLM 組不用「由 refutes claim 產生的假 NEI」（X、Y 組，＝組合乙） | 2348 | 0.900 |
| 28o | 24e；24e 判 NEI 而 27b 不是時用 27b | 2348 | 0.901 |
| 29e | 28o＋替換偵測（同義改寫過濾） | 2350 | 0.901 |
| 41c | 29e＋保守的最後檢查（驗證器＋規則特徵，test 改 6 題） | 2350.8（5 個 seed 平均） | 0.901 |
| 49 | 29e，但 4 個 BERT 類分類器先在 OCNLI 上暖身（n 組） | 2353 | 0.901 |
| 57-49 | 49＋LLM 挑第 5 句 | 2363 | 0.901 |
| **63b-49** | 57-49＋兄弟陳述句共識 | **2369** | 0.901 |
| **66-49** | 63b-49＋去除重複 | **2369** | 0.901 |

- 最終提交的組合曾經是 24e＋29e、41c＋49、57-49＋57-41c，最後是 63b-49＋66-49。24e 的 public 最高（0.902），但 0.001 大約只差 1 題，在雜訊範圍內；之後的版本 dev 都比較高，所以最後選 dev 最高的兩個。
- **為什麼 public 分數比 dev 高。** test 中大約一半的 claim（id ≥ 32000）是用樣板產生的，幾乎都會答對，所以 public ≈ 0.5 + 0.5 ×（真實 claim 上的分數）。dev 只有真實的 claim。
- **我們怎麼決定要上傳什麼。** 在看到新實驗的結果之前，就先固定它的規則與門檻（目前最佳版本記在 `bert_student_output/current_best.json`），以免選到只是運氣好的版本。看過結果才決定的改變都會註明（例如 28o、63b）。
- 完整歷程（包括許多**沒有**幫助的想法）在 [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)；所有提交與 public 分數在 [`submissions/README.md`](submissions/README.md)。

## 執行

**在 Kaggle 上（不需要 GPU，也不需要網路）。** 把競賽資料與「已存結果」dataset（`kaggle_upload/cfever-saved-results.zip`，不在 git 中）加入 notebook 的 Input，再執行 `NLP_HW3_NTHU_115065538_kaggle_66-49.ipynb` 或 `..._kaggle_63b-49.ipynb`。各模型的預測機率已存在 dataset 中，所以約 25 秒就會寫出 `/kaggle/working/submission.csv`，與提交的 CSV 每一列都相同。把 `USE_SAVED_WEIGHTS = True` 會改用 dataset 中上傳的模型權重重新推論（需要 GPU，約 68 分鐘），結果接近但不完全相同（public 同樣是 0.901）。

**在本機上。** 需要 Python 3.11 與 CUDA GPU（使用的是 RTX 3090，24 GB）。在專案根目錄執行：

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt ipykernel
python -m jupyter notebook NLP_HW3_NTHU_115065538_kaggle_66-49.ipynb
```

- 工作目錄要是專案根目錄；把課程檔案（`train.jsonl`、`dev.jsonl`、`test.jsonl`、`wiki_pages.jsonl`、`sample_submission.csv`）放在專案根目錄。
- notebook 會重複使用 `bert_student_output/` 中已存的結果（證據清單、模型預測、LoRA adapter）。每個存檔都以產生它的所有東西（資料、設定、模型）的 **fingerprint** 命名，所以設定一改就不會誤用舊檔。缺少的部分才重新計算，模型在第一次使用時從 Hugging Face 下載。
- 檢查 Kaggle 的版本能否重現：`bash analysis/kaggle/test_kaggle_layout.sh 66-49 /tmp/klayout`（需要解開的 `kaggle_upload/cfever-saved-results/`）。

## 檔案

```text
NLP_HW3_NTHU_115065538_kaggle_63b-49.ipynb   最終提交之一（含報告）
NLP_HW3_NTHU_115065538_kaggle_66-49.ipynb    最終提交之二（含報告）
NLP_HW3_NTHU_115065538_kaggle_66-41c.ipynb   另一個候選（66-41c）
README.md                    本檔案
EXPERIMENT_LOG.md            每一個實驗：改了什麼、分數、什麼有幫助、什麼沒有
requirements.txt             套件版本
train.jsonl dev.jsonl test.jsonl sample_submission.csv   課程資料（wiki_pages.jsonl 太大，不在 git 中）
docs/                        作業說明
submissions/
  final/                     兩個最終 CSV 的複本
  README.md                  所有提交的索引與 public 分數
past_notebooks/              之前的 notebook，依 submission 編號分組
analysis/
  notebook_builders/         產生 notebook 的程式
  kaggle/                    Kaggle dataset 的打包與重現檢查
  evidence57/ … ablation76/  每個實驗一個資料夾（名稱後的數字＝實驗編號）
  queues/                    排程執行的 shell 腳本與其紀錄
  reviews/                   早期的錯誤分析與提交比較
  bridge/                    超連結跳轉（bridge retrieval）的實作與驗證
bert_student_output/         notebook 讀寫的已存結果（路徑被程式使用，不要搬動）
  models/                    搜尋模型、reranker、分類器、LoRA adapter
  cache/                     存下的分數與預測
  data/                      處理過的訓練資料
  past_submissions/          每個 submission 一個資料夾；record ＝ public 分數
  current_best.json          新實驗必須勝過的版本
bert-base-chinese/           tokenizer 設定
kaggle_upload/               Kaggle dataset（12 GB，不在 git 中）
```

## AI 協助

Claude（Anthropic，透過 Claude Code）協助撰寫與修改流程程式、分析各次提交、設定環境，並撰寫報告、`EXPERIMENT_LOG.md` 與本檔案。
Codex（OpenAI）協助審查程式並準備 submission 4 的報告。以 AI 協助撰寫或修改的程式格，開頭都有標示。
詳見各 notebook 的 Generative AI Usage Statement。
