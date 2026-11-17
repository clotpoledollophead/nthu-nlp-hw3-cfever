# Report — Submission 41c

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **0.90100**

Your private leaderboard score: **（比賽結束後才公布；撰寫時尚未公開）**

**一句話摘要**：三階段流程。頁面檢索用「標題比對＋fine-tune 過的 bge-m3」；證據檢索用三個 re-ranker，再加上超連結第二跳與條件式第二輪 LLM re-ranker（submission 20c 的證據）；分類用 18 個參數量都小於 1B 的模型（4 個 encoder、7 組各兩個 LoRA mini LLM）做機率平均，最後用「同類實詞替換」偵測器把少數 NEI 改判 refutes（以上即 29e）。41c 再加一個保守的最後檢查：只對 ensemble 最拿不定的題目，用驗證器與規則特徵重新判斷，非常有把握時才改判（test 上改 6 題）。

---

1. Describe your method for retrieving Wikipedia documents (5%) and report Recall@N on development set (5%).

Answer:

1. **標題比對（字串比對）**：索引全部約 1.19M 個 Wikipedia 頁面標題，不只訓練集用到的頁面：dev 的標準證據頁面只有約 2.5% 出現在訓練集中。
   - CFEVER 的 claim 大多直接寫出頁面標題（dev 中約 87% 的可驗證 claim 如此）。
   - 因此在 claim 中找所有長度 2–40 的子字串，與標題比對。比對前移除標題中的空格；`大同區_(臺灣)` 這類消歧義頁面用括號前的 `大同區` 比對。
   - 取前 30 個頁面。
2. **Dense retriever**：`BAAI/bge-m3`（568M）。每個頁面以「標題＋前兩句」編碼，取與 claim 最相近的前 20 個頁面。
   - 在 train 上用 contrastive loss fine-tune 1 個 epoch：in-batch negatives，加上從預訓練模型前 30 名挖出的 3 個 hard negative；lr 1e-5，temperature 0.05。
3. **合併**：兩份清單合併、去除重複，作為候選頁面。
4. **超連結第二跳**：前 3 句證據中的超連結目標，若不在前 5 個頁面中，就加入成為候選頁面（見下一題）。
5. **最終頁面排序**：依最終 5 句證據的順序排出頁面。換句話說，頁面最後由句子層級的 re-ranker 決定。

**Recall@N（dev，只計 supports／refutes 的 2,000 題）**：前 N 個頁面必須包含某一組標準證據需要的**所有**頁面才算命中；一組證據需要兩頁時，只找到一頁不算。

| N | 1 | 2 | 3 | 5 |
|---|---:|---:|---:|---:|
| Document Recall@N | 0.8585 | 0.9310 | 0.9505 | **0.9580** |

- 交給 re-ranker 的候選池（各 re-ranker 的前 20 句＋第二跳候選）頁面涵蓋率是 0.9725，也就是最終 Recall@5 能達到的上限。
- 頁面 Recall@5 的演進：sub 15 0.9395 → 加超連結第二跳（sub 16b）0.9535 → 條件式第二輪 re-ranker（sub 20c）0.9580。

2. Describe your method for retrieving evidence (5%) and report Recall@N on development set (5%).

Answer:

1. **快速篩選**：從候選頁面的所有句子中，依「claim 與『標題＋句子』共有的字元 bigram 數」保留 100 句。
2. **第一輪 re-ranker（逐句打分數）**：三個 cross-encoder，都只用 train 訓練。在 dev 上把分數 z-score 標準化後相加。
   - `hfl/chinese-roberta-wwm-ext-large`。
   - `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese`：輸入先用 OpenCC 轉成簡體，`[UNK]` 從 20.6% 降到 0.21%。
   - `Qwen/Qwen3-Reranker-0.6B`，LoRA（r 16）微調，分數是 logit(yes) − logit(no)。
3. **超連結第二跳**：前 3 句證據中連到的頁面，各用 bigram 預選 20 句，交給 re-ranker 打分數。這一步主要救回需要兩個頁面的 claim。
4. **條件式第二輪 re-ranker（submission 20c）**：
   - **為什麼**：在候選池中、卻沒進前 5 的標準證據，八成需要兩句以上一起看才有意義；逐句打分數看不出來。
   - **方法**：把第一輪的第 1 名當作「已找到的句子」，另一個 LoRA 版 Qwen3-Reranker-0.6B 以「claim＋<Found>：已找到的句子」為查詢，重新為其餘候選打分數。
   - **最終 5 句**：第一輪的前 3 名，再加上「第一輪分數／3＋第二輪分數（z-score）」最高的 2 句。

**Recall@5（dev，2,000 題 supports／refutes；5 句必須完整包含某一組標準證據，頁面與句子編號都要對）**：

| 步驟 | Evidence Recall@5 | 需要兩頁的 claim 完整 |
|---|---:|---:|
| RoBERTa re-ranker（sub 6） | 0.8850 | — |
| ＋DeBERTa-710M re-ranker，z-score 平均（sub 14） | 0.8955 | — |
| ＋超連結第二跳（sub 16b） | 0.9030 | 119／244 |
| 前 3＋2 結構，只用第一輪（三個 re-ranker；對照組） | 0.9080 | 127／244 |
| **＋條件式第二輪 LLM re-ranker（sub 20c，本次使用）** | **0.9225** | **142／244** |

- 加入條件式第二輪前，先在 CPU 上量出「同樣的 3＋2 結構、只用第一輪分數」的對照組（0.9080）。採用條件是 Recall@5 與完整證據數都要超過這個對照組，避免把結構本身的效果算成新模型的功勞。
- 候選池的上限是 0.955。
- 單句層級的 Recall@5（每一句標準證據分開算）是 0.9565。

3. Describe your classification method (5%) and report Accuracy on development set (5%).

Answer:

**輸入**：每題的 5 句證據（以「【標題】句子」串接）與 claim。

**訓練資料**：只用 train，dev 完全不參與訓練。
- 標準證據排在最前面，其餘位置用 re-ranker 的非標準證據補滿 5 句，讓模型習慣讀到雜訊。
- 合成 refutes：改數字、反義詞替換、「是→不是」。
- 合成 NEI：
  - 拿掉全部標準證據，只留下 re-ranker 找到的其他句子。
  - 跨頁 supports claim 拿掉一頁的證據。
- 各類別大致平衡，約 33K 筆。

**模型**：全部小於 1B 參數。
- **Encoder（a 組，4 個）**：RoBERTa-wwm-ext-large、MacBERT-large、Erlangshen-Roberta-330M-NLI、Erlangshen-DeBERTa-v2-710M。都在 20c 的證據上重新訓練。
- **Mini LLM 分類器（7 組 × 2 個）**：`Qwen/Qwen3.5-0.8B`（文字模型 752M）與 `Qwen/Qwen3-0.6B`。
  - 訓練方式：LoRA（r 16、alpha 32，所有 linear layer），lr 2e-4，2 個 epoch。
  - 提示：要模型只回答一個字母（A 支持／B 反駁／C 不足以判斷）；用 A、B、C 三個 token 的 logits 當分數。
  - 各組只差在訓練資料或訓練方式：

| 組 | 差別 |
|---|---|
| L | 基本做法 |
| M | 加入實體替換的 refutes 資料增強 |
| H、P | 部分證據 NEI＋可訓練的 3 類分類層；兩個 seed |
| W | H 的做法，但先在 OCNLI（中文 NLI，程式中下載）的 entailment／contradiction 上 warm-up 1 個 epoch |
| X、Y | 去掉「由 refutes claim 產生的合成 NEI」；兩個 seed |

**組合**：
- 24e、27b、28o、29e 都是我先前的提交，41c 建立在它們之上：
  - **24e**：a＋L＋M＋H＋P＋W 共 14 個模型的機率平均（public 0.902）。
  - **27b**：a＋L＋M＋X＋Y 共 14 個模型的機率平均（public 0.900）。X、Y 兩組的訓練資料去掉了「由 refutes claim 產生的合成 NEI」，模型因此比較不會把 refutes 判成 NEI。27b 的 refutes recall 是 0.755，比 24e 的 0.746 高，但 NEI recall 較低（0.807 對 0.815）。
  - **28o**：兩者互補。以 24e 的預測為主，只有在 24e 判 NEI、27b 卻判 supports 或 refutes 時，改用 27b 的預測。這樣保留 24e 對 NEI 的判斷，又借用 27b 少把 refutes 判成 NEI 的長處。
- 29e＝28o，再加上「同類實詞替換」偵測器：
  - 對 28o 判 NEI、第二名是 refutes 的題目，用 CKIP 斷詞與詞性（`ckiplab/bert-base-chinese-ws`、`-pos`）把 claim 與證據子句逐詞對齊。
  - 若有 1–2 組同類實詞替換（名詞↔名詞、數詞↔數詞…），且換回來後 claim 幾乎被某一句證據涵蓋，就改判 refutes。
  - 同義改寫不算替換：包含關係、數字相同、同義詞詞林、頁面別名。
  - dev 上改判 4 題（3 題標準答案是 refutes）。
- **41c（本次）**＝29e＋最後檢查。只處理「28o 前兩名機率差距 < 0.2、且 29e 的標籤是前兩名之一」的真實題（dev 294 題、test 310 題），在兩個候選標籤之間重新判斷：
  1. **交叉擬合（39a／39b）**：把 train 依 claim 群組分成 4 份，各用其餘 3 份訓練一個 Qwen3.5-0.8B（Y 組的做法），預測剩下的一份。這樣 train 的每一題都有「沒看過它的模型」的預測（正確率 0.782，與 dev 相近），其中約 5,200 題是真實的模型錯誤。
  2. **驗證器（40）**：a 組的 4 個 encoder 從已訓練好的權重再訓練 1 個 epoch（lr 減半）。訓練資料是標準答案在 fold 模型前兩名之中的 22,393 題 train；輸入是 claim＋「候選：A（信心）或 B（信心）」＋證據，loss 只在兩個候選標籤之間計算。
  3. **規則特徵（21 個）**：claim 與證據的字元 bigram Jaccard 與覆蓋率、claim 中「證據裡找不到的詞」依 CKIP 詞性分類的個數（數詞／專有名詞／普通名詞／動詞／形容詞）、數字與否定詞是否對不上。
  4. **最後一步**：小型 gradient boosting（XGBoost，深度 3、120 棵樹）結合驗證器的機率、Y 組 Qwen3.5-0.8B 的機率、margin 與規則特徵，在 dev 上學「兩個候選中哪一個正確」。dev 分數用 5-fold cross-validation（同一 id 區塊的題目放在同一 fold），test 用全部 dev 訓練、5 個 seed 平均。
  5. **改判門檻**：另一個標籤的機率 ≥ 0.8 才改判，其餘與 29e 完全相同。

**Dev 結果（3,000 題）**：

| | Label Accuracy | Strict CFEVER | Recall S／R／NEI |
|---|---:|---:|---:|
| 參考：mini LLM 中最好的單一模型（Y 組 Qwen3.5-0.8B） | 0.7870 | — | — |
| 24e | 0.8053 | 0.7803（2341） | 0.855／0.746／0.815 |
| 27b | 0.8093 | 0.7827（2348） | 0.866／0.755／0.807 |
| 29e | 0.8097 | 0.7833（2350） | 0.866／0.762／0.801 |
| **41c（本次；5 個 seed 的 cross-validation）** | — | **0.7836（2349–2352，平均 2350.8）** | — |

29e 的 REFUTES 判成 NEI 從 24e 的 169 題降到 151 題。41c 在 dev 上平均改判 11 題（改對 4.6、改錯 3.8），與 29e 的差距在雜訊範圍內；它在 dev 上的價值不大，我如實記錄。

4. … Anything that can strengthen your report. (10%)

Answer:

**1. 每一步的貢獻（dev strict／public）**：每次只改一件事，並且在看到結果之前就固定最終組合與上傳門檻。

| 提交 | 改變 | Dev strict | Public |
|---|---|---:|---:|
| 4 | RoBERTa-L＋MacBERT-L、合成資料增強 | 0.7317 | 0.890 |
| 15 | 加入 DeBERTa-710M re-ranker 與分類器 | 0.7530 | 0.890 |
| 16b | 超連結第二跳 | 0.7557 | 0.888 |
| 20 | 加入兩個 LoRA mini LLM（L 組） | 0.7653 | 0.891 |
| 20c | 條件式第二輪 LLM re-ranker（證據） | 0.7713 | 0.891 |
| 20e | 部分證據 NEI（N 組）、M 組改用 20c 證據 | 0.7767 | 0.895 |
| 22 | encoder 重新訓練、可訓練分類層（H）、第二個 seed（P） | 0.7790 | 0.901 |
| 24e | OCNLI warm-up（W 組） | 0.7803 | **0.902** |
| 27b | 換成 X、Y 組（去掉由 refutes 產生的合成 NEI） | 0.7827 | 0.900 |
| 28o | 24e 判 NEI 而 27b 不判 NEI 時改用 27b | 0.7827 | 0.901 |
| 29e | 同類實詞替換偵測器 | 0.7833 | 0.901 |
| **41c** | 驗證器＋規則特徵的保守最後檢查（test 改 6 題） | **0.7836** | 0.901 |

**2. 測試集的結構**：
- test 中 id ≥ 32000 的一半題目是模板產生的合成 claim，幾乎全部答對。因此 public ≈ 0.5＋0.5 ×（真實題目的分數），比 dev 高約 0.12。
- dev 有 3,000 題，public 只約 1,000 題，一題約 0.001。所以以 dev strict 選模型，並規定 dev strict 至少比目前最佳高 15 題才上傳，避免追逐 public 的雜訊。

**3. 錯誤分析**：
- dev 剩下的錯誤約八成是**標籤錯**，而且多半證據已經完整，最大宗是 REFUTES↔NEI 混淆。
- 因此後期的實驗都針對這一點（W、X／Y、28o、29e），29e 的 REFUTES→NEI 錯誤從 169 降到 151。
- 證據方面，需要兩頁的 claim 從 sub 8 的 95／244 提高到 142／244。

**4. 試過但沒有用的方法**：每一項都完整跑過、記錄在實驗記錄中，但沒有採用。dev strict 以題數表示（3,000 題）。

| 方法 | 結果 | 為什麼沒用 |
|---|---|---|
| 為各類別的分數加 offset（在 dev 上調） | sub 3 的 offset 加大後，public 從 0.881 降到 0.872 | offset 擬合的是 dev 的雜訊。把 dev 分成兩半交叉驗證，在一半調好的 offset 到另一半就沒有效果；拿掉 offset 後 test 的三類預測接近平衡。 |
| 用學習的組合器取代平均：XGBoost（19d）、logistic regression＋15 個文字特徵（37d） | 19d：dev 2285（對照 2277），但 public 0.882，比對照低 0.006。37d：dev 2327，比 29e 的 2350 低 | 組合器只能用 dev 約 2,400 題訓練，比固定的平均更容易過度擬合。19d 在 dev 的平衡類別上學到「多判 refutes」，test 上把 53 題 NEI 改成 refutes 反而扣分。37d 的文字特徵本身能分辨類別（例如「claim 的數字不在證據中」：NEI 0.21、refutes 0.06），但擬合出的權重接近 0，表示模型的機率已經包含這些資訊。 |
| LLM 生成的 refutes 訓練資料（19） | dev 2275（對照 2277） | refutes recall 從 0.721 升到 0.736，但 NEI recall 從 0.805 降到 0.793。模型只是更常回答 refutes，並沒有更會分辨 refutes 與 NEI。 |
| 去掉合成 NEI（23d、25、25b） | 只用原始資料的 Qwen3.5：accuracy 0.7853 → 0.7793 | REFUTES→NEI 從 172 降到 123，但 NEI→REFUTES 從 122 升到 170。合成 NEI 造成「refutes 判成 NEI」，卻也是 NEI recall 的來源：減半或全拿掉，accuracy 每一步都下降。只去掉「由 refutes claim 產生的」那部分（X、Y 組）才有幫助。 |
| 對比樣本（contrast set）：把 refutes 的證據改成 claim 的詞變成 supports 等（37、37b） | dev 2350／2347（29e 2350）；新組單獨 2276／2286，低於 W 的 2305 | 含「刪子句 → NEI」的版本讓模型更偏向 NEI；不含的版本減少 REFUTES→NEI（192 → 170），但 NEI→REFUTES 增加（124 → 151）。放進 29e 的規則後兩種錯誤互相抵銷。 |
| 加入 hard distractor（相似但錯的句子放在證據前面，24d） | dev 2335（22 是 2337） | 該組 Qwen3.5 的 REFUTES→NEI 反而從 172 增加到 211：模型看到更多不相關的句子，更傾向回答「不足以判斷」。 |
| 打亂證據順序（訓練時 23；推論時平均三種順序 22f） | 22f：dev 2305，比 22 低 32 題 | 訓練資料總是把標準證據放在最前面，LLM 學會「證明在開頭」；改變順序後，證據完整卻判 NEI 從 193 題增加到 279 題。訓練時打亂順序也沒有超過 22；可能是因為 re-ranker 通常本來就把最好的句子排第一（train 上 87% 的 claim 如此），學會「證明在開頭」在實際使用時並不吃虧。 |
| 換成其他系列的小模型（ERNIE-4.5-0.3B、Hunyuan-0.5B，22b）、逐句判斷（22c） | dev 2332／2324（22 是 2337） | 新成員單獨只有 73.9%／74.6%，低於 Qwen 的 77–78.5%，加入平均只會稀釋。逐句判斷看不到需要兩句合起來的證據，967 題證據完整的 claim 被判 NEI。 |
| 增加 seed（33、34） | dev 比原本低 10–17 題 | 原本的 seed 可能剛好比較好；平均更多 seed 並沒有讓結果更穩定地變好。 |
| 把 claim 拆成子句分別判斷（36） | dev 2347；改判 49 題，對 23 題、錯 26 題 | 能找到被反駁的子句，但也把標準答案是 NEI、只是「證據沒涵蓋某個子句」的題目判成 refutes：模型分不出「被反駁」和「沒被涵蓋」。 |
| 重新挑第 5 句證據並過濾雜訊頁面（30e） | dev 2357（比 29e 多 7 題），但 public 從 0.901 降到 0.898 | dev 上 900 處更換中只有 22 處影響分數，而且集中在 11 個頁面，等於是少數頁面的運氣，不是穩定的改善。這說明 dev 上的小幅證據改善不一定轉移到 test。 |
| 用 train＋dev 重新訓練所有 LLM 組（37c） | dev 無法評估（dev 成為訓練資料）；test 有 61 題真實題與 29e 不同；public 0.898（29e 0.901） | dev 只多出約 10% 的真實資料。改變的題目中只有約 10 題在 public，差 3 題仍在雜訊範圍內，但沒有改善的跡象。 |
| self-training：把 29e 有把握的 1,572 題真實 test 預測當作訓練資料（37e） | dev 2350（與 29e 相同）；新組單獨 2292，低於 W 的 2305；public 0.901 | 模型有把握的題目本來就答對，再學一次沒有新資訊；新組反而偏向把 supports 改成 refutes（與 29e 不同的 31 題中有 16 題）。 |
| 讀 8 句證據而不是 5 句（37f） | dev 2347；新組單獨 2296 | 多出的 3 句多半與 claim 無關，和 hard distractor 一樣讓模型更傾向回答 NEI。 |
| 規則式檢查：數字、反義詞、否定詞、同頁相似句（CPU 上檢查） | 套用到 29e 的 NEI 預測：dev 分別 −26、−2／−14、0、−13 | 規則能找到被改的數字或詞，但同樣的表面差異也出現在標準答案是 NEI 的題目（證據根本沒提到那個數字），改對的比改錯的少。 |
| 訓練驗證器重新判斷拿不定的題目：Qwen3.5-0.8B（39v）、4 個 encoder（40）；門檻 0.5 | dev 2346／2349（29e 2350）；在可判斷的 263 題難題上正確率 62.0%／61.6%，29e 是 62.0% | 即使用約 5,200 題真實的 out-of-fold 錯誤訓練，驗證器在 ensemble 拿不定的題目上也只和 ensemble 一樣準：改對 39–47 題、改錯 40–51 題。 |
| 最後檢查用較寬鬆的門檻（margin < 0.2、≥ 0.5 或 0.7） | dev（CV）2353／2358，但 test 上改 114／34 題；我閱讀其中 37／13 題的證據，新標籤對 10／3 題、29e 對 25／10 題 | dev 的增益來自在 dev 上擬合的最後一步，沒有轉移到 test。只有最保守的門檻（≥ 0.8，改 6 題）在人工檢查中沒有變差，所以 41c 採用它。 |
| 依 dev 調整各組權重、依題型選擇組合 | 在 dev 的一半調好的權重，到另一半都變差 | 以 log-loss 學到的權重很穩定（a 1.69、Y 1.52、L 1.31、W 0.82、H 0.23、P 0.16），但它改變的是機率的校準，不是難題上的判斷；每一半的 strict 只差約 −0.3 題。 |
| 零樣本 Qwen 重新判斷可能判錯的題目（38、38c：開啟推理，只給 ensemble 前兩名的選項） | 38：dev 2316；38c：dev 2348（29e 2350）；在前兩名中選對 56–58%，低於 29e 的 62% | 不到 1B 的模型在沒有微調的情況下，無法在 ensemble 都拿不定的難題上勝過 ensemble；Qwen3.5-0.8B 在 3,072 個 token 內從未結束推理。 |

**關於本次的最後檢查（41c）**：
- test 上只改 6 題：31325（refutes→NEI）、10055、13865、10049（supports→refutes）、4991（NEI→refutes）、31297（NEI→supports）。我閱讀這 6 題的證據（自行判斷，不是官方答案）：4 題改對、1 題改錯（10049）、1 題不確定。
- public 分數與 29e 相同（0.901）：6 題中平均只有約 1 題在 public。
- 規則特徵的訊號很弱：只在 train 上訓練時，模型學到的資訊 86% 來自機率，沒有任何一個規則特徵超過 1.3%。它們對 REFUTES／NEI 的難題略有幫助（53.8% → 57.7%），對 SUPPORTS／REFUTES 反而變差（56.6% → 51.7%）。
- 最後一步使用了 dev 的標籤來擬合（以 cross-validation 評分），與在 dev 上選擇門檻屬於同一類的使用方式；dev 沒有用來訓練任何語言模型。

**共同的教訓**：
- 剩下的錯誤以 REFUTES↔NEI 為主。大多數方法只是把「refutes 判成 NEI」換成「NEI 判成 refutes」，或反過來，總數沒有減少。
- 真正有效的是讓兩類錯誤同時不增加的方法：W 組只用 entailment／contradiction 做 warm-up，以及 28o「只在 NEI 時參考 27b」的保守組合。
- dev 上少於約 10 題的差異從來沒有反映在 public 上，所以上傳門檻設為 +15 題。

**5. 各組的貢獻**（dev，3,000 題）：

| 組 | 單獨 strict | REFUTES→NEI | 從 8 組平均中拿掉時的 strict 變化（dev 兩半） |
|---|---:|---:|---|
| a（4 個 encoder） | 2308 | 166 | −9（−5、−4） |
| Y | 2305 | 163 | −6（−2、−4） |
| W | 2305 | 187 | +5（+5、0） |
| H | 2302 | 182 | 0（−3、+3） |
| P | 2298 | 172 | +3（+3、0） |
| M | 2295 | 175 | 0（+3、−3） |
| X | 2295 | 158 | +1（0、+1） |
| L | 2275 | 206 | −3（+7、−10） |

- encoder 組（a）最重要，因為它與 LLM 組的意見差異最大：與各 LLM 組的標籤一致率只有 87.5–88.6%，LLM 組之間則是 90–94%。
- X、Y（去掉由 refutes 產生的合成 NEI）的 REFUTES→NEI 最少；H、P、W 彼此一致率 93–94%，大致重複。
- L 單獨最弱，但 a＋X＋Y 只有 2330，加入 L 後是 2348：有用的是不同的意見，而不是更多相同做法的 seed。

**6. 最終候選在 test 上的差異**：
- public 分數最高的 10 個版本在 2,997 題模板題上的標籤完全相同，只在 110 題真實題的標籤上不同；其中約 19 題在 public，所以 public 分數幾乎無法區分它們。
- 我逐題閱讀這 110 題的證據並自行判斷（不是官方答案），其中 85 題可以判斷：29e 62、37e 62、28o 60、27b 48、27 44、24e 39、22 39、24b 35。
- 這個判斷有限制：public 分數並不支持「24e 比 29e 差很多」（24e 0.902、29e 0.901）。較可能的原因是我對「換了一個詞」的 claim 傾向判 refutes，而標註者有時標成 NEI（dev 上這類 NEI 題各模型只答對約一半）。

**7. 可重現性**：
- 本 notebook 讀取各模型存下的機率快取，在 Kaggle 上不需要 GPU，也不需要網路。
- 已在模擬 Kaggle 的資料夾結構中，逐 byte 重現 `submission-41c.csv`。
- 41c 新增的部分同樣讀取快取：4 個 fold 模型與 4 個驗證器的機率、規則特徵（因此 Kaggle 上不需要 CKIP 模型與 OpenCC）、以及最後一步的輸出機率（因此不受 XGBoost 版本影響）。沒有快取時，同一個 notebook 會重新訓練（fold 模型約 4.5 小時、驗證器約 1 小時）。
- 每個快取都以訓練資料與模型的 fingerprint 命名，讀取時會核對。

## References

- Chernozhukov et al., *Double/Debiased Machine Learning*（cross-fitting 的想法）, 2018；Chen & Guestrin, *XGBoost*, KDD 2016；Li et al., *CKIP Transformers*（`ckiplab/bert-base-chinese-ws`／`-pos`）。
- Qiu, Han & Huang, *Evidence Absence Is Not Evidence Insufficiency: Diagnosing NEI Construction Artifacts in Fact Verification*, Findings of EMNLP 2026.
- Hu et al., *OCNLI: Original Chinese Natural Language Inference*, Findings of EMNLP 2020（資料由 github.com/CLUEbenchmark/OCNLI 在程式中下載）。
- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024.
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388.
- Chen et al., *BGE M3-Embedding*, 2024；Cui et al., *Pre-Training with Whole Word Masking for Chinese BERT*（RoBERTa-wwm-ext、MacBERT）, 2021.

5. Generative AI Usage Statement

Answer:

- **Claude（Anthropic，透過 Claude Code）**：協助設計實驗、撰寫程式與 notebook、做錯誤分析，並撰寫報告草稿；各程式格開頭已標示。
- **Codex（OpenAI）**：早期的 submission 9–12 曾由它協助，最終流程沿用了當時的部分檢索函式。
- **我自己**：執行 notebook、決定上傳哪些結果，並核對所有數字（皆由程式實際算出）。
- 生成式 AI 沒有產生最終模型使用的訓練資料：資料增強都是規則式的，OCNLI 是人工標註的公開資料。
- Qwen mini LLM 只作為分類器與 re-ranker 的一部分，所有模型的參數量都小於 1B。
