# Written with help from Claude (Anthropic), a generative AI assistant.
"""Make a Kaggle notebook readable on its own: no references to earlier runs in markdown, comments or printed text.

Used by build_nb_kaggle.py. The logic of the code cells is untouched (the Kaggle-layout test must still reproduce the
CSV byte for byte); only comments, messages and the labels of the combinations change. File names, cache prefixes and
the keys of saved diagnostics keep their internal run codes, because they name files in the saved-results dataset.
Combinations are named by what they are: 組合甲 (a＋L＋M＋H＋P＋W), 組合乙 (a＋L＋M＋X＋Y), 甲乙合併, 替換偵測.
"""
import re

NAME = {"24e": "組合甲：14 個模型（4 個 encoder、5 組 LoRA mini LLM）的機率平均",
        "29e": "甲乙合併＋替換偵測：18 個模型的兩種機率平均，以保守的規則合併，再用同類實詞替換偵測器把少數 NEI 改判 refutes",
        "37e": "甲乙合併＋替換偵測，其中 W 組換成以 self-training（test 虛擬標籤）訓練的 T 組",
        "41c": "甲乙合併＋替換偵測，再加上保守的最後檢查（交叉擬合的驗證器＋規則特徵；非常有把握時才改判）",
        "49": "甲乙合併＋替換偵測，其中 4 個 encoder（a 組）換成先在 OCNLI 上 warm-up 的 n 組"}

INTRO = """# CFEVER 中文事實查核：最終提交 notebook

**這份 notebook 做什麼**：讀取 claim，從中文 Wikipedia 找出 5 句證據，判斷 supports／refutes／NOT ENOUGH INFO，寫出 `submission.csv`。

**本次提交**：@NAME@。

**怎麼讀**：
- 完整的方法、所有結果與分析都在最後的 **Report**，不需要先讀程式格。
- 程式格依序是：Kaggle 設定 → 套件與參數 → 資料與證據 → 訓練資料 → 分類器 → 組合與驗證 → 寫出 CSV。
- 各模型的預測機率已經存成檔案，程式會直接讀取；沒有這些檔案時，同樣的程式會重新訓練（需要 GPU）。
- 所有模型都小於 1B 參數；外部資料（OCNLI）在程式中下載。
- 程式中的檔名與變數帶有內部的實驗代號（例如 `sub24e`、`submission-20c`），那是已存結果的檔案名稱，不影響閱讀。
"""

HEADINGS = [("## 1.", "## 1. 套件與參數\n\n各模型的機率都讀取已存的檔案；沒有時才需要 GPU 重新訓練。"),
            ("## 2.", "## 2. 資料、排序與證據"),
            ("## 3.", "## 3. 訓練資料（合成 refutes／NEI）與 OCNLI"),
            ("## 4.", "## 4. 事先固定的選擇"),
            ("## 5.", "## 5. Mini LLM 分類器（讀取已存的機率；沒有時重新訓練）"),
            ("## 6.", "## 6. 組合與驗證"),
            ("## 7.", "## 7. 產生 submission.csv")]
# 41c 的程式格沒有小標題：依序加上。
HEADINGS_41C = ["## 1. 套件與參數", "## 2. 資料、排序與證據", "## 3. 訓練資料（合成 refutes／NEI）", None, "## 4. LoRA mini LLM 的訓練與推論函式",
                "## 5. 交叉擬合：把 train 分成 4 份，得到每一題「沒看過它的模型」的預測", "## 6. 讀取各組模型的機率，重現甲乙合併＋替換偵測",
                None, "## 7. 驗證器：4 個 encoder 在兩個候選標籤之間判斷", "## 8. 規則特徵", "## 9. 最後檢查並寫出結果"]

R = [  # (old, new) — comments, messages and labels only
    ("# data augmentation 的 seed（與 submission 15 相同）", "# data augmentation 的 seed"),
    ("只用來核對 submission 18 的 fingerprint", "只用來核對已存 encoder 權重的 fingerprint"),
    ("# L 組（submission 20 的兩個 LLM）：讀取快取", "# L 組（基本做法的兩個 LLM）：讀取快取"),
    ("# N 組（submission 20e）：讀取快取", "# N 組（加入部分證據的合成 NEI）：讀取快取"),
    ("# P 組（submission 22）：讀取快取", "# P 組（H 組的第二個 seed）：讀取快取"),
    ("# W 組（本次；只用", "# W 組（只用"),
    ("   # 與 submission 18b 相同", ""),
    ("（與 18b 相同）", ""),
    ("# 與 submission 21b 相同（R 組的", "# R-Drop 的設定（R 組的"),
    ("# 17b 的 encoder（只用來", "# 早期的 encoder 組（只用來"),
    ("# submission 20／20c 的輸出：在", "# 已存的輸出檔：在"),
    ('"dev 排序與 submission 14 不同"', '"dev 排序與已存的第一輪證據不同"'),
    ("由快取重建的 dev 前 5 句與 submission 14 逐筆相同；最終證據使用 submission 16b（第二跳改變 dev", "由快取重建的 dev 前 5 句與已存的第一輪證據逐筆相同；再加入超連結第二跳（改變 dev"),
    ('"submission 20c 未採用新證據"', '"條件式第二輪 re-ranker 的證據未被採用"'),
    ("（與 submission 6／14 相同）", ""),
    ("# submission 20c 的證據（第二輪條件式 re-ranker）：N 組在這份證據上推論。", "# 最終證據（條件式第二輪 re-ranker）：N 組與之後的模型都在這份證據上推論。"),
    ('print("submission 20c 的證據與 16b 不同：dev"', 'print("最終證據與第二跳證據不同：dev"'),
    ("# The recipe is the submission-15 training-data cell, wrapped", "# The basic training-data recipe, wrapped"),
    ("fingerprint 必須等於 submission 18 第三組（C，seed 2027）的資料夾名稱", "fingerprint 必須等於已存 encoder 權重（seed 2027）的資料夾名稱"),
    ('print("只用 train（submission 15／18 的訓練資料）：")', 'print("只用 train（基本訓練資料）：")'),
    ('f"重建的訓練資料與 submission 18 不同：', 'f"重建的訓練資料與已存的 encoder 權重不符：'),
    ('print("重建的訓練資料與 submission 18 的四個 fingerprint 完全相同。")', 'print("重建的訓練資料與已存的四個 encoder 權重的 fingerprint 完全相同。")'),
    ('print("L 組（submission 20）的訓練筆數：', 'print("L 組的訓練筆數：'),
    ("（與 submission 18b 相同的網址）", ""),
    ("N（20e，一般）、R（21b，R-Drop）、H（21c，可訓練分類層）中", "N（一般）、R（R-Drop）、H（可訓練分類層）中"),
    ('"找不到 submission 20e 的 diagnostics"', '"找不到 N 組的 diagnostics"'),
    ("# 2) encoder：20f 重新訓練的 A 組（在 20c 證據上推論）若在 20f 自己的比較中不輸舊 A 組", "# 2) encoder：在最終證據上重新訓練的 a 組，若在當時的比較中不輸舊 A 組"),
    ('print("20f：新 A 組"', 'print("encoder 比較：新 a 組"'),
    ('"20f 重新訓練的 A 組（20c 證據）"', '"在最終證據上重新訓練的 a 組"'),
    ('"""與 submission 20 相同的訓練迴圈，另外', '"""LoRA 的訓練迴圈，另外'),
    ("# submission 16b／20 的證據", "# 第二跳證據（L 組使用）"),
    ("# submission 20c 的證據（本次）", "# 最終證據"),
    ("# 16b 的證據：與 L 組逐一比較用", "# 第二跳證據：與 L 組逐一比較用"),
    ("# 21b／21c 的 R、H 組（讀取快取）", "# R、H 組（讀取快取）"),
    ("# submission 22（讀取快取）", "# P 組（讀取快取）"),
    ("請先完成 submission 20e／21b／21c／22", "請先訓練並存下 N、R、H、P 組的機率"),
    ("（與 submission 21c 相同）", ""),
    ("# M 組：submission 20d 存下的兩個 LoRA adapter", "# M 組：先前存下的兩個 LoRA adapter"),
    ("# 在 20c 的證據（dev、test）上推論；另外在 16b 的證據（dev_16b）上推論，核對能重現 20d 的機率快取。", "# 在最終證據（dev、test）上推論；另外在第二跳證據（dev_16b）上推論，核對能重現當時存下的機率快取。"),
    ("重新載入的 adapter 與 20d 的快取只有", "重新載入的 adapter 與當時的快取只有"),
    ("：16b 證據上與 20d 快取的預測相同 {agree:.4f}；20c 證據上 dev Accuracy", "：第二跳證據上與當時快取的預測相同 {agree:.4f}；最終證據上 dev Accuracy"),
    ('"""submission 15 證據上的機率，第二跳改變證據的 claim 換成重新推論的結果（16b／17b 的快取）。"""', '"""第一輪證據上的機率，第二跳改變證據的 claim 換成重新推論的結果。"""'),
    ("# 20f 重新訓練的 A 組（在 20c 證據上推論）", "# 在最終證據上重新訓練的 a 組"),
    ('"A＋B＋L＋M＋N 無法重現 submission-20e.csv"', '"A＋B＋L＋M＋N 無法重現已存的基準組合 CSV"'),
    ('print("A＋B＋L＋M＋N 重現 submission-20e.csv 的全部 6,000 個標籤。")', 'print("A＋B＋L＋M＋N 重現已存的基準組合 CSV 的全部 6,000 個標籤。")'),
    ('SUB22 = f"submission 22（{ENCODER}＋L＋M＋{V}＋P）"', 'SUB22 = f"組合 {ENCODER}＋L＋M＋{V}＋P"'),
    ('PRIMARY = f"submission 24e（本次，{ENCODER}＋L＋M＋{V}＋P＋W）"', 'PRIMARY = f"組合甲（本次，{ENCODER}＋L＋M＋{V}＋P＋W）"'),
    ('REF20E = "submission 20e（A＋B＋L＋M＋N）"', 'REF20E = "基準組合 A＋B＋L＋M＋N"'),
    ('"submission 20e 應為 2330 題"', '"基準組合應為 2330 題"'),
    ('"無法重現 submission 22 的結果"', '"無法重現組合 a＋L＋M＋H＋P 的結果"'),
    ('"｜與 submission 20e 不同的標籤：真實題"', '"｜與基準組合不同的標籤：真實題"'),
    ("# K 組（本次）：W 組的方式（24e）、seed 2034", "# K 組：W 組的方式、seed 2034"),
    ("# X、Y 組（本次）：W 方式", "# X、Y 組：W 方式"),
    ("# submission 24e（讀取快取）", "# W 組（讀取快取）"),
    ("# submission 26b（讀取快取）", "# K 組（讀取快取）"),
    ('SUB24E = f"submission 24e（{ENCODER}＋L＋M＋{V}＋P＋W）"', 'SUB24E = f"組合甲（{ENCODER}＋L＋M＋{V}＋P＋W）"'),
    ('SUB27 = f"submission 27（{ENCODER}＋L＋M＋W＋K）"', 'SUB27 = f"對照組合（{ENCODER}＋L＋M＋W＋K）"'),
    ('SUB27B = f"submission 27b（{ENCODER}＋L＋M＋X＋Y）"', 'SUB27B = f"組合乙（{ENCODER}＋L＋M＋X＋Y）"'),
    ('SUB28O = "submission 28o（24e；24e 判 NEI 而 27b 不是時改用 27b）"', 'SUB28O = "甲乙合併（甲為主；甲判 NEI 而乙不是時改用乙）"'),
    ('PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"', 'PRIMARY = "甲乙合併＋替換偵測（本次）"'),
    ("# 事先固定：24e 判 NEI、27b 判 refutes 或 supports 的題目，改用 27b 的機率；其餘維持 24e。", "# 事先固定：組合甲判 NEI、組合乙判 refutes 或 supports 的題目，改用乙的機率；其餘維持甲。"),
    ("{split}：改用 27b 的題目", "{split}：改用組合乙的題目"),
    ("# 事先固定（29b）：28o 判 NEI 的題目", "# 事先固定：合併後判 NEI 的題目"),
    ("# 29c：同義改寫過濾。", "# 同義改寫過濾。"),
    ("# 29d：從兩端逐步", "# 從兩端逐步"),
    ("# 29e：只去掉同義改寫的那一組", "# 只去掉同義改寫的那一組"),
    ('print("29e 改判（dev）："', 'print("替換偵測改判（dev）："'),
    ('print(f"29e 改判（{split}）：', 'print(f"替換偵測改判（{split}）：'),
    ('"無法重現 submission 24e 的結果"', '"無法重現組合甲的結果"'),
    ('"無法重現 submission 27 的結果"', '"無法重現對照組合的結果"'),
    ('"無法重現 submission 27b 的結果"', '"無法重現組合乙的結果"'),
    ("# 本次：W 方式（seed 2030，與 W 相同）的新組", "# T 組：W 方式（seed 2030）＋test 虛擬標籤"),
    ("# 37e：self-training。29e 有把握的真實 test 題（28o 的平均機率 ≥ 0.9，且與 submission-29e.csv 的標籤相同）當作虛擬標籤加入訓練資料。",
     "# Self-training：有把握的真實 test 題（甲乙合併的平均機率 ≥ 0.9，且與「甲乙合併＋替換偵測」的預測相同）當作虛擬標籤加入訓練資料。"),
    ('print(f"37e 虛擬標籤：真實 test 題 {len(pseudo)} 題（28o 機率 ≥ {PSEUDO_MIN_PROB}、與 29e 標籤相同）"', 'print(f"虛擬標籤：真實 test 題 {len(pseudo)} 題（甲乙合併機率 ≥ {PSEUDO_MIN_PROB}、與替換偵測後的標籤相同）"'),
    ('SUB29E = "submission 29e（28o＋逐組替換偵測）"', 'SUB29E = "甲乙合併＋替換偵測"'),
    ('f"24e‴（{ENCODER}＋L＋M＋{V}＋P＋T）", "28o‴（24e‴；24e‴ 判 NEI 而 27b 不是時用 27b）"', 'f"組合甲′（{ENCODER}＋L＋M＋{V}＋P＋T）", "甲′乙合併（甲′判 NEI 而乙不是時用乙）"'),
    ('PRIMARY = "submission 37e（本次，29e 的規則、24e 的 W 換成 T）"', 'PRIMARY = "甲′乙合併＋替換偵測（本次：W 組換成 T 組）"'),
    ('"無法重現 29e 的 2350"', '"無法重現「甲乙合併＋替換偵測」的 2350"'),
    ('"無法重現 submission-29e.csv"', '"無法重現已存的「甲乙合併＋替換偵測」CSV"'),
    ('print("29e 的 test 標籤重現 submission-29e.csv。")', 'print("「甲乙合併＋替換偵測」的 test 標籤重現已存的 CSV。")'),
    ('print("本次與 29e 不同的 test 標籤：', 'print("本次與不用 T 組時不同的 test 標籤：'),
    ("# 完整執行時讀取 40 的快取", "# 完整執行時讀取驗證器的快取"),
    ("# 41c（事先固定＝CPU 測試中最保守的一組）：", "# 最後檢查（事先固定＝最保守的一組門檻）："),
    ('"無法重現 28o 的 2348"', '"無法重現甲乙合併的 2348"'),
    ("（39a、39b 在另一張 GPU 上訓練：完整執行時等待全部完成）", "（4 份可以在另一張 GPU 上訓練：完整執行時等待全部完成）"),
    ("（20f 訓練好的權重）", "（已訓練好的權重）"),
    ("# 訓練資料：與 39v 相同（標準答案在 out-of-fold 前兩名之中的真實 train 題）", "# 訓練資料：標準答案在 out-of-fold 前兩名之中的真實 train 題"),
    ("# dev／test 的候選：28o 的前兩名（28o margin < 0.5、29e 的標籤在前兩名之中）", "# dev／test 的候選：甲乙合併的前兩名（差距 < 0.5、目前的標籤在前兩名之中）"),
    ("：驗證器判斷的題目（28o margin < 0.5、29e 的標籤在前兩名之中）", "：驗證器判斷的題目（甲乙合併前兩名差距 < 0.5、目前的標籤在前兩名之中）"),
    ("驗證器 40 的兩個機率、28o margin、規則特徵", "驗證器的兩個機率、前兩名的差距、規則特徵"),
    ("（29e 2350）｜", "（不加檢查 2350）｜"),
    ('print("test 與 29e 不同的標籤："', 'print("test 上改判的標籤："'),
    ('print("固定平均：24e"', 'print("固定平均：組合甲"'),
    ('"｜27b"', '"｜組合乙"'),
    ('"｜28o 2348 ｜29e 2350"', '"｜甲乙合併 2348 ｜＋替換偵測 2350"'),
]
R49 = [  # 49 only, applied before R: the encoder warm-up cell and the labels of its combinations (comments, messages, labels only)
    ("# n 組：a 組的四個 encoder（20f 的模型、learning rate、輸入方式、訓練資料、seed 2026、2 epoch），",
     "# n 組：a 組的四個 encoder（相同的模型、learning rate、輸入方式、訓練資料、seed 2026、2 epoch），"),
    ("# 18b 的 encoder warm-up 含 neutral（+3，在雜訊內）；LLM 去掉 neutral 後（24e）才有效。最終權重不存（磁碟空間），機率存成快取。",
     "# 只用 entailment／contradiction：LLM 的 OCNLI warm-up 也是去掉 neutral 後才有效（W 組）。最終權重不存（磁碟空間），機率存成快取。"),
    ("# 49：與 20f 的 a 組相同（2026）；49b／49c：2027", "# 與 a 組相同"),
    ("# 49c（對照組）：不 warm-up", "# False＝不 warm-up（對照組）"),
    ("# 49e：2；其他：1（＝WARMUP_EPOCHS）", "# warm-up 1 epoch（與 W 組相同）"),
    ("# 49d：OCNLI 之外再加的 CMNLI 筆數（entailment／contradiction，隨機抽樣）", "# 本次為 0：不加 CMNLI（> 0 時另加這麼多筆 CMNLI 的 entailment／contradiction）"),
    ("；與 submission 19 相同", ""),
    ("（與 submission 15／18／20f 相同）", ""),
    ("# 與 20f 的 a 組相同的訓練資料", "# 與 a 組相同的訓練資料"),
    ("# 49d：CMNLI 的 entailment／contradiction（19 曾含 neutral，結果偏向 refutes）", "# 本次不執行（CMNLI_MAX＝0）"),
    ('f"24e‴（n＋L＋M＋{V}＋P＋W）", "27b‴（n＋L＋M＋X＋Y）", "28o‴（a 換成 n）"',
     'f"組合甲′（n＋L＋M＋{V}＋P＋W）", "組合乙′（n＋L＋M＋X＋Y）", "甲′乙′合併（a 組換成 n 組）"'),
    ('PRIMARY = "submission 49（本次，29e 的規則、兩個組合的 a 都換成 n）"', 'PRIMARY = "甲′乙′合併＋替換偵測（本次：a 組換成 n 組）"'),
    ('print("本次與 29e 不同的 test 標籤：', 'print("本次與用 a 組時（甲乙合併＋替換偵測）不同的 test 標籤：'),
]
REF = re.compile(r"[Ss]ubmission ?\d|\bsub ?\d\d[a-z]? |(?<![\w.\-_\"'/])[1-4]\d[a-z]{1,2}‴?(?![\w.\-_\"'])|[一-龥（＝「：]\s?[1-4]\d[a-z]?\s?(的|組|證據|判|；|、|）|／)")


def human_text(line):
    """The part of a code line a reader sees as prose: the comment, or the whole line if it prints / asserts a message."""
    if "#" in line:
        return line[line.index("#"):]
    if "fingerprint(" in line:      # fingerprint inputs name saved files
        return ""
    return re.sub(r"\{[^}]*\}", "", line) if re.search(r"print\(|assert |\"\"\"", line) else ""


def clean(cells, base, cell):
    """Rewrite the non-report markdown and the comments / messages of the code cells. Returns the leftover lines."""
    out, used = [], set()
    for c in cells:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown":
            if src.startswith("# Report") or src.startswith("## 0."):
                out.append(c)
                continue
            if src.startswith("# CFEVER"):
                src = INTRO.replace("@NAME@", NAME[base])
            else:
                hits = [new for start, new in HEADINGS if src.startswith(start)]
                assert len(hits) == 1, src[:40]
                src = hits[0]
            out.append(cell("markdown", src))
            continue
        if base == "49":
            for old, new in R49:
                src = src.replace(old, new)
        for n, (old, new) in enumerate(R):
            if old in src:
                src = src.replace(old, new)
                used.add(n)
        c["source"] = src.splitlines(keepends=True)
        out.append(c)
    if base == "41c":   # add section headings before the code cells (after the intro, the Kaggle heading and its cell)
        code_pos = [i for i, c in enumerate(out) if c["cell_type"] == "code"][1:1 + len(HEADINGS_41C)]
        for i, title in reversed(list(zip(code_pos, HEADINGS_41C))):
            if title:
                out.insert(i, cell("markdown", title))
    left = [(i, l.strip()) for i, c in enumerate(out) if c["cell_type"] == "code" for l in "".join(c["source"]).split("\n")
            if REF.search(human_text(l))]
    return out, left, used
