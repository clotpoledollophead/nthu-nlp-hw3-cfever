"""Generate the submission 19 notebook from the submission 18 notebook (cell sources only).

19: a new classifier group (G) trained with the sub-15 recipe, except that the refutes slots filled by
    rule edits (number swaps, antonyms, negation; 3,972 in sub 15) are filled first with implicit
    contradictions written by an open LLM (Qwen2.5-7B-Instruct) from supports claims and their gold
    evidence. Rule edits remain only as a fallback. Classifier seed 2028; no NLI warm-up.
    The LLM only generates training claims; every prediction comes from the four <1B encoders.
    Prediction (predeclared): 12-model average A + B (17b) + G. Upload only if strict dev >= 2292.
Motivation: analysis of 18b on dev (warm-up shifted bias toward refutes but left the targeted
refutes->NEI errors at 138/140; 302 of 635 ensemble errors are wrong in all 12 members).
"""
import copy, json
import nbformat as nbf
from pathlib import Path
ROOT = Path('/workspace/S115065538/nthu-nlp-hw3-cfever')
SRC = json.loads((ROOT / 'past_notebooks/submission18/NLP_HW3_NTHU_115065538_submission18.ipynb').read_text())
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
def s(i): return ''.join(SRC['cells'][i]['source'])
def R(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old[:90])
    return text.replace(old, new)

LLM_NAME = "Qwen/Qwen2.5-7B-Instruct"
cells = []

# ------------------------------------------------------------ intro
cells.append(md(f"""# CFEVER：三階段事實查核作業

本作業的三個階段：

1. **Document Retrieval**：混合檢索。標題比對取前 30 頁，加上 fine-tune 過的 `BAAI/bge-m3` dense retriever 取前 20 頁，兩份清單合併（與 submission 16b／17b 相同）。
2. **Evidence Retrieval**：字元 bigram 快速篩選 100 句後，用兩個 cross-encoder re-ranker 打分並平均，取前 5 句，再以 Wikipedia 超連結第二跳取代第 5 句
   （與 submission 16b 相同，程式會檢查 dev／test 證據逐筆相同）。
3. **Classification**：RoBERTa-large、MacBERT-large、Erlangshen-NLI、Erlangshen-DeBERTa-710M 各三份權重，共十二個模型平均機率，不加類別偏移量。

**本次的改變（相對 submission 17b）：** 新的一組四個分類器（G），訓練資料中原本由規則改寫補足的 refutes（改數字、反義詞、否定；submission 15 中共 3,972 筆），
改由開源 LLM（[`{LLM_NAME}`](https://huggingface.co/{LLM_NAME})，由程式自動下載）根據 supports claim 與其標準證據，寫出**隱含矛盾**的 claim；LLM 不足時才用原本的規則補足。

為什麼改訓練資料，而不是再加模型（submission 18b 在 dev 上的分析）：

- 17b 的錯誤中最大宗是「前 5 句已含標準證據，但 refutes 判成 NEI」（140 題），多半是需要推論的隱含矛盾（例如「在大學教書」對「從大學畢業」）。
- 18b 的 OCNLI warm-up 沒有改善這一類（140 → 138），只是讓模型更常回答 refutes（NEI 被判成 refutes 由 127 增為 134）。
- 十二個模型（A＋B＋N）的 635 個標籤錯誤中，302 題**全部模型都錯**：所有組都用同一份訓練資料，學到相同的錯誤，再多平均幾個模型也無法修正。
- 現有的合成 refutes 只有表面的字詞變化（3,365 筆改數字、607 筆反義詞），模型因此學到「refutes＝表面不一致」。LLM 改寫的目標正是補上「要讀懂證據才看得出」的矛盾。

**LLM 只用來產生訓練資料**（約 6,000 個改寫，結果存檔重用）；所有 dev／test 預測都來自上述四種參數少於 1B 的 encoder，LLM 不參與預測。
分類器訓練 seed 為 2028（A／B 為 2026），不做 NLI warm-up。最終預測為十二個模型平均：17b 的兩組（A、B）＋本次的 G。

**事先決定的規則**：strict dev ≥ **2292／3000（0.7640）**，即比 submission 17b（2277）高 0.005 以上，才上傳 `submission-19.csv`；否則保留 submission 17b。

請由上而下執行（使用 **nlp-hw3** kernel），**不要與其他訓練中的 notebook 同時執行**（GPU 記憶體不足）。
第一次執行時會從 Hugging Face 下載 `{LLM_NAME}`（約 15 GB），需要 Internet。
預估時間（A6000）：LLM 改寫約 20～40 分鐘（含下載）、四個分類器約 4 小時；已存的改寫、權重與機率會自動重用，中斷後可重跑。
本 notebook 在 Claude（Anthropic 的生成式 AI）協助下完成，修改過的程式格開頭皆有註明。

此檔為 **submission19** 版本。"""))

# ------------------------------------------------------------ 1
cells.append(md(s(1)))
cells.append(code(s(2)))
p = s(3)
p = R(p, '# Modified with help from Claude (Anthropic): submission 18 parameters (sub-16b evidence + a third classifier group).',
      '# Modified with help from Claude (Anthropic): submission 19 parameters (sub-16b evidence + a classifier group trained with LLM-written implicit refutes).')
p = R(p, 'EXPERIMENT_TAG = "submission-18"', 'EXPERIMENT_TAG = "submission-19"')
p = R(p, '# Submission 18：檢索、re-ranker、第二跳沿用 submission 16b；第三組分類器（submission 15 的流程，seed 2027）＋17b 的兩組，十二個模型平均。',
      '# Submission 19：檢索、re-ranker、第二跳沿用 submission 16b；新的一組分類器（refutes 增強改用 LLM 寫的隱含矛盾，seed 2028）＋17b 的兩組，十二個模型平均。')
p = R(p, 'SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"\n',
      'SUB17B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-17b/submission-17b.csv"\n'
      'SUB18_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18/submission-18.csv"\n'
      'SUB18B_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18b/submission-18b.csv"\n')
p = R(p, 'CLS_SEED = 2027            # 第三組分類器的訓練 seed（第一、二組為 2026）；資料增強仍用 SEED，訓練資料與 submission 15 相同',
      f'''CLS_SEED = 2028            # 新一組分類器的訓練 seed（A／B 為 2026，18／18b 為 2027）；資料增強的抽樣仍用 SEED
# 外部模型（只用來產生訓練資料，不參與預測）：Qwen2.5-7B-Instruct（Qwen Team, Alibaba Cloud；Apache-2.0；
# https://huggingface.co/{LLM_NAME} ；Qwen2.5 Technical Report, arXiv:2412.15115），第一次執行時由 transformers 自動下載。
# LLM 改寫（事先固定）：從打亂後的 supports claim 取前 6,000 個，依標準證據改寫成隱含矛盾；greedy decoding，結果存到 bert_student_output/data/。
LLM_REFUTES = {{"model": "{LLM_NAME}", "candidates": 6000, "batch_size": 32, "max_new_tokens": 96,
               "max_evidence_chars": 600, "min_length_ratio": 0.5, "max_length_ratio": 2.0}}
import opencc
to_traditional = opencc.OpenCC("s2t").convert   # LLM 輸出可能是簡體，統一轉繁體''')
p = R(p, '''                                                     "cls_probs_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_ddc5919ca056.pt"),
}''', '''                                                     "cls_probs_sub15r_Erlangshen-DeBERTa-v2-710M-Chinese_ddc5919ca056.pt"),
}
# 參考組（只用於第 5 節的比較，不進入提交的平均）：
# N＝submission 18b（OCNLI warm-up，seed 2027）；C＝submission 18（submission 15 的流程，只換 seed 2027）
SUB18B_CLASSIFIERS = {
    "hfl/chinese-roberta-wwm-ext-large": "cls_probs_sub18b_chinese-roberta-wwm-ext-large_9b8589eef79f.pt",
    "hfl/chinese-macbert-large": "cls_probs_sub18b_chinese-macbert-large_136aeca6f790.pt",
    "IDEA-CCNL/Erlangshen-Roberta-330M-NLI": "cls_probs_sub18_Erlangshen-Roberta-330M-NLI_f1d01c38b91e.pt",
    "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": "cls_probs_sub18b_Erlangshen-DeBERTa-v2-710M-Chinese_89a8af302494.pt",
}
SUB18_CLASSIFIERS = {
    "hfl/chinese-roberta-wwm-ext-large": "cls_probs_sub18_chinese-roberta-wwm-ext-large_5fa43fc29d4b.pt",
    "hfl/chinese-macbert-large": "cls_probs_sub18_chinese-macbert-large_61756dee9b73.pt",
    "IDEA-CCNL/Erlangshen-Roberta-330M-NLI": "cls_probs_sub18_Erlangshen-Roberta-330M-NLI_f1d01c38b91e.pt",
    "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese": "cls_probs_sub18_Erlangshen-DeBERTa-v2-710M-Chinese_2e0dd6c098bf.pt",
}''')
p = R(p, 'SUB16B_EVIDENCE, SUB16B_SUBMISSION, SUB17B_SUBMISSION]:',
      'SUB16B_EVIDENCE, SUB16B_SUBMISSION, SUB17B_SUBMISSION, SUB18_SUBMISSION, SUB18B_SUBMISSION]:')
cells.append(code(p))

# ------------------------------------------------------------ 2, 3 (unchanged)
for i in range(4, 33):
    c = SRC['cells'][i]
    cells.append((md if c['cell_type'] == 'markdown' else code)(s(i)))

# ------------------------------------------------------------ 4
cm = s(33)
cm = R(cm, '## 4. Classification：第三組四個分類器＋17b 的兩組，十二個模型的 Ensemble',
       '## 4. Classification：新一組四個分類器（LLM 隱含矛盾的 refutes）＋17b 的兩組，十二個模型的 Ensemble')
cm = R(cm, '''- **refutes（規則改寫 supports 的 claim）**，依序嘗試：''',
       '''- **refutes（本次新增：LLM 寫的隱含矛盾）**：先使用第 4.1 節由 LLM 改寫的 claim（每個 supports claim 最多一筆），不足時才用下列規則補足。
- **refutes（規則改寫 supports 的 claim，作為後備）**，依序嘗試：''')
cells.append(md(cm))

cells.append(md(f"""### 4.1 LLM 改寫：隱含矛盾的 refutes 訓練資料（新）

**外部模型來源：** [`{LLM_NAME}`](https://huggingface.co/{LLM_NAME})（Qwen Team, Alibaba Cloud，Apache-2.0；*Qwen2.5 Technical Report*, arXiv:2412.15115）。
下一格程式第一次執行時由 `transformers` 從 Hugging Face 自動下載（約 15 GB），不需手動準備。**LLM 只用來產生訓練用的 claim，不參與 dev／test 的預測。**

做法（事先固定）：

1. 以與 submission 15 相同的亂數順序打亂 supports claim，取前 `LLM_REFUTES["candidates"]`（6,000）個。
2. 把 claim 與它的標準證據（加上頁面標題，最多 600 字）放進固定的提示：要求只改動一個關鍵事實（身分、做過的事、地點、所屬單位、時間、類別、順序、數量等），
   使改寫後的 claim **與證據矛盾、但要讀懂證據才看得出來**；不可使用否定詞、不可只換反義詞、不可改成證據沒提到的事。提示附三個自行撰寫的範例（不取自 CFEVER）。
3. greedy decoding（不抽樣，結果可重現），bfloat16，batch 32；輸出存到 `bert_student_output/data/llm_refutes_<fingerprint>.jsonl`，重跑時直接讀取。
4. 自動檢查：取第一行、去掉「改寫：」等前綴與引號、轉繁體；去掉空白、與原句相同、長度不在原句 0.5～2 倍之間、或比原句多出否定詞（不／沒／非／未／無／否）的結果。
   沒有再用 NLI 模型過濾：小規模試跑（24 筆）中，原版 Erlangshen-NLI 把 7 筆判為「仍被支持」，但其中 6 筆其實是正確的隱含矛盾
   （例如「協助鄭昭擊退緬甸入侵」→「協助鄭昭入侵緬甸」），正是本次想教給分類器的例子；因此接受少量標籤雜訊（試跑中約 1～2 筆）。
5. 通過檢查的改寫依打亂順序填入 refutes 名額（3,972 筆），證據使用原 claim 的標準證據；名額未滿時才用原本的規則補足。

第 4 節的資料增強會印出各種來源的筆數與範例，請確認 LLM 改寫的品質（隱含矛盾、通順、與證據相關）。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
# LLM（Qwen2.5-7B-Instruct）只用來產生訓練資料：把 supports claim 改寫成與標準證據隱含矛盾的 claim。
LLM_PROMPT = """你要幫忙建立事實查核的訓練資料。下面的「陳述」被「證據」支持。請把陳述改寫成一句與證據矛盾的陳述，規則：
1. 只改動一個關鍵事實（人物的身分或職業、做過的事、地點、所屬單位、時間或年代、類別、先後順序、數量等），換成看起來合理、但與證據內容衝突的說法。
2. 矛盾要靠理解證據才能看出：不要使用「不」「沒有」「非」「未」「無」等否定詞，也不要只把某個詞換成反義詞。
3. 改寫後的陳述必須能被證據明確推翻，而不是證據沒有提到的事。
4. 保持原句的長度與語氣，使用繁體中文，只輸出改寫後的一句話。

範例
證據：陳大文：陳大文於1985年畢業於國立臺灣大學法律系，之後在臺北擔任執業律師二十年。
陳述：陳大文的大學主修法律。
改寫：陳大文在臺灣大學法律系擔任教授。

範例
證據：海鷗號：海鷗號於1962年下水，同年首航前往日本橫濱。
陳述：海鷗號在1960年代開始航行。
改寫：海鷗號在1962年完成退役前的最後一次航行。

範例
證據：綠島：綠島位於臺灣東南方外海，面積約16平方公里，主要產業為觀光業。
陳述：綠島的經濟以觀光為主。
改寫：綠島是以重工業為主要產業的島嶼。

證據：{evidence}
陳述：{claim}
改寫："""
NEGATION_CHARS = re.compile("[不沒非未無否]")
REWRITE_PREFIX = re.compile(r"^(改寫後的陳述|改寫後|改寫|陳述)\\s*[:：]\\s*")

def clean_rewrite(claim, output):
    """回傳（通過檢查的改寫或 None, 原因）。"""
    lines = [line for line in output.strip().splitlines() if line.strip()]
    text = REWRITE_PREFIX.sub("", lines[0].strip()).strip(" \\"'「」『』“”") if lines else ""
    text = to_traditional(text)
    if not text:
        return None, "空白"
    if text == claim:
        return None, "與原句相同"
    if not LLM_REFUTES["min_length_ratio"] <= len(text) / max(len(claim), 1) <= LLM_REFUTES["max_length_ratio"]:
        return None, "長度不合"
    if len(NEGATION_CHARS.findall(text)) > len(NEGATION_CHARS.findall(claim)):
        return None, "多出否定詞"
    return text, "通過"

def llm_implicit_refutes(items):
    """items：(訓練資料索引, 標準證據組)。回傳 {索引: 改寫後的 claim}，只含通過檢查的結果；LLM 輸出存檔重用。"""
    claims = [train_df.at[i, "claim"] for i, _ in items]
    evidences = [build_context(sorted({(x[2], x[3]) for x in group}))[:LLM_REFUTES["max_evidence_chars"]] for _, group in items]
    path = OUTPUT_DIR / "data" / f"llm_refutes_{fingerprint('llm_refutes_v1', LLM_REFUTES, LLM_PROMPT, claims, evidences)}.jsonl"
    if path.exists():
        outputs = [json.loads(line)["output"] for line in path.open(encoding="utf-8")]
        print("讀取已存的 LLM 改寫：", path)
    else:
        from transformers import AutoModelForCausalLM
        print("載入 LLM（第一次執行會從 Hugging Face 下載）：", LLM_REFUTES["model"])
        llm_tokenizer = AutoTokenizer.from_pretrained(LLM_REFUTES["model"])
        llm_tokenizer.padding_side = "left"
        llm = AutoModelForCausalLM.from_pretrained(LLM_REFUTES["model"], dtype=torch.bfloat16).to(device).eval()
        prompts = [llm_tokenizer.apply_chat_template([{"role": "user", "content": LLM_PROMPT.format(evidence=e, claim=c)}],
                                                     tokenize=False, add_generation_prompt=True)
                   for c, e in zip(claims, evidences)]
        order = sorted(range(len(prompts)), key=lambda k: len(prompts[k]))   # 長度相近的放同一批，減少 padding
        outputs = [None] * len(prompts)
        batch = LLM_REFUTES["batch_size"]
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            enc = llm_tokenizer([prompts[k] for k in idx], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                generated = llm.generate(**enc, max_new_tokens=LLM_REFUTES["max_new_tokens"], do_sample=False,
                                         pad_token_id=llm_tokenizer.pad_token_id)
            for k, text in zip(idx, llm_tokenizer.batch_decode(generated[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                outputs[k] = text
            if (b // batch) % 25 == 0:
                print(f"LLM 改寫 {b + len(idx)}/{len(prompts)}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            for (i, _), claim, output in zip(items, claims, outputs):
                file.write(json.dumps({"index": int(i), "claim": claim, "output": output}, ensure_ascii=False) + "\\n")
        print("已儲存 LLM 改寫：", path)
        del llm
        if device.type == "cuda":
            torch.cuda.empty_cache()
    accepted, reasons = {}, collections.Counter()
    for (i, _), claim, output in zip(items, claims, outputs):
        new_claim, reason = clean_rewrite(claim, output)
        reasons[reason] += 1
        if new_claim is not None:
            accepted[i] = new_claim

    for i, new_claim in list(accepted.items())[:10]:
        print(f"  {train_df.at[i, 'claim']} → {new_claim}")
    print("LLM 改寫檢查：", dict(reasons))
    return accepted'''))

rc = s(34)
rc = R(rc, '# Modified with help from Claude (Anthropic): submission-6 recipe on the sub-15 ranking; deterministic gold order (stable caches).',
       '# Modified with help from Claude (Anthropic): submission-6 recipe on the sub-15 ranking; refutes filled first with LLM-written implicit contradictions (4.1).')
rc = R(rc, '''    # refutes：依序嘗試改數字、反義詞、否定。
    need = target - counts[label_to_id["REFUTES"]]
    shuffled = rng.sample(supports_sources, len(supports_sources))
''', '''    # refutes：先用 LLM 改寫的隱含矛盾（4.1 節），不足時再依序嘗試改數字、反義詞、否定。
    need = target - counts[label_to_id["REFUTES"]]
    shuffled = rng.sample(supports_sources, len(supports_sources))   # 與 submission 15 相同的亂數順序
    llm_claims = llm_implicit_refutes(shuffled[:LLM_REFUTES["candidates"]])
    unused = []
    for i, group in shuffled:
        if augmentation_counts["refutes：LLM 隱含矛盾"] >= need or i not in llm_claims:
            unused.append((i, group))
            continue
        add_example(llm_claims[i], gold_first_evidence(group, train_ranked[i]), "refutes")
        augmentation_counts["refutes：LLM 隱含矛盾"] += 1
    shuffled = unused   # 每個 supports claim 最多產生一筆 refutes
''')
cells.append(code(rc))

tm = s(35)
tm = R(tm, '只有訓練 seed 改為 `CLS_SEED`（2027）', '只有訓練資料的 refutes 增強（4.1 節）與訓練 seed（`CLS_SEED`＝2028）不同')
tm = R(tm, 'cls_probs_sub18*_<模型>', 'cls_probs_sub19_<模型>')
tm = R(tm, 'cls_model_sub18*_<模型>', 'cls_model_sub19_<模型>')
cells.append(md(tm))

tr = s(36)
tr = R(tr, '# Modified with help from Claude (Anthropic): submission-15 training loop, seed CLS_SEED, sub18 file names.',
       '# Modified with help from Claude (Anthropic): submission-15 training loop, seed CLS_SEED, sub19 file names (no NLI warm-up).')
tr = R(tr, '''NLI_WARMUP_MEMBERS = set()   # submission 18b 才做 OCNLI warm-up
nli_warmup = None
''', '')
tr = R(tr, '''    warm = model_name in NLI_WARMUP_MEMBERS
    prefix = "sub18b" if warm else "sub18"     # 沒有 warm-up 的模型與 submission 18 共用 fingerprint 與檔案
    train_fp = fingerprint("sub18", ''', '''    prefix = "sub19"
    train_fp = fingerprint("sub19", ''')
tr = R(tr, ', *([NLI_WARMUP, OCNLI_URLS] if warm else []))', ')')
tr = R(tr, '''            if warm:
                member = nli_warmup(model_name, member_tokenizer)
            elif model_name in NLI_HEAD_ORDER:''', '''            if model_name in NLI_HEAD_ORDER:''')
cells.append(code(tr))

cells.append(md("""### Ensemble Prediction：十二個模型

三組各四個模型，平均十二個機率，直接選機率最大的類別；全部成員固定採用，不依 dev 挑選，也不加類別偏移量。

| 組別 | 權重 | 訓練 |
|---|---|---|
| A | submission 15 上傳版本 | submission 15 的流程，seed 2026 |
| B | submission 16 執行時重新訓練（`cls_model_sub15r_*`） | 同上 |
| G | 本次 | refutes 增強改用 LLM 隱含矛盾（4.1 節），seed 2028 |

A、B 的 dev／test 機率由已存的機率重建（submission 15 證據上的機率，第二跳改變證據的 claim 換成 16b／17b 重新推論的結果），
並檢查 A 能重現 `submission-16b.csv`、A＋B 能重現 `submission-17b.csv` 的全部標籤。
第 5 節另外讀取 submission 18（C）與 submission 18b（N）已存的機率作為參考，它們不進入提交的平均；程式也檢查 A＋B＋C、A＋B＋N 能重現 `submission-18.csv`、`submission-18b.csv`。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
import glob
changed_idx = {"dev": [i for i, x in enumerate(changed_dev) if x], "test": [i for i, x in enumerate(changed_test) if x]}
def reconstructed(classifiers, update_prefix):
    """submission 15 證據上的機率，證據被第二跳改變的 claim 換成重新推論的結果（submission 16b／17b 的快取）。"""
    out = {}
    for model_name, (_, probs_file) in classifiers.items():
        probs = torch.load(PROBS_DIR / probs_file, map_location="cpu", weights_only=True)
        files = glob.glob(str(PROBS_DIR / f"cls_probs_{update_prefix}_{model_name.split('/')[-1]}_*.pt"))
        assert len(files) == 1, files
        updates = torch.load(files[0], map_location="cpu", weights_only=True)
        out[model_name] = {}
        for split in ("dev", "test"):
            out[model_name][split] = probs[split].clone()
            out[model_name][split][changed_idx[split]] = updates[split]
    return out

def cached_group(probs_files):
    """讀取已在 submission 16b 證據上推論的 dev／test 機率（submission 18／18b）；檔案不存在的模型略過。"""
    return {m: torch.load(PROBS_DIR / f, map_location="cpu", weights_only=True)
            for m, f in probs_files.items() if (PROBS_DIR / f).is_file()}

NEW_GROUP = "G"
group_probs = {"A": reconstructed(SUB15_CLASSIFIERS, "sub16b"), "B": reconstructed(RETRAINED_CLASSIFIERS, "sub17b"),
               "N": cached_group(SUB18B_CLASSIFIERS), "C": cached_group(SUB18_CLASSIFIERS),
               NEW_GROUP: {m: {"dev": dev_probabilities[m], "test": test_probabilities[m]} for m, _ in ENSEMBLE}}
def group_mean(groups, split, members=None):
    members = members or [m for m, _ in ENSEMBLE]
    return torch.stack([group_probs[g][m][split] for g in groups for m in members]).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]
sub16b_csv, sub17b_csv = pd.read_csv(SUB16B_SUBMISSION), pd.read_csv(SUB17B_SUBMISSION)
assert to_labels(group_mean("A", "test")) == sub16b_csv["predicted_label"].tolist(), "第一組無法重現 submission-16b.csv"
assert to_labels(group_mean("AB", "test")) == sub17b_csv["predicted_label"].tolist(), "第一、二組無法重現 submission-17b.csv"
assert len(group_probs["N"]) == 4 and to_labels(group_mean("ABN", "test")) == pd.read_csv(SUB18B_SUBMISSION)["predicted_label"].tolist(), \\
    "A＋B＋N 無法重現 submission-18b.csv"
assert len(group_probs["C"]) == 4 and to_labels(group_mean("ABC", "test")) == pd.read_csv(SUB18_SUBMISSION)["predicted_label"].tolist(), \\
    "A＋B＋C 無法重現 submission-18.csv"
print("A、A＋B、A＋B＋C、A＋B＋N 分別重現 submission-16b／17b／18／18b.csv 的全部 6,000 個標籤。")

dev_probs, test_probs = group_mean("AB" + NEW_GROUP, "dev"), group_mean("AB" + NEW_GROUP, "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
print("前 5 筆測試預測：", test_predictions[:5])'''))
cells.append(md(s(39)))
cells.append(code(s(40)))

# ------------------------------------------------------------ 5
cells.append(md("""## 5. Validation：與 submission 17b 比較

所有組合使用完全相同的 dev／test 證據，差異只來自分類器：

- **submission 17b（對照）**：A＋B 八個模型，目前上傳的版本（2277／3000）。
- **submission 19（本次）**：A＋B＋G 十二個模型。**只有這一個組合用於提交規則**，其餘僅供參考。
- **submission 18、18b（參考）**：A＋B＋C（2277，只換 seed）與 A＋B＋N（2283，OCNLI warm-up），同樣是十二個模型。G 要比它們好，才表示改訓練資料有用。
- **G 單獨（參考）**：與 C（2268）、N（2271）、A（2267）、B（2265）比較單一組的水準。
- **目標錯誤**：gold refutes 判成 NEI、gold NEI 判成 refutes 的題數（後者用來檢查 G 是否只是更常回答 refutes）。

提交規則（事先固定）：submission 19 的 strict 題數 ≥ `UPLOAD_MIN_STRICT`（2292）才上傳。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
evidence_found = torch.tensor([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])
multi = torch.tensor(multi_page)
MAIN = "submission 19（本次，A＋B＋G）"
arms = {"submission 17b（對照，A＋B）": "AB", MAIN: "ABG", "submission 18（參考，A＋B＋C）": "ABC",
        "submission 18b（參考，A＋B＋N）": "ABN", "G 單獨（參考）": "G", "C 單獨（參考，18）": "C", "N 單獨（參考，18b）": "N", "submission 16b（參考，A）": "A", "B 單獨（參考）": "B"}
def summary(dev_p):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & evidence_found
    return hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()),
                 "cfever": hit.float().mean().item(), "multi_page_strict": int(hit[multi].sum()),
                 "refutes_as_nei": int(((gold_ids == 1) & (pred == 2)).sum()),
                 "nei_as_refutes": int(((gold_ids == 2) & (pred == 1)).sum()),
                 "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)}}
print("單一模型 dev Accuracy（A／B／C／N／G）：")
metrics = {"members_dev_accuracy": {}}
for m, _ in ENSEMBLE:
    accs = [label_accuracy(group_probs[g][m]["dev"], dev_df) for g in "ABCNG"]
    metrics["members_dev_accuracy"][m] = dict(zip("ABCNG", accs))
    print(f"  {m:46s} " + " / ".join(f"{a:.4f}" for a in accs))
hits = {}
for name, groups in arms.items():
    hits[name], metrics[name] = summary(group_mean(groups, "dev"))
    r, x = metrics[name]["recall_by_class"], metrics[name]
    print(f"{name}: Accuracy {x['accuracy']:.4f}  CFEVER {x['cfever']:.4f} ({x['strict_hits']}/3000)  "
          f"多頁 strict {x['multi_page_strict']}/{int(multi.sum())}  recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}  "
          f"refutes→NEI {x['refutes_as_nei']}  NEI→refutes {x['nei_as_refutes']}")
assert metrics["submission 17b（對照，A＋B）"]["strict_hits"] == 2277, "對照組應為 submission 17b 的 2277 題"
base, new = hits["submission 17b（對照，A＋B）"], hits[MAIN]
metrics["strict_fixed_vs_sub17b"], metrics["strict_broken_vs_sub17b"] = int((new & ~base).sum()), int((base & ~new).sum())
print("相對 submission 17b：strict 修正", metrics["strict_fixed_vs_sub17b"], "題、變錯", metrics["strict_broken_vs_sub17b"], "題")
upload = metrics[MAIN]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["upload"] = bool(upload)
print(f"提交規則（strict ≥ {UPLOAD_MIN_STRICT}）：", "上傳 submission-19.csv" if upload else "不上傳，保留 submission 17b")
confusion = pd.crosstab(pd.Series([labels[i] for i in gold_ids.tolist()], name="標準"),
                        pd.Series(dev_predictions, name="預測")).reindex(index=labels, columns=labels, fill_value=0)
print(confusion)
metrics["confusion_gold_rows"] = {g: confusion.loc[g].to_dict() for g in labels}
_ = (OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")'''))
cells.append(md(s(43)))
cells.append(code(s(44)))

# ------------------------------------------------------------ 6
cells.append(md("""## 6. 產生 submission.csv

提交檔需要 `id`、`predicted_label`、`predicted_evidence` 三欄。證據使用 `json.dumps()` 轉成合法 JSON 字串，NEI 的證據填 `[]`。
保持測試資料的 ID 與順序，輸出 `submission-19.csv`（十二個模型：A＋B＋G），並列出與 submission 17b 不同的標籤數（證據與 submission 16b／17b 相同）。"""))
cells.append(code(s(46)))

# ------------------------------------------------------------ report
cells.append(md(f"""# Report — Submission 19

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

Your private leaderboard score: **待公布後填入**

本報告對應 `NLP_HW3_NTHU_115065538_submission19.ipynb` 與 `bert_student_output/submission-19.csv`。執行完成後，依第 4～5 節的輸出填入標示「待填」的數字。

**評估範圍：** dev 共 3,000 題，supports、refutes、NOT ENOUGH INFO 各 1,000 題。Document／Evidence Recall 只計算 2,000 題可驗證 claim；
strict CFEVER 對 supports／refutes 同時要求標籤正確與前 5 句包含一組完整證據，NEI 只要求標籤正確。

---

## 1. Describe your method for retrieving Wikipedia documents and report Recall@N

**方法：標題比對（30 頁）與 fine-tuned BGE-M3（20 頁）混合檢索，再以句子分數重排頁面；超連結第二跳補上第二個頁面。**（與 submission 16b／17b 相同）

| 方法 | Recall@1 | Recall@5 | Recall@10 | 其他範圍 |
|---|---:|---:|---:|---:|
| 標題比對 | 0.4875 | 0.8160 | 0.8540 | @30：0.8635 |
| Dense（fine-tuned） | 0.7870 | 0.9025 | 0.9185 | @20：0.9325 |
| 混合候選全部頁面 | — | — | — | 0.9500 |
| 句子分數重排＋超連結第二跳 | 0.8585 | 0.9535 | 0.9575 | — |

## 2. Describe your method for retrieving evidence and report Recall@N

**方法：字元 bigram 預篩 100 句，兩個 cross-encoder（RoBERTa-large、Erlangshen-DeBERTa-v2-710M）打分並平均；再以超連結第二跳取代第 5 句。**（與 submission 16b／17b 相同）

| 證據 | Recall@1 | Recall@5 | Recall@10 | 多頁 claim R@5 |
|---|---:|---:|---:|---:|
| 平均 re-ranker | 0.5015 | 0.8955 | 0.9215 | 0.406 |
| **＋超連結第二跳** | 0.5015 | 0.9030 | 0.9325 | 0.488 |

## 3. Describe your classification method and report Accuracy

**方法：十二個模型平均機率的 ensemble。** 新的一組（G）以 submission 15 的流程 fine-tune（seed 2028），但訓練資料中合成的 refutes 改由
`{LLM_NAME}` 根據 supports claim 與標準證據寫出隱含矛盾的 claim（待填 筆；規則改寫補足 待填 筆）。LLM 只產生訓練資料，不參與預測。
其餘訓練資料沿用 submission 6／15 的流程（標準證據優先、移除證據產生 NEI，三類各 11,085 筆，共 33,255 筆）。

| 分類器 | A（seed 2026） | B（seed 2026，重訓） | G（本次，LLM refutes） |
|---|---:|---:|---:|
| RoBERTa-large | 0.7567 | 0.7643 | 待填 |
| MacBERT-large | 0.7647 | 0.7613 | 待填 |
| Erlangshen-NLI | 0.7713 | 0.7713 | 待填 |
| Erlangshen-DeBERTa-710M | 0.7780 | 0.7873 | 待填 |
| **四模型平均** | 0.7850 | 0.7850 | **待填** |

LLM 改寫的範例與檢查結果：待填（第 4 節輸出）。

## 4. Additional analysis

| dev | 17b（A＋B） | **19（A＋B＋G）** | 18（A＋B＋C，參考） | 18b（A＋B＋N，參考） | G 單獨 |
|---|---:|---:|---:|---:|---:|
| Classification Accuracy | 0.7873 | 待填 | 0.7870 | 0.7883 | 待填 |
| Strict CFEVER | 0.7590（2277） | 待填 | 0.7590（2277） | 0.7610（2283） | 待填 |
| refutes → NEI／NEI → refutes | 待填 | 待填 | 待填 | 待填 | 待填 |
| recall S/R/N | 0.836/0.721/0.805 | 待填 | 0.834/0.723/0.804 | 0.832/0.728/0.805 | 待填 |
| strict 修正／變錯（相對 17b） | — | 待填 | 22／22 | 28／22 | — |

- 單一組（四模型）strict：A 2267、B 2265、C 2268、N 2271、G 待填。
- 混淆矩陣：待填（第 5 節輸出）。
- 提交規則（strict ≥ 2292）：待填。

## 5. Generative AI Usage Statement

本 notebook 使用 Claude（Anthropic，透過 Claude Code）協助撰寫與修改程式及說明，修改過的程式格開頭皆有註明。
另外以開源 LLM `{LLM_NAME}` 產生一部分**訓練資料**（隱含矛盾的 refutes claim，見 4.1 節）；dev／test 的所有預測都來自參數少於 1B 的 encoder，LLM 不參與預測。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024. [官方專案](https://github.com/IKMLab/CFEVER)
- [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)
- [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)
- [hfl/chinese-macbert-large](https://huggingface.co/hfl/chinese-macbert-large)
- [IDEA-CCNL/Erlangshen-Roberta-330M-NLI](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-NLI)
- [IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese](https://huggingface.co/IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese)
- Qwen Team, *Qwen2.5 Technical Report*, arXiv:2412.15115, 2024. [{LLM_NAME}](https://huggingface.co/{LLM_NAME})（只用於產生訓練資料）
- [OpenCC](https://github.com/BYVoid/OpenCC)"""))

nb = nbf.v4.new_notebook(cells=cells, metadata=copy.deepcopy(SRC['metadata']))
out = ROOT / 'NLP_HW3_NTHU_115065538_submission19.ipynb'
assert not out.exists(), out
for cc in nb.cells:
    if cc.cell_type == 'code':
        compile(cc.source, 'cell', 'exec')
nbf.write(nb, out)
print('wrote', out, len(nb.cells), 'cells; all code compiles')
