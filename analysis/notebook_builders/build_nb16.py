"""Generate NLP_HW3_NTHU_115065538_submission16.ipynb (sub-4 layout): sub 15 + microsoft/mdeberta-v3-base classifier."""
import json, nbformat as nbf
from pathlib import Path
ROOT = Path('/workspace/S115065538/nthu-nlp-hw3-cfever')
s12 = json.loads((ROOT / 'past_notebooks/submission10-12/NLP_HW3_NTHU_115065538_submission12.ipynb').read_text())
s14 = json.loads((ROOT / 'NLP_HW3_NTHU_115065538_submission14.ipynb').read_text())
s6 = json.loads((ROOT / 'past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission6.ipynb').read_text())
s4 = json.loads((ROOT / 'past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission4.ipynb').read_text())
def c12(i): return ''.join(s12['cells'][i]['source'])
def c14(i): return ''.join(s14['cells'][i]['source'])
def c6(i): return ''.join(s6['cells'][i]['source'])
def c4(i): return ''.join(s4['cells'][i]['source'])
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

# ---------------------------------------------------------------- title
cells.append(md("""# CFEVER：三階段事實查核作業

本作業的三個階段：

1. **Document Retrieval**：混合檢索。標題比對取前 30 頁，加上 fine-tune 過的 `BAAI/bge-m3` dense retriever 取前 20 頁，兩份清單合併（與 submission 6 相同，直接讀取已存的模型與頁面向量）。
2. **Evidence Retrieval**：字元 bigram 快速篩選 100 句後，用兩個 cross-encoder re-ranker 打分並**平均**（與 submission 14 相同）：
   submission 6 的 `chinese-roberta-wwm-ext-large`，以及 submission 14 的 `Erlangshen-DeBERTa-v2-710M-Chinese`（輸入轉為簡體）。
   兩者的分數各自以 dev 的平均數／標準差標準化後相加，取前 5 句。
3. **Classification**：五個模型的 ensemble（RoBERTa-large、MacBERT-large、Erlangshen-NLI、Erlangshen-DeBERTa-710M、**mDeBERTa-v3-base**），平均機率，不加類別偏移量。

**本次唯一的改變（相對 submission 15）：加入第五個分類器 `microsoft/mdeberta-v3-base`。**
submission 15 用 submission 14 的平均 re-ranker 重新產生訓練 context，並重新訓練四個分類器；本次沿用完全相同的訓練資料、證據與四個分類器，
只多訓練一個 mDeBERTa-v3-base，五個模型等權平均。

為什麼選 mDeBERTa-v3-base：

- 架構與訓練方式和現有成員都不同（DeBERTa-v3：disentangled attention＋ELECTRA 式 replaced token detection；CC100 多語資料），錯誤較不重疊，對 ensemble 較有幫助。
- 多語 SentencePiece 詞表（25 萬）本身就涵蓋繁體字，不需要轉簡體。
- 但它不會把全形標點正規化：CFEVER 文字中的「：，（）；」全部變成 `[UNK]`（6.6%）。輸入先做 Unicode **NFKC** 正規化（全形→半形）後降到 **0.1%**（RoBERTa-large 為 0.42%）。

dev/test 的證據與 submission 14／15 完全相同（程式會檢查），因此相對 submission 15 的差異只來自新增的成員。

請由上而下執行（需要 `opencc` 與 `protobuf`：`pip install protobuf`，mDeBERTa 的 tokenizer 需要它；使用 **nlp-hw3** kernel）。所有模型皆為參數少於 1B 的 encoder，不使用 LLM。
若 submission 15 已執行完畢，訓練集排序與四個分類器都會讀取它存下的結果（fingerprint 相同），只需訓練 mDeBERTa（約 1 小時）；否則全部重跑約 7～8 小時。
本 notebook 在 Claude（Anthropic 的生成式 AI）協助下完成，修改過的程式格開頭皆有註明。

此檔為 **submission16** 版本。"""))

# ---------------------------------------------------------------- 1. setup
cells.append(md(c4(1)))
cells.append(code(c14(2)))
params = c12(3)
params = params[:params.index('# Submission 12 is inference-only')]
params = params.replace('EXPERIMENT_TAG = "submission-12-qualified-titles"', 'EXPERIMENT_TAG = "submission-16"')
params = params.replace('NLI_HEAD_ORDER = {}', '# 沿用 NLI 分類層：supports／refutes／NEI 依序取自 ENTAILMENT(2)／CONTRADICTION(0)／NEUTRAL(1)。\n'
                        'NLI_HEAD_ORDER = {"IDEA-CCNL/Erlangshen-Roberta-330M-NLI": [2, 0, 1]}')
params = params.replace('# Frozen sub-6 three-model ensemble; no optional members or class offsets.',
                        '# 四個成員固定全部採用（不依 dev 選擇成員），不加類別偏移量。')
params = params.replace('''ENSEMBLE = [
    ("hfl/chinese-roberta-wwm-ext-large", 2e-5),
    ("hfl/chinese-macbert-large", 2e-5),
    ("IDEA-CCNL/Erlangshen-Roberta-330M-NLI", 2e-5),
]''', '''DEBERTA_NAME = "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese"
MDEBERTA_NAME = "microsoft/mdeberta-v3-base"
ENSEMBLE = [
    ("hfl/chinese-roberta-wwm-ext-large", 2e-5),
    ("hfl/chinese-macbert-large", 2e-5),
    ("IDEA-CCNL/Erlangshen-Roberta-330M-NLI", 2e-5),
    (DEBERTA_NAME, 1e-5),   # 大型 DeBERTa 在 2e-5 容易發散，沿用 submission 13 的 1e-5
    (MDEBERTA_NAME, 2e-5),  # 新成員（submission 16）
]''')
assert 'NLI_HEAD_ORDER = {"IDEA' in params and 'MDEBERTA_NAME, 2e-5' in params and 'submission-16' in params
params = '# Modified with help from Claude (Anthropic): submission 16 parameters (sub-15 ensemble + mDeBERTa-v3-base).\n' + params
params += '''# Written with help from Claude (Anthropic), a generative AI assistant.
# Submission 16：檢索、re-ranker、訓練資料與四個分類器沿用 submission 15；新增 mDeBERTa-v3-base。
import opencc, unicodedata
try:
    import google.protobuf  # noqa: F401  mDeBERTa 的 SentencePiece tokenizer 轉換需要
except ImportError as error:
    raise ImportError("請先執行 pip install protobuf（mDeBERTa-v3 的 tokenizer 需要），再重新啟動 kernel。") from error
PINNED_DENSE_DIR = OUTPUT_DIR / "dense_finetuned"
PINNED_EMBEDDINGS = OUTPUT_DIR / "page_embeddings_bge_m3_finetuned.pt"
PINNED_RERANK_DIR = OUTPUT_DIR / "rerank_round1_chinese-roberta-wwm-ext-large_a57270abb0a7"           # submission 6
DEBERTA_RERANK_DIR = OUTPUT_DIR / "rerank_round1_Erlangshen-DeBERTa-v2-710M-Chinese-t2s_23dd55c67189"  # submission 14
SUB14_EVIDENCE = OUTPUT_DIR / "past_submissions/submission-14/submission-14-evidence.json"
SUB14_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-14/submission-14.csv"
RERANK_ARM = "average"     # submission 14 依事先定好的規則（dev R@5 至少 +0.005）選出，此處固定
T2S = {DEBERTA_NAME}       # 這些模型的輸入先轉為簡體（DeBERTa 詞表以簡體為主）
NFKC = {MDEBERTA_NAME}     # 這些模型的輸入先做 NFKC（全形標點→半形；mDeBERTa 不認得全形標點）
NEW_MEMBERS = {MDEBERTA_NAME}   # 只有新成員的檔名用 sub16；其他成員與 submission 15 共用權重與機率
to_simplified = opencc.OpenCC("t2s").convert
SUB15_SUBMISSION = OUTPUT_DIR / "submission-15.csv"   # 若已移到 past_submissions/ 也會自動尋找
for checkpoint_dir in [PINNED_DENSE_DIR, PINNED_RERANK_DIR, DEBERTA_RERANK_DIR]:
    if not (checkpoint_dir / "config.json").is_file() or not list(checkpoint_dir.glob("*.safetensors")):
        raise FileNotFoundError(f"Required checkpoint missing: {checkpoint_dir}")
for path in [PINNED_EMBEDDINGS, SUB14_EVIDENCE, SUB14_SUBMISSION]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}")
assert CANDIDATE_PAGES == 30 and DENSE_PAGES == 20 and SENT_PRESELECT == 100 and EVIDENCE_TOP_K == 5
assert RERANK_MAX_LENGTH == 128 and MAX_LENGTH == 512 and EPOCHS == 2 and BATCH_SIZE == 4 and GRAD_ACCUM == 4
assert BALANCE_CLASSES and not USE_RERANK_ROUND2 and not USE_CLASS_OFFSETS and len(ENSEMBLE) == 5
'''
cells.append(code(params))

cells.append(md(c4(4).replace('`train_df` 是本次用來訓練 BERT 的抽樣資料。', '`train_df` 是本次用來訓練分類器的資料（全部 24,012 筆）。')))
data = c12(5)
data = data[:data.index('# Inference-only experiment')].rstrip() + '\n'
cells.append(code(data))

# ---------------------------------------------------------------- 2. document retrieval
cells.append(md(c4(6)))
cells.append(code(c14(7)))
cells.append(md(c4(8)))
cells.append(code(c14(8)))
cells.append(md(c4(10)))
cells.append(code(c14(9)))
cells.append(md(c4(12)))
cells.append(code(c14(10)))
cells.append(md("""### 2.5 Dense Retriever：用語意找頁面

約 13% 的可驗證 claim 不包含正確頁面的標題（別名、同義詞、改寫），標題比對無法找到。
使用 submission 4 起以 hard negative mining fine-tune 過的 `BAAI/bge-m3`（約 568M 參數的 embedding 模型，非 LLM），
把每個頁面的「標題：開頭兩句」與 claim 轉成向量，以 cosine similarity 取前 `DENSE_PAGES`（20）頁，與標題比對的結果合併。
本次直接讀取已存的 fine-tune 模型與 1.19M 頁的向量（`page_embeddings_bge_m3_finetuned.pt`），不重新訓練。
訓練集 claim 也需要候選頁面，因為分類器的訓練 context 來自 re-ranker 對訓練 claim 的排序。"""))
cells.append(code(c14(11)))
cells.append(code(c14(12)))
cells.append(md(c4(18)))
cells.append(code(c14(13)))

# ---------------------------------------------------------------- 3. evidence retrieval
cells.append(md("""## 3. Evidence Retrieval：從頁面挑選句子

第一階段回答「看哪些頁面」，第二階段回答「使用哪些句子」。
讀取候選頁面的所有句子，並保留 Wikipedia 的原始句子編號（跳過空白的第 1 句後，第 2 句仍然是第 2 句）。分兩步：

1. **快速篩選**：用 claim 與「標題＋句子」共有的字元 bigram 數量打分，保留前 `SENT_PRESELECT`（100）句。
2. **Re-ranker**：兩個 cross-encoder 為每個候選句打分，輸入 `[CLS] claim [SEP] 標題：句子 [SEP]`，分數為 `logit(證據) − logit(非證據)`。

本次 train／dev／test 三份資料都做篩選：訓練 claim 的排序結果用來組成分類器的訓練 context（第 4 節）。"""))
pre = c12(21)
assert 'train_candidates = [preselect_sentences' in pre
cells.append(code(pre))

cells.append(md("""### Re-ranker 的共用函式

`pair_logits` 批次推論文字配對；`rerank_scored` 為候選句打分並排序，可指定模型、tokenizer 與是否轉簡體；
`train_pair_model` 是 submission 6 的訓練函式（AdamW、10% warmup、梯度裁切、混合精度），第 4 節用來訓練分類器。"""))
cells.append(code(c14(17)))

cells.append(md("""### 3.1 兩個 re-ranker 打分（沿用 submission 14 的權重）

| re-ranker | 來源 | 輸入 |
|---|---|---|
| `chinese-roberta-wwm-ext-large`（`a57270abb0a7`） | submission 6 | 繁體原文 |
| `Erlangshen-DeBERTa-v2-710M-Chinese`（`23dd55c67189`） | submission 14 | OpenCC `t2s` 轉簡體 |

分數依「checkpoint＋輸入」的 fingerprint 快取：dev／test 會直接讀取 submission 14 存下的分數。
訓練集（24,012 筆、約 240 萬個配對）是新的，在 3.3 節打分，每 2,000 筆存一個分段檔，中斷後可從斷點繼續。
re-ranker 本身是用訓練 claim 訓練的，所以訓練集的排序會比 dev 更準；submission 6 的分類器訓練資料也有同樣的性質，這裡保持一致。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
def scored_cache(name, model_dir, split, claims, candidates, model, tok, simplified, prefix="sub14"):
    """用一個 re-ranker 打分；快取以 checkpoint 與完整輸入為 key（prefix="sub14" 時與 submission 14 共用 dev/test 快取）。"""
    key = fingerprint("sub14_rerank_scores_v1", str(Path(model_dir).resolve()), simplified, RERANK_MAX_LENGTH, claims, candidates)
    path = OUTPUT_DIR / f"rerank_scores_{prefix}_{name}_{split}_{key}.json"
    if path.exists():
        return [[tuple(x) for x in items] for items in json.loads(path.read_text())]
    scored = rerank_scored(claims, candidates, model=model, tok=tok, simplified=simplified)
    path.write_text(json.dumps(scored, ensure_ascii=False))
    return scored

def scored_train(name, model_dir, model, tok, simplified, chunk=2000):
    """訓練集分段打分，每段各自快取。"""
    claims = list(train_df["claim"])
    out = []
    for start in range(0, len(claims), chunk):
        out += scored_cache(name, model_dir, f"train{start:05d}", claims[start:start + chunk],
                            train_candidates[start:start + chunk], model, tok, simplified, prefix="sub15")
        print(f"{name}: train scored {len(out)}/{len(claims)}")
    return out

RERANKERS = [("roberta", PINNED_RERANK_DIR, False), ("deberta", DEBERTA_RERANK_DIR, True)]
def load_reranker(model_dir):
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True).to(device).eval()
    return model, tok

# 先打 dev／test（讀取 submission 14 的快取），下一格確認證據相同後才打訓練集。
scored = {}
for name, model_dir, simplified in RERANKERS:
    model, tok = load_reranker(model_dir)
    scored[name] = {
        "dev": scored_cache(name, model_dir, "dev", list(dev_df["claim"]), dev_candidates, model, tok, simplified),
        "test": scored_cache(name, model_dir, "test", list(test_df["claim"]), test_candidates, model, tok, simplified),
    }
    print(f"{name} re-ranker dev Evidence Recall@5: {evidence_recall(to_ranked(scored[name]['dev']), dev_df, 5):.4f}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()'''))

cells.append(md("""### 3.2 平均兩個 re-ranker 的分數

每個 re-ranker 的分數先用它在 **dev** 上的平均數／標準差標準化，再相加（與 submission 14 相同的常數，也套用到 train 與 test）。
接著組成證據與分類器 context，並檢查 dev／test 的前 5 句與 submission 14 存下的證據**逐筆相同**：
這保證本次 dev 分數的變化只來自分類器。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
def score_stats(items_list):
    values = np.array([s for items in items_list for s, _, _ in items])
    return float(values.mean()), float(values.std())
stats = {name: score_stats(scored[name]["dev"]) for name in ("roberta", "deberta")}

def averaged(roberta_items, deberta_items):
    """每個 (頁面, 句子) 的標準化分數相加；兩份清單包含相同的候選句。"""
    (mr, sr), (md_, sd) = stats["roberta"], stats["deberta"]
    other = {(p, s): (v - md_) / sd for v, p, s in deberta_items}
    merged = [((v - mr) / sr + other[(p, s)], p, s) for v, p, s in roberta_items]
    return sorted(merged, key=lambda x: -x[0])

dev_ranked, test_ranked = (
    to_ranked([averaged(a, b) for a, b in zip(scored["roberta"][split], scored["deberta"][split])])
    for split in ("dev", "test"))

def rank_pages(ranked, pages):
    return list(dict.fromkeys([page for page, _ in ranked] + list(pages)))

def build_context(evidence):
    """同一頁的句子放在一起、依原始句子順序排列，前面加上頁面標題（與 submission 6／14 相同）。"""
    parts = []
    for page in dict.fromkeys(page for page, _ in evidence):
        sentence_ids = sorted(sid for p, sid in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(page_sentences[page][sid] for sid in sentence_ids))
    return " ".join(parts)

dev_page_ranking = [rank_pages(r, p) for r, p in zip(dev_ranked, dev_documents)]
dev_evidence = [ranked[:EVIDENCE_TOP_K] for ranked in dev_ranked]
test_evidence = [ranked[:EVIDENCE_TOP_K] for ranked in test_ranked]
sub14_evidence = json.loads(SUB14_EVIDENCE.read_text(encoding="utf-8"))
assert sub14_evidence["dev_ids"] == list(dev_df["id"]) and sub14_evidence["test_ids"] == list(test_df["id"])
assert dev_evidence == sub14_evidence["dev_evidence"], "dev 證據與 submission 14 不同"
assert test_evidence == sub14_evidence["test_evidence"], "test 證據與 submission 14 不同"
print("dev／test 證據與 submission 14 逐筆相同。")
dev_contexts = [build_context(e) for e in dev_evidence]
test_contexts = [build_context(e) for e in test_evidence]'''))

cells.append(md("""### 3.3 訓練集的排序（新）

確認 dev／test 證據相同後，用兩個 re-ranker 為 24,012 筆訓練 claim 的候選句打分，以同樣的 dev 標準化常數平均。
這一步約 2 小時（DeBERTa 較慢），每 2,000 筆存一個分段檔。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
for name, model_dir, simplified in RERANKERS:
    model, tok = load_reranker(model_dir)
    scored[name]["train"] = scored_train(name, model_dir, model, tok, simplified)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
train_ranked = to_ranked([averaged(a, b) for a, b in zip(scored["roberta"]["train"], scored["deberta"]["train"])])
assert len(train_ranked) == len(train_df)
print("訓練集排序完成：", len(train_ranked))'''))

cells.append(md(c4(27).replace("- 另外列出快速篩選的涵蓋率，也就是 re-ranker 能達到的上限。",
    "- 另外列出快速篩選的涵蓋率（re-ranker 的上限），以及需要兩個以上頁面的 claim 的 Evidence Recall@5。")))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
for k in (1, 5, 10):
    print(f"Document Recall@{k}: {document_recall(dev_page_ranking, dev_df, k):.4f}   "
          f"Evidence Recall@{k}: {evidence_recall(dev_ranked, dev_df, k):.4f}")
document_recall_at5 = document_recall(dev_page_ranking, dev_df, 5)
evidence_recall_at5 = evidence_recall(dev_ranked, dev_df, 5)
print(f"快速篩選的涵蓋率（re-ranker 的上限）：{evidence_recall(dev_candidates, dev_df, SENT_PRESELECT):.4f}")
multi_page = [row.label.upper() != "NOT ENOUGH INFO" and bool(row.evidence)
              and all(len({x[2] for x in g}) > 1 for g in row.evidence) for row in dev_df.itertuples()]
multi_df = dev_df[multi_page].reset_index(drop=True)
print(f"多頁 claim（{len(multi_df)} 題）Evidence Recall@5：",
      round(evidence_recall([r for r, m in zip(dev_ranked, multi_page) if m], multi_df, 5), 4))'''))

# ---------------------------------------------------------------- 4. classification
cls_md = c6(29)
cls_md = cls_md.replace("## 4. Classification：兩個模型的 Ensemble", "## 4. Classification：四個模型的 Ensemble（以新 re-ranker 的 context 重新訓練）")
cls_md = cls_md.replace("訓練資料的 context 與測試時一樣，都來自 re-ranker 的前 5 句：",
    "訓練資料的 context 與測試時一樣，都來自 re-ranker 的前 5 句。**本次的 re-ranker 改為第 3.2 節的平均 re-ranker**，"
    "與 dev／test 使用的完全相同（submission 6／14 的分類器用的是 submission 6 的 RoBERTa re-ranker）：")
assert "平均 re-ranker" in cls_md
cells.append(md(cls_md))
recipe = c6(30)
assert 'ranked = train_ranked[i]' in recipe and 'build_context(evidence)' in recipe
cells.append(code(recipe))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
# 與 submission 6／14 分類器的訓練資料比較：claim 與標籤應相同，只有 context 因 re-ranker 不同而改變。
sub6_examples_path = OUTPUT_DIR / "llm_finetuned_sub6/training-examples.json"
if sub6_examples_path.exists():
    sub6_examples = json.loads(sub6_examples_path.read_text(encoding="utf-8"))
    same_claims = len(sub6_examples) == len(cls_claims) and all(
        e["claim"] == c and e["target"] == t for e, c, t in zip(sub6_examples, cls_claims, cls_targets))
    print("claim／標籤與 submission 6 訓練資料相同：", same_claims)
    if same_claims:
        changed = [labels[t] for e, x, t in zip(sub6_examples, cls_contexts, cls_targets) if e["context"] != x]
        print(f"context 改變的訓練資料：{len(changed)}/{len(cls_contexts)}", dict(collections.Counter(changed)))
else:
    print("找不到 submission 6 的訓練資料快取，略過比較。")'''))

cells.append(md("""### 訓練 Ensemble 的五個模型

依序 fine-tune `ENSEMBLE` 中的模型，訓練設定與 submission 6／13 相同（2 epochs、batch 4 × gradient accumulation 4、max length 512、10% warmup、weight decay 0.01、seed 2026）：

| 模型 | 參數量 | learning rate | 特色 |
|---|---|---|---|
| `hfl/chinese-roberta-wwm-ext-large` | 約 325M | 2e-5 | 中文全詞遮罩預訓練 |
| `hfl/chinese-macbert-large` | 約 325M | 2e-5 | 以相似詞取代遮罩，減少預訓練與 fine-tune 的落差 |
| `IDEA-CCNL/Erlangshen-Roberta-330M-NLI` | 約 326M | 2e-5 | 已在中文 NLI 上 fine-tune；沿用 NLI 分類層（`NLI_HEAD_ORDER`），輸入為 `[CLS] context [SEP] claim [SEP]`（`EVIDENCE_FIRST`） |
| `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese` | 約 710M | 1e-5 | DeBERTa-v2；詞表以簡體為主，claim 與 context 先以 OpenCC `t2s` 轉簡體（`[UNK]` 由 20.6% 降到 0.2%） |
| `microsoft/mdeberta-v3-base`（**新**） | 約 278M（其中 embedding 約 190M） | 2e-5 | 多語 DeBERTa-v3（RTD 預訓練、CC100）；輸入先做 NFKC，`[UNK]` 由 6.6% 降到 0.1%；使用 bf16 混合精度（mDeBERTa 在 fp16 下容易溢位） |

所有模型都以 **float32** 載入：DeBERTa 的 checkpoint 存成 float16，直接用 AdamW 訓練會因 epsilon underflow 在第一次更新就產生 NaN。
每個模型訓練完立即預測 dev 與 test，把機率存到 `OUTPUT_DIR/cls_probs_sub15_<模型>_<fingerprint>.pt`，權重存到 `cls_model_sub15_<模型>_<fingerprint>/`（新成員用 `sub16`）；
前四個成員的 fingerprint 與 submission 15 相同，因此直接讀取 submission 15 的結果；
fingerprint 包含訓練資料、超參數與 dev/test context，重跑時只重用完全相同設定的結果。分類層是新初始化的，載入時看到 MISSING／UNEXPECTED 的提示是正常的。"""))
cells.append(code('''# Modified with help from Claude (Anthropic): submission-6 training loop; t2s / NFKC inputs; sub-15 members reused by fingerprint.
# Written with help from Claude (Anthropic), a generative AI assistant.
def label_accuracy(probabilities, data):
    predicted = probabilities.argmax(dim=1).tolist()
    return sum(labels[p].upper() == g.upper() for p, g in zip(predicted, data["label"])) / len(data)

def member_inputs(model_name, claims, contexts):
    """依模型決定輸入：T2S 中的模型先轉簡體；NFKC 中的模型先做 NFKC；EVIDENCE_FIRST 中的模型用 (context, claim)。"""
    claims, contexts = list(claims), list(contexts)
    if model_name in NFKC:
        claims, contexts = [unicodedata.normalize("NFKC", x) for x in claims], [unicodedata.normalize("NFKC", x) for x in contexts]
    if model_name in T2S:
        claims, contexts = [to_simplified(x) for x in claims], [to_simplified(x) for x in contexts]
    return (contexts, claims) if model_name in EVIDENCE_FIRST else (claims, contexts)

def load_with_nli_head(model_name):
    """載入已有 NLI 分類層的模型，把分類層的列重新排成 supports／refutes／NEI 的順序。"""
    model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float32)
    order = torch.tensor(NLI_HEAD_ORDER[model_name])
    print("沿用 NLI 分類層：", [model.config.id2label[int(i)] for i in order], "→", labels)
    with torch.no_grad():
        model.classifier.weight.copy_(model.classifier.weight[order].clone())
        model.classifier.bias.copy_(model.classifier.bias[order].clone())
    model.config.id2label = dict(enumerate(labels))
    model.config.label2id = {label: index for index, label in enumerate(labels)}
    return model

inference_fingerprint = fingerprint(list(dev_df["claim"]), dev_contexts, list(test_df["claim"]), test_contexts)
dev_probabilities, test_probabilities, member_accuracy = {}, {}, {}
for model_name, learning_rate in ENSEMBLE:
    short_name = model_name.split("/")[-1]
    train_fp = fingerprint("sub15", model_name, learning_rate, EPOCHS, BATCH_SIZE, GRAD_ACCUM, MAX_LENGTH, SEED,
                           cls_claims, cls_contexts, cls_targets, NLI_HEAD_ORDER.get(model_name),
                           model_name in EVIDENCE_FIRST, model_name in T2S, *(["nfkc"] if model_name in NFKC else []))
    tag = "sub16" if model_name in NEW_MEMBERS else "sub15"   # 前四個成員與 submission 15 的 fingerprint、檔名相同
    model_dir = OUTPUT_DIR / f"cls_model_{tag}_{short_name}_{train_fp}"
    cache_path = OUTPUT_DIR / f"cls_probs_{tag}_{short_name}_{fingerprint(str(model_dir), inference_fingerprint)}.pt"
    if REUSE_CACHED_PROBS and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        print("讀取 fingerprint 相同的預測機率：", cache_path)
    else:
        if (model_dir / "config.json").exists():
            print("讀取已存的分類器權重，只重新推論：", model_dir)
            member_tokenizer = AutoTokenizer.from_pretrained(model_dir)
            member = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32).to(device)
        else:
            print("========== 訓練", model_name, "==========")
            torch.manual_seed(SEED)
            member_tokenizer = AutoTokenizer.from_pretrained(model_name)
            if model_name in NLI_HEAD_ORDER:
                member = load_with_nli_head(model_name).to(device)
            else:
                member = AutoModelForSequenceClassification.from_pretrained(
                    model_name, dtype=torch.float32, num_labels=3,
                    id2label=dict(enumerate(labels)),
                    label2id={label: index for index, label in enumerate(labels)},
                ).to(device)
            member = train_pair_model(member, member_tokenizer, *member_inputs(model_name, cls_claims, cls_contexts),
                                      cls_targets, MAX_LENGTH, BATCH_SIZE, EPOCHS, learning_rate, GRAD_ACCUM)
            if SAVE_CLASSIFIERS:
                member.save_pretrained(model_dir)
                member_tokenizer.save_pretrained(model_dir)
                print("已儲存分類器權重：", model_dir)
        cached = {split: pair_logits(member, member_tokenizer, *member_inputs(model_name, data["claim"], ctx),
                                     MAX_LENGTH, BATCH_SIZE * 8).softmax(dim=1)
                  for split, data, ctx in [("dev", dev_df, dev_contexts), ("test", test_df, test_contexts)]}
        torch.save(cached, cache_path)
        print("已儲存預測機率：", cache_path)
        del member
        if device.type == "cuda":
            torch.cuda.empty_cache()
    dev_probabilities[model_name] = cached["dev"]
    test_probabilities[model_name] = cached["test"]
    member_accuracy[model_name] = label_accuracy(cached["dev"], dev_df)
    print(f"{model_name} 單一模型 dev Accuracy：{member_accuracy[model_name]:.4f}")'''))

cells.append(md("""### Ensemble Prediction

平均五個模型的機率，直接選機率最大的類別。五個成員固定全部採用（mDeBERTa 不論 dev 表現都納入），不依 dev 挑選成員，也不加類別偏移量：
歷次提交中以 dev 調整的偏移量都沒有在 leaderboard 上帶來改善（submission 2：0.881、submission 3：0.872，不加偏移量的 submission 4：0.890）。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
dev_probs = torch.stack([dev_probabilities[m] for m, _ in ENSEMBLE]).mean(0)
test_probs = torch.stack([test_probabilities[m] for m, _ in ENSEMBLE]).mean(0)
dev_predictions = [labels[i] for i in dev_probs.argmax(1).tolist()]
test_predictions = [labels[i] for i in test_probs.argmax(1).tolist()]
print("前 5 筆測試預測：", test_predictions[:5])'''))
cells.append(md(c4(35)))
cells.append(code(c4(36)))

# ---------------------------------------------------------------- 5. validation
cells.append(md("""## 5. Validation：分開觀察三階段的表現，並與 submission 14／15 比較

Document Recall、Evidence Recall 都要求完整涵蓋任一組標準證據，且只統計可驗證的題目。
Label Accuracy 只看分類；CFEVER Score 還要求前 5 句包含一組完整證據，NEI 則只看標籤。
公開測試集沒有標準答案，因此分數在 dev.jsonl 上計算，test.jsonl 只輸出預測。

三個版本使用完全相同的 dev 證據：

- **submission 14**：四個模型，以 submission 6 re-ranker 的 context 訓練（讀取 submission 14 存下的機率）。
- **submission 15**：同樣四個模型，以平均 re-ranker 的 context 重新訓練（即本 notebook 的前四個成員）。
- **submission 16（本次）**：submission 15 的四個模型＋mDeBERTa-v3-base，五模型等權平均。

submission 15 → 16 的差異只來自新增的成員。"""))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
import glob
gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
evidence_found = torch.tensor([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])
multi = torch.tensor(multi_page)

sub14_files = {m: glob.glob(str(OUTPUT_DIR / f"cls_probs_sub14_{m.split('/')[-1]}_*.pt")) for m, _ in ENSEMBLE if m not in NEW_MEMBERS}
assert all(len(f) == 1 for f in sub14_files.values()), sub14_files
sub14_probs = {m: torch.load(f[0], map_location="cpu", weights_only=True) for m, f in sub14_files.items()}
arms = {
    "submission 14": {s: torch.stack([sub14_probs[m][s] for m in sub14_probs]).mean(0) for s in ("dev", "test")},
    "submission 15（四模型）": {s: torch.stack([(dev_probabilities if s == "dev" else test_probabilities)[m]
                                              for m, _ in ENSEMBLE if m not in NEW_MEMBERS]).mean(0) for s in ("dev", "test")},
    "submission 16（本次）": {"dev": dev_probs, "test": test_probs},
}
def summary(dev_p):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & evidence_found
    return pred, hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()),
                       "cfever": hit.float().mean().item(), "multi_page_strict": int(hit[multi].sum()),
                       "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                           for i, l in enumerate(labels)}}
print("單一模型 dev Accuracy（submission 14 → 15／16）：")
for m, _ in ENSEMBLE:
    before = f"{label_accuracy(sub14_probs[m]['dev'], dev_df):.4f}" if m in sub14_probs else "  —   "
    print(f"  {m:46s} {before} → {member_accuracy[m]:.4f}")
metrics, hits = {}, {}
for name, p in arms.items():
    _, hits[name], metrics[name] = summary(p["dev"])
    r = metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {metrics[name]['accuracy']:.4f}  CFEVER {metrics[name]['cfever']:.4f} "
          f"({metrics[name]['strict_hits']}/3000)  多頁 strict {metrics[name]['multi_page_strict']}/{int(multi.sum())}  "
          f"recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}")
new = hits["submission 16（本次）"]
for ref, key in [("submission 15（四模型）", "sub15"), ("submission 14", "sub14")]:
    base = hits[ref]
    metrics[f"strict_fixed_vs_{key}"] = int((new & ~base).sum())
    metrics[f"strict_broken_vs_{key}"] = int((base & ~new).sum())
    print(f"相對 {ref}：strict 修正 {metrics[f'strict_fixed_vs_{key}']} 題、變錯 {metrics[f'strict_broken_vs_{key}']} 題")
confusion = pd.crosstab(pd.Series([labels[i] for i in gold_ids.tolist()], name="標準"),
                        pd.Series(dev_predictions, name="預測")).reindex(index=labels, columns=labels, fill_value=0)
print(confusion)
metrics["confusion"] = confusion.to_dict()
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")'''))
cells.append(md(c4(37).replace("## 5. Validation：分開觀察三階段的表現\n\n", "### 三階段彙整\n\n")))
cells.append(code(c4(38)))

# ---------------------------------------------------------------- 6. submission
cells.append(md(c4(39).replace("保持測試資料的 ID 與順序，再從 Kaggle Notebook 輸出提交這份 CSV。",
    "保持測試資料的 ID 與順序。提交檔為 `submission-16.csv`，並列出與 submission 14／15 不同的標籤數。")))
cells.append(code('''# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv(find_data_file("sample_submission.csv"))
sub14_csv = pd.read_csv(SUB14_SUBMISSION)
sub15_path = next((p for p in [SUB15_SUBMISSION, OUTPUT_DIR / "past_submissions" / SUB15_SUBMISSION.name] if p.exists()), None)
for name, filename in [("submission 16（本次）", f"{EXPERIMENT_TAG}.csv")]:
    predictions = [labels[i] for i in arms[name]["test"].argmax(1).tolist()]
    submission = pd.DataFrame({
        "id": test_df["id"],
        "predicted_label": predictions,
        "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                               for label, evidence in zip(predictions, test_evidence)],
    })
    assert list(submission.columns) == list(sample_submission.columns)
    assert submission["id"].tolist() == sample_submission["id"].tolist() == sub14_csv["id"].tolist()
    submission.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8")
    print(OUTPUT_DIR / filename, submission["predicted_label"].value_counts().to_dict(),
          "與 submission 14 不同的標籤：", int((submission["predicted_label"] != sub14_csv["predicted_label"]).sum()))
    if sub15_path is not None:
        sub15_csv = pd.read_csv(sub15_path)
        print("與 submission 15 不同的標籤：", int((submission["predicted_label"] != sub15_csv["predicted_label"]).sum()))'''))

# ---------------------------------------------------------------- report
cells.append(md("""# Report — Submission 16

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

Your private leaderboard score: **待公布後填入**

本報告對應 `NLP_HW3_NTHU_115065538_submission16.ipynb` 與 `bert_student_output/submission-16.csv`。執行完成後，依第 3～5 節的輸出填入標示「待填」的數字。

**評估範圍：** dev 共 3,000 題，supports、refutes、NOT ENOUGH INFO 各 1,000 題。
Document／Evidence Recall 只計算 2,000 題可驗證 claim；前 N 個預測須完整涵蓋任一標準證據組。
strict CFEVER 對 supports／refutes 同時要求標籤正確與前 5 句包含一組完整證據，NEI 只要求標籤正確。

---

## 1. Describe your method for retrieving Wikipedia documents and report Recall@N

**方法：標題比對（30 頁）與 fine-tuned BGE-M3（20 頁）混合檢索，再以句子分數重排頁面。** 與 submission 6／14／15 相同，讀取已存的模型與頁面向量。

| 方法 | Recall@1 | Recall@5 | Recall@10 | 其他範圍 |
|---|---:|---:|---:|---:|
| 標題比對 | 0.4875 | 0.8160 | 0.8540 | @30：0.8635 |
| Dense（fine-tuned） | 0.7870 | 0.9025 | 0.9185 | @20：0.9325 |
| 混合候選全部頁面 | — | — | — | 0.9500 |
| **句子分數重排後** | 0.8585 | 0.9395 | 0.9440 | — |

## 2. Describe your method for retrieving evidence and report Recall@N

**方法：字元 bigram 預篩 100 句，再由兩個 cross-encoder 打分並平均**（RoBERTa-large＋Erlangshen-DeBERTa-v2-710M，分數各自以 dev 平均數／標準差標準化後相加）。

| re-ranker | Recall@1 | Recall@5 | Recall@10 | 多頁 claim R@5 |
|---|---:|---:|---:|---:|
| RoBERTa（submission 6） | 0.4875 | 0.8850 | 0.9170 | 0.393 |
| DeBERTa | 0.5030 | 0.8920 | 0.9210 | 0.393 |
| **平均（採用）** | **0.5015** | **0.8955** | **0.9215** | **0.406** |

## 3. Describe your classification method and report Accuracy

**方法：五個模型平均機率的 ensemble。** 訓練資料沿用 submission 6 的流程（標準證據優先、移除證據產生 NEI、改數字／反義詞／否定產生 refutes，共 33,255 筆、三類平衡），
context 由平均 re-ranker 產生（submission 15）。新增的 mDeBERTa-v3-base 輸入先做 NFKC 正規化。

| 分類器 | dev Accuracy |
|---|---:|
| RoBERTa-large | 待填 |
| MacBERT-large | 待填 |
| Erlangshen-NLI | 待填 |
| Erlangshen-DeBERTa-710M（簡體輸入） | 待填 |
| mDeBERTa-v3-base（NFKC，新） | 待填 |
| **五模型平均** | **待填** |

## 4. Additional analysis

| dev | submission 14 | submission 15 | submission 16 |
|---|---:|---:|---:|
| Classification Accuracy | 0.7807 | 待填 | 待填 |
| Strict CFEVER | 0.7490 | 待填 | 待填 |
| 多頁 claim strict | 72/244 | 待填 | 待填 |

- strict 修正／變錯（相對 submission 15）：待填。
- tokenizer 分析：mDeBERTa 的多語詞表涵蓋繁體字，但全形標點（：，（）；）全部是 `[UNK]`（6.6%）；NFKC 後為 0.1%。轉簡體反而略升（7.0%），因此不轉簡體。
- 限制：re-ranker 是用訓練 claim 訓練的，訓練集的排序比 dev 準，訓練 context 中的證據品質仍高於推論時。

## 5. Generative AI Usage Statement

本 notebook 使用 Claude（Anthropic，透過 Claude Code）協助撰寫與修改程式及說明，修改過的程式格開頭皆有註明。所有模型皆為參數少於 1B 的 encoder，未使用 LLM 產生預測。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024. [官方專案](https://github.com/IKMLab/CFEVER)
- He et al., *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing*, ICLR 2023. [microsoft/mdeberta-v3-base](https://huggingface.co/microsoft/mdeberta-v3-base)
- [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)
- [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large)
- [hfl/chinese-macbert-large](https://huggingface.co/hfl/chinese-macbert-large)
- [IDEA-CCNL/Erlangshen-Roberta-330M-NLI](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-330M-NLI)
- [IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese](https://huggingface.co/IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese)
- [OpenCC](https://github.com/BYVoid/OpenCC)"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'nlp-hw3 (3.11.15)', 'language': 'python', 'name': 'python3'},
                                                'language_info': {'name': 'python', 'version': '3.11.15'}})
out = ROOT / 'NLP_HW3_NTHU_115065538_submission16.ipynb'
assert not out.exists()
for c in nb.cells:
    if c.cell_type == 'code': compile(c.source, 'cell', 'exec')
nbf.write(nb, out)
print('wrote', out, len(nb.cells), 'cells; all code compiles')
