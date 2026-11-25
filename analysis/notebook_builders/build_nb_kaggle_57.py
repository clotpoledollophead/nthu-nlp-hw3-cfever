# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build the Kaggle notebook for submission-57-49: the Kaggle 49 notebook (NLP_HW3_NTHU_115065538_kaggle_49.ipynb, built by
build_nb_kaggle.py --base 49) plus one section before the CSV is written: classifier-guided evidence completion (57).
The rule is the one fixed in EXPERIMENT_LOG.md ("57 setup"): for a claim labelled supports / refutes, try replacing the 5th
evidence sentence with a sentence on a page already in the top 5 (line 0 or within 3 lines of a top-5 sentence of that page);
keep the replacement whose mean P(label) over the 6 W / X / Y LLM classifiers rises the most, if it rises by >= 0.10.
Labels never change. The scores are read from cache/evidence57 (made by analysis/evidence57/make_kaggle_cache57.py);
without the cache they are recomputed with the saved LoRA adapters (GPU).
Usage (project root): nlp-hw3/bin/python analysis/notebook_builders/build_nb_kaggle_57.py [--force]
Output: NLP_HW3_NTHU_115065538_kaggle_57-49.ipynb"""
import json
import sys
from pathlib import Path

SRC = Path("past_notebooks/NLP_HW3_NTHU_115065538_kaggle_49.ipynb")
OUT = Path("NLP_HW3_NTHU_115065538_kaggle_57-49.ipynb")
nb = json.loads(SRC.read_text(encoding="utf-8"))
cells = nb["cells"]
src = lambda c: "".join(c["source"])
def setsrc(c, text):
    c["source"] = text.splitlines(keepends=True)
def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}
def replace_once(c, old, new):
    text = src(c)
    assert text.count(old) == 1, (old, text.count(old))
    setsrc(c, text.replace(old, new))
def find(pred):
    hits = [i for i, c in enumerate(cells) if pred(c)]
    assert len(hits) == 1, hits
    return hits[0]

# Title cell: what this submission adds and the reading order.
intro = find(lambda c: c["cell_type"] == "markdown" and src(c).startswith("# CFEVER"))
replace_once(cells[intro], "**本次提交**：甲乙合併＋替換偵測，其中 4 個 encoder（a 組）換成先在 OCNLI 上 warm-up 的 n 組。",
             "**本次提交**：甲乙合併＋替換偵測，其中 4 個 encoder（a 組）換成先在 OCNLI 上 warm-up 的 n 組；"
             "最後再用 LLM 分類器補全證據（只換第 5 句，標籤不變）。")
replace_once(cells[intro], "→ 組合與驗證 → 寫出 CSV", "→ 組合與驗證 → 證據補全 → 寫出 CSV")

params = find(lambda c: c["cell_type"] == "code" and 'EXPERIMENT_TAG = "submission-49"' in src(c))
replace_once(cells[params], 'EXPERIMENT_TAG = "submission-49"', 'EXPERIMENT_TAG = "submission-57-49"')

# The CSV uses the completed evidence.
write = find(lambda c: c["cell_type"] == "code" and "for label, evidence in zip(test_predictions, test_evidence_20c)" in src(c))
replace_once(cells[write], "zip(test_predictions, test_evidence_20c)", "zip(test_predictions, test_evidence_final)")

SECTION = [
    md("""
## 8. 證據補全：用分類器挑第 5 句

**為什麼**：strict 分數要求 5 句證據完整包含一組標準證據。很多題已經找到正確的頁面與大部分句子，只差一句，標籤對了也不算分。

**怎麼做**（規則在看到結果之前固定）：
- 只處理預測為 supports／refutes 的題目；標籤完全不變，只可能換掉排名最後的第 5 句。
- 候選句：已在前 5 句中的頁面上，第 0 句或與前 5 句相距 3 句以內、且不在前 5 句中的句子。每個候選句取代第 5 句，形成一組新的 5 句。
- 用 W、X、Y 三組 LLM 分類器（各兩個模型，共 6 個，都是前面已訓練好的 LoRA adapter，不重新訓練）對每一組 5 句計算「預測標籤」的機率，取 6 個模型的平均。
- 機率提高最多的那一組，如果比原本的 5 句高出至少 0.10，就換成那一組；否則不變。
"""),
    md("""
### 候選的 5 句組合
"""),
    code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
COMPLETION_GAIN = 0.10   # 事先固定：平均機率至少提高 0.10 才換
COMPLETION_GROUPS = [("W", W_PREFIX), ("X", X_PREFIX), ("Y", Y_PREFIX)]
COMPLETION_DIR = OUTPUT_DIR / "cache/evidence57"

def completion_candidates(evidence):
    """已在前 5 句中的頁面上：第 0 句，或與該頁的前 5 句相距 1–3 句；不含已在前 5 句中的句子。"""
    have, out = set(evidence), []
    for page in dict.fromkeys(p for p, _ in evidence):
        lines = page_sentences.get(page, {})
        near = {0} | {sid + d for p, sid in evidence if p == page for d in (-3, -2, -1, 1, 2, 3)}
        out += [(page, sid) for sid in sorted(near) if sid in lines and (page, sid) not in have]
    return out

synthetic = (test_df["id"] >= 32000).to_numpy()
completion_claims = {"dev": list(range(len(dev_df))),   # dev 全部，才能用標準證據評估
                     "test": [i for i in range(len(test_df)) if not synthetic[i] and test_predictions[i] != "NOT ENOUGH INFO"]}
completion = {}
for split, data, evidence_list in (("dev", dev_df, dev_evidence_20c), ("test", test_df, test_evidence_20c)):
    completion[split] = []
    for i in completion_claims[split]:
        base = [tuple(e) for e in evidence_list[i][:5]]
        sets = [base] + [base[:4] + [c] for c in completion_candidates(base)]   # 第 0 組是原本的 5 句
        completion[split].append({"i": i, "claim": data["claim"].iloc[i], "sets": sets, "contexts": [build_context(s) for s in sets]})
    print(f"{split}：{len(completion[split])} 題，平均每題 {np.mean([len(x['sets']) - 1 for x in completion[split]]):.1f} 個候選組合")
'''),
    md("""
### 6 個 LLM 分類器的機率（讀取已存的機率；沒有時載入 LoRA adapter 推論）
"""),
    code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
completion_fp_items = [(x["claim"], x["contexts"]) for split in ("dev", "test") for x in completion[split]]
completion_probs = {}
for group, prefix in COMPLETION_GROUPS:
    for model_name, _ in LLM_MEMBERS:
        short_name = model_name.split("/")[-1]
        cache_path = COMPLETION_DIR / f"completion_probs_{prefix}_{short_name}_{fingerprint(prefix, short_name, completion_fp_items)}.pt"
        if cache_path.exists():
            probs = torch.load(cache_path, map_location="cpu", weights_only=True)
            print("讀取 fingerprint 相同的預測機率：", cache_path.name)
        else:
            started = time.time()
            adapters = sorted(glob.glob(str(CLASSIFIER_DIR / f"{prefix}_{short_name}_lora_*")))
            assert len(adapters) == 1, adapters
            tok = AutoTokenizer.from_pretrained(model_name)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
            model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False)   # 權重由 adapter 載入
            model = PeftModel.from_pretrained(model, adapters[0]).to(device)
            answer_ids = torch.tensor([tok.encode(letter, add_special_tokens=False)[0] for letter in "ABC"], device=device)
            probs = {}
            for split, items in completion.items():
                flat = predict_llm(model, tok, encode_prompts(tok, [x["claim"] for x in items for _ in x["contexts"]],
                                                              [c for x in items for c in x["contexts"]]), answer_ids)
                probs[split] = list(torch.split(flat, [len(x["contexts"]) for x in items]))
            COMPLETION_DIR.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_suffix(".tmp")
            torch.save(probs, temporary)
            os.replace(temporary, cache_path)
            print(f"  已儲存 {cache_path.name}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        # 核對：原本的 5 句（第 0 組）要重現前面該組在 dev 上的預測
        base_dev = torch.stack([p[0] for p in probs["dev"]])
        agree = (base_dev.argmax(1) == run_probs[group][model_name]["dev"].argmax(1)).float().mean().item()
        assert agree > 0.99, f"{group} 組 {model_name}：原本的 5 句只重現 {agree:.4f} 的預測"
        print(f"  {group} 組 {model_name}：原本的 5 句與前面的 dev 預測相同 {agree:.4f}")
        completion_probs[(group, model_name)] = probs
'''),
    md("""
### 套用規則並評估
"""),
    code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
completion_mean = {split: [torch.stack([p[split][k] for p in completion_probs.values()]).mean(0) for k in range(len(items))]
                   for split, items in completion.items()}

def choose_set(split, k, label_id):
    """回傳要用的組合編號（0 = 不換）。"""
    p = completion_mean[split][k][:, label_id]
    if len(p) < 2:
        return 0
    best = int(p[1:].argmax()) + 1
    return best if p[best] - p[0] >= COMPLETION_GAIN else 0

def completed_evidence(split, predictions, evidence_list):
    out, changed = [list(map(list, e[:5])) for e in evidence_list], 0
    for k, x in enumerate(completion[split]):
        label = predictions[x["i"]].upper()
        if label == "NOT ENOUGH INFO":
            continue
        best = choose_set(split, k, label_to_id[label])
        if best:
            out[x["i"]] = [list(e) for e in x["sets"][best]]
            changed += 1
    return out, changed

dev_evidence_final, dev_changed = completed_evidence("dev", dev_predictions, dev_evidence_20c)
test_evidence_final, test_changed = completed_evidence("test", test_predictions, test_evidence_20c)
gold_groups = [[{(item[2], item[3]) for item in group} for group in row.evidence] if row.label.upper() != "NOT ENOUGH INFO" else []
               for row in dev_df.itertuples()]
def strict_hits(evidence_list):
    return sum(pred.upper() == row.label.upper() and (row.label.upper() == "NOT ENOUGH INFO"
               or any(g <= set(map(tuple, evidence_list[i])) for g in gold_groups[i]))
               for i, (pred, row) in enumerate(zip(dev_predictions, dev_df.itertuples())))
before, after = strict_hits(dev_evidence_20c), strict_hits(dev_evidence_final)
completed = sum(any(g <= set(map(tuple, dev_evidence_final[i])) for g in gold_groups[i]) and not any(g <= set(map(tuple, dev_evidence_20c[i])) for g in gold_groups[i]) for i in range(len(dev_df)))
broken = sum(any(g <= set(map(tuple, dev_evidence_20c[i])) for g in gold_groups[i]) and not any(g <= set(map(tuple, dev_evidence_final[i])) for g in gold_groups[i]) for i in range(len(dev_df)))
print(f"dev：換了 {dev_changed} 題的第 5 句；補全標準證據 {completed} 題、破壞 {broken} 題；strict {before} → {after}（{after - before:+d}）")
print(f"test：換了 {test_changed} 題的第 5 句（真實題、預測為 supports／refutes）")
assert all(len(e) == 5 for e in test_evidence_final)
metrics["evidence_completion"] = {"gain": COMPLETION_GAIN, "dev_changed": dev_changed, "dev_completed": completed, "dev_broken": broken,
                                  "dev_strict_before": before, "dev_strict_after": after, "test_changed": test_changed}
'''),
]
sec8 = find(lambda c: c["cell_type"] == "markdown" and src(c).startswith("## 8. 產生 submission.csv"))
replace_once(cells[sec8], "## 8. 產生 submission.csv", "## 9. 產生 submission.csv")
cells[sec8:sec8] = SECTION

# Report: name this submission and add the step.
report = find(lambda c: c["cell_type"] == "markdown" and src(c).startswith("# Report"))
replace_once(cells[report], "**本 notebook 的提交**：甲乙合併＋替換偵測，4 個 encoder 先在 OCNLI 上 warm-up（18 個模型）。",
             "**本 notebook 的提交**：甲乙合併＋替換偵測，4 個 encoder 先在 OCNLI 上 warm-up（18 個模型），"
             "最後用 LLM 分類器補全證據（只換第 5 句，標籤不變）。")
replace_once(cells[report], "\n## References", """
**8. 證據補全（本 notebook 新增）**：
- **問題**：dev 上有 155 題 supports／refutes 的前 5 句沒有完整包含任何一組標準證據；其中很多只差一句。
- **做法**：只換第 5 句。候選句是已在前 5 句中的頁面上、第 0 句或與前 5 句相距 3 句以內的句子；用 W、X、Y 三組的 6 個 LLM 分類器（不重新訓練）對每一組 5 句計算預測標籤的機率，平均機率至少提高 0.10 才換。標籤不變。
- **結果**（dev，3,000 題；用本組合的標籤）：換了 95 題的第 5 句，補全 10 題的標準證據，破壞 0 題，strict +10。門檻是事先固定的 0.10；作為診斷，0.02／0.05／0.20 分別是 +7／+13／+5，都變好。用另一個提交（41c）的標籤，5 個 seed 都是 +10。test 上換了 128 題的第 5 句。
- **限制**：155 題中只有 54 題能靠換一句補全；其餘缺的句子不在已找到的頁面附近。

## References""")

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
