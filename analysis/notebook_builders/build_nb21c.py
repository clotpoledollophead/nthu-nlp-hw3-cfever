# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission21c.ipynb.

Submission 21c: a trainable classification head for the LoRA mini-LLM classifiers ("Fine-Tuning Causal LLMs for
Text Classification: Embedding-Based vs. Instruction-Based Approaches", arXiv:2512.12677: a LoRA model with a
classification head beats label-token prediction on single-label tasks). Group H = 20e's group N (same data, seed,
LoRA settings, 20c evidence) with a trainable 3-way head on the last token, initialised from the output-layer rows
of A/B/C (so at step 0 it equals N) and trained in full (PEFT modules_to_save). L, M, N load 20e's caches.
Final (predeclared): A + B + L + M + H (20e's final with N replaced by H), so 21c vs 20e isolates the head.
Code cells 0-5 come from the 20e builder's output (built to a temp file) with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb21c.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission21c.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    e_path = Path(tmp) / "nb20e.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb20e.py", "--force", "--out", str(e_path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(e_path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, LLM_CELL, M_CELL = src[:6]
assert "PARTIAL_CACHE_PREFIX" in PARAM_CELL and "def add_partial_nei" in PARTIAL_CELL and "LLM_RUNS = [" in LLM_CELL


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")   # 預設用第二張 GPU（submission 20d 用第一張）',
                  'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # 預設用第一張 GPU；排程會依空出來的 GPU 設定')
PARAM_CELL = swap(PARAM_CELL, 'UPLOAD_MIN_STRICT = 2329    # 事先固定：strict dev ≥ 2329／3000（submission 20c 的 2314＋15）才上傳',
                  'UPLOAD_MARGIN = 15          # 事先固定：strict dev ≥ 目前最佳提交（current_best.json）＋15 才上傳（動態門檻）')
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-20e"', 'EXPERIMENT_TAG = "submission-21c"')
PARAM_CELL = swap(PARAM_CELL, 'PARTIAL_CACHE_PREFIX = "sub20e"   # N 組（本次）：與 L 組相同的 seed，只有 NEI 資料增強不同',
                  'PARTIAL_CACHE_PREFIX = "sub20e"   # N 組（submission 20e）：讀取快取\n'
                  'HEAD_PREFIX = "sub21c"             # H 組（本次）：N 組的資料與設定＋可訓練的三類分類層')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB20E_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB21C_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX = 240, "submission-20e-smoke", "sub20esmoke"   # L 組仍讀取完整的快取',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, HEAD_PREFIX = 240, "submission-21c-smoke", "sub21csmokeN", "sub21csmoke"   # L、M 組仍讀取完整的快取')
PARAM_CELL = swap(PARAM_CELL, 'SUB20C_EVIDENCE = next(',
                  'CURRENT_BEST = OUTPUT_DIR / "current_best.json"   # 目前最佳提交與其 dev strict（動態上傳門檻）\n'
                  'SUB20C_EVIDENCE = next(')

# ---- LLM cell: a third run H with a trainable 3-way head; L and N are never trained (except in the smoke test) ----
LLM_CELL = swap(LLM_CELL, """    hidden = base.model(input_ids=input_ids, attention_mask=attention).last_hidden_state[:, -1]
    return base.lm_head(hidden)[:, answer_ids]""",
                """    hidden = base.model(input_ids=input_ids, attention_mask=attention).last_hidden_state[:, -1]
    head = getattr(base, "cls_head", None)   # H 組：可訓練的三類分類層
    return head(hidden) if head is not None else base.lm_head(hidden)[:, answer_ids]""")
LLM_CELL = swap(LLM_CELL, '            ("N", PARTIAL_CACHE_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS)]',
                '            ("N", PARTIAL_CACHE_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS),\n'
                '            ("H", HEAD_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS)]   # 本次：N＋可訓練的分類層')
LLM_CELL = swap(LLM_CELL, "fingerprint(run_prefix, model_name",
                'fingerprint(run_prefix, *(("cls_head", "init=ABC rows", "exclude from LoRA") if run_group == "H" else ()), model_name')
marker = 'assert parameters < MAX_PARAMETERS, f"{model_name} 有 {parameters:,} 個參數，超過 1B"'
pos = LLM_CELL.index(marker)
indent = LLM_CELL[LLM_CELL.rindex("\n", 0, pos) + 1:pos]
LLM_CELL = swap(LLM_CELL, indent + marker,
                indent + marker + "\n"
                + indent + 'if run_group == "H":   # 可訓練的三類分類層，以輸出層中 A／B／C 三個 token 的權重初始化（第 0 步時與 N 組相同）\n'
                + indent + '    letter_ids = [tok.encode(letter, add_special_tokens=False)[0] for letter in "ABC"]\n'
                + indent + '    model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False).to(device)\n'
                + indent + '    with torch.no_grad():\n'
                + indent + '        model.cls_head.weight.copy_(model.lm_head.weight[letter_ids])')
LLM_CELL = swap(LLM_CELL, 'target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))',
                'target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM",\n'
                '                                                         **({"modules_to_save": ["cls_head"], "exclude_modules": ["cls_head"]} if run_group == "H" else {})))')
marker = 'print(f"========== 訓練 {run_group} 組 {model_name} ==========", flush=True)'
pos = LLM_CELL.index(marker)
indent = LLM_CELL[LLM_CELL.rindex("\n", 0, pos) + 1:pos]
LLM_CELL = swap(LLM_CELL, indent + marker,
                indent + 'assert SMOKE or run_group == "H", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e"\n' + indent + marker)

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 21c — LLM 分類器改用可訓練的分類層

目前的 LoRA mini LLM 分類器以輸出層中 A／B／C 三個 token 的 logit 作為三類分數；LoRA 的 "all-linear" 不含輸出層，
所以這三列權重是凍結的，只有下面各層的 LoRA 在學。
*Fine-Tuning Causal LLMs for Text Classification: Embedding-Based vs. Instruction-Based Approaches*（arXiv:2512.12677，2025）
比較兩種做法：在最後一個 token 上加**可訓練的分類層**（配合 LoRA），在單標籤分類上明顯優於讓模型輸出標籤 token。

本次：

1. **H 組**：submission 20e 的 N 組（「部分證據 → NEI」的訓練資料、seed 2030、LoRA rank 16、lr 2e-4、2 epochs、20c 的證據），
   加上**可訓練的三類分類層**（1024 → 3），以輸出層中 A／B／C 三列的權重初始化——第 0 步時與 N 組完全相同，差別只在分類層可以學習。
   分類層整層訓練（PEFT `modules_to_save`，不加 LoRA），與 LoRA adapter 一起存檔。
2. L、M、N 讀取 submission 20e 的快取，不重新訓練。
3. **最終預測（事先固定）**：A＋B＋L＋M＋H（submission 20e 的最終預測，把 N 換成 H），證據用 submission 20c 的；
   因此 21c 與 20e 的差別就是分類層。另外列出 N 與 H 的逐一比較，以及較輕的 A＋L＋M＋H。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`；目前為 20e 的 2330，門檻 2345）。達標時本次成為新的目前最佳。
""")

md("""
## 1. 套件與參數

**必須先完成 submission 20e**（讀取 N 組的快取）。單張 24 GB GPU；H 組兩個 LLM 依序訓練，約 2.5–3 小時。
**Checkpoint** 與 20e 相同（每 1,000 個 batch，`models/classifiers/sub21c_*_ckpt_*`）。`SUB21C_SMOKE=1` 是快速測試（N、H 組只用 240 筆訓練資料）。
""")
code(PARAM_CELL)

md("""
## 2. 資料、排序與證據（讀取快取；另外讀取 submission 20c 的證據）
""")
code(DATA_CELL)

md("""
## 3. 訓練資料（與 submission 20e 相同）
""")
code(RECIPE_CELL)
code(PARTIAL_CELL)

md("""
## 4. Mini LLM 分類器：L、N 讀取快取；H 組（N＋可訓練的分類層）新訓練
""")
code(LLM_CELL)
code(M_CELL)

md("""
## 5. 彙整與驗證

| 組合 | 說明 |
|---|---|
| A＋B＋L（對照） | submission 20c，strict 2314 |
| A＋B＋L＋M＋N | submission 20e 的最終預測 |
| **A＋B＋L＋M＋H（本次，事先固定）** | 把 N 換成 H：差別只有分類層 |
| A＋L＋M＋N、A＋L＋M＋H | 較輕的組合（一組 encoder） |
| H 單獨、N 單獨 | |
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
def load_probs(path):
    return torch.load(path, map_location="cpu", weights_only=True)

def reconstructed(base_prefix, update_prefix):
    """submission 15 證據上的機率，第二跳改變證據的 claim 換成重新推論的結果（16b／17b 的快取）。"""
    out = {}
    for model_name, _ in REF_MODELS:
        short = model_name.split("/")[-1]
        base, update = (glob.glob(str(PROBS_DIR / f"cls_probs_{p}_{short}_*.pt")) for p in (base_prefix, update_prefix))
        assert len(base) == 1 and len(update) == 1, (base, update)
        probs, updates = load_probs(base[0]), load_probs(update[0])
        out[model_name] = {}
        for split in ("dev", "test"):
            out[model_name][split] = probs[split].clone()
            out[model_name][split][changed_idx[split]] = updates[split]
    return out

group_probs = {"A": reconstructed("sub15", "sub16b"), "B": reconstructed("sub15r", "sub17b"), "L": run_probs["L"],
               "M": m_probs, "N": run_probs["N"], "H": run_probs["H"]}
def group_mean(groups, split):
    return torch.stack([probs[split] for g in groups for probs in group_probs[g].values()]).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]

sub20c_csv = pd.read_csv(SUB20C_SUBMISSION)
assert to_labels(group_mean("ABL", "test")) == sub20c_csv["predicted_label"].tolist(), "A＋B＋L 無法重現 submission-20c.csv 的標籤"
evidence_found = torch.tensor([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence_20c[i][:5])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])

def summary(dev_p):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & evidence_found
    return hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()), "cfever": hit.float().mean().item(),
                 "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)}}

metrics = {"members_dev_accuracy": {}}
for g in "LNH":
    for model_name, probs in group_probs[g].items():
        metrics["members_dev_accuracy"][f"{g}:{model_name}"] = (probs["dev"].argmax(1) == gold_ids).float().mean().item()
for model_name in group_probs["N"]:
    n_pred, r_pred = group_probs["N"][model_name]["dev"].argmax(1), group_probs["H"][model_name]["dev"].argmax(1)
    print(f"{model_name}：N（凍結的 A／B／C 輸出）dev Accuracy {(n_pred == gold_ids).float().mean():.4f}，H（可訓練分類層）{(r_pred == gold_ids).float().mean():.4f}；"
          f"預測相同 {(n_pred == r_pred).float().mean():.3f}")

PRIMARY, CONTROL, SUB20E = "submission 21c（本次，A＋B＋L＋M＋H）", "submission 20c（對照，A＋B＋L）", "submission 20e（A＋B＋L＋M＋N）"
arms = {CONTROL: "ABL", SUB20E: "ABLMN", PRIMARY: "ABLMH", "A＋L＋M＋N（較輕）": "ALMN", "A＋L＋M＋H（較輕）": "ALMH",
        "N 單獨": "N", "H 單獨": "H"}
hits = {}
for name, groups in arms.items():
    hits[name], metrics[name] = summary(group_mean(groups, "dev"))
    m, r = metrics[name], metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {m['accuracy']:.4f}  CFEVER {m['cfever']:.4f} ({m['strict_hits']}/3000)  recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}")
assert metrics[CONTROL]["strict_hits"] == 2314, "對照組應為 submission 20c 的 2314 題"
for name in arms:
    if name != CONTROL:
        metrics[name]["strict_fixed_vs_20c"] = int((hits[name] & ~hits[CONTROL]).sum())
        metrics[name]["strict_broken_vs_20c"] = int((hits[CONTROL] & ~hits[name]).sum())
print(f"{PRIMARY} 相對 submission 20e：strict {metrics[PRIMARY]['strict_hits'] - metrics[SUB20E]['strict_hits']:+d}")

# 上傳門檻（動態，事先固定）：目前最佳提交的 dev strict＋UPLOAD_MARGIN（讀取 current_best.json）。
# 達標時本次成為新的目前最佳（寫回 current_best.json），之後的實驗門檻跟著提高。
current_best = json.loads(CURRENT_BEST.read_text(encoding="utf-8"))
threshold = current_best["dev_strict"] + UPLOAD_MARGIN
print(f"目前最佳：{current_best['submission']}（dev strict {current_best['dev_strict']}）→ 門檻 {threshold}")
upload = metrics[PRIMARY]["strict_hits"] >= threshold
metrics["current_best"], metrics["upload_threshold"], metrics["upload"] = current_best, threshold, bool(upload)
if upload and not SMOKE:
    CURRENT_BEST.write_text(json.dumps({"submission": EXPERIMENT_TAG, "dev_strict": metrics[PRIMARY]["strict_hits"], "public_lb": None,
                                        "margin": UPLOAD_MARGIN, "note": current_best.get("note", ""),
                                        "updated": f"{time.strftime('%Y-%m-%d %H:%M')} by {EXPERIMENT_TAG} (passed {threshold})"},
                                       ensure_ascii=False, indent=2), encoding="utf-8")
    print("本次成為新的目前最佳，已更新", CURRENT_BEST.name)
print(f"提交規則（A＋B＋L＋M＋H strict ≥ {threshold}）：", f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標")
dev_probs, test_probs = group_mean("ABLMH", "dev"), group_mean("ABLMH", "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
''')

md("""
## 6. 產生 submission.csv

證據與 submission 20c 相同；NEI 的證據欄為空。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv("sample_submission.csv")
synthetic = (test_df["id"] >= 32000).to_numpy()
submission = pd.DataFrame({
    "id": test_df["id"],
    "predicted_label": test_predictions,
    "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                           for label, evidence in zip(test_predictions, test_evidence_20c)],
})
assert list(submission.columns) == list(sample_submission.columns)
assert submission["id"].tolist() == sample_submission["id"].tolist() == sub20c_csv["id"].tolist()
output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"
submission.to_csv(output, index=False, encoding="utf-8")
different = (submission["predicted_label"] != sub20c_csv["predicted_label"]).to_numpy()
metrics["test"] = {"file": output.name, "labels_changed_vs_sub20c_real": int(different[~synthetic].sum()),
                   "labels_changed_vs_sub20c_synthetic": int(different[synthetic].sum())}
print(output, "｜與 submission 20c 不同的標籤：真實題", metrics["test"]["labels_changed_vs_sub20c_real"], "、樣板題", metrics["test"]["labels_changed_vs_sub20c_synthetic"])
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print("已儲存", f"{EXPERIMENT_TAG}-dev-diagnostics.json")
''')

md("""
# Report — Submission 21c

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：證據沿用 submission 20c。分類器為 submission 20e 的組合，但 N 組換成加上可訓練分類層的 H 組（同樣的資料、seed 與設定）。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- *Fine-Tuning Causal LLMs for Text Classification: Embedding-Based vs. Instruction-Based Approaches*, arXiv:2512.12677, 2025（可訓練分類層 vs. 標籤 token）。
- Qiu, Han & Huang, *Evidence Absence Is Not Evidence Insufficiency*, Findings of EMNLP 2026；Tang et al., *MiniCheck*, EMNLP 2024（N／H 組的資料增強）。
- Hu et al., *LoRA*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388（`Qwen/Qwen3-0.6B`、`Qwen/Qwen3.5-0.8B`）。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
