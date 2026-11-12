# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission21b.ipynb.

Submission 21b: R-Drop (Liang et al., NeurIPS 2021) for the LoRA mini-LLM classifiers. Group R = 20e's group N
(same partial-evidence-NEI training data, same seed, same LoRA settings, same 20c evidence) trained with the
R-Drop loss: each batch runs twice with different dropout masks (LoRA dropout), and the loss adds the symmetric
KL divergence between the two A/B/C distributions. L, M, N load 20e's caches; only R is trained.
Final (predeclared): A + B + L + M + R (20e's final with N replaced by R), so 21b vs 20e isolates R-Drop.
Code cells 0-5 come from the 20e builder's output (built to a temp file) with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb21b.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission21b.ipynb")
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
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-20e"', 'EXPERIMENT_TAG = "submission-21b"')
PARAM_CELL = swap(PARAM_CELL, 'PARTIAL_CACHE_PREFIX = "sub20e"   # N 組（本次）：與 L 組相同的 seed，只有 NEI 資料增強不同',
                  'PARTIAL_CACHE_PREFIX = "sub20e"   # N 組（submission 20e）：讀取快取\n'
                  'RDROP_PREFIX = "sub21b"            # R 組（本次）：N 組的資料與設定＋R-Drop\n'
                  'RDROP_ALPHA = 1.0                  # 事先固定：R-Drop 的 KL 權重（論文在分類任務常用 0.1–1）\n'
                  'RDROP_BATCH, RDROP_ACCUM = 2, 8    # 每個 batch 跑兩次（兩個 dropout mask），所以 batch 減半、累積加倍：有效 batch 仍是 16')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB20E_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB21B_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX = 240, "submission-20e-smoke", "sub20esmoke"   # L 組仍讀取完整的快取',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, RDROP_PREFIX = 240, "submission-21b-smoke", "sub21bsmokeN", "sub21bsmoke"   # L、M 組仍讀取完整的快取')
PARAM_CELL = swap(PARAM_CELL, 'SUB20C_EVIDENCE = next(',
                  'CURRENT_BEST = OUTPUT_DIR / "current_best.json"   # 目前最佳提交與其 dev strict（動態上傳門檻）\n'
                  'SUB20C_EVIDENCE = next(')

# ---- LLM cell: train_llm gets R-Drop; a third run R; L and N are never trained (except in the smoke test) ----
LLM_CELL = swap(LLM_CELL, "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None):",
                "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None):")
start, end = LLM_CELL.index("def train_llm("), LLM_CELL.index("def predict_llm(")
body = LLM_CELL[start:end]
body = body.replace("LLM_BATCH_SIZE", "bs").replace("LLM_GRAD_ACCUM", "ga")
body = swap(body, "    trainable = [p for p in model.parameters() if p.requires_grad]\n",
            "    bs, ga = batch_size or LLM_BATCH_SIZE, grad_accum or LLM_GRAD_ACCUM\n"
            "    trainable = [p for p in model.parameters() if p.requires_grad]\n")
body = swap(body,
            "            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):\n"
            "                logits = answer_logits(model, input_ids, attention, answer_ids)\n"
            "            loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)\n",
            "            if rdrop_alpha:   # R-Drop：同一個 batch 跑兩次（兩個不同的 dropout mask）\n"
            "                input_ids, attention = torch.cat([input_ids, input_ids]), torch.cat([attention, attention])\n"
            "            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):\n"
            "                logits = answer_logits(model, input_ids, attention, answer_ids)\n"
            "            if rdrop_alpha:\n"
            "                lp1, lp2 = logits.float().log_softmax(-1).chunk(2)\n"
            "                ce = 0.5 * (torch.nn.functional.nll_loss(lp1, batch_targets) + torch.nn.functional.nll_loss(lp2, batch_targets))\n"
            "                kl = 0.5 * (torch.nn.functional.kl_div(lp1, lp2, log_target=True, reduction=\"batchmean\")\n"
            "                            + torch.nn.functional.kl_div(lp2, lp1, log_target=True, reduction=\"batchmean\"))\n"
            "                loss = ce + rdrop_alpha * kl   # 兩次的 cross-entropy 平均＋對稱 KL\n"
            "            else:\n"
            "                loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)\n")
assert body.count("LLM_BATCH_SIZE") == 1 and body.count("LLM_GRAD_ACCUM") == 1   # only in the "bs, ga = ..." line
LLM_CELL = LLM_CELL[:start] + body + LLM_CELL[end:]
LLM_CELL = swap(LLM_CELL, '            ("N", PARTIAL_CACHE_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS)]',
                '            ("N", PARTIAL_CACHE_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS),\n'
                '            ("R", RDROP_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS)]   # 本次：N＋R-Drop')
LLM_CELL = swap(LLM_CELL, "fingerprint(run_prefix, model_name",
                'fingerprint(run_prefix, *((RDROP_ALPHA, RDROP_BATCH, RDROP_ACCUM) if run_group == "R" else ()), model_name')
LLM_CELL = swap(LLM_CELL, "model = train_llm(model, tok, train_encoded, run_targets, answer_ids, learning_rate, run_seed, ckpt_dir)",
                'model = train_llm(model, tok, train_encoded, run_targets, answer_ids, learning_rate, run_seed, ckpt_dir,\n'
                '                                  **({"rdrop_alpha": RDROP_ALPHA, "batch_size": RDROP_BATCH, "grad_accum": RDROP_ACCUM} if run_group == "R" else {}))')
marker = 'print(f"========== 訓練 {run_group} 組 {model_name} ==========", flush=True)'
pos = LLM_CELL.index(marker)
indent = LLM_CELL[LLM_CELL.rindex("\n", 0, pos) + 1:pos]
LLM_CELL = swap(LLM_CELL, indent + marker,
                indent + 'assert SMOKE or run_group == "R", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e"\n' + indent + marker)

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 21b — LLM 分類器加上 R-Drop

在 submission 20c 的證據上，留一法顯示 LLM 分類器是最重要的成員（每個 −5 到 −8 strict）。
**R-Drop**（Liang et al., *R-Drop: Regularized Dropout for Neural Networks*, NeurIPS 2021）：同一個 batch 跑兩次，
兩次的 dropout mask 不同；loss 是兩次的 cross-entropy 平均，加上兩個預測分布之間的對稱 KL divergence，讓模型對 dropout 的雜訊更穩定。
論文指出 fine-tune 大型預訓練模型（RoBERTa-large、BART 等）時效果最明顯。

本次：

1. **R 組**：submission 20e 的 N 組（「部分證據 → NEI」的訓練資料、seed 2030、LoRA rank 16、lr 2e-4、2 epochs、20c 的證據）**加上 R-Drop**，
   α＝1.0（事先固定）。每個 batch 跑兩次，所以 batch 從 4 減為 2、累積從 4 增為 8，有效 batch 仍是 16；訓練時間約為 N 組的兩倍。
   Qwen 本身沒有 dropout，兩次之間的差異來自 LoRA 的 dropout（0.05，所有線性層）。
2. L、M、N 讀取 submission 20e 的快取，不重新訓練。
3. **最終預測（事先固定）**：A＋B＋L＋M＋R（submission 20e 的最終預測，把 N 換成 R），證據用 submission 20c 的；
   因此 21b 與 20e 的差別就是 R-Drop。另外列出 N 與 R 的逐一比較，以及較輕的 A＋L＋M＋R。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`；目前為 20e 的 2330，門檻 2345）。達標時本次成為新的目前最佳。
""")

md("""
## 1. 套件與參數

**必須先完成 submission 20e**（讀取 N 組的快取）。單張 24 GB GPU；R 組兩個 LLM 依序訓練，約 5 小時。
**Checkpoint** 與 20e 相同（每 1,000 個 batch，`models/classifiers/sub21b_*_ckpt_*`）。`SUB21B_SMOKE=1` 是快速測試（N、R 組只用 240 筆訓練資料）。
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
## 4. Mini LLM 分類器：L、N 讀取快取；R 組（N＋R-Drop）新訓練
""")
code(LLM_CELL)
code(M_CELL)

md("""
## 5. 彙整與驗證

| 組合 | 說明 |
|---|---|
| A＋B＋L（對照） | submission 20c，strict 2314 |
| A＋B＋L＋M＋N | submission 20e 的最終預測 |
| **A＋B＋L＋M＋R（本次，事先固定）** | 把 N 換成 R：差別只有 R-Drop |
| A＋L＋M＋N、A＋L＋M＋R | 較輕的組合（一組 encoder） |
| R 單獨、N 單獨 | |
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
               "M": m_probs, "N": run_probs["N"], "R": run_probs["R"]}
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
for g in "LNR":
    for model_name, probs in group_probs[g].items():
        metrics["members_dev_accuracy"][f"{g}:{model_name}"] = (probs["dev"].argmax(1) == gold_ids).float().mean().item()
for model_name in group_probs["N"]:
    n_pred, r_pred = group_probs["N"][model_name]["dev"].argmax(1), group_probs["R"][model_name]["dev"].argmax(1)
    print(f"{model_name}：N（無 R-Drop）dev Accuracy {(n_pred == gold_ids).float().mean():.4f}，R（R-Drop）{(r_pred == gold_ids).float().mean():.4f}；"
          f"預測相同 {(n_pred == r_pred).float().mean():.3f}")

PRIMARY, CONTROL, SUB20E = "submission 21b（本次，A＋B＋L＋M＋R）", "submission 20c（對照，A＋B＋L）", "submission 20e（A＋B＋L＋M＋N）"
arms = {CONTROL: "ABL", SUB20E: "ABLMN", PRIMARY: "ABLMR", "A＋L＋M＋N（較輕）": "ALMN", "A＋L＋M＋R（較輕）": "ALMR",
        "N 單獨": "N", "R 單獨": "R"}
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
print(f"提交規則（A＋B＋L＋M＋R strict ≥ {threshold}）：", f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標")
dev_probs, test_probs = group_mean("ABLMR", "dev"), group_mean("ABLMR", "test")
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
# Report — Submission 21b

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：證據沿用 submission 20c。分類器為 submission 20e 的組合，但 N 組換成以 R-Drop 訓練的 R 組（同樣的資料、seed 與設定）。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- Liang et al., *R-Drop: Regularized Dropout for Neural Networks*, NeurIPS 2021, arXiv:2106.14448。
- Qiu, Han & Huang, *Evidence Absence Is Not Evidence Insufficiency*, Findings of EMNLP 2026；Tang et al., *MiniCheck*, EMNLP 2024（N／R 組的資料增強）。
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
