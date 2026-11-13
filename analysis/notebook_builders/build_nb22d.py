# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission22d.ipynb.

Submission 22d: no training, no GPU. Combines cached probabilities from 22, 22b and 22c.
Predeclared rule (written before 22b and 22c reported):
  - Base = submission 22's final (a + L + M + H + P); the notebook first reproduces 22's dev strict and all 6,000 test labels.
  - Each addition is included only if, in its own run, base + that addition scored strictly above 22's dev strict:
      F (22b: "22 + F"), X (22c: "22 + X, no S"), S (22c: "22 + S, no X").
  - Final = base + every included addition. If none qualifies, the final equals 22 (nothing new to upload).
Upload rule: dynamic (current_best.json + 15). All other subsets are printed for reference only.
Run from the project root:  python analysis/notebook_builders/build_nb22d.py [--force] [--out PATH]
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission22d.ipynb")

PARAM_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
import glob
import itertools
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import torch

EXPERIMENT_TAG = "submission-22d"
UPLOAD_MARGIN = 15          # 事先固定：strict dev ≥ 目前最佳提交（current_best.json）＋15 才上傳（動態門檻）
EVIDENCE_TOP_K = 5
OUTPUT_DIR = Path("bert_student_output")
PROBS_DIR = OUTPUT_DIR / "cache/cls_probs"
CURRENT_BEST = OUTPUT_DIR / "current_best.json"
NO_WAIT = os.environ.get("SUB22D_NO_WAIT") == "1"   # 測試用：不等待 22b／22c，缺少的組視為不加入
labels = ["supports", "refutes", "NOT ENOUGH INFO"]
label_to_id = {"SUPPORTS": 0, "REFUTES": 1, "NOT ENOUGH INFO": 2}

# 各組的機率快取（檔名前綴、成員）。每個前綴＋成員只能有一個快取檔。
ENCODERS = ["chinese-roberta-wwm-ext-large", "chinese-macbert-large", "Erlangshen-Roberta-330M-NLI", "Erlangshen-DeBERTa-v2-710M-Chinese"]
QWEN = ["Qwen3.5-0.8B", "Qwen3-0.6B"]
GROUPS = {"a": ("sub20fA", ENCODERS),      # 20f 重新訓練的 encoder（20c 證據）
          "L": ("sub20llm", QWEN),         # submission 20 的 LLM
          "M": ("sub20dx20c", QWEN),       # 20d 的 adapter 在 20c 證據上
          "H": ("sub21c", QWEN),           # 21c：可訓練分類層
          "P": ("sub22", QWEN),            # 22：新 seed
          "F": ("sub22b", ["ERNIE-4.5-0.3B-PT", "Hunyuan-0.5B-Instruct"]),   # 22b：其他模型家族
          "X": ("sub22c", QWEN)}           # 22c：「改證據」的 refutes
S_PREFIX = "sub22cS"                       # 22c：M 組 adapter 逐句推論（原始逐句機率）
BASE = "aLMHP"

def find_output(name):   # 在 bert_student_output/ 或 past_submissions/ 找輸出檔；找不到回傳 None
    stem = re.match(r"submission-\d+[a-z]*", name).group()   # 'submission-20c-evidence.json' -> 'submission-20c'
    return next((p for p in (OUTPUT_DIR / name, OUTPUT_DIR / "past_submissions" / stem / name) if p.exists()), None)

def read_diag(tag):
    path = find_output(f"submission-{tag}-dev-diagnostics.json")
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))

for tag in ("22b", "22c"):
    while not NO_WAIT and read_diag(tag) is None:
        print(f"等待 submission {tag} 完成…", flush=True)
        time.sleep(300)
'''

DATA_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        return pd.read_json(file, lines=True)

dev_df, test_df = read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")[["id", "claim"]]
evidence_20c = json.loads(find_output("submission-20c-evidence.json").read_text(encoding="utf-8"))
assert evidence_20c["adopted"] and evidence_20c["dev_ids"] == list(dev_df["id"]) and evidence_20c["test_ids"] == list(test_df["id"])
dev_evidence_20c, test_evidence_20c = evidence_20c["dev_evidence"], evidence_20c["test_evidence"]
gold_ids = torch.tensor([label_to_id[label.upper()] for label in dev_df["label"]])
evidence_found = torch.tensor([
    row.label.upper() == "NOT ENOUGH INFO" or any(
        {(item[2], item[3]) for item in group} <= set(map(tuple, dev_evidence_20c[i][:EVIDENCE_TOP_K])) for group in row.evidence)
    for i, row in enumerate(dev_df.itertuples())])

def load_group(prefix, members):
    out = {}
    for short in members:
        files = glob.glob(str(PROBS_DIR / f"cls_probs_{prefix}_{short}_*.pt"))
        if not files:
            return None
        assert len(files) == 1, files
        out[short] = torch.load(files[0], map_location="cpu", weights_only=True)
    return out

group_probs = {}
for g, (prefix, members) in GROUPS.items():
    probs = load_group(prefix, members)
    if probs is not None:
        group_probs[g] = probs
    print(g, "組：", "已載入" if probs is not None else "沒有快取（不加入）", prefix)

# S 組：逐句機率 → 每題 max P(supports)、max P(refutes)、min P(NEI)，重新正規化；沒有證據句的題目用 M 組整段證據的機率（與 22c 相同）。
def aggregate(sentence_probs, owner, fallback):
    owner = torch.tensor(owner, dtype=torch.long)
    n = fallback.shape[0]
    sup = torch.full((n,), -1.0).scatter_reduce(0, owner, sentence_probs[:, 0], "amax")
    ref = torch.full((n,), -1.0).scatter_reduce(0, owner, sentence_probs[:, 1], "amax")
    nei = torch.full((n,), 2.0).scatter_reduce(0, owner, sentence_probs[:, 2], "amin")
    has = torch.zeros(n, dtype=torch.bool)
    has[owner] = True
    agg = torch.stack([sup, ref, nei], dim=1)
    out = fallback.clone()
    out[has] = (agg / agg.sum(dim=1, keepdim=True))[has]
    return out

raw_s = load_group(S_PREFIX, QWEN)
if raw_s is not None:
    owners = {split: [i for i, ev in enumerate(evidence) for _ in ev[:EVIDENCE_TOP_K]]
              for split, evidence in (("dev", dev_evidence_20c), ("test", test_evidence_20c))}
    group_probs["S"] = {}
    for short in QWEN:
        assert all(len(raw_s[short][split]) == len(owners[split]) for split in owners), "逐句機率的筆數與 20c 證據不符"
        group_probs["S"][short] = {split: aggregate(raw_s[short][split], owners[split], group_probs["M"][short][split]) for split in owners}
print("S 組：", "已載入" if raw_s is not None else "沒有快取（不加入）")
'''

EVAL_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
def group_mean(groups, split):
    return torch.stack([probs[split] for g in groups for probs in group_probs[g].values()]).mean(0)

def strict(groups):
    pred = group_mean(groups, "dev").argmax(1)
    return int(((pred == gold_ids) & evidence_found).sum())

def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]

# 1) 重現 submission 22：dev strict 與全部 6,000 個 test 標籤。
diag22 = read_diag("22")
sub22_strict = diag22[next(k for k in diag22 if k.startswith("submission 22（本次"))]["strict_hits"]
sub22_csv = pd.read_csv(find_output("submission-22.csv"))
assert strict(BASE) == sub22_strict, (strict(BASE), sub22_strict)
assert to_labels(group_mean(BASE, "test")) == sub22_csv["predicted_label"].tolist(), "無法重現 submission-22.csv 的標籤"
print(f"重現 submission 22：dev strict {sub22_strict}，test 6,000 個標籤完全相同。")

# 2) 事先固定的選擇：各組在自己那次實驗中「22＋該組」的 dev strict 必須嚴格高於 22。
def reported(tag, prefix):
    diag = read_diag(tag)
    if diag is None:
        return None
    key = next((k for k in diag if k.startswith(prefix)), None)
    return None if key is None else diag[key]["strict_hits"]

candidates = {"F": reported("22b", "submission 22b（本次"), "X": reported("22c", "22＋X（不含 S）"), "S": reported("22c", "22＋S（不含 X）")}
selected = ""
for g, value in candidates.items():
    if value is None or g not in group_probs:
        print(f"{g} 組：沒有結果，不加入")
        continue
    assert strict(BASE + g) == value, f"{g} 組：重算的 22＋{g}（{strict(BASE + g)}）與其實驗回報的 {value} 不同"
    use = value > sub22_strict
    selected += g if use else ""
    print(f"{g} 組：22＋{g} = {value}（22 為 {sub22_strict}）→ {'加入' if use else '不加入'}")
FINAL = BASE + selected
print("最終組合：", FINAL)

# 3) 參考：所有子集（不用來選擇）。
metrics = {"sub22_strict": sub22_strict, "candidates": candidates, "selected": selected, "final_groups": FINAL, "reference_subsets": {}}
available = [g for g in "FXS" if g in group_probs]
for r in range(len(available) + 1):
    for combo in itertools.combinations(available, r):
        groups = BASE + "".join(combo)
        metrics["reference_subsets"][groups] = value = strict(groups)
        print(f"  參考 {groups:10s} strict {value}")

final_dev = group_mean(FINAL, "dev").argmax(1)
hit = (final_dev == gold_ids) & evidence_found
base_hit = (group_mean(BASE, "dev").argmax(1) == gold_ids) & evidence_found
metrics["final"] = {"accuracy": (final_dev == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()), "cfever": hit.float().mean().item(),
                    "strict_fixed_vs_22": int((hit & ~base_hit).sum()), "strict_broken_vs_22": int((base_hit & ~hit).sum()),
                    "verifiable_complete_to_nei": int(((gold_ids != 2) & evidence_found & (final_dev == 2)).sum()),
                    "refutes_to_nei": int(((gold_ids == 1) & (final_dev == 2)).sum()),
                    "nei_to_refutes": int(((gold_ids == 2) & (final_dev == 1)).sum())}
print("最終：", metrics["final"])

# 4) 上傳門檻（動態，事先固定）。最終組合等於 22 時沒有新東西可上傳。
current_best = json.loads(CURRENT_BEST.read_text(encoding="utf-8"))
threshold = current_best["dev_strict"] + UPLOAD_MARGIN
upload = bool(selected) and metrics["final"]["strict_hits"] >= threshold
metrics["current_best"], metrics["upload_threshold"], metrics["upload"] = current_best, threshold, upload
print(f"目前最佳：{current_best['submission']}（dev strict {current_best['dev_strict']}）→ 門檻 {threshold}；",
      f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標（或與 22 相同）")
if upload and not NO_WAIT:
    CURRENT_BEST.write_text(json.dumps({"submission": EXPERIMENT_TAG, "dev_strict": metrics["final"]["strict_hits"], "public_lb": None,
                                        "margin": UPLOAD_MARGIN, "note": current_best.get("note", ""),
                                        "updated": f"{time.strftime('%Y-%m-%d %H:%M')} by {EXPERIMENT_TAG} (passed {threshold})"},
                                       ensure_ascii=False, indent=2), encoding="utf-8")
    print("本次成為新的目前最佳，已更新", CURRENT_BEST.name)
'''

CSV_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
def make_submission(groups):
    predictions = to_labels(group_mean(groups, "test"))
    return pd.DataFrame({"id": test_df["id"], "predicted_label": predictions,
                         "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                                                for label, evidence in zip(predictions, test_evidence_20c)]})

# 檢查：用同樣的程式產生 22 的 CSV，必須與 submission-22.csv 逐字相同（標籤與證據）。
check = make_submission(BASE)
assert check.astype(str).equals(sub22_csv.astype(str)), "重新產生的 22 CSV 與 submission-22.csv 不同"
print("重新產生的 22 CSV 與 submission-22.csv 逐字相同。")
submission = make_submission(FINAL)
output = OUTPUT_DIR / (f"{EXPERIMENT_TAG}-nowait-test.csv" if NO_WAIT else f"{EXPERIMENT_TAG}.csv")
submission.to_csv(output, index=False, encoding="utf-8")
synthetic = (test_df["id"] >= 32000).to_numpy()
different = (submission["predicted_label"] != sub22_csv["predicted_label"]).to_numpy()
metrics["test"] = {"file": output.name, "labels_changed_vs_sub22_real": int(different[~synthetic].sum()),
                   "labels_changed_vs_sub22_synthetic": int(different[synthetic].sum())}
print(output, "｜與 submission 22 不同的標籤：真實題", metrics["test"]["labels_changed_vs_sub22_real"], "、樣板題", metrics["test"]["labels_changed_vs_sub22_synthetic"])
diag_name = f"{EXPERIMENT_TAG}-nowait-test-dev-diagnostics.json" if NO_WAIT else f"{EXPERIMENT_TAG}-dev-diagnostics.json"
(OUTPUT_DIR / diag_name).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print("已儲存", diag_name)
'''

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 22d — 合併 22、22b、22c 的快取（不訓練、不用 GPU）

submission 22（public 0.90100）之後的兩個實驗各在 22 的最終組合上加了新的組：22b 的 F 組（ERNIE、Hunyuan，其他模型家族），
22c 的 X 組（「改證據」的 refutes）與 S 組（逐句驗證再彙整）。本次只讀取它們的機率快取並合併。

**事先固定的規則**（在 22b、22c 回報之前寫下）：

1. 先重現 submission 22：dev strict 與全部 6,000 個 test 標籤、整份 CSV 都必須完全相同。
2. 每一組只有在**它自己那次實驗**中「22＋該組」的 dev strict **嚴格高於** 22 時才加入（F：22b 的最終組合；X：22c 的「22＋X」；S：22c 的「22＋S」）。
3. 最終預測＝22 的組合＋所有加入的組。沒有任何一組加入時，最終預測就是 22（沒有新的東西可上傳）。
4. 上傳規則（動態）：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。其他子集只列出來參考，不用來選擇。
""")
md("## 1. 參數與等待 22b、22c\n\n`SUB22D_NO_WAIT=1` 是測試用：不等待，缺少的組不加入，輸出檔名加上 `-nowait-test`。")
code(PARAM_CELL)
md("## 2. 資料與機率快取")
code(DATA_CELL)
md("## 3. 重現 22、事先固定的選擇、上傳門檻")
code(EVAL_CELL)
md("## 4. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 22d

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22 的組合（20f 的 encoder、L、M、H、P 組），加上 22b／22c 中在各自實驗裡讓 22 進步的組，證據沿用 submission 20c。不另外訓練。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- 各組的方法與文獻見 submission 22、22b、22c 的 notebook。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
