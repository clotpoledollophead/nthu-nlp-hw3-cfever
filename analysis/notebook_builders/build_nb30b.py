# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission30b.ipynb: retrieve up to 8 evidence sentences, keep the 5 the label model USED.

Run after 30 (reads bert_student_output/data/expanded_evidence_30.json). For every claim predicted SUPPORTS or REFUTES:
  candidates (<= 8) = 20c's 5 sentences + the sentences 30 picks for slots 4-5 (reference arm) and slot 5 (primary arm);
  a label model (24e's a-group chinese-roberta-wwm-ext-large, sub20fA, weights saved) reads all candidates
  (context built as in training: grouped by page, page title first, original line order);
  leave-one-out: drop each candidate in turn and measure how much the probability of the PREDICTED label falls
  (the "erasure" view of rationales, DeYoung et al. 2020 ERASER);
  output = the 5 candidates whose removal hurts most (ties: 20c order). NEI predictions output no evidence.
Labels are NOT changed: dev uses 29e's labels for scoring; the test CSV uses 28o's labels (a final pick) with the new
evidence. Predeclared; judged on dev (complete evidence and strict, fixed vs broken against 20c's evidence).
Run from the project root:  python analysis/notebook_builders/build_nb30b.py [--force] [--out PATH]
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission30b.ipynb")


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


cells = [md("""
# CFEVER：Submission 30b — 先取最多 8 句證據，再保留標籤模型「用到」的 5 句

在 30 之後執行（讀取 `bert_student_output/data/expanded_evidence_30.json`）。對每一題判為 supports／refutes 的 claim：
- 候選句（≤ 8）＝ 20c 的 5 句 ＋ 30 為第 4、5 句（參考）與第 5 句（主要）選出的句子；
- 標籤模型（24e 的 a 組 `chinese-roberta-wwm-ext-large`，sub20fA，權重已存）讀全部候選句（依頁面分組、頁面標題在前、原始句序，與訓練時相同）；
- **逐句移除**：每次拿掉一句，看「預測標籤」的機率下降多少（ERASER，DeYoung et al. 2020 的 erasure 觀點）；
- 輸出：拿掉後下降最多的 5 句（同分依 20c 的順序）。NEI 不輸出證據。

**標籤完全不變**：dev 用 29e 的標籤計分；test 的 CSV 用 28o（最終提交之一）的標籤配上新的證據。事先固定；以 dev 判斷（證據完整、strict，與 20c 的證據比較救回／失去）。
"""), code(r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
import csv, json, re, time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

OUTPUT_DIR = Path("bert_student_output")
MODEL_DIR = next(OUTPUT_DIR.glob("models/classifiers/cls_model_sub20fA_chinese-roberta-wwm-ext-large_*"))
MAX_CANDIDATES, KEEP, MAX_LENGTH, BATCH = 8, 5, 512, 32   # 事先固定
LABELS = ["supports", "refutes", "NOT ENOUGH INFO"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]
dev, test = read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")
ev20c = json.loads((OUTPUT_DIR / "past_submissions/submission-20c/submission-20c-evidence.json").read_text(encoding="utf-8"))
ex30 = json.loads((OUTPUT_DIR / "data/expanded_evidence_30.json").read_text(encoding="utf-8"))
assert ev20c["dev_ids"] == ex30["dev_ids"] == [r["id"] for r in dev] and ev20c["test_ids"] == ex30["test_ids"] == [r["id"] for r in test]
arm_names = list(ex30["arms"])
print("30 的選項：", arm_names, "；模型：", MODEL_DIR.name)

def candidates(split, n):
    out = []
    for name in ("20c", "slot 5 re-chosen (primary)", "slots 4-5 re-chosen (reference)"):
        for p, s in ex30["arms"][name][split][n]:
            if (p, s) not in out:
                out.append((p, s))
    return out[:MAX_CANDIDATES]
cands = {sp: [candidates(sp, n) for n in range(len(rows))] for sp, rows in (("dev", dev), ("test", test))}
print("每題候選句數（dev）：", {k: sum(len(c) == k for c in cands["dev"]) for k in range(5, 9)})
'''), code(r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 標籤：dev ＝ 29e（逐題預測由 29e 的 notebook 重建）；test ＝ 28o 的 CSV。
def dev_labels_29e():
    path = OUTPUT_DIR / "data/dev_predictions_29e.json"
    return json.loads(path.read_text(encoding="utf-8"))["pred"]
dev_pred = dev_labels_29e()
o28 = {r["id"]: r for r in csv.DictReader((OUTPUT_DIR / "past_submissions/submission-28o/submission-28o.csv").open(encoding="utf-8"))}
test_pred = [o28[str(r["id"])]["predicted_label"] for r in test]
labels_of = {"dev": dev_pred, "test": test_pred}

pages = {p for sp in cands for c in cands[sp] for p, _ in c}
sent = {}
with Path("wiki_pages.jsonl").open(encoding="utf-8") as f:
    for line in f:
        page = json.loads(line)
        if page["id"] in pages:
            sent[page["id"]] = {int(r.split("\t")[0]): r.split("\t")[1].strip() for r in page["lines"].split("\n")
                                if len(r.split("\t")) >= 2 and r.split("\t")[0].isdigit() and r.split("\t")[1].strip()}
title = lambda p: re.sub(r"_\(.*\)$", "", p).replace("_", " ").replace(" ", "")

def build_context(evidence):
    parts = []
    for page in dict.fromkeys(p for p, _ in evidence):
        ids = sorted(s for p, s in evidence if p == page)
        parts.append(title(page) + "：" + " ".join(sent.get(page, {}).get(s, "") for s in ids))
    return " ".join(parts)
'''), code(r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 逐句移除：全部候選句一次＋每次拿掉一句；記錄預測標籤機率的下降。結果存成快取。
cache = OUTPUT_DIR / "cache/cls_probs/loo_sub30b.json"
claims_of = {"dev": [r["claim"] for r in dev], "test": [r["claim"] for r in test]}
jobs = []   # (split, n, dropped index or -1)
for sp in ("dev", "test"):
    for n, c in enumerate(cands[sp]):
        if labels_of[sp][n].upper() != "NOT ENOUGH INFO" and len(c) > KEEP:
            jobs += [(sp, n, -1)] + [(sp, n, k) for k in range(len(c))]
print("要評分的輸入：", len(jobs))
if cache.exists():
    probs = json.loads(cache.read_text())
    assert len(probs) == len(jobs)
else:
    started = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()
    firsts = [claims_of[sp][n] for sp, n, _ in jobs]
    seconds = [build_context([e for j, e in enumerate(cands[sp][n]) if j != k]) for sp, n, k in jobs]
    order = sorted(range(len(jobs)), key=lambda i: len(seconds[i]))
    probs = [None] * len(jobs)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for s in range(0, len(order), BATCH):
            ids = order[s:s + BATCH]
            enc = tok([firsts[i] for i in ids], [seconds[i] for i in ids], truncation=True, padding=True, max_length=MAX_LENGTH,
                      return_tensors="pt").to(device)
            out = model(**enc).logits.float().softmax(-1).cpu().tolist()
            for i, p in zip(ids, out):
                probs[i] = p
            if (s // BATCH) % 500 == 0:
                print(f"  {s + len(ids)}/{len(jobs)}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
    cache.write_text(json.dumps(probs))
    print(f"完成：{(time.time() - started) / 60:.1f} 分鐘")
'''), code(r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
full, drop = {}, {}
for (sp, n, k), p in zip(jobs, probs):
    y = LABELS.index(labels_of[sp][n]) if labels_of[sp][n] in LABELS else LABELS.index(labels_of[sp][n].lower())
    if k < 0:
        full[(sp, n)] = p[y]
    else:
        drop.setdefault((sp, n), {})[k] = p[y]
selected = {}
for sp in ("dev", "test"):
    out = []
    for n, c in enumerate(cands[sp]):
        if labels_of[sp][n].upper() == "NOT ENOUGH INFO":
            out.append([])
        elif len(c) <= KEEP:
            out.append([list(e) for e in c])
        else:
            scores = [(full[(sp, n)] - drop[(sp, n)][k], -k) for k in range(len(c))]   # 下降越多越重要；同分依 20c 的順序
            keep = sorted(range(len(c)), key=lambda k: scores[k], reverse=True)[:KEEP]
            out.append([list(c[k]) for k in sorted(keep)])
    selected[sp] = out

def hits(evidence_lists, labels):
    complete, strict = [], []
    for n, (row, ev) in enumerate(zip(dev, evidence_lists)):
        gold = row["label"].upper()
        ok = gold == "NOT ENOUGH INFO" or any({(a[2], a[3]) for a in g} <= set(map(tuple, ev[:5])) for g in row["evidence"])
        complete.append(ok)
        strict.append(ok and labels[n].upper() == gold)
    return complete, strict
base_ev = [[list(e) for e in x[:5]] for x in ev20c["dev_evidence"]]
b_complete, b_strict = hits(base_ev, dev_pred)
results = {}
for name, evs in (("20c", base_ev), ("30 primary", ex30["arms"]["slot 5 re-chosen (primary)"]["dev"]),
                  ("30 reference", ex30["arms"]["slots 4-5 re-chosen (reference)"]["dev"]), ("30b (leave-one-out)", selected["dev"])):
    c, s = hits(evs, dev_pred)
    results[name] = {"strict": sum(s), "fixed": sum(a and not b for a, b in zip(s, b_strict)), "broken": sum(b and not a for a, b in zip(s, b_strict))}
    print(f"{name}: dev strict（29e 的標籤）{sum(s)}；相對 20c 救回 {results[name]['fixed']}、失去 {results[name]['broken']}")
(OUTPUT_DIR / "data/evidence_30b.json").write_text(json.dumps({"dev_ids": ev20c["dev_ids"], "test_ids": ev20c["test_ids"],
    "dev_evidence": selected["dev"], "test_evidence": selected["test"], "dev_results": results}, ensure_ascii=False), encoding="utf-8")
with (OUTPUT_DIR / "submission-30b.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "predicted_label", "predicted_evidence"])
    changed = 0
    for n, r in enumerate(test):
        old = o28[str(r["id"])]
        ev = selected["test"][n] if old["predicted_label"].upper() != "NOT ENOUGH INFO" else []
        new = json.dumps(ev, ensure_ascii=False)
        changed += sorted(map(tuple, json.loads(old["predicted_evidence"] or "[]"))) != sorted(map(tuple, ev))
        w.writerow([r["id"], old["predicted_label"], new])
print("寫出 submission-30b.csv（28o 的標籤）；證據與 28o 不同的 test 題目：", changed)
''')]

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "nlp-hw3", "language": "python", "name": "nlp-hw3"}},
            "nbformat": 4, "nbformat_minor": 5}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
