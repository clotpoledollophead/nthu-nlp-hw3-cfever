# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission30d.ipynb: 28o's voters RE-READ 30c's evidence (inference only, labels may change).

Run after 30c (reads bert_student_output/data/evidence_30c.json). For every dev / test claim whose 5 evidence sentences
differ between 30c and 20c, the voters that read 20c's evidence are re-run on the new evidence with their SAVED weights:
  a (4 encoders, sub20fA), M (sub20d adapters), H (sub21c), P (sub22), W (sub24e), X (sub27bX), Y (sub27bY);
  L (sub20llm) reads 16b's evidence and its adapters were not saved: its probabilities stay as they are.
Every other claim keeps its cached probabilities. 24e = a+L+M+H+P+W, 27b = a+L+M+X+Y, 28o = 24e except where 24e says NEI and
27b does not (then 27b). Safety checks: (1) with the cached probabilities the rebuilt 28o labels must equal submission-28o.csv
exactly; (2) each reloaded model, re-run on 20c's evidence for 300 dev claims, must agree >= 98% with its cache.
Reports dev strict (30c evidence) for old vs new labels, REFUTES->NEI, and writes submission-30d.csv (new labels + 30c evidence).
Run from the project root:  python analysis/notebook_builders/build_nb30d.py [--force] [--out PATH]
"""
import json
import re
import sys
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission30d.ipynb")
src28o = json.loads(Path("past_notebooks/submission28/NLP_HW3_NTHU_115065538_submission28o.ipynb").read_text(encoding="utf-8"))
llm_cell = next("".join(c["source"]) for c in src28o["cells"] if c["cell_type"] == "code" and "def predict_llm" in "".join(c["source"]))
HELPERS = llm_cell[llm_cell.index("PROMPT_PREFIX = "):llm_cell.index("gold_ids = torch.tensor")]
assert "def encode_prompts" in HELPERS and "def answer_logits" in HELPERS and "def predict_llm" in HELPERS


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


SETUP = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
import csv, glob, json, math, os, random, re, time
from pathlib import Path
import numpy as np
import opencc
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from peft import PeftModel

OUTPUT_DIR = Path("bert_student_output")
PROBS_DIR, CLASSIFIER_DIR = OUTPUT_DIR / "cache/cls_probs", OUTPUT_DIR / "models/classifiers"
LLM_MEMBERS = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-0.6B"]
ENCODERS = ["hfl/chinese-roberta-wwm-ext-large", "hfl/chinese-macbert-large", "IDEA-CCNL/Erlangshen-Roberta-330M-NLI",
            "IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese"]
EVIDENCE_FIRST, T2S = {"IDEA-CCNL/Erlangshen-Roberta-330M-NLI"}, {"IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese"}
MAX_CONTEXT_TOKENS, MAX_CLAIM_TOKENS, LLM_INFER_BATCH, ENC_MAX_LEN = 512, 128, 16, 512
GROUPS_RERUN = {"M": ("sub20dx20c", "sub20d", "plain"), "H": ("sub21c", "sub21c", "H"), "P": ("sub22", "sub22", "H"),
                "W": ("sub24e", "sub24e", "H"), "X": ("sub27bX", "sub27bX", "H"), "Y": ("sub27bY", "sub27bY", "H")}
labels = ["supports", "refutes", "NOT ENOUGH INFO"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"
AMP_DTYPE = torch.bfloat16 if USE_AMP and torch.cuda.is_bf16_supported() else torch.float16
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]
dev, test = read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")
ev20c = json.loads((OUTPUT_DIR / "past_submissions/submission-20c/submission-20c-evidence.json").read_text(encoding="utf-8"))
ev30c = json.loads((OUTPUT_DIR / "data/evidence_30c.json").read_text(encoding="utf-8"))
assert ev20c["dev_ids"] == ev30c["dev_ids"] and ev20c["test_ids"] == ev30c["test_ids"]
old_ev = {"dev": [[tuple(e) for e in x[:5]] for x in ev20c["dev_evidence"]], "test": [[tuple(e) for e in x[:5]] for x in ev20c["test_evidence"]]}
new_ev = {"dev": [[tuple(e) for e in x[:5]] for x in ev30c["dev_evidence"]], "test": [[tuple(e) for e in x[:5]] for x in ev30c["test_evidence"]]}
changed = {sp: [n for n in range(len(old_ev[sp])) if old_ev[sp][n] != new_ev[sp][n]] for sp in ("dev", "test")}
print("證據改變的題目：dev", len(changed["dev"]), "／test", len(changed["test"]), "｜30c 採用：", ev30c.get("adopt"))
pages = {p for sp in old_ev for x in old_ev[sp] + new_ev[sp] for p, _ in x}
page_sentences = {}
with Path("wiki_pages.jsonl").open(encoding="utf-8") as f:
    for line in f:
        page = json.loads(line)
        if page["id"] in pages:
            page_sentences[page["id"]] = {int(r.split("\t")[0]): r.split("\t")[1].strip() for r in page["lines"].split("\n")
                                          if len(r.split("\t")) >= 2 and r.split("\t")[0].isdigit() and r.split("\t")[1].strip()}
base_title = lambda p: re.sub(r"_\(.*\)$", "", p).replace("_", " ").replace(" ", "")
def build_context(evidence):
    parts = []
    for page in dict.fromkeys(p for p, _ in evidence):
        ids = sorted(s for p, s in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(page_sentences[page][s] for s in ids if s in page_sentences.get(page, {})))
    return " ".join(parts)
claims = {"dev": [r["claim"] for r in dev], "test": [r["claim"] for r in test]}
gold_ids = torch.tensor([labels.index(r["label"]) if r["label"] in labels else labels.index(r["label"].lower()) for r in dev])
'''

HELPER_CELL = "# Written with help from Claude (Anthropic), a generative AI assistant.\n# 與 24e／28o 相同的 LLM prompt 與推論函式（逐字複製）。\n" + HELPERS

RERUN = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
cache_new = PROBS_DIR / "rerun_sub30d.pt"
def one(pattern):
    files = [f for f in glob.glob(str(PROBS_DIR / pattern)) if "smoke" not in f]
    assert len(files) == 1, (pattern, files)
    return torch.load(files[0], map_location="cpu", weights_only=True)
old = {"a": {m: one(f"cls_probs_sub20fA_{m.split('/')[-1]}_*.pt") for m in ENCODERS},
       "L": {m: one(f"cls_probs_sub20llm_{m.split('/')[-1]}_*.pt") for m in LLM_MEMBERS}}
for g, (cache_prefix, _, _) in GROUPS_RERUN.items():
    old[g] = {m: one(f"cls_probs_{cache_prefix}_{m.split('/')[-1]}_*.pt") for m in LLM_MEMBERS}

def contexts(sp, idx, which):
    return [build_context((new_ev if which == "new" else old_ev)[sp][n]) for n in idx]
check_idx = random.Random(0).sample(range(len(dev)), 300)
if cache_new.exists():
    new = torch.load(cache_new, map_location="cpu", weights_only=True)
else:
    new, started = {}, time.time()
    to_s = opencc.OpenCC("t2s").convert
    for m in ENCODERS:
        d = next(Path(p) for p in glob.glob(str(CLASSIFIER_DIR / f"cls_model_sub20fA_{m.split('/')[-1]}_*")))
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d).to(device).eval()
        def run(sp, idx, which):
            c, x = [claims[sp][n] for n in idx], contexts(sp, idx, which)
            if m in T2S:
                c, x = [to_s(t) for t in c], [to_s(t) for t in x]
            a, b = (x, c) if m in EVIDENCE_FIRST else (c, x)
            out = torch.empty(len(idx), 3)
            with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                for s in range(0, len(idx), 32):
                    enc = tok(a[s:s + 32], b[s:s + 32], truncation=True, padding=True, max_length=ENC_MAX_LEN, return_tensors="pt").to(device)
                    out[s:s + 32] = model(**enc).logits.float().softmax(-1).cpu()
            return out
        agree = (run("dev", check_idx, "old").argmax(1) == old["a"][m]["dev"][check_idx].argmax(1)).float().mean().item()
        print(f"a 組 {m}：重新推論與快取一致 {agree:.3f}", flush=True)
        assert agree >= 0.98
        new[f"a|{m}"] = {sp: run(sp, changed[sp], "new") for sp in ("dev", "test")}
        del model; torch.cuda.empty_cache()
    for g, (_, adapter_prefix, recipe) in GROUPS_RERUN.items():
        for m in LLM_MEMBERS:
            short = m.split("/")[-1]
            d = Path(next(p for p in glob.glob(str(CLASSIFIER_DIR / f"{adapter_prefix}_{short}_lora_*"))))
            tok = AutoTokenizer.from_pretrained(m)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(m, dtype=torch.float32).to(device)
            letter_ids = [tok.encode(x, add_special_tokens=False)[0] for x in "ABC"]
            if recipe == "H":
                model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False).to(device)
            model = PeftModel.from_pretrained(model, d).eval()
            answer_ids = torch.tensor(letter_ids, device=device)
            run = lambda sp, idx, which: predict_llm(model, tok, encode_prompts(tok, [claims[sp][n] for n in idx], contexts(sp, idx, which)), answer_ids)
            agree = (run("dev", check_idx, "old").argmax(1) == old[g][m]["dev"][check_idx].argmax(1)).float().mean().item()
            print(f"{g} 組 {m}：重新推論與快取一致 {agree:.3f}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
            assert agree >= 0.98
            new[f"{g}|{m}"] = {sp: run(sp, changed[sp], "new") for sp in ("dev", "test")}
            del model; torch.cuda.empty_cache()
    torch.save(new, cache_new)
    print(f"重新推論完成：{(time.time() - started) / 60:.1f} 分鐘")
'''

COMBINE = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
def probs(sp, use_new):
    groups = {}
    for g, members in old.items():
        groups[g] = {}
        for m, p in members.items():
            q = p[sp].clone()
            if use_new and f"{g}|{m}" in new:
                q[changed[sp]] = new[f"{g}|{m}"][sp]
            groups[g][m] = q
    mean = lambda gs: torch.stack([groups[g][m] for g in gs for m in groups[g]]).mean(0)
    p24, p27b = mean(["a", "L", "M", "H", "P", "W"]), mean(["a", "L", "M", "X", "Y"])
    rows = (p24.argmax(1) == 2) & (p27b.argmax(1) != 2)
    p24[rows] = p27b[rows]
    return p24
o28 = {r["id"]: r for r in csv.DictReader((OUTPUT_DIR / "past_submissions/submission-28o/submission-28o.csv").open(encoding="utf-8"))}
rebuilt = [labels[i] for i in probs("test", False).argmax(1).tolist()]
assert rebuilt == [o28[str(r["id"])]["predicted_label"] for r in test], "無法重現 submission-28o.csv 的標籤"
print("以快取重建的 28o 標籤與 submission-28o.csv 完全相同。")

def strict(pred, evs):
    hit = 0
    for n, r in enumerate(dev):
        g = r["label"].upper()
        ok = g == "NOT ENOUGH INFO" or any({(a[2], a[3]) for a in grp} <= set(evs[n]) for grp in r["evidence"])
        hit += int(ok and pred[n] == int(gold_ids[n]))
    return hit
old_pred, new_pred = probs("dev", False).argmax(1), probs("dev", True).argmax(1)
r2n = lambda p: int(((gold_ids == 1) & (p == 2)).sum())
n2r = lambda p: int(((gold_ids == 2) & (p == 1)).sum())
res = {"28o labels + 20c evidence": strict(old_pred.tolist(), old_ev["dev"]), "28o labels + 30c evidence": strict(old_pred.tolist(), new_ev["dev"]),
       "30d: re-read labels + 30c evidence": strict(new_pred.tolist(), new_ev["dev"])}
for k, v in res.items():
    print(f"{k}: dev strict {v}")
print("REFUTES→NEI：", r2n(old_pred), "→", r2n(new_pred), "｜NEI→REFUTES：", n2r(old_pred), "→", n2r(new_pred),
      "｜dev 標籤改變", int((old_pred != new_pred).sum()), "題，其中改對", int(((new_pred == gold_ids) & (old_pred != gold_ids)).sum()),
      "、改錯", int(((old_pred == gold_ids) & (new_pred != gold_ids)).sum()))
test_new = [labels[i] for i in probs("test", True).argmax(1).tolist()]
print("test 標籤改變：", sum(a != b for a, b in zip(test_new, rebuilt)))
with (OUTPUT_DIR / "submission-30d.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "predicted_label", "predicted_evidence"])
    for n, r in enumerate(test):
        lab = test_new[n]
        w.writerow([r["id"], lab, json.dumps([] if lab.upper() == "NOT ENOUGH INFO" else [list(e) for e in new_ev["test"][n]], ensure_ascii=False)])
(OUTPUT_DIR / "submission-30d-dev-diagnostics.json").write_text(json.dumps({"dev_strict": res, "refutes_to_nei": [r2n(old_pred), r2n(new_pred)],
    "changed_evidence": {sp: len(changed[sp]) for sp in changed}}, ensure_ascii=False, indent=1), encoding="utf-8")
print("寫出 submission-30d.csv")
'''

cells = [{"cell_type": "markdown", "metadata": {}, "source": """# CFEVER：Submission 30d — 28o 的投票者重新讀 30c 的證據

在 30c 之後執行。證據在 30c 與 20c 不同的題目上，用**已存的權重**重新推論讀 20c 證據的投票者（a、M、H、P、W、X、Y；L 讀 16b 的證據且沒有存 adapter，維持原本的機率），
其餘題目沿用快取。24e＝a＋L＋M＋H＋P＋W、27b＝a＋L＋M＋X＋Y、28o＝24e（24e 判 NEI 而 27b 不是時用 27b）。
檢查：以快取重建的 28o 標籤必須與 submission-28o.csv 完全相同；每個重新載入的模型在 20c 證據上必須與快取一致 ≥ 98%。
""".splitlines(keepends=True)}, code(SETUP), code(HELPER_CELL), code(RERUN), code(COMBINE)]
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "nlp-hw3", "language": "python", "name": "nlp-hw3"}}, "nbformat": 4, "nbformat_minor": 5}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
