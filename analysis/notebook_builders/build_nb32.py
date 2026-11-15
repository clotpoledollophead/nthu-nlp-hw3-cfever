# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission32.ipynb: test-time augmentation with a second evidence order (inference only).

28o's voters that read 20c's evidence (a = 4 encoders sub20fA; M, H, P, W, X, Y = LoRA mini LLMs) are re-run with their SAVED
weights on the same 5 evidence sentences with the PAGE ORDER REVERSED (sentences inside a page stay in page order, so the
text still reads naturally). Each member's probability = mean of the original order (cache) and the reversed order.
Small LMs are sensitive to input order (Lu et al. 2022; Zhao et al. 2021), and a 512-token cut now drops a different page.
L (sub20llm) reads 16b's evidence and its adapters were not saved: it keeps its cached probabilities.
Fixed in advance: primary = 28o rule on the averaged probabilities (24e, except where 24e says NEI and 27b does not -> 27b).
Also reported: 24e and 27b with the averaged probabilities, and reversed order alone.
Safety checks: rebuilt 28o labels (cache only) must equal submission-28o.csv; each reloaded model must agree >= 98% with its
cache on 300 dev claims in the ORIGINAL order.
Run from the project root:  python analysis/notebook_builders/build_nb32.py [--force] [--out PATH]
"""
import json
import re
import sys
from pathlib import Path

sys.argv_backup = list(sys.argv)
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission32.ipynb")
src = Path("analysis/notebook_builders/build_nb30d.py").read_text(encoding="utf-8")
ns = {}
exec(src[:src.index("cells = [")].replace('OUT = Path(sys.argv', 'OUT_UNUSED = (sys.argv') , ns)   # SETUP / HELPER_CELL from 30d
SETUP, HELPER_CELL = ns["SETUP"], ns["HELPER_CELL"]


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


SETUP = swap(SETUP, 'ev30c = json.loads((OUTPUT_DIR / "data/evidence_30c.json").read_text(encoding="utf-8"))\n'
             'assert ev20c["dev_ids"] == ev30c["dev_ids"] and ev20c["test_ids"] == ev30c["test_ids"]\n', "")
SETUP = swap(SETUP, 'new_ev = {"dev": [[tuple(e) for e in x[:5]] for x in ev30c["dev_evidence"]], "test": [[tuple(e) for e in x[:5]] for x in ev30c["test_evidence"]]}\n'
             'changed = {sp: [n for n in range(len(old_ev[sp])) if old_ev[sp][n] != new_ev[sp][n]] for sp in ("dev", "test")}\n'
             'print("證據改變的題目：dev", len(changed["dev"]), "／test", len(changed["test"]), "｜30c 採用：", ev30c.get("adopt"))\n'
             'pages = {p for sp in old_ev for x in old_ev[sp] + new_ev[sp] for p, _ in x}\n',
             'pages = {p for sp in old_ev for x in old_ev[sp] for p, _ in x}\n')
SETUP = swap(SETUP, 'def build_context(evidence):\n    parts = []\n    for page in dict.fromkeys(p for p, _ in evidence):',
             'def build_context(evidence, reverse=False):\n    parts = []\n    order = list(dict.fromkeys(p for p, _ in evidence))\n'
             '    for page in (order[::-1] if reverse else order):')
SETUP += r'''
multi = {sp: sum(build_context(x) != build_context(x, True) for x in old_ev[sp]) for sp in ("dev", "test")}
print("頁面順序反轉後輸入有改變的題目：dev", multi["dev"], "／test", multi["test"])
'''

RERUN = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
cache_rev = PROBS_DIR / "rerun_sub32_reversed.pt"
def one(pattern):
    files = [f for f in glob.glob(str(PROBS_DIR / pattern)) if "smoke" not in f]
    assert len(files) == 1, (pattern, files)
    return torch.load(files[0], map_location="cpu", weights_only=True)
old = {"a": {m: one(f"cls_probs_sub20fA_{m.split('/')[-1]}_*.pt") for m in ENCODERS},
       "L": {m: one(f"cls_probs_sub20llm_{m.split('/')[-1]}_*.pt") for m in LLM_MEMBERS}}
for g, (cache_prefix, _, _) in GROUPS_RERUN.items():
    old[g] = {m: one(f"cls_probs_{cache_prefix}_{m.split('/')[-1]}_*.pt") for m in LLM_MEMBERS}

ALL = {sp: list(range(len(old_ev[sp]))) for sp in ("dev", "test")}
def contexts(sp, idx, reverse):
    return [build_context(old_ev[sp][n], reverse) for n in idx]
check_idx = random.Random(0).sample(range(len(dev)), 300)
if cache_rev.exists():
    rev = torch.load(cache_rev, map_location="cpu", weights_only=True)
else:
    rev, started = {}, time.time()
    to_s = opencc.OpenCC("t2s").convert
    for m in ENCODERS:
        d = next(Path(p) for p in glob.glob(str(CLASSIFIER_DIR / f"cls_model_sub20fA_{m.split('/')[-1]}_*")))
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d).to(device).eval()
        def run(sp, idx, reverse):
            c, x = [claims[sp][n] for n in idx], contexts(sp, idx, reverse)
            if m in T2S:
                c, x = [to_s(t) for t in c], [to_s(t) for t in x]
            a, b = (x, c) if m in EVIDENCE_FIRST else (c, x)
            out = torch.empty(len(idx), 3)
            with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                for s in range(0, len(idx), 32):
                    enc = tok(a[s:s + 32], b[s:s + 32], truncation=True, padding=True, max_length=ENC_MAX_LEN, return_tensors="pt").to(device)
                    out[s:s + 32] = model(**enc).logits.float().softmax(-1).cpu()
            return out
        agree = (run("dev", check_idx, False).argmax(1) == old["a"][m]["dev"][check_idx].argmax(1)).float().mean().item()
        print(f"a 組 {m}：原順序重新推論與快取一致 {agree:.3f}", flush=True)
        assert agree >= 0.98
        rev[f"a|{m}"] = {sp: run(sp, ALL[sp], True) for sp in ("dev", "test")}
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
            run = lambda sp, idx, reverse: predict_llm(model, tok, encode_prompts(tok, [claims[sp][n] for n in idx], contexts(sp, idx, reverse)), answer_ids)
            agree = (run("dev", check_idx, False).argmax(1) == old[g][m]["dev"][check_idx].argmax(1)).float().mean().item()
            print(f"{g} 組 {m}：原順序重新推論與快取一致 {agree:.3f}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
            assert agree >= 0.98
            rev[f"{g}|{m}"] = {sp: run(sp, ALL[sp], True) for sp in ("dev", "test")}
            del model; torch.cuda.empty_cache()
    torch.save(rev, cache_rev)
    print(f"反轉順序推論完成：{(time.time() - started) / 60:.1f} 分鐘")
'''

COMBINE = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
G24E, G27B = ["a", "L", "M", "H", "P", "W"], ["a", "L", "M", "X", "Y"]
def member(g, m, sp, mode):   # mode: "orig"（快取）、"rev"（反轉順序）、"tta"（兩者平均）
    p = old[g][m][sp].float()
    if f"{g}|{m}" not in rev or mode == "orig":
        return p
    q = rev[f"{g}|{m}"][sp].float()
    return q if mode == "rev" else (p + q) / 2
def mean(gs, sp, mode):
    return torch.stack([member(g, m, sp, mode) for g in gs for m in old[g]]).mean(0)
def rule_o(sp, mode):
    p24, p27b = mean(G24E, sp, mode), mean(G27B, sp, mode)
    rows = (p24.argmax(1) == 2) & (p27b.argmax(1) != 2)
    p24[rows] = p27b[rows]
    return p24
o28 = {r["id"]: r for r in csv.DictReader((OUTPUT_DIR / "past_submissions/submission-28o/submission-28o.csv").open(encoding="utf-8"))}
rebuilt = [labels[i] for i in rule_o("test", "orig").argmax(1).tolist()]
assert rebuilt == [o28[str(r["id"])]["predicted_label"] for r in test], "無法重現 submission-28o.csv 的標籤"
print("以快取重建的 28o 標籤與 submission-28o.csv 完全相同。")

def strict(pred):
    hit = 0
    for n, r in enumerate(dev):
        g = r["label"].upper()
        ok = g == "NOT ENOUGH INFO" or any({(a[2], a[3]) for a in grp} <= set(old_ev["dev"][n]) for grp in r["evidence"])
        hit += int(ok and pred[n] == int(gold_ids[n]))
    return hit
r2n = lambda p: int(((gold_ids == 1) & (p == 2)).sum())
n2r = lambda p: int(((gold_ids == 2) & (p == 1)).sum())
res = {}
for name, fn in (("24e", lambda sp, mode: mean(G24E, sp, mode)), ("27b", lambda sp, mode: mean(G27B, sp, mode)), ("28o", rule_o)):
    for mode in ("orig", "rev", "tta"):
        pred = fn("dev", mode).argmax(1)
        res[f"{name} {mode}"] = {"strict": strict(pred.tolist()), "refutes_to_nei": r2n(pred), "nei_to_refutes": n2r(pred)}
        print(f"{name:4s} {mode:4s}: dev strict {res[f'{name} {mode}']['strict']}  refutes→NEI {r2n(pred)}  NEI→refutes {n2r(pred)}")
for g in old:
    for m in old[g]:
        if f"{g}|{m}" in rev:
            acc = {mode: (member(g, m, "dev", mode).argmax(1) == gold_ids).float().mean().item() for mode in ("orig", "rev", "tta")}
            print(f"  {g} {m.split('/')[-1]:38s} dev Accuracy 原 {acc['orig']:.4f} 反 {acc['rev']:.4f} 平均 {acc['tta']:.4f}")
old_pred, new_pred = rule_o("dev", "orig").argmax(1), rule_o("dev", "tta").argmax(1)
print("28o → 32：dev 標籤改變", int((old_pred != new_pred).sum()), "題，其中改對", int(((new_pred == gold_ids) & (old_pred != gold_ids)).sum()),
      "、改錯", int(((old_pred == gold_ids) & (new_pred != gold_ids)).sum()))
test_new = [labels[i] for i in rule_o("test", "tta").argmax(1).tolist()]
synthetic = [r["id"] >= 32000 for r in test]
print("test 標籤改變：真實題", sum(a != b and not s for a, b, s in zip(test_new, rebuilt, synthetic)),
      "、樣板題", sum(a != b and s for a, b, s in zip(test_new, rebuilt, synthetic)))
best = json.loads((OUTPUT_DIR / "current_best.json").read_text(encoding="utf-8"))
print(f"目前最佳：{best['submission']}（dev strict {best['dev_strict']}）→ 門檻 {best['dev_strict'] + 15}；32 = {res['28o tta']['strict']}",
      "達標" if res["28o tta"]["strict"] >= best["dev_strict"] + 15 else "未達標")
with (OUTPUT_DIR / "submission-32.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "predicted_label", "predicted_evidence"])
    for n, r in enumerate(test):
        lab = test_new[n]
        w.writerow([r["id"], lab, json.dumps([] if lab.upper() == "NOT ENOUGH INFO" else [list(e) for e in old_ev["test"][n]], ensure_ascii=False)])
(OUTPUT_DIR / "submission-32-dev-diagnostics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("寫出 submission-32.csv")
'''


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


cells = [{"cell_type": "markdown", "metadata": {}, "source": """# CFEVER：Submission 32 — 兩種證據順序（test-time augmentation）

只推論、不訓練。28o 中讀 20c 證據的投票者（a、M、H、P、W、X、Y）用**已存的權重**再讀一次同樣的 5 句證據，但**頁面順序反轉**
（同一頁內的句子仍照原本順序），每個模型的機率取原順序（快取）與反轉順序的平均。小型語言模型對輸入順序敏感（Lu et al., 2022；Zhao et al., 2021），
而且 512 token 截斷時被截掉的頁面也不同。L 組讀 16b 的證據且沒有存 adapter，維持原本的機率。

**事先固定**：主要結果＝平均後的機率套用 28o 的規則（24e 判 NEI 而 27b 不是時用 27b）。
檢查：以快取重建的 28o 標籤必須與 submission-28o.csv 完全相同；每個重新載入的模型在原順序上必須與快取一致 ≥ 98%。
""".splitlines(keepends=True)}, code(SETUP), code(HELPER_CELL), code(RERUN), code(COMBINE)]
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "nlp-hw3", "language": "python", "name": "nlp-hw3"}}, "nbformat": 4, "nbformat_minor": 5}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
