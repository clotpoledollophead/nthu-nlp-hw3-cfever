# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission31.ipynb: a learned combiner (stacking) over every cached group (CPU, no training of LMs).

24e / 28o average the groups' probabilities with fixed equal weights. 31 fits a multinomial logistic regression (L2) on the
groups' cached probabilities instead (stacking, Wolpert 1992). It is fitted on dev, so it is judged ONLY by out-of-fold dev
strict: 5-fold stratified CV repeated with 3 fold seeds, the L2 strength chosen by an inner 5-fold CV inside each training fold.
Fixed in advance:
  primary  = features: log of the group-mean probabilities of a, L, M, H, P, W, K, X, Y (27) + the logit of the
             REFUTES-vs-NEI specialists 28b, 28d, 28h, 28j, 28k, 28m (6), standardized.
  also     = the same with only 28o's groups (a, L, M, H, P, W, X, Y; no K, no specialists).
  test     = refit on all of dev (L2 by 5-fold CV) and applied to the REAL test claims (id < 32000) only; template claims
             (id >= 32000, not like dev) keep 28o's labels. Evidence = 20c's (same as 28o). Writes submission-31.csv.
Run from the project root:  python analysis/notebook_builders/build_nb31.py [--force] [--out PATH]
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission31.ipynb")

SETUP = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
import csv, glob, json, random
from pathlib import Path
import torch

OUTPUT_DIR = Path("bert_student_output")
PROBS_DIR = OUTPUT_DIR / "cache/cls_probs"
labels = ["supports", "refutes", "NOT ENOUGH INFO"]
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]
dev, test = read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")
gold = torch.tensor([labels.index(r["label"]) if r["label"] in labels else labels.index(r["label"].lower()) for r in dev])
ev20c = json.loads((OUTPUT_DIR / "past_submissions/submission-20c/submission-20c-evidence.json").read_text(encoding="utf-8"))
dev_ev = [[tuple(e) for e in x[:5]] for x in ev20c["dev_evidence"]]
test_ev = [[list(e) for e in x[:5]] for x in ev20c["test_evidence"]]
found = torch.tensor([r["label"].upper() == "NOT ENOUGH INFO" or any({(a[2], a[3]) for a in g} <= set(dev_ev[n]) for g in r["evidence"])
                      for n, r in enumerate(dev)])
strict = lambda pred: int(((pred == gold) & found).sum())

GROUPS = {"a": "sub20fA", "L": "sub20llm", "M": "sub20dx20c", "H": "sub21c", "P": "sub22", "W": "sub24e", "K": "sub26b",
          "X": "sub27bX", "Y": "sub27bY"}
SPECS = {"28b": "sub28bS", "28d": "sub28dT", "28h": "sub28hS", "28j": "sub28jS", "28k": "sub28kS", "28m": "sub28mS"}
def load(prefix):
    files = sorted(f for f in glob.glob(str(PROBS_DIR / f"cls_probs_{prefix}_*.pt")) if "smoke" not in f)
    assert files, prefix
    return [torch.load(f, map_location="cpu", weights_only=True) for f in files]
members = {g: load(p) for g, p in GROUPS.items()}
specs = {s: load(p) for s, p in SPECS.items()}
print({g: len(v) for g, v in members.items()}, {s: len(v) for s, v in specs.items()})
group_mean = lambda g, sp: torch.stack([x[sp].float() for x in members[g]]).mean(0)
flat_mean = lambda gs, sp: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)

def rule_28o(sp):
    p24, p27b = flat_mean("aLMHPW", sp), flat_mean("aLMXY", sp)
    rows = (p24.argmax(1) == 2) & (p27b.argmax(1) != 2)
    p24[rows] = p27b[rows]
    return p24
o28 = {r["id"]: r["predicted_label"] for r in csv.DictReader((OUTPUT_DIR / "past_submissions/submission-28o/submission-28o.csv").open(encoding="utf-8"))}
o28_test = [o28[str(r["id"])] for r in test]
assert [labels[i] for i in rule_28o("test").argmax(1).tolist()] == o28_test, "無法重現 submission-28o.csv"
base = {"24e": strict(flat_mean("aLMHPW", "dev").argmax(1)), "27b": strict(flat_mean("aLMXY", "dev").argmax(1)), "28o": strict(rule_28o("dev").argmax(1))}
print("固定平均（沒有在 dev 上擬合）：", base)
assert base["28o"] == 2348
'''

FIT = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
def features(groups, spec_names, sp):
    cols = [group_mean(g, sp).clamp_min(1e-6).log() for g in groups]
    for s in spec_names:
        q = torch.stack([x[sp].float() for x in specs[s]]).mean(0).clamp(1e-6, 1 - 1e-6)
        cols.append((q.log() - (1 - q).log()).unsqueeze(1))
    return torch.cat(cols, 1)

def fit(X, y, lam):
    W = torch.zeros(X.shape[1], 3, requires_grad=True)
    b = torch.zeros(3, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=300, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ W + b, y) + lam * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()

def folds(idx, y, k, seed):
    rng, out = random.Random(seed), [[] for _ in range(k)]
    for c in range(3):
        rows = [i for i in idx if y[i] == c]
        rng.shuffle(rows)
        for j, i in enumerate(rows):
            out[j % k].append(i)
    return out

LAMS = [1e-4, 1e-3, 1e-2, 1e-1]
def choose_lam(X, y, idx):
    acc = {}
    for lam in LAMS:
        hit = 0
        for f in folds(idx, y.tolist(), 5, 123):
            fs = set(f)
            tr = [i for i in idx if i not in fs]
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            W, b = fit((X[tr] - mu) / sd, y[tr], lam)
            hit += int((((X[f] - mu) / sd @ W + b).argmax(1) == y[f]).sum())
        acc[lam] = hit
    return max(acc, key=acc.get)

def oof(X, seed):
    pred, lams = torch.empty(len(dev), dtype=torch.long), []
    allidx = list(range(len(dev)))
    for f in folds(allidx, gold.tolist(), 5, seed):
        fs = set(f)
        tr = [i for i in allidx if i not in fs]
        lam = choose_lam(X, gold, tr); lams.append(lam)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        W, b = fit((X[tr] - mu) / sd, gold[tr], lam)
        pred[f] = (((X[f] - mu) / sd) @ W + b).argmax(1)
    return pred, lams

ARMS = {"31（全部組＋專家）": ("aLMHPWKXY", list(SPECS)), "只用 28o 的組": ("aLMHPWXY", [])}
r2n = lambda p: int(((gold == 1) & (p == 2)).sum())
res = {}
for name, (groups, sn) in ARMS.items():
    X = features(groups, sn, "dev")
    runs = []
    for seed in (0, 1, 2):
        pred, lams = oof(X, seed)
        runs.append({"strict": strict(pred), "refutes_to_nei": r2n(pred), "lams": lams})
        print(f"{name} fold seed {seed}: out-of-fold dev strict {runs[-1]['strict']}  refutes→NEI {runs[-1]['refutes_to_nei']}  L2 {lams}", flush=True)
    res[name] = {"runs": runs, "mean_strict": sum(r["strict"] for r in runs) / 3}
    print(f"  → 平均 {res[name]['mean_strict']:.1f}（28o 2348、門檻 2363）")
'''

FINAL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
PRIMARY = "31（全部組＋專家）"
groups, sn = ARMS[PRIMARY]
Xd, Xt = features(groups, sn, "dev"), features(groups, sn, "test")
lam = choose_lam(Xd, gold, list(range(len(dev))))
mu, sd = Xd.mean(0), Xd.std(0) + 1e-6
W, b = fit((Xd - mu) / sd, gold, lam)
names = [f"{g}:{l[:3]}" for g in groups for l in labels] + [f"spec {s}" for s in sn]
print("全部 dev 擬合的 L2：", lam, "｜權重（standardized，S/R/N）：")
for n_, w in zip(names, W.tolist()):
    print(f"  {n_:12s} " + " ".join(f"{v:+.2f}" for v in w))
test_pred = [labels[i] for i in (((Xt - mu) / sd) @ W + b).argmax(1).tolist()]
real = [r["id"] < 32000 for r in test]
final = [p if is_real else o for p, o, is_real in zip(test_pred, o28_test, real)]
print("test 與 28o 不同：真實題", sum(a != b for a, b, r_ in zip(final, o28_test, real) if r_),
      "｜若樣板題也套用會再改變", sum(a != b for a, b, r_ in zip(test_pred, o28_test, real) if not r_))
print("test 標籤分布 28o：", {l: o28_test.count(l) for l in labels}, "→ 31：", {l: final.count(l) for l in labels})
passed = res[PRIMARY]["mean_strict"] >= 2363
print("提交規則（out-of-fold 平均 ≥ 2363）：", "達標" if passed else "未達標")
with (OUTPUT_DIR / "submission-31.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "predicted_label", "predicted_evidence"])
    for n, r in enumerate(test):
        w.writerow([r["id"], final[n], json.dumps([] if final[n].upper() == "NOT ENOUGH INFO" else test_ev[n], ensure_ascii=False)])
(OUTPUT_DIR / "submission-31-dev-diagnostics.json").write_text(json.dumps({"fixed_average": base, "stacking": res, "final_lam": lam,
    "passed": passed}, ensure_ascii=False, indent=1), encoding="utf-8")
print("寫出 submission-31.csv")
'''


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


cells = [{"cell_type": "markdown", "metadata": {}, "source": """# CFEVER：Submission 31 — 學習的組合方式（stacking）

24e／28o 以固定的相同權重平均各組機率。本次改用 multinomial logistic regression（L2）學習如何組合所有已快取的組（Wolpert, 1992）。
因為是在 dev 上擬合，**只用 out-of-fold 的 dev strict 評估**：5-fold stratified CV、3 個 fold seed，L2 強度在每個訓練 fold 內再用 5-fold CV 選。

**事先固定**：特徵＝a、L、M、H、P、W、K、X、Y 各組平均機率的 log（27 維）＋refutes／NEI 專家 28b、28d、28h、28j、28k、28m 的 logit（6 維），標準化。
test：以全部 dev 重新擬合，只套用在真實題（id < 32000）；樣板題維持 28o 的標籤。證據＝20c（與 28o 相同）。
""".splitlines(keepends=True)}, code(SETUP), code(FIT), code(FINAL)]
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "nlp-hw3", "language": "python", "name": "nlp-hw3"}}, "nbformat": 4, "nbformat_minor": 5}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
