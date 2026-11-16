# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission37d.ipynb: 31's learned combiner + text features of claim and evidence (CPU).

31 fitted a multinomial logistic regression on the groups' cached probabilities only (out-of-fold dev 2336). REFUTES->NEI and
NEI->REFUTES differ mainly in whether the claim's content is in the evidence, so 37d adds features computed from the claim
and its 5 evidence sentences (20c's evidence, the same the models read):
  coverage   best single-sentence character coverage of the claim; claim character-bigram coverage over all 5 sentences
  swap       number of word pairs in the cached diff hint; 29e's swap condition (1-2 pairs, coverage >= 0.85 after the swap);
             whether every pair is a synonym / substring (詞林)
  numbers    numbers in the claim; numbers missing from the evidence; missing fraction
  negation   negation words in the claim; in the best-covering sentence; mismatch flag
  length     claim length; number of clauses; distinct evidence pages; an evidence page title appears in the claim
Fixed in advance:
  primary   = log group-mean probabilities of 29e's groups a, L, M, H, P, W, X, Y (24) + the 14 text features, standardized
  reference = the same without text features (isolates them); and the primary + text features x (log p_R - log p_N)
Judged ONLY by out-of-fold dev strict (31's protocol: 5-fold stratified CV, 3 fold seeds, L2 chosen by inner 5-fold CV).
Baseline 29e = 2350; bar = 2363 (out-of-fold mean). Test: refit on all of dev, applied to REAL claims (id < 32000) only;
template claims keep 29e's labels; evidence = 20c's. Writes submission-37d.csv and its diagnostics.
Run from the project root:  python analysis/notebook_builders/build_nb37d.py [--force] [--out PATH]
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission37d.ipynb")

SETUP = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
import collections, csv, difflib, glob, hashlib, json, random, re
from pathlib import Path
import opencc
import torch

OUTPUT_DIR = Path("bert_student_output")
PROBS_DIR = OUTPUT_DIR / "cache/cls_probs"
labels = ["supports", "refutes", "NOT ENOUGH INFO"]
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]
dev, test = read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")
gold = torch.tensor([labels.index(r["label"]) if r["label"] in labels else labels.index(r["label"].lower()) for r in dev])
ev20c = json.loads((OUTPUT_DIR / "past_submissions/submission-20c/submission-20c-evidence.json").read_text(encoding="utf-8"))
assert ev20c["dev_ids"] == [r["id"] for r in dev] and ev20c["test_ids"] == [r["id"] for r in test]
EV = {"dev": [[tuple(e) for e in x] for x in ev20c["dev_evidence"]], "test": [[tuple(e) for e in x] for x in ev20c["test_evidence"]]}
found = torch.tensor([r["label"].upper() == "NOT ENOUGH INFO" or any({(a[2], a[3]) for a in g} <= set(EV["dev"][n][:5]) for g in r["evidence"])
                      for n, r in enumerate(dev)])
strict = lambda pred: int(((pred == gold) & found).sum())

GROUPS = {"a": "sub20fA", "L": "sub20llm", "M": "sub20dx20c", "H": "sub21c", "P": "sub22", "W": "sub24e", "X": "sub27bX", "Y": "sub27bY"}
def load(prefix):
    files = sorted(f for f in glob.glob(str(PROBS_DIR / f"cls_probs_{prefix}_*.pt")) if "smoke" not in f)
    assert files, prefix
    return [torch.load(f, map_location="cpu", weights_only=True) for f in files]
members = {g: load(p) for g, p in GROUPS.items()}
print({g: len(v) for g, v in members.items()})
group_mean = lambda g, sp: torch.stack([x[sp].float() for x in members[g]]).mean(0)
flat_mean = lambda gs, sp: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
def rule_28o(sp):
    p24, p27b = flat_mean("aLMHPW", sp), flat_mean("aLMXY", sp)
    rows = (p24.argmax(1) == 2) & (p27b.argmax(1) != 2)
    p24[rows] = p27b[rows]
    return p24
assert strict(rule_28o("dev").argmax(1)) == 2348, "無法重現 28o 的 2348"
pred29e = json.loads((OUTPUT_DIR / "data/dev_predictions_29e.json").read_text(encoding="utf-8"))["pred"]
base29e = torch.tensor([labels.index(p) for p in pred29e])
assert strict(base29e) == 2350, "無法重現 29e 的 2350"
sub29e = list(csv.DictReader((OUTPUT_DIR / "past_submissions/submission-29e/submission-29e.csv").open(encoding="utf-8")))
assert [int(r["id"]) for r in sub29e] == [r["id"] for r in test]
test29e = [r["predicted_label"] for r in sub29e]
print("固定平均：24e", strict(flat_mean("aLMHPW", "dev").argmax(1)), "｜27b", strict(flat_mean("aLMXY", "dev").argmax(1)),
      "｜28o 2348 ｜29e 2350")
'''

TEXT = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 讀取證據句（與 29e 的 build_context 相同的處理），並核對差異提示快取的 fingerprint 與 29e 相同。
needed = {p for sp in EV for x in EV[sp] for p, _ in x}
page_sentences = {}
with Path("wiki_pages.jsonl").open(encoding="utf-8") as fh:
    for line in fh:
        page = json.loads(line)
        if page["id"] in needed:
            out = {}
            for raw in page["lines"].split("\n"):
                parts = raw.split("\t")
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].strip():
                    out[int(parts[0])] = parts[1].strip()
            page_sentences[page["id"]] = out
base_title = lambda pid: re.sub(r"_\(.*\)$", "", pid).replace("_", " ").replace(" ", "")
def build_context(evidence):
    parts = []
    for page in dict.fromkeys(p for p, _ in evidence):
        sids = sorted(s for p, s in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(page_sentences[page][s] for s in sids))
    return " ".join(parts)
def fingerprint(*parts):
    d = hashlib.sha256()
    for part in parts:
        d.update(json.dumps(part, ensure_ascii=False, default=str).encode("utf-8"))
    return d.hexdigest()[:12]
CLAIMS = {"dev": [r["claim"] for r in dev], "test": [r["claim"] for r in test]}
CTX = {sp: [build_context(e) for e in EV[sp]] for sp in EV}
HINTS = {}
for sp in EV:
    path = OUTPUT_DIR / "cache/diff_hints" / f"hints_{fingerprint('diff hints v1', CLAIMS[sp], CTX[sp])}.json"
    assert path.exists(), f"差異提示快取不存在（證據文字與 29e 不同？）：{path.name}"
    HINTS[sp] = json.loads(path.read_text(encoding="utf-8"))
print("差異提示快取：dev", len(HINTS["dev"]), "、test", len(HINTS["test"]))

t2s = opencc.OpenCC("t2s").convert
cilin = collections.defaultdict(set)
for line in (OUTPUT_DIR / "data/cilin.txt").read_text(encoding="utf-8").splitlines():
    parts = line.split()
    if parts and len(parts[0]) == 8 and parts[0][7] == "=":
        for w in parts[1:]:
            cilin[w].add(parts[0][:7])
synonym = lambda a, b: a in b or b in a or bool(cilin.get(t2s(a), set()) & cilin.get(t2s(b), set()))

PUNCT = set(" ，。、,.()（）「」《》〈〉：:；;！!？?“”\"'·-－—　")
norm = lambda s: "".join(ch for ch in s if ch not in PUNCT)
NEG = re.compile(r"不|未|沒|無|非|從未|並未")
NUM = re.compile(r"\d+(?:\.\d+)?")
CLAUSE = re.compile(r"[，,；;。]")
def coverage(claim, sentence):
    c, t = norm(claim), norm(sentence)
    if not c or not t:
        return 0.0
    return sum(b.size for b in difflib.SequenceMatcher(None, c, t, autojunk=False).get_matching_blocks()) / len(c)
def hint_pairs(hint):
    if not hint.startswith("【差異】"):
        return []
    return [tuple(p.split("↔")) for p in hint[len("【差異】"):].rstrip("　").split("；") if p.count("↔") == 1]

FEATURES = ["claim_len", "n_clauses", "cov_best", "cov_bigram", "n_hint_pairs", "swap_ok", "swap_synonym",
            "num_claim", "num_missing", "num_missing_frac", "neg_claim", "neg_best", "neg_mismatch", "n_pages", "title_in_claim"]
def text_features(sp):
    rows = []
    for claim, evidence, hint in zip(CLAIMS[sp], EV[sp], HINTS[sp]):
        sents = [page_sentences.get(p, {}).get(s, "") for p, s in evidence[:5]]
        covs = [coverage(claim, s) for s in sents] or [0.0]
        best = sents[max(range(len(covs)), key=covs.__getitem__)] if sents else ""
        c = norm(claim)
        bigrams = {c[i:i + 2] for i in range(len(c) - 1)}
        etext = norm("".join(sents))
        cov_bigram = sum(b in etext for b in bigrams) / len(bigrams) if bigrams else 0.0
        pairs = hint_pairs(hint)
        swap_ok = 0.0
        if 1 <= len(pairs) <= 2 and all(a in claim for a, _ in pairs):
            swapped = claim
            for a, b in pairs:
                swapped = swapped.replace(a, b, 1)
            swap_ok = float(max(coverage(swapped, s) for s in sents) >= 0.85) if sents else 0.0
        nums = NUM.findall(claim.replace(",", ""))
        enums = set(NUM.findall(" ".join(sents).replace(",", "").replace(" ", "")))
        missing = sum(n not in enums for n in nums)
        neg_c, neg_b = len(NEG.findall(claim)), len(NEG.findall(best))
        pages = list(dict.fromkeys(p for p, _ in evidence[:5]))
        rows.append([len(c), len([x for x in CLAUSE.split(claim) if x.strip()]), max(covs), cov_bigram, len(pairs), swap_ok,
                     float(bool(pairs) and all(synonym(a, b) for a, b in pairs)), len(nums), missing, missing / len(nums) if nums else 0.0,
                     neg_c, neg_b, float((neg_c > 0) != (neg_b > 0)), len(pages), float(any(base_title(p) in claim for p in pages))])
    return torch.tensor(rows, dtype=torch.float32)
TF = {sp: text_features(sp) for sp in EV}
r_i, n_i = 1, 2
for name, j in zip(FEATURES, range(len(FEATURES))):
    col = TF["dev"][:, j]
    print(f"  {name:16s} dev 平均：gold refutes {col[gold == r_i].mean():.3f} ｜gold NEI {col[gold == n_i].mean():.3f} ｜gold supports {col[gold == 0].mean():.3f}")
'''

FIT = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
PROB_GROUPS = "aLMHPWXY"
def features(sp, text=True, inter=False):
    cols = [group_mean(g, sp).clamp_min(1e-6).log() for g in PROB_GROUPS]
    if text:
        cols.append(TF[sp])
    if inter:
        lp = flat_mean(PROB_GROUPS, sp).clamp_min(1e-6).log()
        cols.append(TF[sp] * (lp[:, r_i] - lp[:, n_i]).unsqueeze(1))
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

PRIMARY = "37d（29e 的組＋文字特徵）"
ARMS = {PRIMARY: (True, False), "只有機率（參考，31 的「28o 的組」）": (False, False), "文字特徵＋交互作用（參考）": (True, True)}
r2n = lambda p: int(((gold == r_i) & (p == n_i)).sum())
n2r = lambda p: int(((gold == n_i) & (p == r_i)).sum())
res, oof_pred = {}, {}
print(f"29e：dev strict 2350  refutes→NEI {r2n(base29e)}  NEI→refutes {n2r(base29e)}")
for name, (text, inter) in ARMS.items():
    X = features("dev", text, inter)
    runs = []
    for seed in (0, 1, 2):
        pred, lams = oof(X, seed)
        if seed == 0:
            oof_pred[name] = pred
        runs.append({"strict": strict(pred), "refutes_to_nei": r2n(pred), "nei_to_refutes": n2r(pred), "lams": lams})
        print(f"{name} fold seed {seed}: out-of-fold dev strict {runs[-1]['strict']}  refutes→NEI {runs[-1]['refutes_to_nei']}  "
              f"NEI→refutes {runs[-1]['nei_to_refutes']}  L2 {lams}", flush=True)
    res[name] = {"runs": runs, "mean_strict": sum(r["strict"] for r in runs) / 3}
    print(f"  → 平均 {res[name]['mean_strict']:.1f}（29e 2350、門檻 2363）")
p = oof_pred[PRIMARY]
hit_new, hit_old = (p == gold) & found, (base29e == gold) & found
print("主要結果（fold seed 0）相對 29e：救回", int((hit_new & ~hit_old).sum()), "、失去", int((hit_old & ~hit_new).sum()),
      "｜標籤不同", int((p != base29e).sum()))
'''

FINAL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
text, inter = ARMS[PRIMARY]
Xd, Xt = features("dev", text, inter), features("test", text, inter)
lam = choose_lam(Xd, gold, list(range(len(dev))))
mu, sd = Xd.mean(0), Xd.std(0) + 1e-6
W, b = fit((Xd - mu) / sd, gold, lam)
names = [f"{g}:{l[:3]}" for g in PROB_GROUPS for l in labels] + FEATURES
print("全部 dev 擬合的 L2：", lam, "｜文字特徵的權重（standardized，S/R/N）：")
for n_, w in list(zip(names, W.tolist()))[3 * len(PROB_GROUPS):]:
    print(f"  {n_:16s} " + " ".join(f"{v:+.2f}" for v in w))
test_pred = [labels[i] for i in (((Xt - mu) / sd) @ W + b).argmax(1).tolist()]
real = [r["id"] < 32000 for r in test]
final = [p_ if is_real else o for p_, o, is_real in zip(test_pred, test29e, real)]
print("test 與 29e 不同：真實題", sum(a != b_ for a, b_, r_ in zip(final, test29e, real) if r_),
      "｜若樣板題也套用會再改變", sum(a != b_ for a, b_, r_ in zip(test_pred, test29e, real) if not r_))
pairs = collections.Counter((o, n) for o, n, r_ in zip(test29e, final, real) if r_ and o != n)
print("真實題的改變（29e → 37d）：", dict(pairs))
passed = res[PRIMARY]["mean_strict"] >= 2363
print("提交規則（out-of-fold 平均 ≥ 2363）：", "達標" if passed else "未達標")
with (OUTPUT_DIR / "submission-37d.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "predicted_label", "predicted_evidence"])
    for n, r in enumerate(test):
        w.writerow([r["id"], final[n], json.dumps([] if final[n].upper() == "NOT ENOUGH INFO" else [list(e) for e in EV["test"][n][:5]], ensure_ascii=False)])
(OUTPUT_DIR / "submission-37d-dev-diagnostics.json").write_text(json.dumps({"baseline_29e": 2350, "stacking": res, "final_lam": lam,
    "features": FEATURES, "passed": passed}, ensure_ascii=False, indent=1), encoding="utf-8")
print("寫出 submission-37d.csv")
'''


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


cells = [{"cell_type": "markdown", "metadata": {}, "source": """# CFEVER：Submission 37d — 學習的組合方式＋文字特徵

31 只用各組的快取機率學習組合方式（out-of-fold dev 2336）。refutes→NEI 與 NEI→refutes 的差別主要在「claim 的內容是否出現在證據中」，
所以本次另加從 claim 與 5 句證據（20c，與模型讀的相同）算出的特徵：涵蓋率、差異提示的替換、數字是否出現在證據中、否定詞、長度。

**事先固定**：主要結果＝29e 的組（a、L、M、H、P、W、X、Y）的 log 機率＋15 個文字特徵，標準化，multinomial logistic regression（L2）。
參考：不加文字特徵；文字特徵另乘上 log p(refutes) − log p(NEI)。只用 out-of-fold dev strict 評估（31 的方式）。基準 29e＝2350，門檻 2363。
test：以全部 dev 重新擬合，只套用在真實題（id < 32000）；樣板題維持 29e 的標籤。證據＝20c。
""".splitlines(keepends=True)}, code(SETUP), code(TEXT), code(FIT), code(FINAL)]
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "nlp-hw3", "language": "python", "name": "nlp-hw3"}}, "nbformat": 4, "nbformat_minor": 5}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
