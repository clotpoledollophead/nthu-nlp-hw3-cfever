# Written with help from Claude (Anthropic), a generative AI assistant.
"""65 step 2 (CPU): slot-5 selector trained on train with out-of-fold reranker scores, evaluated on dev.

Fixed before results (EXPERIMENT_LOG "65 setup"):
- Train: per verifiable train claim, OOF DeBERTa / RoBERTa scores on its 100-candidate pool; ranking = mean rank of the two;
  simulated top 5 = first 5. Options = keep (slot 5) or swap in a candidate (near lines: line 0 / ±3 of a top-5 sentence on a
  top-5 page; pool ranks 6-20). Rows only from claims whose top 4 lacks a full gold group; target = top 4 + option has one.
- Features (as 62 without the 20c conditional score): DeBERTa / RoBERTa score, mean rank, the same for slot 5, page in top 4,
  page's first slot, line distance to a top-4 sentence on that page, line 0, claim-bigram coverage gain over the top 4,
  top-4 coverage, raw claim overlap, title in claim, number of pages in the top 5, is-keep.
- Model: XGBoost depth 4, eta 0.05, 300 rounds, subsample / colsample 0.8, seed 0.
- Dev: real sub14 dev scores; top 5 = 66's final dev evidence (rebased from 63 before any result, EXPERIMENT_LOG "65 rebased");
  claims predicted S/R by 49; swap if P(best) - P(keep) >= 0.20 (diagnostics 0.10, 0.30). Bar: dev strict >= 2374 (66's 2371 + 3).
  Test (if passed): on 66-49's evidence -> submission-65-49.
Usage: nlp-hw3/bin/python analysis/crossfit65/select65.py [--smoke] [--test]"""
import csv, glob, json, pickle, re, runpy, sys
from pathlib import Path
import numpy as np, xgboost as xgb

SMOKE, TEST = "--smoke" in sys.argv, "--test" in sys.argv
D = Path("bert_student_output/data/crossfit65"); RS = "bert_student_output/cache/rerank_scores/"
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8-sig") if l.strip()]
train, dev, test = read_jsonl("train.jsonl"), read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")
gsets = lambda r: [{(a[2], a[3]) for a in g} for g in r["evidence"]] if r["label"].upper() != "NOT ENOUGH INFO" else []

# ---- scores: per claim {(page, sid): (deberta, roberta)} and the mean-rank order
def merge(deb, rob):
    sd = {(p, s): v for v, p, s in deb}; sr = {(p, s): v for v, p, s in rob}
    rd = {(p, s): k for k, (_, p, s) in enumerate(deb)}; rr = {(p, s): k for k, (_, p, s) in enumerate(rob)}
    keys = [q for q in sd if q in sr]
    mr = {q: (rd[q] + rr[q]) / 2 for q in keys}
    return {q: (sd[q], sr[q], mr[q]) for q in keys}, sorted(keys, key=mr.get)
suffix = "_smoke" if SMOKE else ""
tr_scores = {}
for k in range(4):
    fd, fr = D / f"scores_deberta_fold{k}{suffix}.json", D / f"scores_roberta_fold{k}{suffix}.json"
    if not (fd.exists() and fr.exists()):
        assert SMOKE, f"missing {fd} / {fr}"; continue
    A, B = json.load(open(fd, encoding="utf-8")), json.load(open(fr, encoding="utf-8"))
    for i in A:
        if i in B: tr_scores[int(i)] = merge(A[i], B[i])
print("train claims with OOF scores:", len(tr_scores))
def split_scores(sp):
    P = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(RS + f"rerank_scores_sub14_*_{sp}_*.json"))]   # deberta, roberta
    return [merge(P[0][n], P[1][n]) for n in range(len(P[0]))]
dv_scores = split_scores("dev")

need = {p for sc, _ in tr_scores.values() for p, _ in sc} | {p for sc, _ in dv_scores for p, _ in sc}
b = runpy.run_path(str(Path(__file__).resolve().parents[1] / "evidence59" / "_base59.py")) if not SMOKE or True else None
dev_pred, gold, ok = b["dev_pred"], b["gold"], b["ok"]
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    F = runpy.run_path(str(Path(__file__).resolve().parents[1] / "recall68" / "recall68.py"))["E66"]   # 66's dev evidence
need |= {p for e in F for p, _ in e}
if TEST:
    ts_scores = split_scores("test")
    r63 = list(csv.DictReader(open("bert_student_output/past_submissions/submission-66-49/submission-66-49.csv", encoding="utf-8")))
    ET = [[tuple(x) for x in json.loads(r["predicted_evidence"])] if r["predicted_label"] != "NOT ENOUGH INFO" and int(r["id"]) < 32000 else None for r in r63]
    need |= {p for sc, _ in ts_scores for p, _ in sc} | {p for e in ET if e for p, _ in e}
lines = {}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for l in f:
        g = json.loads(l)
        if g["id"] in need:
            lines[g["id"]] = {int(p[0]): p[1].strip() for p in (r.split("\t") for r in g["lines"].split("\n")) if len(p) >= 2 and p[0].isdigit() and p[1].strip()}
bt = lambda pid: re.sub(r"_\(.*\)$", "", pid).replace("_", "").replace(" ", "")
bigr = lambda s: {s[i:i + 2] for i in range(len(s) - 1)}
txt = lambda q: lines.get(q[0], {}).get(q[1], "").replace(" ", "")

def options(claim, e, sc, order):
    """rows of features for keep + candidates; e = current top 5 (list of tuples)."""
    top4, s5 = e[:4], e[4]
    cb = bigr(claim.replace(" ", "")); cov4 = set().union(*[bigr(txt(q)) for q in top4]) & cb
    pages4 = [p for p, _ in top4]
    near = []
    for p in dict.fromkeys(p for p, _ in e):
        L = lines.get(p, {})
        near += [(p, s) for s in sorted({0} | {sid + d for pp, sid in e if pp == p for d in (-3, -2, -1, 1, 2, 3)}) if s in L]
    pool = [q for q in order if q not in e][:15]
    cands = [q for q in dict.fromkeys(near + pool) if q not in e and txt(q)]
    nump = len({p for p, _ in e}); miss = (-12.0, -12.0, 120.0)
    s5f = sc.get(s5, miss); out = []
    for q in [s5] + cands:
        t = txt(q); f = sc.get(q, miss)
        dist = min([abs(q[1] - s) for p, s in top4 if p == q[0]] or [99])
        out.append((q, [f[0], f[1], f[2], s5f[0], s5f[1], s5f[2], q[0] in pages4, pages4.index(q[0]) if q[0] in pages4 else 5, dist,
                        q[1] == 0, len((bigr(t) & cb) - cov4) / max(1, len(cb)), len(cov4) / max(1, len(cb)),
                        len(bigr(t) & cb) / max(1, len(cb)), bt(q[0]) in claim.replace(" ", ""), nump, q == s5]))
    return out

# ---- train rows
X, y = [], []; nclaims = 0
for i, (sc, order) in tr_scores.items():
    gs = gsets(train[i]); e = order[:5]
    if len(e) < 5 or any(g <= set(e[:4]) for g in gs):
        continue
    nclaims += 1
    for q, f in options(train[i]["claim"], e, sc, order):
        X.append(f); y.append(any(g <= set(e[:4]) | {q} for g in gs))
X, y = np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
hit5 = sum(any(g <= set(o[:5]) for g in gsets(train[i])) for i, (_, o) in tr_scores.items()) / max(1, len(tr_scores))
print(f"train OOF R@5 (simulated top 5) {hit5:.4f} | claims with an incomplete top 4: {nclaims} | rows {len(X)} | positives {int(y.sum())} "
      f"(keep {int(y[X[:, -1] == 1].sum())})")
model = xgb.train(dict(max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8, objective="binary:logistic", seed=0, nthread=16, verbosity=0),
                  xgb.DMatrix(X, label=y), 300)

def apply(E, scores, labels, claims, delta):
    out, ch = [list(e) if e is not None else None for e in E], []
    for n, e in enumerate(E):
        if e is None or labels[n] == 2 or len(e) < 5:
            continue
        sc, order = scores[n]; opts = options(claims[n], [tuple(x) for x in e], sc, order)
        if len(opts) < 2:
            continue
        p = model.predict(xgb.DMatrix(np.array([f for _, f in opts], dtype=np.float32)))
        j = int(np.argmax(p[1:])) + 1
        if p[j] - p[0] >= delta:
            out[n] = [tuple(x) for x in e[:4]] + [opts[j][0]]; ch.append(n)
    return out, ch
E = [[tuple(x) for x in e] for e in F]
dg = [gsets(r) for r in dev]
strict = lambda E2: sum(int(dev_pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, E2[n])) for n in range(3000))
base = strict(E); print("dev strict, 49 labels, 66 evidence:", base)
assert SMOKE or base == 2371
for d in (0.2, 0.1, 0.3):
    E2, ch = apply(E, dv_scores, [int(v) for v in dev_pred], [r["claim"] for r in dev], d)
    fx = sum(ok(n, E2[n]) and not ok(n, E[n]) for n in ch); br = sum(ok(n, E[n]) and not ok(n, E2[n]) for n in ch)
    s = strict(E2)
    print(f"{'PRIMARY' if d == 0.2 else 'diag   '} delta {d}: dev strict {s} ({s - base:+d}) | changed {len(ch)}, completed {fx}, broken {br}")
    if d == 0.2: primary = s
adopt = primary >= base + 3
print("rule:", primary, ">=", base + 3, "->", "ADOPT" if adopt else "not adopted")
if TEST and adopt:
    labs = [{"supports": 0, "refutes": 1}.get(r["predicted_label"], 2) for r in r63]
    E2, ch = apply(ET, ts_scores, labs, [r["claim"] for r in test], 0.2)
    for n in ch: r63[n]["predicted_evidence"] = json.dumps([list(x) for x in E2[n]], ensure_ascii=False)
    out = Path("bert_student_output/past_submissions/submission-65-49"); out.mkdir(exist_ok=True)
    with open(out / "submission-65-49.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "predicted_label", "predicted_evidence"]); w.writeheader(); w.writerows(r63)
    json.dump([int(test[n]["id"]) for n in ch], open(out / "changed_ids.json", "w"))
    print(f"test: evidence changed on {len(ch)} real S/R claims -> {out / 'submission-65-49.csv'}")
