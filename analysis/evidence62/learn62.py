# Written with help from Claude (Anthropic), a generative AI assistant.
"""62 (CPU): learned slot-5 completion, cross-fitted on dev (fixes 45's train-simulation problem).

Fixed before results:
- Base: 57's evidence, 49's labels (dev 2365). Only slot 5 can change; labels never change.
- Options per claim: keep (current slot 5) or swap in a candidate = near lines (line 0, ±3 of a top-5 sentence, top-5 pages)
  + sub14 pool top 20 + every sentence in the 20c conditional list; must not already be in the set.
- Features (cached scores + text only): conditional score / rank, sub14 DeBERTa / RoBERTa score and mean rank, the same for
  the current slot 5, page already in the top 4, page's first slot, line distance to a top-4 sentence on that page, line 0,
  claim-bigram coverage gain over the top 4 (the key feature), coverage of the top 4, raw claim overlap, title-in-claim,
  number of pages in the top 5, is-keep flag.
- Target: top 4 + option contains a full gold group. Training rows: dev claims with gold S/R.
- Model: XGBoost depth 3, lr 0.05, 200 rounds, subsample / colsample 0.8. Folds: id blocks of 20 (siblings together),
  5 folds, 5 seeds (as 41c).
- Rule: for claims predicted S/R, swap to the best candidate if P(best) - P(keep) >= 0.20 (diagnostics 0.10, 0.30).
- Bar: mean CV dev strict >= 2368 (57's 2365 + 3). Test (if passed): model trained on all dev, 5 seeds averaged.
Usage: nlp-hw3/bin/python analysis/evidence62/learn62.py [--test]"""
import glob, json, pickle, re, runpy, sys
from pathlib import Path
import numpy as np, xgboost as xgb

b = runpy.run_path(str(Path(__file__).resolve().parents[1] / "evidence59" / "_base59.py"))
dev_pred, gold, gold_sets, evid, ok, base = b["dev_pred"], b["gold"], b["gold_sets"], b["evid"], b["ok"], b["base"]
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8-sig") if l.strip()]
dev, test = read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")
RS = "bert_student_output/cache/rerank_scores/"
def load(sp):
    C = json.load(open(glob.glob(RS + f"cond_scores_{sp}_*.json")[0], encoding="utf-8"))
    POOL = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(RS + f"rerank_scores_sub14_*_{sp}_*.json"))]
    return C, POOL

bt = lambda pid: re.sub(r"_\(.*\)$", "", pid).replace("_", "").replace(" ", "")
bigr = lambda s: {s[i:i + 2] for i in range(len(s) - 1)}
lines = {}
def need_pages(C, POOL, E):
    return {p for c in C for p, _, _ in c} | {p for Q in POOL for row in Q for _, p, _ in row[:20]} | {p for e in E for p, _ in e}

def build(sp, claims, E, C, POOL):
    rows, meta = [], []
    for n, e in enumerate(E):
        if e is None:
            continue
        cond = {(p, s): sc for p, s, sc in C[n]}; crank = {q: i for i, q in enumerate(sorted(cond, key=lambda q: -cond[q]))}
        sc, rk = [{}, {}], {}
        for m, Q in enumerate(POOL):
            for r, (v, p, s) in enumerate(Q[n]):
                sc[m][(p, s)] = v; rk.setdefault((p, s), []).append(r)
        mr = {q: sum(v) / len(v) + 50 * (len(v) < 2) for q, v in rk.items()}
        pool20 = sorted(mr, key=mr.get)[:20]
        e = [tuple(x) for x in e]; top4 = e[:4]; s5 = e[4] if len(e) > 4 else None
        txt = lambda q: lines.get(q[0], {}).get(q[1], "").replace(" ", "")
        cb = bigr(claims[n].replace(" ", "")); cov4 = set().union(*[bigr(txt(q)) for q in top4]) & cb if top4 else set()
        pages4 = [p for p, _ in top4]
        near = []
        for p in dict.fromkeys(p for p, _ in e):
            L = lines.get(p, {})
            near += [(p, s) for s in sorted({0} | {sid + d for pp, sid in e if pp == p for d in (-3, -2, -1, 1, 2, 3)}) if s in L]
        cands = [q for q in dict.fromkeys(near + pool20 + list(cond)) if q not in e and txt(q)]
        opts = ([s5] if s5 else []) + cands
        nump = len({p for p, _ in e})
        for q in opts:
            t = txt(q); gain = len((bigr(t) & cb) - cov4) / max(1, len(cb))
            dist = min([abs(q[1] - s) for p, s in top4 if p == q[0]] or [99])
            f = [cond.get(q, -12), crank.get(q, 60), sc[0].get(q, -12), sc[1].get(q, -12), mr.get(q, 120),
                 cond.get(s5, -12) if s5 else -12, mr.get(s5, 120) if s5 else 120,
                 q[0] in pages4, pages4.index(q[0]) if q[0] in pages4 else 5, dist, q[1] == 0,
                 gain, len(cov4) / max(1, len(cb)), len(bigr(t) & cb) / max(1, len(cb)), bt(q[0]) in claims[n].replace(" ", ""),
                 nump, q == s5]
            rows.append(f); meta.append((n, q))
    return np.array(rows, dtype=np.float32), meta

C_d, P_d = load("dev")
TEST = "--test" in sys.argv
if TEST:
    import csv
    C_t, P_t = load("test")
    r57 = list(csv.DictReader(open("bert_student_output/past_submissions/submission-57-49/submission-57-49.csv", encoding="utf-8")))
    E_t = [json.loads(r["predicted_evidence"]) if r["predicted_label"] != "NOT ENOUGH INFO" and int(r["id"]) < 32000 else None for r in r57]
need = need_pages(C_d, P_d, evid) | (need_pages(C_t, P_t, [e for e in E_t if e]) if TEST else set())
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for l in f:
        g = json.loads(l)
        if g["id"] in need:
            lines[g["id"]] = {int(p[0]): p[1].strip() for p in (r.split("\t") for r in g["lines"].split("\n")) if len(p) >= 2 and p[0].isdigit() and p[1].strip()}
E_d = [e if gold_sets[n] or int(dev_pred[n]) != 2 else e for n, e in enumerate(evid)]
X, meta = build("dev", [r["claim"] for r in dev], E_d, C_d, P_d)
mn = np.array([m[0] for m in meta]); keep = X[:, -1] == 1
y = np.array([any(g <= set(map(tuple, evid[n][:4])) | {q} for g in gold_sets[n]) for n, q in meta], dtype=np.float32)
# bug fix after the first run: train only where the top 4 alone is incomplete (elsewhere every option is "complete")
open4 = {n: bool(gold_sets[n]) and not any(g <= set(map(tuple, evid[n][:4])) for g in gold_sets[n]) for n in range(3000)}
trainable = np.array([open4[n] for n in mn])
print(f"dev option rows {len(X)} | claims {len(set(mn))} | positives {int(y[trainable].sum())} (keep-row positives {int(y[trainable & keep].sum())})")
P = dict(max_depth=3, eta=0.05, subsample=0.8, colsample_bytree=0.8, objective="binary:logistic", nthread=16, verbosity=0)
def fit(mask, Xp, seed):
    d = xgb.DMatrix(X[mask], label=y[mask]); return xgb.train({**P, "seed": seed}, d, 200).predict(xgb.DMatrix(Xp))
def decide(prob, mtab, keepmask, E, labels, delta):
    best = {}
    for i, (n, q) in enumerate(mtab):
        if keepmask[i]:
            best.setdefault(n, [None, -1, None])[0] = prob[i]
        else:
            cur = best.setdefault(n, [None, -1, None])
            if prob[i] > cur[1]:
                cur[1], cur[2] = prob[i], q
    out = [list(e) if e is not None else None for e in E]; ch = []
    for n, (pk, pb, q) in best.items():
        if labels[n] == 2 or pk is None or q is None:
            continue
        if pb - pk >= delta:
            out[n] = [tuple(x) for x in E[n][:4]] + [q]; ch.append(n)
    return out, ch
def strict(E):
    return sum(int(dev_pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, E[n])) for n in range(3000))
blocks = np.array([dev[n]["id"] // 20 for n in mn])
res = {d: [] for d in (0.2, 0.1, 0.3)}
for seed in range(5):
    rng = np.random.RandomState(seed); ub = np.unique(blocks); rng.shuffle(ub)
    fold = {bk: i % 5 for i, bk in enumerate(ub)}; fk = np.array([fold[bk] for bk in blocks])
    prob = np.zeros(len(X))
    for k in range(5):
        prob[fk == k] = fit((fk != k) & trainable, X[fk == k], seed)
    for d in res:
        E2, ch = decide(prob, meta, keep, evid, [int(v) for v in dev_pred], d)
        fx = sum(ok(n, E2[n]) and not ok(n, evid[n]) for n in ch if gold_sets[n]); br = sum(ok(n, evid[n]) and not ok(n, E2[n]) for n in ch if gold_sets[n])
        res[d].append((strict(E2), len(ch), fx, br))
for d, v in res.items():
    s = [x[0] for x in v]
    print(f"{'PRIMARY' if d == 0.2 else 'diag   '} delta {d}: CV dev strict {s} mean {np.mean(s):.1f} ({np.mean(s) - base:+.1f}) | "
          f"changed {np.mean([x[1] for x in v]):.0f}, completed {np.mean([x[2] for x in v]):.1f}, broken {np.mean([x[3] for x in v]):.1f}")
passed = np.mean([x[0] for x in res[0.2]]) >= base + 3
print("rule: mean >= %d?" % (base + 3), "PASS" if passed else "not adopted")
if TEST and passed:
    Xt, mt = build("test", [r["claim"] for r in test], E_t, C_t, P_t)
    kt = Xt[:, -1] == 1
    pt = np.mean([fit(trainable, Xt, s) for s in range(5)], 0)
    labs = [{"supports": 0, "refutes": 1}.get(r["predicted_label"], 2) for r in r57]
    E2, ch = decide(pt, mt, kt, E_t, labs, 0.2)
    for n in ch:
        r57[n]["predicted_evidence"] = json.dumps([list(x) for x in E2[n]], ensure_ascii=False)
    out = Path("bert_student_output/past_submissions/submission-62-49"); out.mkdir(exist_ok=True)
    with open(out / "submission-62-49.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "predicted_label", "predicted_evidence"]); w.writeheader(); w.writerows(r57)
    json.dump([int(test[n]["id"]) for n in ch], open(out / "changed_ids.json", "w"))
    print(f"test: evidence changed on {len(ch)} real S/R claims -> {out / 'submission-62-49.csv'}")
