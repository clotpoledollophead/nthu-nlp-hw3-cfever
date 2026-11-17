import os, json, collections, re
S = os.path.dirname(os.path.abspath(__file__))
import numpy as np, torch
c1 = {}; exec(open(os.path.join(S, "cell1.py"), encoding="utf-8").read(), c1)
gold, found, strict, base, labels, EV, dev = c1["gold"], c1["found"], c1["strict"], c1["base29e"], c1["labels"], c1["EV"], c1["dev"]
P = c1["rule_28o"]("dev"); t2 = P.topk(2, 1); mg = (t2.values[:, 0] - t2.values[:, 1])
L = ["SUPPORTS", "REFUTES", "NEI"]
n = len(dev)
print("dev claims", n, "| gold dist", collections.Counter(L[int(g)] for g in gold))
print("29e strict", strict(base), "-> errors", n - strict(base))
lab_ok = base == gold
cat = collections.Counter()
for i in range(n):
    if lab_ok[i] and found[i]: continue
    if not found[i] and lab_ok[i]: cat["label right, evidence missed"] += 1
    elif not found[i]: cat["label wrong AND evidence missed"] += 1
    else: cat["label wrong (evidence found / NEI)"] += 1
print(dict(cat))
# confusion
M = np.zeros((3, 3), int)
for g, p in zip(gold, base): M[int(g), int(p)] += 1
print("\nconfusion (rows gold, cols pred S R N):")
for k in range(3): print(f"  {L[k]:9s}", M[k], f"acc {M[k,k]/M[k].sum():.3f}")
# strict errors per gold label
print("\nstrict errors by gold label:")
for k in range(3):
    idx = gold == k
    e = int((idx & ~(lab_ok & found)).sum())
    print(f"  {L[k]:9s} {e:4d} / {int(idx.sum())}  label-wrong {int((idx & ~lab_ok).sum())}  evidence-missed(label right) {int((idx & lab_ok & ~found).sum())}")
# margin buckets
print("\nby 28o margin:")
for lo, hi in ((0, .1), (.1, .2), (.2, .5), (.5, .8), (.8, 1.01)):
    idx = (mg >= lo) & (mg < hi)
    print(f"  [{lo},{hi}) n={int(idx.sum()):4d}  strict acc {float(((lab_ok & found)[idx]).float().mean()):.3f}  label acc {float(lab_ok[idx].float().mean()):.3f}")
# evidence: multi-sentence vs single
print("\nevidence misses (gold S/R):")
sr = gold != 2
multi = torch.tensor([min((len(g) for g in r["evidence"]), default=0) > 1 for r in dev])
for name, idx in (("single-sentence gold set", sr & ~multi), ("multi-sentence only", sr & multi)):
    print(f"  {name:26s} n={int(idx.sum()):4d}  missed {int((idx & ~found).sum())} ({float((~found)[idx].float().mean()):.1%})")
