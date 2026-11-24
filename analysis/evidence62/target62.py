# Written with help from Claude (Anthropic), a generative AI assistant.
"""62 (CPU, dev): the 71 claims a recall fix can pay off on (S/R, label right, no full gold group in the top 5).
For each: closest gold group, missing sentences, where each missing sentence is (conditional pool rank / sub14 pool rank /
page in pool / page in top 5 / page never retrieved), and what currently fills the top 5."""
import glob, json, runpy
from collections import Counter
from pathlib import Path
b = runpy.run_path(str(Path(__file__).resolve().parents[1] / "evidence59" / "_base59.py"))
dev_pred, gold, gold_sets, evid, ok = b["dev_pred"], b["gold"], b["gold_sets"], b["evid"], b["ok"]
C = json.load(open(glob.glob("bert_student_output/cache/rerank_scores/cond_scores_dev_*.json")[0], encoding="utf-8"))
POOL = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob("bert_student_output/cache/rerank_scores/rerank_scores_sub14_*_dev_*.json"))]
def prank(n):
    r = {}
    for Q in POOL:
        for k, (_, p, s) in enumerate(Q[n]): r.setdefault((p, s), []).append(k)
    order = sorted(r, key=lambda q: sum(r[q]) / len(r[q]) + 1000 * (len(r[q]) < 2))
    return {q: i for i, q in enumerate(order)}
T = [n for n in range(3000) if gold_sets[n] and int(dev_pred[n]) == int(gold[n]) and not ok(n, evid[n])]
print("target claims:", len(T))
nmiss, where, ranks, gl = Counter(), Counter(), [], Counter()
for n in T:
    e = set(evid[n])
    g = min(gold_sets[n], key=lambda g: len(g - e))
    miss = g - e; nmiss[len(miss)] += 1; gl[len(g)] += 1
    pr = prank(n); cr = {(p, s): i for i, (p, s, _) in enumerate(sorted(C[n], key=lambda c: -c[2]))}
    pages_top = {p for p, _ in e}; pages_pool = {p for p, _ in pr} | {p for p, _ in cr}
    for q in miss:
        if q in pr:
            where["in pool"] += 1; ranks.append(pr[q])
        elif q[0] in pages_top:
            where["page in top 5, sentence not in pool"] += 1
        elif q[0] in pages_pool:
            where["page in pool, sentence not"] += 1
        else:
            where["page never retrieved"] += 1
print("missing sentences per claim (closest group):", dict(sorted(nmiss.items())))
print("gold group size:", dict(sorted(gl.items())))
print("where the missing sentences are:", dict(where))
print("pool ranks of in-pool missing sentences:", Counter("6-10" if r < 10 else "11-20" if r < 20 else "21-50" if r < 50 else "51+" for r in ranks))
one = [n for n in T if min(len(g - set(evid[n])) for g in gold_sets[n]) == 1]
print("claims missing exactly one sentence:", len(one))
