# Written with help from Claude (Anthropic), a generative AI assistant.
"""68 (CPU, dev only, for the report): Recall@N of every evidence stage of the final pipeline (66-49).
Definitions (as earlier in EXPERIMENT_LOG):
- Evidence R@N: share of the 2,000 verifiable dev claims (gold SUPPORTS / REFUTES) whose first N sentences contain every
  sentence of at least one gold evidence group (FEVER convention; label not required).
- Document R@N: same, with the gold group's pages among the first N distinct pages of the ranking.
- Sentence recall@N (diagnostic): share of all gold sentences (union of groups) found in the first N.
Stages: candidate pool (100 sentences per claim, sub15 first pass, as scored by sub14) -> sub14 DeBERTa / RoBERTa / mean rank
-> final top-5 lists (20c conditional reranker, 57 LLM completion, 63 / 63b sibling swap, 66 de-duplication).
Also split into single-sentence vs multi-sentence claims (every gold group has >= 2 sentences).
Usage: nlp-hw3/bin/python analysis/recall68/recall68.py   -> prints Markdown tables; writes analysis/recall68/recall68.json"""
import glob, json, pickle, runpy
from collections import Counter
from pathlib import Path

b = runpy.run_path(str(Path(__file__).resolve().parents[1] / "evidence59" / "_base59.py"))
dev_pred, gold, gold_sets, ok = b["dev_pred"], b["gold"], b["gold_sets"], b["ok"]
dev = [json.loads(l) for l in open("dev.jsonl", encoding="utf-8-sig") if l.strip()]
V = [n for n in range(3000) if gold_sets[n]]
multi = {n for n in V if all(len(g) >= 2 for g in gold_sets[n])}
RS = "bert_student_output/cache/rerank_scores/"
deb, rob = [json.load(open(glob.glob(RS + f"rerank_scores_sub14_{a}_dev_*.json")[0], encoding="utf-8")) for a in ("deberta", "roberta")]
rank_d = [[(p, s) for _, p, s in r] for r in deb]; rank_r = [[(p, s) for _, p, s in r] for r in rob]
def mean_rank(n):
    r = {}
    for L in (rank_d[n], rank_r[n]):
        for k, q in enumerate(L): r.setdefault(q, []).append(k)
    return sorted(r, key=lambda q: sum(r[q]) / len(r[q]) + 1000 * (len(r[q]) < 2))
rank_m = [mean_rank(n) for n in range(3000)]

# final top-5 lists
E20c, E57 = b["base20c"], b["evid"]
E63 = pickle.load(open("bert_student_output/data/evidence64/sets.pkl", "rb"))["dev"]["final_evidence"]
ids = [r["id"] for r in dev]; E = [[tuple(x) for x in e] for e in E57]
def swap(V_):
    F = [list(e) for e in E]
    for n in range(3000):
        if int(dev_pred[n]) == 2 or len(E[n]) < 5: continue
        pg = {p for p, _ in E[n]}
        sib = [m for m in range(max(0, n - 18), min(3000, n + 19)) if m != n and abs(ids[m] - ids[n]) <= 6 and pg & {p for p, _ in E[m]}]
        v = Counter(q for m in sib for q in E[m][:3]); c = [(x, q) for q, x in v.items() if q not in E[n]]
        if c:
            x, q = max(c)
            if x >= V_ and v.get(E[n][4], 0) == 0: F[n] = E[n][:4] + [q]
    return F
E63b = swap(3)
def dedup(e, pool):
    e = [tuple(x) for x in e]; u = list(dict.fromkeys(e))
    return u + [q for q in pool if q not in u][:len(e) - len(u)] if len(u) < len(e) else e
E66 = [dedup(E63b[n], rank_m[n]) if int(dev_pred[n]) != 2 else E63b[n] for n in range(3000)]
strict = lambda G: sum(int(dev_pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, G[n])) for n in range(3000))
import os
assert os.environ.get("RETRAIN") == "1" or os.environ.get("N_PREFIX", "sub49n") != "sub49n" or strict(E63b) == strict(E66) == 2371, (strict(E63b), strict(E66))

def ev_hit(n, L, N): S = set(map(tuple, L[:N])); return any(g <= S for g in gold_sets[n])
def doc_hit(n, L, N):
    pages = list(dict.fromkeys(p for p, _ in L))[:N]
    return any({p for p, _ in g} <= set(pages) for g in gold_sets[n])
def sent_rec(L, N, claims):
    tot = hit = 0
    for n in claims:
        u = set().union(*gold_sets[n]); S = set(map(tuple, L[n][:N])); tot += len(u); hit += len(u & S)
    return hit / tot
R = lambda L, N, claims, f=ev_hit: sum(f(n, L[n], N) for n in claims) / len(claims)

NS = [1, 2, 3, 5, 10, 20, 50, 100]
out = {"n_verifiable": len(V), "n_multi": len(multi), "pool_size_mean": sum(map(len, rank_m)) / 3000}
print(f"verifiable dev claims {len(V)} (multi-sentence {len(multi)}); candidates per claim {out['pool_size_mean']:.1f}\n")
print("| Ranking | " + " | ".join(f"R@{N}" for N in NS) + " |"); print("|---|" + "---|" * len(NS))
for name, L in (("sub14 DeBERTa", rank_d), ("sub14 RoBERTa", rank_r), ("sub14 mean rank", rank_m)):
    row = [R(L, N, V) for N in NS]; out[f"evidence {name}"] = dict(zip(NS, row))
    print(f"| Evidence, {name} | " + " | ".join(f"{x:.4f}" for x in row) + " |")
for name, L in (("sub14 mean rank", rank_m),):
    row = [R(L, N, V, doc_hit) for N in NS]; out[f"document {name}"] = dict(zip(NS, row))
    print(f"| Document (pages), {name} | " + " | ".join(f"{x:.4f}" for x in row) + " |")
row = [sent_rec(rank_m, N, V) for N in NS]; out["sentence recall mean rank"] = dict(zip(NS, row))
print("| Gold sentences found, mean rank | " + " | ".join(f"{x:.4f}" for x in row) + " |")
print("\n| Final top 5 | Evidence R@5 | single-sentence | multi-sentence | Gold sentences @5 | Dev strict (49 labels) |\n|---|---|---|---|---|---|")
single = [n for n in V if n not in multi]
for name, L in (("sub14 mean rank (first pass)", rank_m), ("20c conditional reranker", E20c), ("57 LLM completion", E57),
                ("63 sibling swap (>= 2 votes)", E63), ("63b sibling swap (>= 3 votes)", E63b), ("66 de-duplicated (final)", E66)):
    r = (R(L, 5, V), R(L, 5, single), R(L, 5, sorted(multi)), sent_rec(L, 5, V), strict(L) if name[0] != "s" else None)
    out[f"final {name}"] = r
    print(f"| {name} | {r[0]:.4f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.4f} | {r[4] if r[4] is not None else '–'} |")
json.dump(out, open(Path(__file__).with_name("recall68.json"), "w"), indent=1, default=str)
