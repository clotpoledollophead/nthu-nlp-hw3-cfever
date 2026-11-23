# Written with help from Claude (Anthropic), a generative AI assistant.
"""58 step 0 (CPU): reachability only, before any scoring. For the dev S/R claims whose final top 5 (20c) holds no full
gold group, count how many each wider candidate scheme could complete, and how many alternative sets it creates per
claim (the GPU cost of scoring them). No model is run; the choice of scheme is made from this table, not from scores.
Usage: python3 analysis/evidence58/reach58.py"""
import glob, itertools, json, re
from pathlib import Path

read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8-sig") if l.strip()]
dev = read_jsonl("dev.jsonl")
ev = json.load(open("bert_student_output/past_submissions/submission-20c/submission-20c-evidence.json", encoding="utf-8"))
EV = [[tuple(e) for e in x[:5]] for x in ev["dev_evidence"]]
gold = [[{(a[2], a[3]) for a in g} for g in r["evidence"]] if r["label"].upper() != "NOT ENOUGH INFO" else [] for r in dev]
miss = [n for n, gs in enumerate(gold) if gs and not any(g <= set(EV[n]) for g in gs)]

# pool: mean rank of the two sub14 rerankers (deberta, roberta)
pools = []
for f in sorted(glob.glob("bert_student_output/cache/rerank_scores/rerank_scores_sub14_*_dev_*.json")):
    pools.append(json.load(open(f, encoding="utf-8")))
def pool(n):
    rank = {}
    for P in pools:
        for r, (_, p, s) in enumerate(P[n]):
            rank.setdefault((p, s), []).append(r)
    return sorted(rank, key=lambda k: sum(rank[k]) / len(rank[k]) + 1000 * (len(rank[k]) < len(pools)))

titles, page_lines = set(), {}
def base_title(pid): return re.sub(r"_\(.*\)$", "", pid).replace("_", " ").replace(" ", "")
need = {p for n in miss for p, _ in EV[n]} | {p for n in miss for g in gold[n] for p, _ in g}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for line in f:
        pg = json.loads(line); titles.add(pg["id"])
        if True:
            ids = [int(q.split("\t")[0]) for q in pg["lines"].split("\n") if "\t" in q and q.split("\t")[0].isdigit() and q.split("\t", 1)[1].strip()]
            page_lines[pg["id"]] = ids
by_base = {}
for t in titles:
    b = base_title(t)
    if len(b) >= 2: by_base.setdefault(b, []).append(t)

def near(evid, d=3):
    out = []
    for page in dict.fromkeys(p for p, _ in evid):
        L = set(page_lines.get(page, []))
        nb = {0} | {s + k for p, s in evid if p == page for k in range(-d, d + 1) if k}
        out += [(page, s) for s in sorted(nb) if s in L]
    return out
def whole(evid):
    return [(p, s) for p in dict.fromkeys(p for p, _ in evid) for s in page_lines.get(p, [])]
_tp = {}
def title_pages(n, k=3):   # pages whose base title is a substring of the claim (length >= 2)
    if n not in _tp:
        c = dev[n]["claim"]; have = {p for p, _ in EV[n]}
        subs = {c[i:j] for i in range(len(c)) for j in range(i + 2, min(len(c), i + 25) + 1)}
        pages = [t for b in subs if b in by_base for t in by_base[b] if t not in have]
        _tp[n] = [(p, s) for p in pages for s in page_lines.get(p, [])[:k]]
    return _tp[n]

def run(name, cands_fn, slots=(4,), pair=False):
    reach, alts = 0, 0
    allc = 0
    for n in range(len(dev)):
        base = EV[n]; c = [x for x in dict.fromkeys(cands_fn(n)) if x not in base]
        sets = []
        if pair:
            sets = [base[:3] + [a, b] for a, b in itertools.combinations(c, 2)] + [base[:4] + [a] for a in c]
        else:
            sets = [base[:i] + base[i + 1:] + [a] for i in slots for a in c]
        alts += len(sets)
        if n in miss and any(g <= set(s) for s in sets for g in gold[n]): reach += 1
    print(f"{name:42s} reachable {reach:3d}/{len(miss)}  | alternative sets per claim {alts / len(dev):7.1f}")

print("dev S/R claims missing a full gold group:", len(miss))
P = {n: pool(n) for n in range(len(dev))}
run("A  57: slot 5, near(±3, line 0)", lambda n: near(EV[n]))
run("B  slot 4 or 5, near", lambda n: near(EV[n]), slots=(3, 4))
run("B' any slot 2-5, near", lambda n: near(EV[n]), slots=(1, 2, 3, 4))
run("C  slot 5, whole top-5 pages", lambda n: whole(EV[n]))
for K in (10, 20, 40):
    run(f"D  slot 5, pool ranks 6-{K}", lambda n, K=K: P[n][:K])
run("E  slot 5, near + pool 20", lambda n: near(EV[n]) + P[n][:20])
run("E' slot 4 or 5, near + pool 20", lambda n: near(EV[n]) + P[n][:20], slots=(3, 4))
run("G  slot 5, claim-title pages (first 3 lines)", title_pages)
run("H  slot 5, near + pool 20 + title pages", lambda n: near(EV[n]) + P[n][:20] + title_pages(n))
run("F  slots 4+5 pairs, near", lambda n: near(EV[n]), pair=True)
run("F' slots 4+5 pairs, near + pool 10", lambda n: near(EV[n]) + P[n][:10], pair=True)
# where the unreachable gold sentences are
inpool = sum(any(all(x in P[n][:100] or x in EV[n] for x in g) for g in gold[n]) for n in miss)
print(f"misses whose gold group is entirely inside top-5 + pool top-100: {inpool}/{len(miss)}")
sizes = [min(len(g - set(EV[n])) for g in gold[n]) for n in miss]
print("missing sentences in the closest gold group:", {k: sizes.count(k) for k in sorted(set(sizes))})
