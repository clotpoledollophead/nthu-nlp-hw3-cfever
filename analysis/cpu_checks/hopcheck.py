import os, json, collections, re
S = os.path.dirname(os.path.abspath(__file__))
import numpy as np, torch
c1 = {}; exec(open(os.path.join(S, "cell1.py"), encoding="utf-8").read(), c1)
gold, found, base, EV, dev = c1["gold"], c1["found"], c1["base29e"], c1["EV"], c1["dev"]
print("retrieval list length (dev):", collections.Counter(len(x) for x in EV["dev"]).most_common(3))
miss = [i for i in range(len(dev)) if int(gold[i]) != 2 and not found[i]]
print("missed gold S/R claims:", len(miss), "| label right:", sum(int(base[i]) == int(gold[i]) for i in miss))
# pick, per claim, the gold set with fewest sentences outside the top 5
def best_set(i):
    top5 = set(EV["dev"][i][:5])
    sets = [{(a[2], a[3]) for a in g} for g in dev[i]["evidence"]]
    return min(sets, key=lambda s: (len(s - top5), len(s)))
need = {i: best_set(i) - set(EV["dev"][i][:5]) for i in miss}
pages_needed = {p for i in miss for p in [x[0] for x in EV["dev"][i][:5]] + [m[0] for m in need[i]]}
LINKS, LINES = {}, {}
for line in open("wiki_pages.jsonl", encoding="utf-8"):
    d = json.loads(line)
    if d["id"] in pages_needed:
        for ln in d["lines"].split("\n"):
            a = ln.split("\t")
            if a[0].isdigit():
                LINES[(d["id"], int(a[0]))] = a[1] if len(a) > 1 else ""
                LINKS[(d["id"], int(a[0]))] = set(a[3::2]) if len(a) > 2 else set()
norm = lambda p: re.sub(r"_\(.*\)$", "", p).replace("_", "")
cat = collections.Counter(); per_claim = collections.Counter(); rank_hist = collections.Counter()
for i in miss:
    ev = EV["dev"][i]; top5 = ev[:5]; t5pages = {p for p, _ in top5}
    linked = set().union(*[LINKS.get(e, set()) for e in top5])
    linked_page_any = set().union(*[s for (p, _), s in LINKS.items() if p in t5pages]) if t5pages else set()
    t5text = "".join(LINES.get(e, "") for e in top5).replace(" ", "")
    claim = dev[i]["claim"].replace(" ", "")
    kinds = []
    for m in need[i]:
        p, s = m
        if m in ev:
            k = "in list, rank 6+"; rank_hist[min(ev.index(m) + 1, 21)] += 1
        elif p in t5pages:
            k = "same page as a top-5 sentence"
        elif p in linked:
            k = "page linked from a top-5 SENTENCE"
        elif p in linked_page_any:
            k = "page linked elsewhere on a top-5 page"
        elif norm(p) and norm(p) in t5text:
            k = "page title appears in top-5 text"
        elif norm(p) and norm(p) in claim:
            k = "page title appears in claim"
        else:
            k = "none of the above"
        cat[k] += 1; kinds.append(k)
    per_claim[" + ".join(sorted(set(kinds)))] += 1
print("\nmissing gold sentences:", sum(cat.values()), "(per claim:", collections.Counter(len(v) for v in need.values()), ")")
for k, v in cat.most_common(): print(f"  {k:40s} {v}")
print("\nrank of missing sentences that are in the list:", sorted(rank_hist.items()))
print("\nclaims by where ALL their missing sentences are:")
for k, v in per_claim.most_common(12): print(f"  {v:4d}  {k}")
# how many claims fixable if we add exactly the sentences reachable in each way, keeping 5 slots? count claims needing only 1 missing sentence
one = [i for i in miss if len(need[i]) == 1]
print("\nclaims needing only one more sentence:", len(one), "| label already right among them:", sum(int(base[i]) == int(gold[i]) for i in one))

# ---- same-page misses: where is the missing line relative to retrieved lines of that page? ----
dist = collections.Counter()
for i in miss:
    t5 = EV["dev"][i][:5]
    for p, s in need[i]:
        got = [ls for pp, ls in t5 if pp == p]
        if got:
            d = min(abs(s - g) for g in got)
            dist["line 0" if s == 0 else f"±{d}" if d <= 3 else "±4+"] += 1
print("\nsame-page missing line: distance to nearest retrieved line of that page:", dict(dist))
# free slots: in the missed claims, how many top-5 slots hold sentences not in ANY gold set?
def gold_all(i): return {(a[2], a[3]) for g in dev[i]["evidence"] for a in g}
print("missed claims, non-gold slots in top 5:", collections.Counter(sum(e not in gold_all(i) for e in EV["dev"][i][:5]) for i in miss))
# cost side: on currently-found S/R claims, which ranks are needed (if slot 5 is dropped, how many lose)?
fnd = [i for i in range(len(dev)) if int(gold[i]) != 2 and found[i]]
def ok_with(i, evs): return any({(a[2], a[3]) for a in g} <= set(evs) for g in dev[i]["evidence"])
for k in (4, 3):
    lost = sum(not ok_with(i, EV["dev"][i][:k]) for i in fnd)
    print(f"found S/R claims that would be lost by keeping only top {k}: {lost} of {len(fnd)}")
# simple rule: for each top-5 page among ranks 1-2, add its line 0 and the ±1 neighbours of retrieved lines; would it cover the gold set?
def expand(i, rule):
    t5 = EV["dev"][i][:5]; add = []
    for p, s in t5[:2]:
        if rule in ("nb", "both"): add += [(p, s - 1), (p, s + 1)]
        if rule in ("l0", "both"): add += [(p, 0)]
    return [e for e in dict.fromkeys(add) if e not in t5 and LINES.get(e, "").strip()]
for rule in ("l0", "nb", "both"):
    cov = [i for i in miss if ok_with(i, EV["dev"][i][:5] + expand(i, rule))]
    print(f"rule {rule}: avg extra sentences {np.mean([len(expand(i, rule)) for i in miss]):.1f} | missed claims covered {len(cov)} (label right {sum(int(base[i]) == int(gold[i]) for i in cov)})")

# ---- net effect of naive swaps (needs line texts for all dev top-1 pages) ----
allp = {p for i in range(len(dev)) for p, _ in EV["dev"][i][:2]} - {p for p, _ in LINES}
for line in open("wiki_pages.jsonl", encoding="utf-8"):
    d = json.loads(line)
    if d["id"] in allp:
        for ln in d["lines"].split("\n"):
            a = ln.split("\t")
            if a[0].isdigit(): LINES[(d["id"], int(a[0]))] = a[1] if len(a) > 1 else ""
labok = base == gold
def strict_ev(newev):
    return sum(bool(labok[i]) and (int(gold[i]) == 2 or ok_with(i, newev[i])) for i in range(len(dev)))
print("\nbaseline strict", strict_ev([EV["dev"][i][:5] for i in range(len(dev))]))
def swap(rule):
    out = []
    for i in range(len(dev)):
        t5 = list(EV["dev"][i][:5]); p, s = t5[0]
        cand = {"next1": [(p, s + 1)], "prev1": [(p, s - 1)], "l0": [(p, 0)]}[rule]
        cand = [e for e in cand if e not in t5 and LINES.get(e, "").strip()]
        if cand: t5[4] = cand[0]
        out.append(t5)
    return out
for rule in ("next1", "prev1", "l0"):
    print(f"replace rank 5 with rank-1 page {rule}: strict {strict_ev(swap(rule))}")
