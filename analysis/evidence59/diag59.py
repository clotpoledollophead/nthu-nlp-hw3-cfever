# Written with help from Claude (Anthropic), a generative AI assistant.
"""59 diagnosis (CPU, dev only): ceilings for two evidence-recall ideas on the post-57 dev evidence.

Idea 1, set fill: when the top 5 comes from one page, put the best sentence from another page into slot 5.
  Rules fixed before looking (scored as dev strict with 49's labels; base = 57's dev evidence):
    R1 single-page top 5 -> slot 5 := best other-page candidate by the conditional (20c) score
    R2 single-page top 5 -> slot 5 := best other-page candidate by the sub14 pool mean rank
    R3 like R1, but only if that candidate's conditional score > slot 5's
  Bar to go further: +3 dev strict over the base (same margin as 57).
Idea 2, second hop: pages never retrieved, reached via
    L  link targets of all five top-5 sentences
    T  pages whose base title (length >= 3) is a substring of a top-5 sentence
  Ceiling = misses completed by replacing slot 5 (or slots 4-5 for two sentences) with sentences from those pages.
Usage: nlp-hw3/bin/python analysis/evidence59/diag59.py"""
import glob, json, pickle, re, runpy
from collections import Counter
from pathlib import Path
import torch

S = Path(__file__).resolve().parents[1]
m = runpy.run_path(str(S / "cpu_checks" / "merge47.py"), run_name="m47")
c1, members, with_swap, gold = m["c1"], m["members"], m["with_swap"], m["gold"]
members["n"] = c1["load"]("sub49n")
flat = lambda gs: torch.stack([x["dev"].float() for g in gs for x in members[g]]).mean(0)
p24, p27 = flat("nLMHPW"), flat("nLMXY")
rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
dev_pred = with_swap("dev", p24.argmax(1))

# 57's dev evidence (decide57's rule at gain 0.10)
D57 = Path("bert_student_output/data/evidence57")
data = pickle.load(open(D57 / "sets.pkl", "rb"))["dev"]
P = [torch.load(f)["dev"] for f in sorted(glob.glob(str(D57 / "probs_*.pt")))]
assert len(P) == 6
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8-sig") if l.strip()]
dev = read_jsonl("dev.jsonl")
gold_sets = [[{(a[2], a[3]) for a in g} for g in r["evidence"]] if r["label"].upper() != "NOT ENOUGH INFO" else [] for r in dev]
evid = [list(x["sets"][0]) for x in data]
base20c = [list(x["sets"][0]) for x in data]
for k, x in enumerate(data):
    lab = int(dev_pred[x["i"]])
    if lab == 2:
        continue
    pr = torch.stack([p[k] for p in P]).mean(0)[:, lab]
    if len(pr) > 1:
        b = int(pr[1:].argmax()) + 1
        if pr[b] - pr[0] >= 0.10:
            evid[x["i"]] = list(x["sets"][b])
ok = lambda n, e: any(g <= set(e) for g in gold_sets[n])
def strict(E):
    return sum(int(dev_pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, E[n])) for n in range(len(dev)))
base = strict(evid)
print("dev strict, 49 labels, 57 evidence:", base, "| 20c evidence:", strict(base20c))
assert base == 2365 or base == 2363, base   # 2365 = CPU replication of 57 in decide57 at 0.10 (notebook printout 2363)
misses = [n for n in range(len(dev)) if gold_sets[n] and not ok(n, evid[n])]
print("S/R misses:", len(misses), "| with correct label:", sum(int(dev_pred[n]) == int(gold[n]) for n in misses))

# ---------------- Idea 1: set fill ----------------
C = json.load(open(glob.glob("bert_student_output/cache/rerank_scores/cond_scores_dev_*.json")[0], encoding="utf-8"))
POOL = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob("bert_student_output/cache/rerank_scores/rerank_scores_sub14_*_dev_*.json"))]
def pool_rank(n):
    rank = {}
    for Q in POOL:
        for r, (_, p, s) in enumerate(Q[n]):
            rank.setdefault((p, s), []).append(r)
    return sorted(rank, key=lambda q: sum(rank[q]) / len(rank[q]) + 1000 * (len(rank[q]) < len(POOL)))
cond = [{(p, s): sc for p, s, sc in C[n]} for n in range(len(dev))]

def apply(rule):
    E, changed = [list(e) for e in evid], 0
    for n in range(len(dev)):
        e = E[n]
        if len({p for p, _ in e}) != 1:
            continue
        page = e[0][0]
        if rule in ("R1", "R3"):
            cands = sorted(((sc, q) for q, sc in cond[n].items() if q[0] != page and q not in e), reverse=True)
            if not cands:
                continue
            sc, q = cands[0]
            if rule == "R3" and sc <= cond[n].get(tuple(e[4]), -1e9):
                continue
        else:
            cands = [q for q in pool_rank(n) if q[0] != page and q not in e]
            if not cands:
                continue
            q = cands[0]
        E[n] = e[:4] + [q]; changed += 1
    return E, changed
single = sum(len({p for p, _ in evid[n]}) == 1 for n in range(len(dev)))
print(f"\n[idea 1] claims whose top 5 is one page: {single}/3000; misses among them: {sum(len({p for p, _ in evid[n]}) == 1 for n in misses)}")
for rule in ("R1", "R2", "R3"):
    E, ch = apply(rule)
    fx = sum(ok(n, E[n]) and not ok(n, evid[n]) for n in range(len(dev)) if gold_sets[n])
    br = sum(ok(n, evid[n]) and not ok(n, E[n]) for n in range(len(dev)) if gold_sets[n])
    print(f"  {rule}: changed {ch}, completed {fx}, broken {br}, dev strict {strict(E)} ({strict(E) - base:+d})")
# ceiling: misses whose missing gold sentences sit on a page other than the single top-5 page, within cond candidates
cl = 0
for n in misses:
    e = evid[n]
    if any(g <= set(e[:4]) | {q} for g in gold_sets[n] for q in cond[n]):
        cl += 1
print(f"  ceiling (any single slot-5 swap from the conditional candidate list): {cl}/{len(misses)}")

# ---------------- Idea 2: second hop ----------------
print("\n[idea 2] reading wiki_pages.jsonl ...", flush=True)
bt = lambda pid: re.sub(r"_\(.*\)$", "", pid).replace("_", " ").replace(" ", "")
by_title, links, lines = {}, {}, {}
need_links = {p for n in range(len(dev)) for p, _ in evid[n]}
gold_pages = {p for n in misses for g in gold_sets[n] for p, _ in g}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for line in f:
        pg = json.loads(line); pid = pg["id"]
        by_title.setdefault(bt(pid), []).append(pid)
        if pid in need_links or pid in gold_pages:
            L, s = {}, {}
            for raw in pg["lines"].split("\n"):
                parts = raw.split("\t")
                if len(parts) >= 2 and parts[0].isdigit():
                    sid = int(parts[0]); s[sid] = parts[1].strip()
                    L[sid] = parts[3::2] if len(parts) > 3 else []
            links[pid], lines[pid] = L, s
print("pages:", sum(len(v) for v in by_title.values()))
retrieved = [{p for p, _ in pool_rank(n)} | {p for p, _ in evid[n]} | {q[0] for q in cond[n]} for n in range(len(dev))]
def hop_pages(n, kind, minlen=3):
    out = set()
    for p, s in evid[n]:
        if kind == "L":
            out |= {t.replace(" ", "_") for t in links.get(p, {}).get(s, [])} | set(links.get(p, {}).get(s, []))
        else:
            txt = lines.get(p, {}).get(s, "").replace(" ", "")
            for i in range(len(txt)):
                for j in range(i + minlen, min(len(txt), i + 15) + 1):
                    out |= set(by_title.get(txt[i:j], []))
    return out - retrieved[n]
# links sanity: how many top-5 sentences have any link
has = sum(bool(links.get(p, {}).get(s)) for n in range(len(dev)) for p, s in evid[n])
print(f"top-5 sentences with at least one link: {has}/{5 * len(dev)}")
never = [n for n in misses if any(all(p not in retrieved[n] for p, _ in g - set(evid[n])) and g - set(evid[n]) for g in gold_sets[n])]
print("misses with a gold page never retrieved (for some gold group, every missing sentence's page unretrieved):", len(never))
for kind in ("L", "T", "LT"):
    reach_page = reach_set = cand = 0
    for n in misses:
        hp = (hop_pages(n, "L") if "L" in kind else set()) | (hop_pages(n, "T") if "T" in kind else set())
        cand += len(hp)
        if any(p in hp for g in gold_sets[n] for p, _ in g):
            reach_page += 1
        # ceiling: slot 5 (or slots 4+5) from hop-page sentences plus anything already retrieved
        e = set(evid[n])
        for g in gold_sets[n]:
            miss_s = g - e
            if not miss_s or len(miss_s) > 2:
                continue
            if all(p in hp or p in retrieved[n] for p, _ in miss_s) and any(p in hp for p, _ in miss_s):
                keep = set(evid[n][:5 - len(miss_s)])
                if g <= keep | miss_s:
                    reach_set += 1; break
    print(f"  {kind:2}: misses with a gold page among hop pages {reach_page}/{len(misses)}, "
          f"completable by slot-5 (or 4+5) swap {reach_set}, hop pages per miss ~{cand / len(misses):.0f}")

# ---------------- Idea 2, realistic cap: top-K hop sentences by character-bigram overlap with the claim ----------------
hp_all = {n: hop_pages(n, "L") | hop_pages(n, "T") for n in range(len(dev))}
need = set().union(*hp_all.values()) - set(lines)
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for line in f:
        pg = json.loads(line)
        if pg["id"] in need:
            lines[pg["id"]] = {int(p[0]): p[1].strip() for p in (r.split("\t") for r in pg["lines"].split("\n")) if len(p) >= 2 and p[0].isdigit() and p[1].strip()}
bigr = lambda s: {s[i:i + 2] for i in range(len(s) - 1)}
def hop_cands(n):
    cb = bigr(dev[n]["claim"].replace(" ", ""))
    c = [((p, s), len(cb & bigr(t.replace(" ", "")))) for p in hp_all[n] for s, t in lines.get(p, {}).items()]
    return [q for q, _ in sorted(c, key=lambda x: -x[1])]
print("\nhop sentences per claim, all dev:", round(sum(len(hop_cands(n)) for n in range(len(dev))) / len(dev)))
for K in (5, 10, 20, 50, 10**6):
    ceil = right = 0
    for n in misses:
        e = evid[n]; hc = hop_cands(n)[:K]
        if any(g <= set(e[:4]) | {q} for g in gold_sets[n] for q in hc) or \
           any(a in g and g <= set(e[:3]) | {a, b} for g in gold_sets[n] for a in hc for b in hc + [q for q in cond[n]] if a != b):
            ceil += 1; right += int(dev_pred[n]) == int(gold[n])
    print(f"  top-{K if K < 10**6 else 'all'}: ceiling {ceil} misses completable (slot 5, or slots 4+5 with one hop + one hop/cond sentence); label already right: {right}")
