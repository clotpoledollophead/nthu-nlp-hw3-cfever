# Written with help from Claude (Anthropic), a generative AI assistant.
"""69 / 70 step 0 (CPU, dev): ceiling of candidate generators for the sentence missing from multi-sentence proofs.
Targets: dev claims predicted S/R with the right label whose final (66) top 5 lacks exactly one sentence of a gold group
(the only misses a one-slot swap can complete). For each generator: how many targets it reaches, candidates per claim.
Generators (sentences not already listed):
  P   the first-pass pool (sub14 mean rank, 100 candidates)
  S   lines 0-2 of pages already in the top 5 / all lines of those pages
  T   lines 0-2 of pages whose base title (>= 2 chars) occurs in the claim or in the top-5 text
  H   lines 0-2 of pages hyperlinked from top-5 sentences
  B   bridge: line 0-2 sentences anywhere in the wiki containing a claim trigram the top 5 does not contain ("uncovered"),
      whose trigram is rare (in <= 2,000 line-0-2 sentences); B+ additionally shares a rare trigram (not in the claim)
      with the top-5 text, or its page title occurs in the top-5 text.
Writes bert_student_output/data/bridge69/cands_dev.pkl for the rule scripts.
Usage: nlp-hw3/bin/python analysis/bridge69/diag69.py"""
import contextlib, io, json, pickle, re, runpy, time
from collections import Counter, defaultdict
from pathlib import Path

with contextlib.redirect_stdout(io.StringIO()):
    r = runpy.run_path(str(Path(__file__).resolve().parents[1] / "recall68" / "recall68.py"))
gs, dev_pred, gold, E66, rank_m, dev = r["gold_sets"], r["dev_pred"], r["gold"], r["E66"], r["rank_m"], r["dev"]
SR = [n for n in range(3000) if int(dev_pred[n]) != 2 and len(E66[n]) == 5]
def lack(n):
    S = set(map(tuple, E66[n])); g = min(gs[n], key=lambda g: (len(g - S), len(g))) if gs[n] else set()
    return g - S
targets = [n for n in SR if int(gold[n]) == int(dev_pred[n]) and len(lack(n)) == 1]
print(f"S/R-predicted dev claims {len(SR)} | targets (right label, exactly one sentence missing) {len(targets)}")

PUNCT = set(" ，。、；：「」『』（）()《》“”‘’！？,.;:!?-—·•[]【】 \t'\"")
norm = lambda s: s.replace(" ", "")
tri = lambda s: {s[i:i + 3] for i in range(len(s) - 2) if not (set(s[i:i + 3]) & PUNCT)}
bt = lambda pid: re.sub(r"_\(.*\)$", "", pid).replace("_", "").replace(" ", "")

# pass 1: lines of the top-5 pages (all lines) + link targets; the top-5 text and uncovered claim trigrams
t0 = time.time()
top_pages = {p for n in SR for p, _ in E66[n]}
L = {}; links = {}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for line in f:
        g = json.loads(line)
        if g["id"] in top_pages:
            d, lk = {}, {}
            for raw in g["lines"].split("\n"):
                parts = raw.split("\t")
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].strip():
                    d[int(parts[0])] = parts[1].strip(); lk[int(parts[0])] = parts[3::2] if len(parts) > 3 else []
            L[g["id"]] = d; links[g["id"]] = lk
print(f"pass 1 {time.time() - t0:.0f}s")
top_text = {n: norm("".join(L.get(p, {}).get(s, "") for p, s in E66[n])) for n in SR}
claim = {n: norm(dev[n]["claim"]) for n in SR}
U = {n: tri(claim[n]) - tri(top_text[n]) for n in SR}
A = {n: tri(top_text[n]) - tri(claim[n]) for n in SR}
Q = set().union(*U.values()) | set().union(*A.values())

# pass 2: lines 0-2 of every page; titles; document frequency and postings of query trigrams
t0 = time.time()
df = Counter(); post = defaultdict(list); sents = []; title_of = {}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for line in f:
        g = json.loads(line); pid = g["id"]; title_of.setdefault(bt(pid), []).append(pid)
        for raw in g["lines"].split("\n")[:3]:
            parts = raw.split("\t")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].strip():
                t = norm(parts[1]); hit = tri(t) & Q
                if hit:
                    k = len(sents); sents.append((pid, int(parts[0]), t))
                    for h in hit: df[h] += 1; post[h].append(k)
print(f"pass 2 {time.time() - t0:.0f}s; sentences with a query trigram {len(sents)}")
RARE = 2000
titles = [t for t in title_of if len(t) >= 2]

cands = {}
for n in SR:
    listed = set(map(tuple, E66[n])); pages5 = list(dict.fromkeys(p for p, _ in E66[n]))
    G = {}
    G["P"] = [q for q in rank_m[n] if q not in listed]
    G["S"] = [(p, s) for p in pages5 for s in sorted(L.get(p, {})) if (p, s) not in listed]
    tt = [t for t in titles if len(t) <= 12 and (t in claim[n] or t in top_text[n])] if False else None
    G["H"] = []
    for p, s in E66[n]:
        for tgt in links.get(p, {}).get(s, []):
            tgt = tgt.replace(" ", "_")
            G["H"] += [(tgt, k) for k in range(3)]
    u = {h for h in U[n] if df[h] <= RARE}; a = {h for h in A[n] if df[h] <= RARE}
    hits = Counter(k for h in u for k in post[h])
    B = []
    for k, c in hits.items():
        pid, s, t = sents[k]
        if (pid, s) in listed: continue
        anchor = bool(tri(t) & a) or bt(pid) in top_text[n]
        B.append(((pid, s), c, anchor))
    G["B"] = [(q, c) for q, c, _ in sorted(B, key=lambda x: -x[1])]
    G["B+"] = [(q, c) for q, c, an in sorted(B, key=lambda x: -x[1]) if an]
    cands[n] = G
# T: titles in the claim / top-5 text (substring scan over titles is slow; use claim / top-text n-grams)
for n in SR:
    grams = {s[i:j] for s in (claim[n], top_text[n]) for i in range(len(s)) for j in range(i + 2, min(len(s), i + 12) + 1)}
    pids = [pid for gm in grams if gm in title_of for pid in title_of[gm]]
    cands[n]["T"] = [(pid, k) for pid in pids for k in range(3) if (pid, k) not in set(map(tuple, E66[n]))]

print("\n| Generator | targets reached (of %d) | median candidates per claim |" % len(targets)); print("|---|---|---|")
import statistics
for name in ("P", "S", "T", "H", "B", "B+"):
    get = (lambda n: [q for q, _ in cands[n][name]]) if name.startswith("B") else (lambda n: cands[n][name])
    reach = sum(next(iter(lack(n))) in set(get(n)) for n in targets)
    print(f"| {name} | {reach} | {statistics.median(len(get(n)) for n in SR):.0f} |")
for name in ("B", "B+"):
    for top in (1, 3, 10):
        reach = sum(next(iter(lack(n))) in {q for q, _ in cands[n][name][:top]} for n in targets)
        print(f"  {name} best-{top} by uncovered-trigram count: {reach}")
union = sum(next(iter(lack(n))) in set(cands[n]["P"]) | set(cands[n]["S"]) | set(cands[n]["T"]) | set(cands[n]["H"]) | {q for q, _ in cands[n]["B"]} for n in targets)
print("union of all generators:", union)
out = Path("bert_student_output/data/bridge69"); out.mkdir(parents=True, exist_ok=True)
pickle.dump({"targets": targets, "cands": cands, "U": U}, open(out / "cands_dev.pkl", "wb"))
