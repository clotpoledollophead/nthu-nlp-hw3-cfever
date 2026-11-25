# Written with help from Claude (Anthropic), a generative AI assistant.
"""75 (CPU, dev): infobox-reliance rule. Fixed before results: for a claim labelled S/R (66-49), if the best infobox line of its top 5
("| key = value") covers more of the claim's character bigrams than the best prose line, relabel it NEI (annotators cite infobox lines
for 0.44% of gold sentences, 59's infobox59.py). Bar: dev strict >= 2374 (66-49: 2371). Diagnostic: margin >= 0.1 / >= 0.2 coverage."""
import contextlib, io, json, runpy, collections
with contextlib.redirect_stdout(io.StringIO()):
    r = runpy.run_path("analysis/recall68/recall68.py")
gold, dp, E, gs, dev = r["gold"], r["dev_pred"], r["E66"], r["gold_sets"], r["dev"]
need = {p for e in E for p, _ in e}; S = {}
for l in open("wiki_pages.jsonl", encoding="utf-8"):
    g = json.loads(l)
    if g["id"] in need: S[g["id"]] = {int(x[0]): x[1].replace(" ", "") for x in (z.split("\t") for z in g["lines"].split("\n")) if len(x) >= 2 and x[0].isdigit()}
bg = lambda s: {s[i:i + 2] for i in range(len(s) - 1)}
ok = lambda n, lab: lab == int(gold[n]) and (int(gold[n]) == 2 or any(g <= set(map(tuple, E[n])) for g in gs[n]))
base = sum(ok(n, int(dp[n])) for n in range(3000)); assert base == 2371, base
info = {}
for n in range(3000):
    if int(dp[n]) == 2: continue
    c = bg(dev[n]["claim"].replace(" ", "")) or {""}
    cov = lambda t: len(c & bg(t)) / len(c)
    lines = [S.get(p, {}).get(s, "") for p, s in E[n]]
    ib = max([cov(t) for t in lines if t.startswith("|")] or [0]); pr = max([cov(t) for t in lines if not t.startswith("|")] or [0])
    info[n] = ib - pr
for name, m in (("PRIMARY infobox > prose", 0.0), ("diagnostic margin >= 0.1", 0.1), ("diagnostic margin >= 0.2", 0.2)):
    flip = [n for n, d in info.items() if d > m]
    fixed = sum(ok(n, 2) and not ok(n, int(dp[n])) for n in flip); broken = sum(ok(n, int(dp[n])) and not ok(n, 2) for n in flip)
    print(f"{name}: flipped {len(flip)} (gold NEI {sum(int(gold[n]) == 2 for n in flip)}), fixed {fixed}, broken {broken} -> dev {base + fixed - broken} ({fixed - broken:+d})")
