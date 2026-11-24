# Written with help from Claude (Anthropic), a generative AI assistant.
"""63 (CPU, dev): sibling-consensus slot-5 swap. Fixed before results:
siblings of n = claims within +-W ids (W=6) sharing a top-5 page with n; votes(q) = #siblings with q in their top 3.
For n predicted S/R: q* = most-voted sentence not in n's top 5; swap into slot 5 if votes(q*) >= V (V=2) and votes(slot 5) == 0.
Labels unchanged. Base: 57 evidence, 49 labels (2365). Bar 2368. Diagnostics: V=3; W=3."""
import runpy
from collections import Counter
from pathlib import Path
import json
b = runpy.run_path(str(Path(__file__).resolve().parents[1] / "evidence59" / "_base59.py"))
dev_pred, gold, gold_sets, evid, ok, base = b["dev_pred"], b["gold"], b["gold_sets"], b["evid"], b["ok"], b["base"]
dev = [json.loads(l) for l in open("dev.jsonl", encoding="utf-8-sig") if l.strip()]
ids = [r["id"] for r in dev]
E = [[tuple(x) for x in e] for e in evid]
def siblings(n, W):
    pages = {p for p, _ in E[n]}
    return [m for m in range(max(0, n - 3 * W), min(len(E), n + 3 * W + 1))
            if m != n and abs(ids[m] - ids[n]) <= W and pages & {p for p, _ in E[m]}]
def run(W, V):
    out, ch = [list(e) for e in E], []
    for n in range(len(E)):
        if int(dev_pred[n]) == 2:
            continue
        votes = Counter(q for m in siblings(n, W) for q in E[m][:3])
        cands = [(v, q) for q, v in votes.items() if q not in E[n]]
        if not cands:
            continue
        v, q = max(cands)
        if v >= V and votes.get(E[n][4], 0) == 0:
            out[n] = E[n][:4] + [q]; ch.append(n)
    s = sum(int(dev_pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, out[n])) for n in range(3000))
    fx = sum(ok(n, out[n]) and not ok(n, E[n]) for n in ch if gold_sets[n]); br = sum(ok(n, E[n]) and not ok(n, out[n]) for n in ch if gold_sets[n])
    return s, len(ch), fx, br
T = [n for n in range(3000) if gold_sets[n] and int(dev_pred[n]) == int(gold[n]) and not ok(n, E[n])]
reach = sum(any(g <= set(E[n][:4]) | {q} for g in gold_sets[n] for m in siblings(n, 6) for q in E[m][:5]) for n in T)
print(f"ceiling: of {len(T)} payable claims, completable by one sentence from a sibling's top 5: {reach}")
print(f"claims with >=1 sibling (W=6): {sum(bool(siblings(n, 6)) for n in range(3000))}/3000")
for W, V, tag in ((6, 2, "PRIMARY"), (6, 3, "diag"), (3, 2, "diag")):
    s, c, f, r = run(W, V)
    print(f"{tag:7} W={W} V={V}: dev strict {s} ({s - base:+d}) | changed {c}, completed {f}, broken {r}")
