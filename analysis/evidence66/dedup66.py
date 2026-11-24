# Written with help from Claude (Anthropic), a generative AI assistant.
"""66 (CPU): de-duplicate the evidence list. Fixed before results: for an S/R row whose 5 sentences contain a repeat, keep the
first occurrence and fill each freed slot (at the end) with the best sub14 pool sentence (mean rank) not already listed.
Cannot remove any listed sentence, so it cannot break a gold set. Adopt if dev strict >= base (63b's evidence).
Test: applied to 63b-<L> -> submission-66-<L>, L = env LABELS (49 default, or 41c; the dev check uses 49's labels)."""
import csv, glob, json, os, runpy
from collections import Counter
from pathlib import Path
b = runpy.run_path(str(Path(__file__).resolve().parents[1] / "evidence59" / "_base59.py"))
dev_pred, gold, gold_sets, evid, ok = b["dev_pred"], b["gold"], b["gold_sets"], b["evid"], b["ok"]
dev = [json.loads(l) for l in open("dev.jsonl", encoding="utf-8-sig") if l.strip()]
test = [json.loads(l) for l in open("test.jsonl", encoding="utf-8-sig") if l.strip()]
RS = "bert_student_output/cache/rerank_scores/"
def pools(sp):
    P = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(RS + f"rerank_scores_sub14_*_{sp}_*.json"))]
    out = []
    for n in range(len(P[0])):
        r = {}
        for Q in P:
            for k, (_, p, s) in enumerate(Q[n]): r.setdefault((p, s), []).append(k)
        out.append(sorted(r, key=lambda q: sum(r[q]) / len(r[q]) + 1000 * (len(r[q]) < len(P))))
    return out
def dedup(e, pool):
    e = [tuple(x) for x in e]; u = list(dict.fromkeys(e))
    if len(u) == len(e): return None
    u += [q for q in pool if q not in u][:len(e) - len(u)]
    return u
# dev evidence = 63b (W=6, V=3) on 57's evidence
ids = [r["id"] for r in dev]; E = [[tuple(x) for x in e] for e in evid]
def sib(n):
    pg = {p for p, _ in E[n]}
    return [m for m in range(max(0, n - 18), min(3000, n + 19)) if m != n and abs(ids[m] - ids[n]) <= 6 and pg & {p for p, _ in E[m]}]
F = [list(e) for e in E]
for n in range(3000):
    if int(dev_pred[n]) == 2: continue
    v = Counter(q for m in sib(n) for q in E[m][:3]); c = [(x, q) for q, x in v.items() if q not in E[n]]
    if c:
        x, q = max(c)
        if x >= 3 and v.get(E[n][4], 0) == 0: F[n] = E[n][:4] + [q]
strict = lambda G: sum(int(dev_pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, G[n])) for n in range(3000))
base = strict(F); print("dev strict, 49 labels, 63b evidence:", base)
pd = pools("dev"); G = [list(e) for e in F]; ch = []
for n in range(3000):
    if int(dev_pred[n]) == 2: continue
    d = dedup(F[n], pd[n])
    if d: G[n] = d; ch.append(n)
s = strict(G)
print(f"dev rows with a repeated sentence (S/R predicted): {len(ch)} | completed {sum(ok(n, G[n]) and not ok(n, F[n]) for n in ch)} | dev strict {s} ({s - base:+d})")
adopt = s >= base; print("rule: >= base ->", "ADOPT" if adopt else "not adopted")
P = Path("bert_student_output/past_submissions"); L = os.environ.get("LABELS", "49")
rows = list(csv.DictReader(open(P / f"submission-63b-{L}/submission-63b-{L}.csv", encoding="utf-8")))
pt = pools("test"); tch = []
for n, r in enumerate(rows):
    if r["predicted_label"] == "NOT ENOUGH INFO": continue
    d = dedup(json.loads(r["predicted_evidence"]), pt[n])
    if d: r["predicted_evidence"] = json.dumps([list(x) for x in d], ensure_ascii=False); tch.append(int(r["id"]))
left = sum(len(json.loads(r["predicted_evidence"])) != len({tuple(x) for x in json.loads(r["predicted_evidence"])}) for r in rows)
print(f"test rows de-duplicated: {len(tch)} (real {sum(i < 32000 for i in tch)}) | rows still with a repeat: {left}")
if adopt:
    out = P / f"submission-66-{L}"; out.mkdir(exist_ok=True)
    with open(out / f"submission-66-{L}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "predicted_label", "predicted_evidence"]); w.writeheader(); w.writerows(rows)
    json.dump(tch, open(out / "changed_ids.json", "w")); print("wrote", out / f"submission-66-{L}.csv")
