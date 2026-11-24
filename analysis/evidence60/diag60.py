# Written with help from Claude (Anthropic), a generative AI assistant.
"""60 (CPU, dev only): which kinds of wiki lines do CFEVER annotators use, and does our evidence waste slots on the others?

Line types: infobox ("|..." / "Infobox ..."), fragment (< 6 non-space chars, e.g. "。", "總統 。"),
disambiguation page (page id contains 消歧義), list/table-like (contains "：" field pattern at start or "·" list) not counted.
Part 1: gold share vs base rate on train (all lines of pages that have train gold).
Part 2: our dev top 5 (57 evidence): slots taken by each type.
Rule A (fixed before scoring): replace every infobox / fragment / disambiguation line in the top 5 by the best remaining
  candidate in the 20c conditional-reranker order that is none of those types (slot order kept). Bar: dev strict >= base + 3.
Part 3 (labels): dev claims predicted S/R whose top 5 has >= 2 infobox lines: gold label distribution, and strict if set to NEI."""
import glob, json, runpy
from collections import Counter
from pathlib import Path

b = runpy.run_path(str(Path(__file__).resolve().parents[1] / "evidence59" / "_base59.py"))
dev_pred, gold, gold_sets, evid, ok, base = b["dev_pred"], b["gold"], b["gold_sets"], b["evid"], b["ok"], b["base"]
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8-sig") if l.strip()]
train, dev = read_jsonl("train.jsonl"), read_jsonl("dev.jsonl")
C = json.load(open(glob.glob("bert_student_output/cache/rerank_scores/cond_scores_dev_*.json")[0], encoding="utf-8"))
tr_gold = [(a[2], a[3]) for r in train if r["label"].upper() != "NOT ENOUGH INFO" for g in r["evidence"] for a in g]
need = {p for p, _ in tr_gold} | {p for e in evid for p, _ in e} | {p for c in C for p, _, _ in c}
lines = {}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for l in f:
        g = json.loads(l)
        if g["id"] in need:
            lines[g["id"]] = {int(p[0]): p[1].strip() for p in (r.split("\t") for r in g["lines"].split("\n")) if len(p) >= 2 and p[0].isdigit() and p[1].strip()}

def kind(p, s):
    t = lines.get(p, {}).get(s, "")
    if t.startswith("|") or t.startswith("Infobox") or t.endswith("Information") and " " in t and len(t) < 40 and t.isascii():
        return "infobox"
    if "消歧義" in p:
        return "disambig"
    if len(t.replace(" ", "")) < 6:
        return "fragment"
    return "text"
def pos(s):
    return "0" if s == 0 else "1-5" if s <= 5 else "6-20" if s <= 20 else "21-50" if s <= 50 else ">50"

# Part 1
gk = Counter(kind(*x) for x in tr_gold)
tr_pages = {p for p, _ in tr_gold}
allk = Counter(kind(p, s) for p in tr_pages for s in lines.get(p, {}))
print("Part 1 — train gold vs all lines of the same pages")
for k in ("text", "infobox", "fragment", "disambig"):
    print(f"  {k:9} gold {gk[k] / sum(gk.values()):.4f} ({gk[k]})   all lines {allk[k] / sum(allk.values()):.4f}")
gp = Counter(pos(s) for _, s in tr_gold); ap = Counter(pos(s) for p in tr_pages for s in lines.get(p, {}))
print("  line position   gold share / all-lines share / ratio")
for k in ("0", "1-5", "6-20", "21-50", ">50"):
    print(f"    {k:6} {gp[k] / len(tr_gold):.3f} / {ap[k] / sum(ap.values()):.3f} / {gp[k] / len(tr_gold) / (ap[k] / sum(ap.values())):.2f}")

# Part 2
sk = Counter(kind(p, s) for e in evid for p, s in e)
print("\nPart 2 — our dev top-5 slots (57 evidence):", dict(sk), f"| claims with any non-text slot: {sum(any(kind(*x) != 'text' for x in e) for e in evid)}")
misses = [n for n in range(len(dev)) if gold_sets[n] and not ok(n, evid[n])]
print("  misses with a non-text slot:", sum(any(kind(*x) != "text" for x in evid[n]) for n in misses), "/", len(misses))

E = []
changed = 0
for n, e in enumerate(evid):
    keep = [x for x in e if kind(*x) == "text"]
    if len(keep) == len(e):
        E.append(e); continue
    fill = [(p, s) for p, s, _ in sorted(C[n], key=lambda c: -c[2]) if (p, s) not in e and kind(p, s) == "text" and s in lines.get(p, {})]
    new, it = [], iter(fill)
    for x in e:
        new.append(x if kind(*x) == "text" else next(it, x))
    E.append(new); changed += new != e
fx = sum(ok(n, E[n]) and not ok(n, evid[n]) for n in range(len(dev)) if gold_sets[n])
br = sum(ok(n, evid[n]) and not ok(n, E[n]) for n in range(len(dev)) if gold_sets[n])
s = sum(int(dev_pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, E[n])) for n in range(len(dev)))
print(f"  Rule A: changed {changed}, completed {fx}, broken {br}, dev strict {s} ({s - base:+d}); bar {base + 3}")

# Part 3
lab = Counter(); pred_lab = Counter()
for n, e in enumerate(evid):
    if int(dev_pred[n]) != 2 and sum(kind(*x) == "infobox" for x in e) >= 2:
        lab[["S", "R", "NEI"][int(gold[n])]] += 1; pred_lab[["S", "R", "NEI"][int(dev_pred[n])]] += 1
print("\nPart 3 — dev S/R predictions whose top 5 has >= 2 infobox lines: gold", dict(lab), "| predicted", dict(pred_lab))
right_now = sum(int(dev_pred[n]) == int(gold[n]) and ok(n, evid[n]) for n, e in enumerate(evid) if int(dev_pred[n]) != 2 and sum(kind(*x) == "infobox" for x in e) >= 2)
print(f"  currently scored right: {right_now}; would be right as NEI: {lab['NEI']}")

# Diagnostic (after Rule A's result): which gold lines did Rule A remove from complete sets?
rm = Counter()
for n in range(len(dev)):
    if gold_sets[n] and ok(n, evid[n]) and not ok(n, E[n]):
        g = next(g for g in gold_sets[n] if g <= set(evid[n]))
        rm.update(kind(*x) for x in g if x not in E[n])
print("gold lines removed from the 37 broken sets, by type:", dict(rm))
dk = Counter(kind(a[2], a[3]) for r in dev if r["label"].upper() != "NOT ENOUGH INFO" for g in r["evidence"] for a in g)
print("dev gold lines by type:", dict(dk))
