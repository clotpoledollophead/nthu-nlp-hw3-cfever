# Evaluate 45's slot-filler: swap evidence slots only (labels = 29e). Primary rule fixed before seeing scores.
import os, sys, json, collections
S = os.path.dirname(os.path.abspath(__file__))
import numpy as np, torch
c1 = {}; exec(open(os.path.join(S, "cell1.py"), encoding="utf-8").read(), c1)
gold, base, dev, test, EV = c1["gold"], c1["base29e"], c1["dev"], c1["test"], c1["EV"]
SC = json.load(open(os.path.join(S, sys.argv[1] if len(sys.argv) > 1 else "slot45_scores.json"), encoding="utf-8"))
n = len(SC["dev"])
def ok_with(r, evs):
    return r["label"].upper().startswith("NOT") or any({(a[2], a[3]) for a in g} <= set(evs) for g in r["evidence"])
def swapped(rows_sc, t5, cand_min, slot_max, max_swaps, ranks=(2, 3, 4)):
    ev = list(t5)
    sc = {(c[0], c[1]): c[3] for c in rows_sc}
    new = sorted([(c[3], (c[0], c[1])) for c in rows_sc if not c[2]], reverse=True)
    done = 0
    for p, c in new:
        if done >= max_swaps or p < cand_min:
            break
        slots = [(sc.get(ev[r], 1.0), r) for r in ranks if r < len(ev)]
        if not slots:
            break
        s, r = min(slots)
        if s > slot_max:
            break
        ev[r] = c; done += 1
    return ev
labok = (base == gold)[:n]
def strict_dev(evs):
    return sum(bool(labok[i]) and ok_with(dev[i], evs[i]) for i in range(n))
t5d = [EV["dev"][i][:5] for i in range(n)]
print("baseline dev strict (29e evidence)", strict_dev(t5d))
def run(cm, sm, k, ranks=(2, 3, 4)):
    evs = [swapped(SC["dev"][i], t5d[i], cm, sm, k, ranks) for i in range(n)]
    fixed = sum(bool(labok[i]) and ok_with(dev[i], evs[i]) and not ok_with(dev[i], t5d[i]) for i in range(n))
    broke = sum(bool(labok[i]) and ok_with(dev[i], t5d[i]) and not ok_with(dev[i], evs[i]) for i in range(n))
    nch = sum(evs[i] != t5d[i] for i in range(n))
    return strict_dev(evs), nch, fixed, broke
s, nch, fx, br = run(0.5, 0.2, 2)
print(f"PRIMARY (cand >= 0.5, slot <= 0.2, <= 2 swaps, ranks 3-5): dev strict {s} | claims changed {nch}, fixed {fx}, broke {br}")
print("diagnostics:")
for cm in (0.3, 0.5, 0.7, 0.9):
    for sm in (0.1, 0.2, 0.5):
        for k in (1, 2):
            print(f"  cand>={cm} slot<={sm} swaps<={k}:", run(cm, sm, k))
print("  ranks 2-5, 0.5/0.2/2:", run(0.5, 0.2, 2, (1, 2, 3, 4)))
# ranking quality: on missed dev S/R claims, are the needed sentences scored above the weakest slot?
miss = [i for i in range(n) if not dev[i]["label"].upper().startswith("NOT") and not ok_with(dev[i], t5d[i])]
gu = lambda r: set() if r["label"].upper().startswith("NOT") else {(a[2], a[3]) for g in r["evidence"] for a in g}
pos = [c[3] for i in miss for c in SC["dev"][i] if not c[2] and (c[0], c[1]) in gu(dev[i])]
neg = [c[3] for i in range(n) for c in SC["dev"][i] if not c[2] and (c[0], c[1]) not in gu(dev[i])]
slot_gold = [c[3] for i in range(n) for c in SC["dev"][i] if c[2] and (c[0], c[1]) in gu(dev[i])]
slot_non = [c[3] for i in range(n) for c in SC["dev"][i] if c[2] and (c[0], c[1]) not in gu(dev[i])]
print(f"missed claims: {len(miss)}; gold sentences among new candidates {len(pos)} (median score {np.median(pos) if pos else 0:.2f}, >=0.5: {np.mean(np.array(pos) >= 0.5) if pos else 0:.0%})")
print(f"non-gold new candidates: {len(neg)} (>=0.5: {np.mean(np.array(neg) >= 0.5):.1%}); top-5 slots gold median {np.median(slot_gold):.2f}, non-gold median {np.median(slot_non):.2f} (<=0.2: {np.mean(np.array(slot_non) <= 0.2):.0%})")
# test
nt = len(SC["test"])
t5t = [EV["test"][i][:5] for i in range(nt)]
evt = [swapped(SC["test"][i], t5t[i], 0.5, 0.2, 2) for i in range(nt)]
print("test claims with evidence changed (primary):", sum(evt[i] != t5t[i] for i in range(nt)), "of", nt)
json.dump({"test_evidence": evt}, open(os.path.join(S, "slot45_test_evidence.json"), "w", encoding="utf-8"), ensure_ascii=False)
