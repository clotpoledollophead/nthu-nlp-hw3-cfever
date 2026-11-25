# Written with help from Claude (Anthropic), a generative AI assistant.
"""73 step 3 (CPU): apply the fixed rule (prep73.py) to dev and to both finals.
Rule: for an S/R-labelled claim, the alias candidate with the highest mean P(label) over the 6 W/X/Y adapters replaces slot 5 of the
66 evidence if it beats the 66 set by >= 0.10. Labels never change. Bar: dev strict >= 2374 (diagnostics: gain 0.05 / 0.20).
Test: applied to submission-66-49 and submission-66-41c (a row is only changed when its evidence equals the scored base set);
written as submission-73-49 / submission-73-41c (user request: new versions, written whether or not the bar is met)."""
import contextlib, csv, glob, io, json, pickle, runpy
from pathlib import Path
import torch

D = Path("bert_student_output/data/alias73")
meta = pickle.load(open(D / "meta.pkl", "rb"))
P = [torch.load(f) for f in sorted(glob.glob(str(D / "probs_*.pt")))]
assert len(P) == 6, len(P)
with contextlib.redirect_stdout(io.StringIO()):
    r = runpy.run_path("analysis/recall68/recall68.py")
gold, dev_pred, E66, gs = r["gold"], r["dev_pred"], r["E66"], r["gold_sets"]
mean = {sp: [torch.stack([p[sp][k] for p in P]).mean(0) for k in range(len(meta[sp]))] for sp in meta}

def choose(sp, k, label, gain):
    x = meta[sp][k]; o = x["offset"]
    if len(x["sets"]) <= o + 1: return None
    p = mean[sp][k][o:, label]
    b = int(p[1:].argmax()) + 1
    return x["sets"][o + b] if p[b] - p[0] >= gain else None

ok = lambda n, e: any(g <= set(map(tuple, e)) for g in gs[n])
strict = lambda E: sum(int(dev_pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, E[n])) for n in range(3000))
base = strict(E66); assert base == 2371, base
for gain in (0.10, 0.05, 0.20):
    E = [list(e) for e in E66]; ch = 0
    for k, x in enumerate(meta["dev"]):
        n = x["i"]
        if int(dev_pred[n]) == 2: continue
        s = choose("dev", k, int(dev_pred[n]), gain)
        if s: E[n] = s; ch += 1
    fixed = sum(1 for n in range(3000) if ok(n, E[n]) and not ok(n, E66[n]) and int(dev_pred[n]) == int(gold[n]))
    broken = sum(1 for n in range(3000) if ok(n, E66[n]) and not ok(n, E[n]) and int(dev_pred[n]) == int(gold[n]))
    s = strict(E)
    print(f"{'PRIMARY' if gain == 0.10 else 'diagnostic'} gain >= {gain:.2f}: dev strict {s} ({s - base:+d}); changed {ch}, completed {fixed}, broken {broken}"
          + (f" -> {'PASSES' if s >= 2374 else 'below'} the bar 2374" if gain == 0.10 else ""))

idx = {x["i"]: k for k, x in enumerate(meta["test"])}
LAB = {"supports": 0, "refutes": 1}
for name in ("49", "41c"):
    rows = list(csv.DictReader(open(f"bert_student_output/past_submissions/submission-66-{name}/submission-66-{name}.csv", encoding="utf-8")))
    changed = 0
    for n, row in enumerate(rows):
        lab = LAB.get(row["predicted_label"].lower())
        if lab is None or n not in idx: continue
        k = idx[n]
        if [tuple(e) for e in json.loads(row["predicted_evidence"])] != list(meta["test"][k]["sets"][0]): continue
        s = choose("test", k, lab, 0.10)
        if s:
            row["predicted_evidence"] = json.dumps([list(e) for e in s], ensure_ascii=False); changed += 1
    out = Path(f"bert_student_output/past_submissions/submission-73-{name}"); out.mkdir(parents=True, exist_ok=True)
    with open(out / f"submission-73-{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "predicted_label", "predicted_evidence"]); w.writeheader(); w.writerows(rows)
    print(f"test {name}: slot 5 replaced on {changed} real S/R rows -> {out / f'submission-73-{name}.csv'}")
