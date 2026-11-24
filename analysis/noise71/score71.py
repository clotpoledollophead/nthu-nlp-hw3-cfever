# Written with help from Claude (Anthropic), a generative AI assistant.
"""71 step 2 (CPU, dev): does the realistic-noise encoder group (sub71r) beat 49's n?
Rule fixed before results: 71r replaces n everywhere in 49's rule (as 49's n replaced a); the evidence chain (57 completion,
63b sibling swap, 66 de-duplication) is recomputed with the new labels. BAR: dev strict >= 2374 (66-49's 2371 + 3).
Diagnostics: member and group-mean dev accuracy (n's members 0.789 / 0.777 / 0.779 / 0.770), changed dev labels, confusion.
Test files are built only if the bar is passed.
Usage: nlp-hw3/bin/python analysis/noise71/score71.py"""
import contextlib, io, os, runpy
from pathlib import Path
import torch

R68 = str(Path(__file__).resolve().parents[1] / "recall68" / "recall68.py")
def run(prefix):
    os.environ["N_PREFIX"] = prefix
    with contextlib.redirect_stdout(io.StringIO()):
        r = runpy.run_path(R68)
    return r
base, new = run("sub49n"), run("sub71r")
strict = lambda r: sum(int(r["dev_pred"][n]) == int(r["gold"][n]) and (int(r["gold"][n]) == 2 or any(g <= set(map(tuple, r["E66"][n])) for g in r["gold_sets"][n])) for n in range(3000))
sb, sn = strict(base), strict(new)
assert sb == 2371, sb
gold = torch.as_tensor(base["gold"]).long()
from glob import glob
for pre in ("sub49n", "sub71r"):
    files = sorted(f for f in glob(f"bert_student_output/cache/cls_probs/cls_probs_{pre}_*[!n].pt") if "smoke" not in f)
    P = [torch.load(f)["dev"].float() for f in files]
    acc = [f"{(p.argmax(1) == gold).float().mean():.3f}" for p in P]
    print(f"{pre}: members {len(P)} acc {' / '.join(acc)} | group mean acc {(torch.stack(P).mean(0).argmax(1) == gold).float().mean():.4f}")
db, dn = torch.as_tensor(base["dev_pred"]).long(), torch.as_tensor(new["dev_pred"]).long()
print(f"final labels changed on dev: {int((db != dn).sum())} (now right {int(((dn == gold) & (db != gold)).sum())}, were right {int(((db == gold) & (dn != gold)).sum())})")
names = "SRN"
for a in range(3):
    print("  gold", names[a], "pred counts 66-49:", [int(((gold == a) & (db == b)).sum()) for b in range(3)], "| 71:", [int(((gold == a) & (dn == b)).sum()) for b in range(3)])
print(f"dev strict: 66-49 {sb} | 71r in place of n {sn} ({sn - sb:+d}) -> {'PASSES the bar 2374' if sn >= 2374 else 'below the bar 2374: not adopted'}")
