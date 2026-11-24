# Written with help from Claude (Anthropic), a generative AI assistant.
"""61 (CPU, dev only): evidence-set averaging (test-time augmentation) for the W/X/Y LLM members.
Fixed before results: each of the 6 W/X/Y members' dev probabilities := mean over all of its scored evidence sets
(57's base set + alternatives); every other member and 49's rule unchanged; evidence = 57's dev evidence.
Bar: dev strict >= 2368 (57's 2365 + 3). Diagnostic: base set weighted 50%, alternatives share the other 50%."""
import glob, pickle, runpy
from pathlib import Path
import torch
S = Path(__file__).resolve().parents[1]
b = runpy.run_path(str(S / "evidence59" / "_base59.py"))
members, with_swap, gold, ok, evid, base = b["members"], b["with_swap"], b["gold"], b["ok"], b["evid"], b["base"]
D = Path("bert_student_output/data/evidence57")
data = pickle.load(open(D / "sets.pkl", "rb"))["dev"]
assert [x["i"] for x in data] == list(range(3000))
files = sorted(glob.glob(str(D / "probs_*.pt"))); P = {f: torch.load(f)["dev"] for f in files}
def strict(pred):
    return sum(int(pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, evid[n])) for n in range(3000))
def run(mode):
    saved = {}
    for g in "WXY":
        for j, x in enumerate(members[g]):
            ref = x["dev"].float()
            f = min(files, key=lambda f: (torch.stack([r[0] for r in P[f]]) - ref).abs().mean().item())   # this member's adapter
            diff = (torch.stack([r[0] for r in P[f]]) - ref).abs().mean().item(); assert diff < 0.02, (g, j, f, diff)
            if mode == "all":
                new = torch.stack([r.mean(0) for r in P[f]])
            else:
                new = torch.stack([0.5 * r[0] + 0.5 * (r[1:].mean(0) if len(r) > 1 else r[0]) for r in P[f]])
            saved[(g, j)] = x["dev"]; x["dev"] = new.to(x["dev"].dtype)
    flat = lambda gs: torch.stack([x["dev"].float() for g in gs for x in members[g]]).mean(0)
    p24, p27 = flat("nLMHPW"), flat("nLMXY")
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    pred = with_swap("dev", p24.argmax(1))
    for (g, j), v in saved.items():
        members[g][j]["dev"] = v
    return pred
pred0 = run_base = None
flat = lambda gs: torch.stack([x["dev"].float() for g in gs for x in members[g]]).mean(0)
for mode in ("all", "half"):
    pred = run(mode); s = strict(pred)
    print(f"{'PRIMARY' if mode == 'all' else 'diag   '} {mode}: dev strict {s} ({s - base:+d}) | labels changed {int((pred != b['dev_pred']).sum())}; bar {base + 3}")
