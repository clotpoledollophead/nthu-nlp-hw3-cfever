# Written with help from Claude (Anthropic), a generative AI assistant.
"""59b (CPU, dev only): NEI rescue with 57's scored alternative sets. Fixed before results:
for a dev claim 49 labels NEI, take the alternative set maximising mean P(S or R) over the 6 W/X/Y adapters;
if that probability >= TAU and rose >= 0.10 over the base set, switch the label to that class and the evidence to that set.
Primary: 57's sets, TAU 0.5. Diagnostics: TAU 0.6 / 0.7, and 58's wider sets. Bar: dev strict >= 2368 (57's 2365 + 3)."""
import glob, pickle, runpy
from pathlib import Path
import torch
b = runpy.run_path(str(Path(__file__).with_name("_base59.py")))
dev_pred, gold, gold_sets, evid, ok, base = b["dev_pred"], b["gold"], b["gold_sets"], b["evid"], b["ok"], b["base"]
def score(pred, E):
    return sum(int(pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, E[n])) for n in range(len(gold)))
for d in ("evidence57", "evidence58"):
    D = Path("bert_student_output/data") / d
    data = pickle.load(open(D / "sets.pkl", "rb"))["dev"]
    P = [torch.load(f)["dev"] for f in sorted(glob.glob(str(D / "probs_*.pt")))]; assert len(P) == 6
    for tau in (0.5, 0.6, 0.7):
        pred, E = dev_pred.clone(), [list(e) for e in evid]
        sw = {"right": 0, "wrong": 0}
        for k, x in enumerate(data):
            n = x["i"]
            if int(dev_pred[n]) != 2 or len(x["sets"]) < 2:
                continue
            pr = torch.stack([p[k] for p in P]).mean(0)       # (sets, 3)
            sr = pr[1:, :2].max(1).values
            j = int(sr.argmax()); c = int(pr[j + 1, :2].argmax())
            if sr[j] >= tau and pr[j + 1, c] - pr[0, c] >= 0.10:
                pred[n] = c; E[n] = list(x["sets"][j + 1])
                sw["right" if int(gold[n]) == c else "wrong"] += 1
        s = score(pred, E)
        tag = "PRIMARY" if (d, tau) == ("evidence57", 0.5) else "diag"
        print(f"{tag:7} {d} tau {tau}: switched {sw['right'] + sw['wrong']} (gold label matches {sw['right']}), dev strict {s} ({s - base:+d})")
