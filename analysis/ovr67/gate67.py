# Written with help from Claude (Anthropic), a generative AI assistant.
"""67 step 2 (CPU): gate for the one-vs-rest idea, using the refutes-vs-rest adapter (OVR_CLASS=1). Fixed before results:
- Hard set (as 28b's gate): dev claims whose gold label is REFUTES or NEI and whose 49-ensemble top-2 labels are {REFUTES, NEI}.
- Scores on the hard set, AUC for "gold is REFUTES":
    OvR    = the adapter's P(refutes)
    X, Y   = the same-recipe 3-class Qwen3.5-0.8B members (X: same seed 2030 and data; Y: seed 2034), P(R) / (P(R) + P(NEI))
    ens    = 49's merged ensemble probabilities, P(R) / (P(R) + P(NEI))   (context; 24e's was 0.913)
- GATE: OvR AUC > max(X AUC, Y AUC), i.e. the per-class target beats the 3-class target by more than one seed's spread.
  Pass -> train the supports and NEI adapters, then test the three-adapter group against the dev strict bar 2374.
  Fail -> stop; nothing is submitted.
- Diagnostics only: R-vs-rest AUC on all 3,000 dev claims; AUC of a 0.5 mix of OvR and the ensemble share on the hard set.
Usage: nlp-hw3/bin/python analysis/ovr67/gate67.py [path to ovr67_c1_*.pt]"""
import glob, runpy, sys
from pathlib import Path
import torch

b = runpy.run_path(str(Path(__file__).resolve().parents[1] / "evidence59" / "_base59.py"))
ens, gold = b["p24"], torch.as_tensor(b["gold"]).long()
f = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("bert_student_output/data/ovr67/ovr67_c1_*.pt"))[-1]
ovr = torch.load(f)["dev"].float()
CP = "bert_student_output/cache/cls_probs/"
X = torch.load(glob.glob(CP + "cls_probs_sub27bX_Qwen3.5-0.8B_*[!n].pt")[0])["dev"].float()
Y = torch.load(glob.glob(CP + "cls_probs_sub27bY_Qwen3.5-0.8B_*[!n].pt")[0])["dev"].float()
share = lambda p: p[:, 1] / (p[:, 1] + p[:, 2])

def auc(score, pos):
    s, pos = score.double(), pos.bool()
    r = torch.empty(len(s), dtype=torch.double); order = s.argsort(); r[order] = torch.arange(1, len(s) + 1, dtype=torch.double)
    for v in s.unique():   # average ranks for ties
        m = s == v
        if m.sum() > 1: r[m] = r[m].mean()
    n1 = int(pos.sum()); n0 = len(s) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

top2 = ens.topk(2, 1).indices.sort(1).values
hard = (top2[:, 0] == 1) & (top2[:, 1] == 2) & ((gold == 1) | (gold == 2))
pos = gold[hard] == 1
res = {"OvR": auc(ovr[hard], pos), "X": auc(share(X)[hard], pos), "Y": auc(share(Y)[hard], pos), "ens": auc(share(ens)[hard], pos)}
print(f"hard set: {int(hard.sum())} claims ({int(pos.sum())} REFUTES) | file {f}")
for k, v in res.items():
    print(f"  AUC {k:4s} {v:.4f}")
print(f"diag: all-dev R-vs-rest AUC  OvR {auc(ovr, gold == 1):.4f} | X {auc(X[:, 1], gold == 1):.4f} | Y {auc(Y[:, 1], gold == 1):.4f}")
print(f"diag: 0.5 mix OvR + ens share on the hard set {auc(0.5 * ovr[hard] + 0.5 * share(ens)[hard], pos):.4f}")
bar = max(res["X"], res["Y"])
print("GATE:", f"OvR {res['OvR']:.4f} > max(X, Y) {bar:.4f} ->", "PASSED (train the S and NEI adapters)" if res["OvR"] > bar else "FAILED (stop)")
