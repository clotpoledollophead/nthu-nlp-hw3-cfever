# Written with help from Claude (Anthropic), a generative AI assistant.
"""64 step 3 (CPU): labels follow the final evidence. Fixed before results:
members of M, H, P, W, X, Y whose base-context agreement > 0.99 take their new-context probabilities on every claim whose
final evidence (57 + 63) differs from 20c's; groups n and L keep cached probabilities; 49's rule unchanged.
Dev scored with 63's final evidence (base 2369). Bar: >= 2372. Test applied to 63-49 (rows -> NEI get [])."""
import csv, glob, json, pickle, runpy
from pathlib import Path
import torch
b = runpy.run_path(str(Path(__file__).resolve().parents[1] / "evidence59" / "_base59.py"))
members, with_swap, gold, gold_sets, ok, dev_pred = b["members"], b["with_swap"], b["gold"], b["gold_sets"], b["ok"], b["dev_pred"]
D = Path("bert_student_output/data/evidence64")
S = pickle.load(open(D / "sets.pkl", "rb")); F = S["dev"]["final_evidence"]
def rule(sp):
    flat = lambda gs: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
    p24, p27 = flat("nLMHPW"), flat("nLMXY")
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return with_swap(sp, p24.argmax(1))
strict = lambda pred: sum(int(pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, F[n])) for n in range(3000))
assert (rule("dev") == dev_pred).all()
base = strict(dev_pred); print("dev strict, 49 labels, 63 evidence:", base)
R = {}
for f in sorted(glob.glob(str(D / "probs_*.pt"))):
    g = Path(f).stem.split("_")[1]; r = torch.load(f)
    j = min(range(len(members[g])), key=lambda j: (members[g][j]["dev"].float() - r["dev_base"]).abs().mean().item())
    print(f"  {Path(f).name}: member {g}{j}, agreement {r['agree']:.4f}", "" if r["agree"] > 0.99 else "-> NOT USED")
    if r["agree"] > 0.99: R[(g, j)] = r
assert len(R) >= 1
orig = {k: {sp: members[k[0]][k[1]][sp].clone() for sp in ("dev", "test")} for k in R}
e57 = [list(map(tuple, x)) for x in b["evid"]]
def run(which):
    for (g, j), r in R.items():
        x = members[g][j]; x["dev"] = orig[(g, j)]["dev"].clone(); x["test"] = orig[(g, j)]["test"].clone()
        for i, p in r["dev_new"].items():
            if which(i): x["dev"][i] = p.to(x["dev"].dtype)
        for i, p in r["test_new"].items(): x["test"][i] = p.to(x["test"].dtype)
    return rule("dev"), rule("test")
c20 = [set(map(tuple, x)) for x in json.load(open("bert_student_output/past_submissions/submission-20c/submission-20c-evidence.json", encoding="utf-8"))["dev_evidence"]]
arms = {"PRIMARY all re-read": lambda i: True, "diag only 57-changed": lambda i: set(e57[i]) != c20[i] and set(F[i]) == set(e57[i]),
        "diag only 63-changed": lambda i: set(F[i]) != set(e57[i])}
for name, w in arms.items():
    pd, _ = run(w); s = strict(pd)
    ch = (pd != dev_pred).nonzero().flatten().tolist()
    print(f"{name}: dev strict {s} ({s - base:+d}) | labels changed {len(ch)}, now right {sum(int(pd[n]) == int(gold[n]) for n in ch)}, were right {sum(int(dev_pred[n]) == int(gold[n]) for n in ch)}")
pd, pt = run(lambda i: True); s = strict(pd)
adopt = s >= base + 3; print("rule:", s, ">=", base + 3, "->", "ADOPT" if adopt else "not adopted")
NAMES = ["supports", "refutes", "NOT ENOUGH INFO"]
rows = list(csv.DictReader(open("bert_student_output/past_submissions/submission-63-49/submission-63-49.csv", encoding="utf-8")))
ch = []
for n, r in enumerate(rows):
    new = NAMES[int(pt[n])]
    if new.lower() != r["predicted_label"].lower():
        assert int(r["id"]) < 32000 and r["predicted_label"] != "NOT ENOUGH INFO" and n in S["test"]["new"], (n, r)
        ch.append((int(r["id"]), r["predicted_label"], new)); r["predicted_label"] = new
        if new == "NOT ENOUGH INFO": r["predicted_evidence"] = "[]"
print("test labels changed vs 63-49:", len(ch))
for c in ch: print("  ", c)
if adopt:
    out = Path("bert_student_output/past_submissions/submission-64-49"); out.mkdir(exist_ok=True)
    with open(out / "submission-64-49.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "predicted_label", "predicted_evidence"]); w.writeheader(); w.writerows(rows)
    json.dump(ch, open(out / "changed.json", "w"), ensure_ascii=False); print("wrote", out / "submission-64-49.csv")
