# Written with help from Claude (Anthropic), a generative AI assistant.
"""61 test (CPU): apply 61's rule (dev 2368 >= bar 2368) to test, on top of 57-49.
Test alternative sets: evidence57 (claims 49/41c label S/R) + evidence59 (claims 49/41c label NEI) = every real claim.
Claims without alternatives keep the cached probabilities. Rows whose label changes to S/R from NEI take 20c's top 5
(57-49's evidence where it already had S/R); rows changing to NEI get [] like 49."""
import csv, glob, json, pickle, runpy
from pathlib import Path
import torch
S = Path(__file__).resolve().parents[1]
b = runpy.run_path(str(S / "evidence59" / "_base59.py"))
members, with_swap = b["members"], b["with_swap"]
def rule(sp):
    flat = lambda gs: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
    p24, p27 = flat("nLMHPW"), flat("nLMXY")
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return with_swap(sp, p24.argmax(1))
NAMES = ["supports", "refutes", "NOT ENOUGH INFO"]
P = Path("bert_student_output/past_submissions")
base_rows = list(csv.DictReader(open(P / "submission-57-49/submission-57-49.csv", encoding="utf-8")))
pred0 = rule("test")
assert all(NAMES[int(p)].lower() == r["predicted_label"].lower() for p, r in zip(pred0, base_rows)), "does not reproduce 49's labels"
print("unchanged ensemble reproduces 57-49's test labels: OK")
alt, base_set = {}, {}
for d in ("evidence57", "evidence59"):
    D = Path("bert_student_output/data") / d
    data = pickle.load(open(D / "sets.pkl", "rb"))["test"]
    for f in sorted(glob.glob(str(D / "probs_*.pt"))):
        key = Path(f).name; pr = torch.load(f)["test"]
        for x, r in zip(data, pr):
            if len(r) > 1:
                alt.setdefault(key, {})[x["i"]] = r
            base_set[x["i"]] = x["sets"][0]
for g in "WXY":
    for j, x in enumerate(members[g]):
        ref = x["test"].float()
        key = min(alt, key=lambda k: sum((v[0] - ref[i]).abs().mean().item() for i, v in list(alt[k].items())[:300]))
        new = ref.clone()
        for i, r in alt[key].items():
            new[i] = r.mean(0)
        print(f"  {g}{j} <- {key}: {len(alt[key])} claims averaged")
        x["test"] = new.to(x["test"].dtype)
pred = rule("test")
rows, ch = [dict(r) for r in base_rows], []
for n, (p, r) in enumerate(zip(pred, rows)):
    new = NAMES[int(p)]
    if new.lower() == r["predicted_label"].lower():
        continue
    old = r["predicted_label"]; r["predicted_label"] = new
    if new == "NOT ENOUGH INFO":
        r["predicted_evidence"] = "[]"
    elif old.upper() == "NOT ENOUGH INFO":
        r["predicted_evidence"] = json.dumps([list(e) for e in base_set[n]], ensure_ascii=False)
    ch.append((n, int(r["id"]), old, new))
syn = [c for c in ch if c[1] >= 32000]
print(f"test labels changed: {len(ch)} (synthetic {len(syn)})")
for c in ch: print("  ", c)
out = P / "submission-61-49"; out.mkdir(exist_ok=True)
with open(out / "submission-61-49.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "predicted_label", "predicted_evidence"]); w.writeheader(); w.writerows(rows)
json.dump(ch, open(out / "changed.json", "w"), ensure_ascii=False)
print("wrote", out / "submission-61-49.csv")
