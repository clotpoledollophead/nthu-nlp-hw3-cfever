# Written with help from Claude (Anthropic), a generative AI assistant.
"""59b step 3 (CPU): apply the NEI-rescue rule (fixed in nei59.py, dev +9) to test.
For a real test row labelled NEI in submission-57-{49,41c}: best alternative set by mean P(S or R) over the 6 W/X/Y adapters;
if >= 0.5 and it rose >= 0.10 over the base set, set the label to that class and the evidence to that set.
Writes past_submissions/submission-59-49 and submission-59-41c."""
import csv, glob, json, pickle
from pathlib import Path
import torch

TAU, GAIN = 0.5, 0.10
D = Path("bert_student_output/data/evidence59")
data = pickle.load(open(D / "sets.pkl", "rb"))["test"]
files = sorted(glob.glob(str(D / "probs_*.pt"))); assert len(files) == 6, files
P = [torch.load(f)["test"] for f in files]
idx = {x["i"]: k for k, x in enumerate(data)}
NAMES = ["supports", "refutes"]
for name in ("49", "41c"):
    src = f"bert_student_output/past_submissions/submission-57-{name}/submission-57-{name}.csv"
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    case = {r["predicted_label"] for r in rows}
    out_label = lambda c: next(l for l in case if l.lower() == NAMES[c])
    sw = []
    for n, r in enumerate(rows):
        if r["predicted_label"].upper() != "NOT ENOUGH INFO" or n not in idx:
            continue
        k = idx[n]; pr = torch.stack([p[k] for p in P]).mean(0)
        if pr.shape[0] < 2:
            continue
        sr = pr[1:, :2].max(1).values; j = int(sr.argmax()); c = int(pr[j + 1, :2].argmax())
        if sr[j] >= TAU and pr[j + 1, c] - pr[0, c] >= GAIN:
            r["predicted_label"] = out_label(c)
            r["predicted_evidence"] = json.dumps([list(e) for e in data[k]["sets"][j + 1]], ensure_ascii=False)
            sw.append((n, NAMES[c], round(float(sr[j]), 3)))
    print(f"{name}: switched {len(sw)} NEI rows ->", {l: sum(s[1] == l for s in sw) for l in NAMES})
    out = Path(f"bert_student_output/past_submissions/submission-59-{name}"); out.mkdir(parents=True, exist_ok=True)
    with open(out / f"submission-59-{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "predicted_label", "predicted_evidence"]); w.writeheader(); w.writerows(rows)
    json.dump(sw, open(out / "switched.json", "w"), ensure_ascii=False)
    print("  wrote", out / f"submission-59-{name}.csv")
