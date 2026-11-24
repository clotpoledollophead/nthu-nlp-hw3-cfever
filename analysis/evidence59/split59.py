# Written with help from Claude (Anthropic), a generative AI assistant.
"""59c / 59i (CPU): split 59-49's 43 NEI switches by whether the new evidence set has >= 2 infobox lines.
59c-49 = 57-49 + the non-infobox switches; 59i-49 = 57-49 + only the infobox switches (a probe of the infobox explanation).
Chosen after 59-49's public score (0.894); see EXPERIMENT_LOG "59b"."""
import csv, json
from pathlib import Path
P = Path("bert_student_output/past_submissions")
base = list(csv.DictReader(open(P / "submission-57-49/submission-57-49.csv", encoding="utf-8")))
s59 = list(csv.DictReader(open(P / "submission-59-49/submission-59-49.csv", encoding="utf-8")))
changed = [n for n in range(len(base)) if base[n] != s59[n]]
assert len(changed) == 43
pages = {p for n in changed for p, _ in json.loads(s59[n]["predicted_evidence"])}
lines = {}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for l in f:
        g = json.loads(l)
        if g["id"] in pages:
            lines[g["id"]] = {int(p[0]): p[1].strip() for p in (r.split("\t") for r in g["lines"].split("\n")) if len(p) >= 2 and p[0].isdigit()}
def infobox(p, s):
    t = lines.get(p, {}).get(s, "")
    return t.startswith("|") or t.startswith("Infobox") or t == "Bank Financial Information"
heavy = {n for n in changed if sum(infobox(p, s) for p, s in json.loads(s59[n]["predicted_evidence"])) >= 2}
print("infobox switches:", sorted(heavy), "| ids:", sorted(int(s59[n]["id"]) for n in heavy))
for tag, keep in (("59c-49", set(changed) - heavy), ("59i-49", heavy)):
    rows = [dict(s59[n]) if n in keep else dict(base[n]) for n in range(len(base))]
    out = P / f"submission-{tag}"; out.mkdir(exist_ok=True)
    with open(out / f"submission-{tag}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "predicted_label", "predicted_evidence"]); w.writeheader(); w.writerows(rows)
    print(f"{tag}: {sum(r != b for r, b in zip(rows, base))} rows differ from 57-49 ->", out / f"submission-{tag}.csv")
