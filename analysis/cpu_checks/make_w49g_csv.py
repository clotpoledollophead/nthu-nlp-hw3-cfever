# Written with help from Claude (Anthropic), a generative AI assistant.
# Write submission-49g-weighted.csv: 49g's encoders at 50% weight in 29e's rule (encweight51.py), 29e's swap flips copied.
# Rows: same order and format as the notebooks' CSVs; NEI rows get [], supports / refutes rows get 20c's top-5 evidence.
# Checked first: the same writer reproduces submission-29e.csv and submission-49.csv byte for byte from their labels.
import csv, io, json, os, runpy, torch
S = os.path.dirname(os.path.abspath(__file__))
P = "bert_student_output/past_submissions"
LAB = ["supports", "refutes", "NOT ENOUGH INFO"]
test = [json.loads(l) for l in open("test.jsonl", encoding="utf-8")]
ev = json.load(open(f"{P}/submission-20c/submission-20c-evidence.json", encoding="utf-8"))
assert ev["test_ids"] == [r["id"] for r in test]
def write(labels):
    out = io.StringIO(newline="")
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["id", "predicted_label", "predicted_evidence"])
    for r, lab, e in zip(test, labels, ev["test_evidence"]):
        w.writerow([r["id"], lab, "[]" if lab == "NOT ENOUGH INFO" else json.dumps([list(x) for x in e[:5]], ensure_ascii=False)])
    return out.getvalue()
for n in ("29e", "49"):
    f = f"{P}/submission-{n}/submission-{n}.csv"
    ref = open(f, encoding="utf-8", newline="").read()
    labels = [r["predicted_label"] for r in csv.DictReader(io.StringIO(ref))]
    assert write(labels) == ref, f"writer does not reproduce {n}"
    print(f"writer reproduces submission-{n}.csv byte for byte")
m = runpy.run_path(os.path.join(S, "encweight51.py"), run_name="e51")
v = m["r28"]("test", "g", 0.5)
v = m["with_swap"]("test", v)
labels = [LAB[int(x)] for x in v]
t29 = [r["predicted_label"] for r in csv.DictReader(open(f"{P}/submission-29e/submission-29e.csv", encoding="utf-8"))]
syn = [r["id"] >= 32000 for r in test]
print("changed vs 29e: real", sum(a != b and not s for a, b, s in zip(labels, t29, syn)), "| template", sum(a != b and s for a, b, s in zip(labels, t29, syn)))
dst = f"{P}/submission-49g-weighted"
os.makedirs(dst, exist_ok=True)
open(f"{dst}/submission-49g-weighted.csv", "w", encoding="utf-8", newline="").write(write(labels))
print("wrote", f"{dst}/submission-49g-weighted.csv")
