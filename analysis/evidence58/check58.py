# Written with help from Claude (Anthropic), a generative AI assistant.
# 58 checks: the new CSVs differ from 49 / 41c only in predicted_evidence (real S/R rows, one sentence each);
# 41c's dev gain with its own 5 seed-wise dev labels; a few swapped test claims to read.
import csv, json, runpy, sys
from pathlib import Path
sys.argv = ["decide58.py"]
g = runpy.run_path(str(Path(__file__).with_name("decide58.py")), run_name="d58")
for name in ("49", "41c"):
    a = list(csv.DictReader(open(f"bert_student_output/past_submissions/submission-{name}/submission-{name}.csv", encoding="utf-8")))
    b = list(csv.DictReader(open(f"bert_student_output/past_submissions/submission-58-{name}/submission-58-{name}.csv", encoding="utf-8")))
    assert [r["id"] for r in a] == [r["id"] for r in b] and [r["predicted_label"] for r in a] == [r["predicted_label"] for r in b]
    diff = [(x, y) for x, y in zip(a, b) if x["predicted_evidence"] != y["predicted_evidence"]]
    assert all(int(x["id"]) < 32000 and x["predicted_label"] != "NOT ENOUGH INFO" for x, _ in diff)
    assert all(len(set(map(tuple, json.loads(y["predicted_evidence"]))) - set(map(tuple, json.loads(x["predicted_evidence"])))) == 1 for x, y in diff)   # one new sentence (slot 5; a few base lists had a duplicate there)
    print(f"{name}: labels identical; evidence differs on {len(diff)} rows, all real S/R claims, one new sentence each")
m = g["m"]; d41 = m["d41"]
def run_with(pred):
    evid = [x["sets"][0] for x in g["data"]["dev"]]
    for k, x in enumerate(g["data"]["dev"]):
        lab = int(pred[x["i"]])
        if lab != 2:
            c = g["choose"]("dev", k, lab, g["GAIN"])
            if c:
                evid[x["i"]] = x["sets"][c]
    return g["strict"](pred, [x["sets"][0] for x in g["data"]["dev"]]), g["strict"](pred, evid)
res = [run_with(p) for p in d41]
print("41c dev (5 seeds) base -> new:", res, "| mean gain", sum(b - a for a, b in res) / len(res))
