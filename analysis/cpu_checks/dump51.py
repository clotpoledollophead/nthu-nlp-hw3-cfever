# Written with help from Claude (Anthropic), a generative AI assistant.
# Unjudged real test claims where 49g with encoders at 50% weight (encweight51.py) differs from 29e, with the 20c top-5 evidence.
import json, os, torch
S = os.path.dirname(os.path.abspath(__file__))
P = "bert_student_output/past_submissions"
v = torch.load("/tmp/claude-1037/-home-S115065538/0b303ab5-7ddf-4d4f-85ed-7b8e883775f3/scratchpad/w49g_labels.pt")["test"]
import csv
L = {"supports": "S", "refutes": "R", "not enough info": "N"}
t29 = [L[r["predicted_label"].lower()] for r in csv.DictReader(open(f"{P}/submission-29e/submission-29e.csv", encoding="utf-8"))]
test = [json.loads(l) for l in open("test.jsonl", encoding="utf-8")]
J = {o["id"] for o in json.load(open(os.path.join(S, "judged110.json"))) if o["judged"] != "-"}
J |= {int(k) for k, x in json.load(open(os.path.join(S, "judged49.json")))["verdicts"].items()}
Lb = "SRN"
todo = [(i, r) for i, r in enumerate(test) if r["id"] < 32000 and Lb[int(v[i])] != t29[i] and r["id"] not in J]
ev = json.load(open(f"{P}/submission-20c/submission-20c-evidence.json", encoding="utf-8"))
E = dict(zip(ev["test_ids"], ev["test_evidence"]))
pages = {p for _, r in todo for p, _ in E[r["id"]][:5]}
LINES = {}
for line in open("wiki_pages.jsonl", encoding="utf-8"):
    d = json.loads(line)
    if d["id"] in pages:
        for ln in d["lines"].split("\n"):
            x = ln.split("\t")
            if x[0].isdigit() and len(x) > 1:
                LINES[(d["id"], int(x[0]))] = x[1]
print(len(todo), "to read")
for i, r in todo:
    print(f"\n### {r['id']}  W={Lb[int(v[i])]}  29e={t29[i]}\nCLAIM: {r['claim']}")
    for p, s in E[r["id"]][:5]:
        print(f"  [{p}#{s}] {LINES.get((p, s), '')[:200]}")
