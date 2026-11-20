# Written with help from Claude (Anthropic), a generative AI assistant.
# Dump the real test claims where 49 and 41c disagree and that are not yet in judged110.json, with the top-5 evidence (20c).
import csv, json, os, re
P = "bert_student_output/past_submissions"
S = os.path.dirname(os.path.abspath(__file__))
L = {"supports": "S", "refutes": "R", "not enough info": "N"}
rd = lambda n: {int(r["id"]): L[r["predicted_label"].lower()] for r in csv.DictReader(open(f"{P}/submission-{n}/submission-{n}.csv", encoding="utf-8"))}
s49, s41 = rd("49"), rd("41c")
J = {o["id"] for o in json.load(open(os.path.join(S, "judged110.json"))) if o["judged"] != "-"}
test = [json.loads(l) for l in open("test.jsonl", encoding="utf-8")]
ev = json.load(open(f"{P}/submission-20c/submission-20c-evidence.json", encoding="utf-8"))
E = dict(zip(ev["test_ids"], ev["test_evidence"]))
todo = [r for r in test if r["id"] < 32000 and s49[r["id"]] != s41[r["id"]] and r["id"] not in J]
pages = {p for r in todo for p, _ in E[r["id"]][:5]}
LINES = {}
for line in open("wiki_pages.jsonl", encoding="utf-8"):
    d = json.loads(line)
    if d["id"] in pages:
        for ln in d["lines"].split("\n"):
            a = ln.split("\t")
            if a[0].isdigit() and len(a) > 1:
                LINES[(d["id"], int(a[0]))] = a[1]
print(len(todo), "claims")
for r in todo:
    print(f"\n### {r['id']}  49={s49[r['id']]}  41c={s41[r['id']]}\nCLAIM: {r['claim']}")
    for p, s in E[r["id"]][:5]:
        print(f"  [{p}#{s}] {LINES.get((p, s), '')[:260]}")
