# Written with help from Claude (Anthropic), a generative AI assistant.
# Real test claims where 49d and 29e disagree: score both against judged110.json + judged49.json, and dump the unjudged ones.
import csv, json, os
P = "bert_student_output/past_submissions"
S = os.path.dirname(os.path.abspath(__file__))
L = {"supports": "S", "refutes": "R", "not enough info": "N"}
rd = lambda n: {int(r["id"]): L[r["predicted_label"].lower()] for r in csv.DictReader(open(f"{P}/submission-{n}/submission-{n}.csv", encoding="utf-8"))}
a, b = rd("49d"), rd("29e")
J = {o["id"]: o["judged"] for o in json.load(open(os.path.join(S, "judged110.json"))) if o["judged"] != "-"}
J.update({int(k): v for k, v in json.load(open(os.path.join(S, "judged49.json")))["verdicts"].items() if v != "?"})
test = [json.loads(l) for l in open("test.jsonl", encoding="utf-8")]
diff = [r for r in test if r["id"] < 32000 and a[r["id"]] != b[r["id"]]]
done = [r for r in diff if r["id"] in J]
print(f"{len(diff)} differ; already judged {len(done)}: 49d right {sum(a[r['id']] == J[r['id']] for r in done)}, 29e right {sum(b[r['id']] == J[r['id']] for r in done)}")
todo = [r for r in diff if r["id"] not in J]
ev = json.load(open(f"{P}/submission-20c/submission-20c-evidence.json", encoding="utf-8"))
E = dict(zip(ev["test_ids"], ev["test_evidence"]))
pages = {p for r in todo for p, _ in E[r["id"]][:5]}
LINES = {}
for line in open("wiki_pages.jsonl", encoding="utf-8"):
    d = json.loads(line)
    if d["id"] in pages:
        for ln in d["lines"].split("\n"):
            x = ln.split("\t")
            if x[0].isdigit() and len(x) > 1:
                LINES[(d["id"], int(x[0]))] = x[1]
print(len(todo), "to read")
for r in todo:
    print(f"\n### {r['id']}  49d={a[r['id']]}  29e={b[r['id']]}\nCLAIM: {r['claim']}")
    for p, s in E[r["id"]][:5]:
        print(f"  [{p}#{s}] {LINES.get((p, s), '')[:220]}")
