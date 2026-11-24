# Written with help from Claude (Anthropic), a generative AI assistant.
"""64 step 1 (CPU): contexts for re-reading. Final evidence = 63's (on top of 57) for S/R-predicted claims.
dev: base contexts (20c, what the cached members read) for all 3000 claims + new contexts where the final evidence differs.
test: new contexts for real claims where 63-49's evidence differs from 20c's top 5 (49's S/R rows).
Output bert_student_output/data/evidence64/sets.pkl = {split: {"i": [...], "claims": [...], "base": [...], "new": [...]}}."""
import csv, json, pickle, re, runpy
from collections import Counter
from pathlib import Path
b = runpy.run_path(str(Path(__file__).resolve().parents[1] / "evidence59" / "_base59.py"))
dev_pred, evid = b["dev_pred"], b["evid"]
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8-sig") if l.strip()]
dev, test = read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")
ev = json.load(open("bert_student_output/past_submissions/submission-20c/submission-20c-evidence.json", encoding="utf-8"))
B = {"dev": [[tuple(e) for e in x[:5]] for x in ev["dev_evidence"]], "test": [[tuple(e) for e in x[:5]] for x in ev["test_evidence"]]}
# dev 63 (primary rule W=6, V=2) on 57's evidence, as in sib63.py
ids = [r["id"] for r in dev]; E = [[tuple(x) for x in e] for e in evid]
def sib(n):
    pages = {p for p, _ in E[n]}
    return [m for m in range(max(0, n - 18), min(3000, n + 19)) if m != n and abs(ids[m] - ids[n]) <= 6 and pages & {p for p, _ in E[m]}]
F = [list(e) for e in E]
for n in range(3000):
    if int(dev_pred[n]) == 2: continue
    votes = Counter(q for m in sib(n) for q in E[m][:3]); c = [(v, q) for q, v in votes.items() if q not in E[n]]
    if c:
        v, q = max(c)
        if v >= 2 and votes.get(E[n][4], 0) == 0: F[n] = E[n][:4] + [q]
r63 = list(csv.DictReader(open("bert_student_output/past_submissions/submission-63-49/submission-63-49.csv", encoding="utf-8")))
FT = {n: [tuple(x) for x in json.loads(r["predicted_evidence"])] for n, r in enumerate(r63) if r["predicted_label"] != "NOT ENOUGH INFO" and int(r["id"]) < 32000}
pages = {p for sp in B for x in B[sp] for p, _ in x} | {p for e in F for p, _ in e} | {p for e in FT.values() for p, _ in e}
ps = {}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for l in f:
        g = json.loads(l)
        if g["id"] in pages:
            ps[g["id"]] = {int(p[0]): p[1].strip() for p in (r.split("\t") for r in g["lines"].split("\n")) if len(p) >= 2 and p[0].isdigit() and p[1].strip()}
base_title = lambda pid: re.sub(r"_\(.*\)$", "", pid).replace("_", " ").replace(" ", "")
def ctx(evidence):
    parts = []
    for page in dict.fromkeys(p for p, _ in evidence):
        sids = sorted(s for p, s in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(ps[page][s] for s in sids))
    return " ".join(parts)
D = pickle.load(open("bert_student_output/data/rwkv54/rwkv_inputs.pkl", "rb"))
assert D["dev"][1] == [ctx(x) for x in B["dev"]], "base context mismatch"
out = {"dev": {"i": list(range(3000)), "claims": [r["claim"] for r in dev], "base": [ctx(x) for x in B["dev"]], "new": {}},
       "test": {"claims": [r["claim"] for r in test], "new": {}}}
for n in range(3000):
    if set(F[n]) != set(B["dev"][n]): out["dev"]["new"][n] = ctx(F[n])
for n, e in FT.items():
    if set(e) != set(B["test"][n]): out["test"]["new"][n] = ctx(e)
out["dev"]["final_evidence"] = F
Path("bert_student_output/data/evidence64").mkdir(parents=True, exist_ok=True)
pickle.dump(out, open("bert_student_output/data/evidence64/sets.pkl", "wb"))
print("dev new contexts:", len(out["dev"]["new"]), "| test new contexts:", len(out["test"]["new"]))
