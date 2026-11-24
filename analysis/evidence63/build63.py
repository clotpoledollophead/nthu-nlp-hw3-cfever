# Written with help from Claude (Anthropic), a generative AI assistant.
"""63 test (CPU): apply the sibling-consensus rule (W=6, V=2; dev 2369 >= 2368) to 57-49 and 57-41c.
Siblings among real test claims only (id < 32000). Top 5 per claim = the submission's evidence for S/R rows,
20c's top 5 for rows labelled NEI. Labels unchanged."""
import csv, json
from collections import Counter
from pathlib import Path
W, V = 6, int(__import__("os").environ.get("SIB_V", "2"))
test = [json.loads(l) for l in open("test.jsonl", encoding="utf-8-sig") if l.strip()]
ev = json.load(open("bert_student_output/past_submissions/submission-20c/submission-20c-evidence.json", encoding="utf-8"))
assert ev["test_ids"] == [r["id"] for r in test]
P = Path("bert_student_output/past_submissions")
for name in ("57-49", "57-41c"):
    rows = list(csv.DictReader(open(P / f"submission-{name}/submission-{name}.csv", encoding="utf-8")))
    E = [[tuple(x) for x in (json.loads(r["predicted_evidence"]) if r["predicted_label"] != "NOT ENOUGH INFO" else ev["test_evidence"][n][:5])]
         for n, r in enumerate(rows)]
    real = sorted((test[n]["id"], n) for n in range(len(test)) if test[n]["id"] < 32000)
    pos = {n: k for k, (_, n) in enumerate(real)}
    ch = []
    for k, (i, n) in enumerate(real):
        if rows[n]["predicted_label"] == "NOT ENOUGH INFO" or len(E[n]) < 5:
            continue
        pages = {p for p, _ in E[n]}
        sib = [m for j, m in real[max(0, k - 3 * W): k + 3 * W + 1] if m != n and abs(j - i) <= W and pages & {p for p, _ in E[m]}]
        votes = Counter(q for m in sib for q in E[m][:3])
        cands = [(v, q) for q, v in votes.items() if q not in E[n]]
        if not cands:
            continue
        v, q = max(cands)
        if v >= V and votes.get(E[n][4], 0) == 0:
            rows[n]["predicted_evidence"] = json.dumps([list(x) for x in E[n][:4] + [q]], ensure_ascii=False); ch.append(test[n]["id"])
    tag = ("63-" if V == 2 else "63b-") + name.split("-", 1)[1]
    out = P / f"submission-{tag}"; out.mkdir(exist_ok=True)
    with open(out / f"submission-{tag}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "predicted_label", "predicted_evidence"]); w.writeheader(); w.writerows(rows)
    json.dump(ch, open(out / "changed_ids.json", "w"))
    print(f"{tag}: evidence changed on {len(ch)} real S/R claims (labels unchanged) -> {out / f'submission-{tag}.csv'}")
