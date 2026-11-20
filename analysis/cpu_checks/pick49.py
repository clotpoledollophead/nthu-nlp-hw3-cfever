# Written with help from Claude (Anthropic), a generative AI assistant.
# Should 49 be a final pick? Compare test labels of the candidates on the judged sample (judged110.json, manual reading)
# and, on the claims where 49 differs from 29e / 41c, how the other strong runs (24e onward, dev strict >= 2340) vote.
import csv, json, os, collections
P = "bert_student_output/past_submissions"
S = os.path.dirname(os.path.abspath(__file__))
L = {"supports": "S", "refutes": "R", "not enough info": "N"}
def rd(name):
    f = f"{P}/submission-{name}/submission-{name}.csv"
    return {int(r["id"]): L[r["predicted_label"].lower()] for r in csv.DictReader(open(f, encoding="utf-8"))}
sub = {n: rd(n) for n in ("29e", "41c", "37e", "24e", "42t", "49")}
real = [i for i in sub["29e"] if i < 32000]
# 49 + 41c's switches: take 41c's label where 41c changed 29e and 49 kept 29e's label
sub["49+41c"] = {i: (sub["41c"][i] if sub["41c"][i] != sub["29e"][i] and sub["49"][i] == sub["29e"][i] else sub["49"][i]) for i in sub["49"]}
J = {o["id"]: (o["judged"], o.get("conf", "")) for o in json.load(open(os.path.join(S, "judged110.json"))) if o["judged"] != "-"}
print(f"judged claims: {len(J)} (confident 'c': {sum(c == 'c' for _, c in J.values())})")
print(f"{'candidate':8s} judged right (all / confident) | real labels differing from 29e / 41c")
for n, s in sub.items():
    a = sum(s[i] == j for i, (j, _) in J.items()); c = sum(s[i] == j for i, (j, k) in J.items() if k == "c")
    print(f"{n:8s} {a:3d} / {c:3d}   | {sum(s[i] != sub['29e'][i] for i in real):3d} / {sum(s[i] != sub['41c'][i] for i in real):3d}")
# voters: strong runs other than the candidates themselves
voters = []
for d in sorted(os.listdir(P)):
    n = d.replace("submission-", "")
    diag = f"{P}/{d}/{d}-dev-diagnostics.json"
    if n in sub or not os.path.exists(diag) or not os.path.exists(f"{P}/{d}/{d}.csv"):
        continue
    try:
        D = json.load(open(diag)); prim = [v for k, v in D.items() if isinstance(v, dict) and "本次" in k and "strict_hits" in v]
    except Exception:
        continue
    if prim and prim[0]["strict_hits"] >= 2340:
        voters.append(n)
V = {n: rd(n) for n in voters}
print(f"\nvoters (dev strict >= 2340, not a candidate): {len(voters)}: {' '.join(voters)}")
for ref in ("29e", "41c"):
    diff = [i for i in real if sub["49"][i] != sub[ref][i]]
    side = collections.Counter()
    for i in diff:
        v49 = sum(V[n][i] == sub["49"][i] for n in voters); vref = sum(V[n][i] == sub[ref][i] for n in voters)
        side["49" if v49 > vref else ref if vref > v49 else "tie"] += 1
    jd = [i for i in diff if i in J]
    print(f"49 vs {ref}: {len(diff)} real claims differ | voters side with 49 on {side['49']}, with {ref} on {side[ref]}, tie {side['tie']}"
          f" | judged {len(jd)}: 49 right {sum(sub['49'][i] == J[i][0] for i in jd)}, {ref} right {sum(sub[ref][i] == J[i][0] for i in jd)}")
