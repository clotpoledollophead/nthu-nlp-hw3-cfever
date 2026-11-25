# Written with help from Claude (Anthropic), a generative AI assistant.
"""74 (CPU, dev): sibling mutation rule. Pairs of dev siblings (|id diff| <= 6, char ratio >= 0.8) both predicted S: the side whose
differing wording is absent from its own top-5 evidence is taken as the mutation and moved to its second label. Exploratory; rejected."""
import contextlib, io, runpy, difflib, collections, json, torch
with contextlib.redirect_stdout(io.StringIO()):
    r = runpy.run_path("analysis/recall68/recall68.py")
b = r["b"]; gold = torch.as_tensor(r["gold"]).long(); dp = torch.as_tensor(r["dev_pred"]).long(); E, dev, gs = r["E66"], r["dev"], r["gold_sets"]
prob = b["p24"]   # 49's merged ensemble probabilities (dev)
need = {p for e in E for p, _ in e}; S = {}
for l in open("wiki_pages.jsonl", encoding="utf-8"):
    g = json.loads(l)
    if g["id"] in need: S[g["id"]] = {int(x[0]): x[1].replace(" ", "") for x in (z.split("\t") for z in g["lines"].split("\n")) if len(x) >= 2 and x[0].isdigit()}
txt = [("".join(S.get(p, {}).get(s, "") for p, s in E[n])) for n in range(3000)]
ids = [x["id"] for x in dev]
ok = lambda n, lab: lab == int(gold[n]) and (int(gold[n]) == 2 or any(g <= set(map(tuple, E[n])) for g in gs[n]))
def spans(a, b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False); A = []; B = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal": A.append(a[i1:i2]); B.append(b[j1:j2])
    return A, B
flips = collections.Counter(); res = collections.Counter(); detail = []
for i in range(3000):
    for j in range(i + 1, min(3000, i + 20)):
        if abs(ids[j] - ids[i]) > 6 or int(dp[i]) != 0 or int(dp[j]) != 0: continue
        a, c = dev[i]["claim"].replace(" ", ""), dev[j]["claim"].replace(" ", "")
        if a == c or difflib.SequenceMatcher(None, a, c, autojunk=False).ratio() < 0.8: continue
        A, B = spans(a, c)
        A, B = [x for x in A if len(x) >= 1], [x for x in B if len(x) >= 1]
        ev = txt[i] if txt[i] else txt[j]
        inA = bool(A) and all(x in txt[i] for x in A); inB = bool(B) and all(x in txt[j] for x in B)
        if inA == inB: res["undecided"] += 1; continue
        k = j if inA else i          # the side whose differing wording is absent from its evidence = the mutation
        second = int(prob[k].topk(2).indices[1])
        flips[k] = second
for k, lab in flips.items():
    before, after = ok(k, int(dp[k])), ok(k, lab)
    res["fixed" if after and not before else "broken" if before and not after else "same"] += 1
print(dict(res), "| claims flipped", len(flips), "| net", res["fixed"] - res["broken"])
for lo, hi in ((0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
    c = collections.Counter()
    for k, lab in flips.items():
        if not lo <= float(prob[k][0]) < hi: continue
        before, after = ok(k, int(dp[k])), ok(k, lab)
        c["fixed" if after and not before else "broken" if before and not after else "same"] += 1
    print(f"P(S) in [{lo}, {hi}): {dict(c)} net {c['fixed'] - c['broken']}")
