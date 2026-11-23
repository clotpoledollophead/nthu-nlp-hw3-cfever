# Written with help from Claude (Anthropic), a generative AI assistant.
# 54 (CPU check): add the RWKV-7 World 0.4B groups to 49's rule. Fixed before results:
#   V (trained on W's data) joins the 24e side, VX (X's data) joins the 27b side; 29e's swap flips copied.
#   Counts only if dev >= 2356 (49's 2353 + 3).
import os, json, runpy, csv, torch
S = os.path.dirname(os.path.abspath(__file__))
m = runpy.run_path(os.path.join(S, "merge47.py"), run_name="m47")
c1, members, report, with_swap, gold, test, t29 = m["c1"], m["members"], m["report"], m["with_swap"], m["gold"], m["test"], m["t29"]
members["n"] = c1["load"]("sub49n")
members["V"] = c1["load"]("sub54V")
members["X2"] = c1["load"]("sub54VX")   # VX
assert len(members["V"]) == 1 and len(members["X2"]) == 1
acc = lambda p: round((p.argmax(1) == gold).float().mean().item(), 4)
print("single-model dev accuracy: V", acc(members["V"][0]["dev"]), "| VX", acc(members["X2"][0]["dev"]),
      "| W", [acc(x["dev"]) for x in members["W"]], "| X", [acc(x["dev"]) for x in members["X"]])
def r(sp, s24, s27):
    flat = lambda gs: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
    p24, p27 = flat(s24), flat(s27)
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return with_swap(sp, p24.argmax(1))
lab = {"supports": 0, "refutes": 1, "not enough info": 2}
t49 = torch.tensor([lab[x["predicted_label"].lower()] for x in csv.DictReader(open("bert_student_output/past_submissions/submission-49/submission-49.csv", encoding="utf-8"))])
b = {sp: r(sp, list("nLMHPW"), list("nLMXY")) for sp in ("dev", "test")}
assert (b["test"] == t49).all()
v = {sp: r(sp, list("nLMHPW") + ["V"], list("nLMXY") + ["X2"]) for sp in ("dev", "test")}
print()
report("49", [b["dev"]], t49)
report("54  49 + V (24e side) + VX (27b side)", [v["dev"]], v["test"])
J = {**{o["id"]: o["judged"] for o in json.load(open(os.path.join(S, "judged110.json")))},
     **{int(k): x for k, x in json.load(open(os.path.join(S, "judged49.json")))["verdicts"].items()}}
ch = [i for i in range(len(test)) if v["test"][i] != t49[i]]
jj = [i for i in ch if J.get(test[i]["id"], "?") in ("S", "R", "N")]
L = "SRN"
print(f"\ntest labels changed vs 49: {len(ch)} (real claims {sum(test[i]['id'] < 32000 for i in ch)})"
      f" | judged {len(jj)}: 54 {sum(L[int(v['test'][i])] == J[test[i]['id']] for i in jj)} / 49 {sum(L[int(t49[i])] == J[test[i]['id']] for i in jj)}")
print("unjudged changed ids:", [test[i]["id"] for i in ch if i not in jj])
