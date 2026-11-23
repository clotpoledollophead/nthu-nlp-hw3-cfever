# Written with help from Claude (Anthropic), a generative AI assistant.
# 49s / 49a (CPU check): 49's rule with group n replaced by the SWA (49s) or FGM (49a) encoders; 29e's swap flips copied.
# Fixed before results: replaces 49 only if dev >= 2358 (49 = 2355 measured this way) and not worse on the judged test claims it changes.
import os, json, csv, runpy, torch
S = os.path.dirname(os.path.abspath(__file__))
m = runpy.run_path(os.path.join(S, "merge47.py"), run_name="m47")
c1, members, report, with_swap, gold, test = m["c1"], m["members"], m["report"], m["with_swap"], m["gold"], m["test"]
for g, p in {"n": "sub49n", "s": "sub49sn", "f": "sub49an"}.items():
    members[g] = c1["load"](p)
acc = lambda g: [round((x["dev"].argmax(1) == gold).float().mean().item(), 4) for x in members[g]]
print("encoder dev accuracy (sorted file order):", {g: acc(g) for g in "nsf"})
def r(sp, e):
    flat = lambda gs: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
    p24, p27 = flat(e + "LMHPW"), flat(e + "LMXY")
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return with_swap(sp, p24.argmax(1))
lab = {"supports": 0, "refutes": 1, "not enough info": 2}
t49 = torch.tensor([lab[x["predicted_label"].lower()] for x in csv.DictReader(open("bert_student_output/past_submissions/submission-49/submission-49.csv", encoding="utf-8"))])
assert (r("test", "n") == t49).all()
J = {**{o["id"]: o["judged"] for o in json.load(open(os.path.join(S, "judged110.json")))},
     **{int(k): x for k, x in json.load(open(os.path.join(S, "judged49.json")))["verdicts"].items()}}
L = "SRN"
print()
report("49", [r("dev", "n")], t49)
for g, name in (("s", "49s (SWA)"), ("f", "49a (FGM)")):
    v = {sp: r(sp, g) for sp in ("dev", "test")}
    report(name, [v["dev"]], v["test"])
    ch = [i for i in range(len(test)) if v["test"][i] != t49[i]]
    jj = [i for i in ch if J.get(test[i]["id"], "?") in ("S", "R", "N")]
    print(f"    vs 49: {len(ch)} test labels changed | judged {len(jj)}: {name} right {sum(L[int(v['test'][i])] == J[test[i]['id']] for i in jj)}"
          f" / 49 right {sum(L[int(t49[i])] == J[test[i]['id']] for i in jj)}")
