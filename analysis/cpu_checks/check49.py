# Written with help from Claude (Anthropic), a generative AI assistant.
# 49 follow-up (CPU): per-encoder accuracy a vs n; 49's test labels vs 29e / 41c and the judged sample; 49 + 41c's switches.
import os, runpy, csv, torch
S = os.path.dirname(os.path.abspath(__file__))
m = runpy.run_path(os.path.join(S, "merge47.py"), run_name="m47")
c1, members, report, with_swap, add41, d41, t41, gold = m["c1"], m["members"], m["report"], m["with_swap"], m["add41"], m["d41"], m["t41"], m["gold"]
members["n"] = c1["load"]("sub49n")
names = ["roberta-wwm-ext-large", "Erlangshen-DeBERTa", "Erlangshen-Roberta-NLI", "macbert-large"]   # sorted file order
for g in "an":
    print(g, [round((x["dev"].argmax(1) == gold).float().mean().item(), 4) for x in members[g]])
def r28n(sp, enc):
    flat = lambda gs: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
    p24, p27 = flat(enc + "LMHPW"), flat(enc + "LMXY")
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return p24.argmax(1)
lab = {"supports": 0, "refutes": 1, "not enough info": 2}
t49 = torch.tensor([lab[r["predicted_label"].lower()] for r in csv.DictReader(open("bert_student_output/submission-49.csv", encoding="utf-8"))])
v = {sp: with_swap(sp, r28n(sp, "n")) for sp in ("dev", "test")}
print("swap-copy rebuild matches 49.csv on test:", bool((v["test"] == t49).all()), "| differing", int((v["test"] != t49).sum()))
print()
report("49 (notebook csv)", [v["dev"]], t49)
report("49 + 41c switches", [add41("dev", v["dev"], d) for d in d41], add41("test", t49, t41))
