# Written with help from Claude (Anthropic), a generative AI assistant.
# 50 (CPU check): average the two warmed encoder seeds (49 = seed 2026, 49b = seed 2027) inside the encoder slot of 29e's rule.
# Fixed before results:  A = encoder slot = per-model mean(49, 49b);  B = A + 41c's switches;  C = 49 + 41c's switches (reference).
# Swap detector: 29e's flips copied (as in merge47.py). 49 itself is shown both ways (copied flips / its own CSV labels).
import os, runpy, csv, torch
S = os.path.dirname(os.path.abspath(__file__))
m = runpy.run_path(os.path.join(S, "merge47.py"), run_name="m47")
c1, members, report, with_swap, add41, d41, t41 = m["c1"], m["members"], m["report"], m["with_swap"], m["add41"], m["d41"], m["t41"]
members["n"], members["b"], members["c"] = c1["load"]("sub49n"), c1["load"]("sub49bn"), c1["load"]("sub49cn")
members["v"] = [{sp: (x[sp].float() + y[sp].float()) / 2 for sp in ("dev", "test")} for x, y in zip(members["n"], members["b"])]
def r28n(sp, enc):
    flat = lambda gs: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
    p24, p27 = flat(enc + "LMHPW"), flat(enc + "LMXY")
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return p24.argmax(1)
lab = {"supports": 0, "refutes": 1, "not enough info": 2}
t49 = torch.tensor([lab[r["predicted_label"].lower()] for r in csv.DictReader(open(
    "bert_student_output/past_submissions/submission-49/submission-49.csv", encoding="utf-8"))])
print()
for name, enc in (("49 (seed 2026)", "n"), ("49b (seed 2027)", "b"), ("49c (control)", "c"), ("A  slot = mean(49, 49b)", "v")):
    v = {sp: with_swap(sp, r28n(sp, enc)) for sp in ("dev", "test")}
    report(name, [v["dev"]], v["test"])
    if enc == "v":
        report("B  A + 41c switches", [add41("dev", v["dev"], d) for d in d41], add41("test", v["test"], t41))
        torch.save(v, "/tmp/claude-1037/-home-S115065538/0b303ab5-7ddf-4d4f-85ed-7b8e883775f3/scratchpad/seedavg_labels.pt")
v49 = {sp: with_swap(sp, r28n(sp, "n")) for sp in ("dev", "test")}
report("C  49 + 41c switches", [add41("dev", v49["dev"], d) for d in d41], add41("test", t49, t41))
