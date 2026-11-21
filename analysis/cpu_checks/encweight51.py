# Written with help from Claude (Anthropic), a generative AI assistant.
# 51 (CPU check): give the encoder group equal weight with the LLM groups combined (fixed before results):
#   each side of 29e's rule = 0.5 * mean(4 encoders) + 0.5 * mean(LLM members), instead of a flat mean over all members.
# Applied to encoder groups a (20f), 49, 49d, 49g. 29e's swap flips copied as in merge47.py.
# Bar fixed before results: a weighted result counts only if dev >= 2358 (49 flat, measured the same way: 2355, + 3).
import os, runpy, torch
S = os.path.dirname(os.path.abspath(__file__))
m = runpy.run_path(os.path.join(S, "merge47.py"), run_name="m47")
c1, members, report, with_swap = m["c1"], m["members"], m["report"], m["with_swap"]
for g, p in (("n", "sub49n"), ("d", "sub49dn"), ("g", "sub49gn")):
    members[g] = c1["load"](p)
mean = lambda gs, sp: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
def r28(sp, enc, w):
    side = lambda llm: mean(enc, sp) if w is None and False else (
        mean(enc + llm, sp) if w is None else w * mean(enc, sp) + (1 - w) * mean(llm, sp))
    p24, p27 = side("LMHPW"), side("LMXY")
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return p24.argmax(1)
print()
for enc, name in (("a", "a (20f)"), ("n", "49"), ("d", "49d"), ("g", "49g")):
    for w, tag in ((None, "flat"), (0.5, "enc 50%")):
        v = {sp: with_swap(sp, r28(sp, enc, w)) for sp in ("dev", "test")}
        report(f"{name:8s} {tag}", [v["dev"]], v["test"])

# breakdown of the judged claims for 49g at 50%, by source, and save its test labels for a manual check
import json, csv
v = {sp: with_swap(sp, r28(sp, "g", 0.5)) for sp in ("dev", "test")}
test, t29 = m["test"], m["t29"]
J110 = {o["id"]: o["judged"] for o in json.load(open(os.path.join(S, "judged110.json"))) if o["judged"] != "-"}
J49 = {int(k): x for k, x in json.load(open(os.path.join(S, "judged49.json")))["verdicts"].items() if x != "?"}
Lb = "SRN"
ch = [i for i in range(len(test)) if test[i]["id"] < 32000 and v["test"][i] != t29[i]]
for name, J in (("judged110", J110), ("judged49", {k: x for k, x in J49.items() if k not in J110})):
    jj = [i for i in ch if test[i]["id"] in J]
    print(f"{name}: {len(jj)} of {len(ch)} changed claims judged | 49g-50% right {sum(Lb[int(v['test'][i])] == J[test[i]['id']] for i in jj)}, 29e right {sum(Lb[int(t29[i])] == J[test[i]['id']] for i in jj)}")
flow = {}
for i in ch:
    k = Lb[int(t29[i])] + "->" + Lb[int(v["test"][i])]; flow[k] = flow.get(k, 0) + 1
print("label changes 29e -> 49g-50%:", dict(sorted(flow.items(), key=lambda kv: -kv[1])))
torch.save(v, "/tmp/claude-1037/-home-S115065538/0b303ab5-7ddf-4d4f-85ed-7b8e883775f3/scratchpad/w49g_labels.pt")
