# Written with help from Claude (Anthropic), a generative AI assistant.
# 47 (CPU check): average the extra LLM groups trained on 2026-11-18 into the existing slots of 29e's rule.
# Same recipe, different learning rate / epochs: O (W, lr 1e-4), C (W, lr 5e-5), Z (W, 3 ep), F (Y, 3 ep).
# Combinations fixed before results ("slot" = per-model mean inside the slot, so the slot keeps its weight):
#  A: W slot = mean(W, O, C)                 B: W slot = mean(W, O, C, Z), Y slot = mean(Y, F)
#  C: O and C added as extra members (LLM weight on the 24e side goes up)
#  D: A + 41c's switches                     E: B + 41c's switches
# 29e's swap detector is applied by copying its flips (claims where 29e differs from 28o) onto each variant.
import os, json, glob, csv
S = os.path.dirname(os.path.abspath(__file__))
import numpy as np, torch
c1 = {}; exec(open(os.path.join(S, "cell1.py"), encoding="utf-8").read(), c1)
gold, strict, base, dev, test, members = c1["gold"], c1["strict"], c1["base29e"], c1["dev"], c1["test"], c1["members"]
for g, p in {"O": "sub46eO", "C": "sub46fC", "Z": "sub46bZ", "F": "sub46cF"}.items():
    members[g] = c1["load"](p)
def slot(gs):   # per-model mean across groups with the same two models (Qwen3-0.6B, Qwen3.5-0.8B in sorted file order)
    return [{sp: torch.stack([members[g][k][sp].float() for g in gs]).mean(0) for sp in ("dev", "test")} for k in range(2)]
def flat(gs, sp, sub):
    return torch.stack([x[sp].float() for g in gs for x in sub.get(g, members[g])]).mean(0)
def r28(sp, sub={}, extra=""):
    p24, p27 = flat("aLMHPW" + extra, sp, sub), flat("aLMXY", sp, sub)
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return p24.argmax(1)
lab = {"supports": 0, "refutes": 1, "not enough info": 2}
rd = lambda f: torch.tensor([lab[r["predicted_label"].lower()] for r in csv.DictReader(open(f, encoding="utf-8"))])
P = "bert_student_output/past_submissions"
t29, t41 = rd(f"{P}/submission-29e/submission-29e.csv"), rd(f"{P}/submission-41c/submission-41c.csv")
o28 = {"dev": r28("dev"), "test": r28("test")}
assert os.environ.get("RETRAIN") == "1" or strict(o28["dev"]) == 2348
swap = {"dev": base != o28["dev"], "test": t29 != o28["test"]}
BASE = {"dev": base, "test": t29}
def with_swap(sp, p):
    p = p.clone(); p[swap[sp]] = BASE[sp][swap[sp]]; return p
# 41c switches (as in merge46.py)
STEP = json.load(open("bert_student_output/cache/rule_step/rule_step_41c_951c23433c00.json"))
Pd = {sp: c1["rule_28o"](sp) for sp in ("dev", "test")}
real = {"dev": [True] * len(dev), "test": [r["id"] < 32000 for r in test]}
def rule41c(sp, prob):
    top = Pd[sp].topk(2, 1); mg = top.values[:, 0] - top.values[:, 1]; pred = BASE[sp].clone()
    cand = [i for i in range(len(mg)) if mg[i] < 0.5 and real[sp][i] and int(BASE[sp][i]) in top.indices[i].tolist()]
    for n, i in enumerate(cand):
        pair = tuple(sorted(int(x) for x in top.indices[i]))
        if mg[i] >= 0.2: continue
        cur = int(pred[i]); other = pair[1] if cur == pair[0] else pair[0]
        if (prob[n] if other == pair[1] else 1 - prob[n]) >= 0.8: pred[i] = other
    return pred
d41 = [] if os.environ.get("RETRAIN") == "1" else [rule41c("dev", p) for p in STEP["cv_probs"]]
assert os.environ.get("RETRAIN") == "1" or (rule41c("test", STEP["test_prob"]) == t41).all()
def add41(sp, p, ref41):
    p = p.clone(); m = (ref41 != BASE[sp]) & (p == BASE[sp]); p[m] = ref41[m]; return p
J = {o["id"]: o["judged"] for o in json.load(open(os.path.join(S, "judged110.json")))}
L = "SRN"
def report(name, dev_preds, tp):
    hits = [strict(p) for p in dev_preds]
    ch = [i for i in range(len(test)) if tp[i] != t29[i]]; jj = [i for i in ch if J.get(test[i]["id"], "-") != "-"]
    print(f"{name:36s} dev {hits if len(hits) > 1 else hits[0]} mean {np.mean(hits):.1f} | test vs 29e {len(ch)} vs 41c {int((tp != t41).sum())}"
          f" | judged {len(jj)}: new {sum(L[int(tp[i])] == J[test[i]['id']] for i in jj)} / 29e {sum(L[int(t29[i])] == J[test[i]['id']] for i in jj)}")
subA, subB = {"W": slot("WOC")}, {"W": slot("WOCZ"), "Y": slot("YF")}
A = {sp: with_swap(sp, r28(sp, subA)) for sp in ("dev", "test")}
B = {sp: with_swap(sp, r28(sp, subB)) for sp in ("dev", "test")}
C = {sp: with_swap(sp, r28(sp, extra="OC")) for sp in ("dev", "test")}
print()
if os.environ.get("RETRAIN") != "1": report("reference 29e", [base], t29)
if os.environ.get("RETRAIN") != "1": report("reference 41c (5 seeds)", d41, t41)
if os.environ.get("RETRAIN") != "1": report("A  W slot = W+O+C", [A["dev"]], A["test"])
if os.environ.get("RETRAIN") != "1": report("B  W slot = W+O+C+Z, Y slot = Y+F", [B["dev"]], B["test"])
if os.environ.get("RETRAIN") != "1": report("C  O, C as extra members", [C["dev"]], C["test"])
if os.environ.get("RETRAIN") != "1": report("D  A + 41c switches", [add41("dev", A["dev"], d) for d in d41], add41("test", A["test"], t41))
if os.environ.get("RETRAIN") != "1": report("E  B + 41c switches", [add41("dev", B["dev"], d) for d in d41], add41("test", B["test"], t41))
