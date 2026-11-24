# 46 (CPU check): merge 43c's best new encoder (ERNIE 3.0 xbase) with other methods. Combinations fixed before results:
#  A: ERNIE alone added to encoder group a (both 24e and 27b sides), then 29e's rule
#  B: A + 42t's U group in place of W        C: A + 41c's switches        D: B + 41c's switches
# 29e's swap detector is applied by copying its flips (claims where 29e differs from 28o) onto each variant.
import os, sys, json, glob, csv, collections
S = os.path.dirname(os.path.abspath(__file__))
import numpy as np, torch
c1 = {}; exec(open(os.path.join(S, "cell1.py"), encoding="utf-8").read(), c1)
gold, strict, base, labels, dev, test, members = c1["gold"], c1["strict"], c1["base29e"], c1["labels"], c1["dev"], c1["test"], c1["members"]
load1 = lambda pat: torch.load(glob.glob(f"bert_student_output/cache/cls_probs/{pat}")[0], map_location="cpu", weights_only=True)
E = {n: load1(f"cls_probs_sub43E_{n}_*[!n].pt") for n in ("ernie-3.0-xbase-zh", "chinese-electra-180g-large-discriminator", "bge-reranker-v2-m3")}
members["U"] = [load1("cls_probs_sub42tU_Qwen3.5-0.8B_*[!n].pt"), load1("cls_probs_sub42tU_Qwen3-0.6B_*.pt")]
def flat(gs, sp, extra):
    xs = [x[sp].float() for g in gs for x in members[g]] + [x[sp].float() for x in extra]
    return torch.stack(xs).mean(0)
def r28(sp, extra, w="W"):
    p24, p27 = flat("aLMHP" + w, sp, extra), flat("aLMXY", sp, extra)
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return p24.argmax(1)
lab = {"supports": 0, "refutes": 1, "not enough info": 2}
rd = lambda f: torch.tensor([lab[r["predicted_label"].lower()] for r in csv.DictReader(open(f, encoding="utf-8"))])
P = "bert_student_output/past_submissions"
t29, t41 = rd(f"{P}/submission-29e/submission-29e.csv"), rd(f"{P}/submission-41c/submission-41c.csv")
o28 = {"dev": r28("dev", []), "test": r28("test", [])}
assert strict(o28["dev"]) == 2348
swap = {"dev": base != o28["dev"], "test": t29 != o28["test"]}
print("29e swap flips copied: dev", int(swap["dev"].sum()), "test", int(swap["test"].sum()))
print("check 43c (all three e, 28o level):", strict(r28("dev", list(E.values()))), "(43c diag 2346)")
def with_swap(sp, p):
    p = p.clone(); ref = base if sp == "dev" else t29; p[swap[sp]] = ref[swap[sp]]; return p
# 41c switches: per-seed dev labels rebuilt as in kg45 (cached rule_step); apply a switch only where the variant agrees with 29e
STEP = json.load(open("bert_student_output/cache/rule_step/rule_step_41c_951c23433c00.json"))
Pd = {sp: c1["rule_28o"](sp) for sp in ("dev", "test")}
BASE = {"dev": base, "test": t29}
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
d41 = [rule41c("dev", p) for p in STEP["cv_probs"]]
assert (rule41c("test", STEP["test_prob"]) == t41).all()
def add41(sp, p, ref41):
    p = p.clone(); m = (ref41 != BASE[sp]) & (p == BASE[sp]); p[m] = ref41[m]; return p
J = {o["id"]: o["judged"] for o in json.load(open(os.path.join(S, "judged110.json")))}
L = "SRN"
def report(name, dev_preds, tp):
    hits = [strict(p) for p in dev_preds]
    ch = [i for i in range(len(test)) if tp[i] != t29[i]]; jj = [i for i in ch if J.get(test[i]["id"], "-") != "-"]
    c41 = int((tp != t41).sum())
    print(f"{name:34s} dev {hits if len(hits) > 1 else hits[0]} mean {np.mean(hits):.1f} | test vs 29e {len(ch)} vs 41c {c41} | judged {len(jj)}: new {sum(L[int(tp[i])] == J[test[i]['id']] for i in jj)} / 29e {sum(L[int(t29[i])] == J[test[i]['id']] for i in jj)}")
ern = [E["ernie-3.0-xbase-zh"]]
A = {sp: with_swap(sp, r28(sp, ern)) for sp in ("dev", "test")}
B = {sp: with_swap(sp, r28(sp, ern, "U")) for sp in ("dev", "test")}
print()
report("reference 29e", [base], t29)
report("reference 41c (5 seeds)", d41, t41)
report("A  ERNIE only in group a", [A["dev"]], A["test"])
report("B  A + U for W (43c x 42t)", [B["dev"]], B["test"])
report("C  A + 41c switches", [add41("dev", A["dev"], d) for d in d41], add41("test", A["test"], t41))
report("D  B + 41c switches", [add41("dev", B["dev"], d) for d in d41], add41("test", B["test"], t41))
