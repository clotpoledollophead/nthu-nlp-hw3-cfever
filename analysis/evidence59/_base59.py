# Written with help from Claude (Anthropic), a generative AI assistant.
"""59 diagnosis (CPU, dev only): ceilings for two evidence-recall ideas on the post-57 dev evidence.

Idea 1, set fill: when the top 5 comes from one page, put the best sentence from another page into slot 5.
  Rules fixed before looking (scored as dev strict with 49's labels; base = 57's dev evidence):
    R1 single-page top 5 -> slot 5 := best other-page candidate by the conditional (20c) score
    R2 single-page top 5 -> slot 5 := best other-page candidate by the sub14 pool mean rank
    R3 like R1, but only if that candidate's conditional score > slot 5's
  Bar to go further: +3 dev strict over the base (same margin as 57).
Idea 2, second hop: pages never retrieved, reached via
    L  link targets of all five top-5 sentences
    T  pages whose base title (length >= 3) is a substring of a top-5 sentence
  Ceiling = misses completed by replacing slot 5 (or slots 4-5 for two sentences) with sentences from those pages.
Usage: nlp-hw3/bin/python analysis/evidence59/diag59.py"""
import glob, json, pickle, re, runpy
from collections import Counter
from pathlib import Path
import torch

S = Path(__file__).resolve().parents[1]
m = runpy.run_path(str(S / "cpu_checks" / "merge47.py"), run_name="m47")
c1, members, with_swap, gold = m["c1"], m["members"], m["with_swap"], m["gold"]
import os
members["n"] = c1["load"](os.environ.get("N_PREFIX", "sub49n"))   # 71: N_PREFIX=sub71r swaps in another encoder group
flat = lambda gs: torch.stack([x["dev"].float() for g in gs for x in members[g]]).mean(0)
p24, p27 = flat("nLMHPW"), flat("nLMXY")
rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
dev_pred = with_swap("dev", p24.argmax(1))

# 57's dev evidence (decide57's rule at gain 0.10)
D57 = Path("bert_student_output/data/evidence57")
data = pickle.load(open(D57 / "sets.pkl", "rb"))["dev"]
P = [torch.load(f)["dev"] for f in sorted(glob.glob(str(D57 / "probs_*.pt")))]
assert len(P) == 6
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8-sig") if l.strip()]
dev = read_jsonl("dev.jsonl")
gold_sets = [[{(a[2], a[3]) for a in g} for g in r["evidence"]] if r["label"].upper() != "NOT ENOUGH INFO" else [] for r in dev]
evid = [list(x["sets"][0]) for x in data]
base20c = [list(x["sets"][0]) for x in data]
for k, x in enumerate(data):
    lab = int(dev_pred[x["i"]])
    if lab == 2:
        continue
    pr = torch.stack([p[k] for p in P]).mean(0)[:, lab]
    if len(pr) > 1:
        b = int(pr[1:].argmax()) + 1
        if pr[b] - pr[0] >= 0.10:
            evid[x["i"]] = list(x["sets"][b])
ok = lambda n, e: any(g <= set(e) for g in gold_sets[n])
def strict(E):
    return sum(int(dev_pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or ok(n, E[n])) for n in range(len(dev)))
base = strict(evid)
print("dev strict, 49 labels, 57 evidence:", base, "| 20c evidence:", strict(base20c))
assert os.environ.get("RETRAIN") == "1" or os.environ.get("N_PREFIX", "sub49n") != "sub49n" or base == 2365 or base == 2363, base   # 2365 = CPU replication of 57 in decide57 at 0.10 (notebook printout 2363)
misses = [n for n in range(len(dev)) if gold_sets[n] and not ok(n, evid[n])]
print("S/R misses:", len(misses), "| with correct label:", sum(int(dev_pred[n]) == int(gold[n]) for n in misses))

