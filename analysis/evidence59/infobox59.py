# Written with help from Claude (Anthropic), a generative AI assistant.
"""59b follow-up (CPU): do CFEVER gold evidence sets ever use infobox lines ("| key = value")?
And on dev: how did the NEI-rescue switches fare when the new set's support rests on infobox lines?"""
import json, pickle, glob, runpy
from pathlib import Path
import torch
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8-sig") if l.strip()]
train, dev = read_jsonl("train.jsonl"), read_jsonl("dev.jsonl")
need = {a[2] for r in train + dev if r["label"].upper() != "NOT ENOUGH INFO" for g in r["evidence"] for a in g}
D57 = pickle.load(open("bert_student_output/data/evidence57/sets.pkl", "rb"))["dev"]
need |= {p for x in D57 for s in x["sets"] for p, _ in s}
lines = {}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for l in f:
        g = json.loads(l)
        if g["id"] in need:
            lines[g["id"]] = {int(p[0]): p[1].strip() for p in (r.split("\t") for r in g["lines"].split("\n")) if len(p) >= 2 and p[0].isdigit()}
ib = lambda p, s: lines.get(p, {}).get(s, "").startswith("|") or lines.get(p, {}).get(s, "").startswith("Infobox")
for name, rows in (("train", train), ("dev", dev)):
    sents = [(a[2], a[3]) for r in rows if r["label"].upper() != "NOT ENOUGH INFO" for g in r["evidence"] for a in g]
    print(f"{name}: gold evidence sentences {len(sents)}, infobox lines among them {sum(ib(*s) for s in sents)}")
# share of infobox lines among pages' sentences overall (for scale)
allp = [ib(p, s) for p in list(lines)[:3000] for s in lines[p]]
print(f"infobox share of all lines on these pages: {sum(allp) / len(allp):.3f}")
# dev switches of the rule
b = runpy.run_path(str(Path(__file__).with_name("_base59.py")))
dev_pred, gold = b["dev_pred"], b["gold"]
P = [torch.load(f)["dev"] for f in sorted(glob.glob("bert_student_output/data/evidence57/probs_*.pt"))]
res = {True: [0, 0], False: [0, 0]}
for k, x in enumerate(D57):
    n = x["i"]
    if int(dev_pred[n]) != 2 or len(x["sets"]) < 2:
        continue
    pr = torch.stack([p[k] for p in P]).mean(0); sr = pr[1:, :2].max(1).values; j = int(sr.argmax()); c = int(pr[j + 1, :2].argmax())
    if sr[j] >= 0.5 and pr[j + 1, c] - pr[0, c] >= 0.10:
        s = x["sets"][j + 1]; heavy = sum(ib(*e) for e in s) >= 2
        res[heavy][int(gold[n]) == 2] += 1
for h in (True, False):
    print(f"dev switches with {'>=2' if h else '<2'} infobox lines in the set: gold S/R {res[h][0]}, gold NEI {res[h][1]}")
