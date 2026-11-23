# Written with help from Claude (Anthropic), a generative AI assistant.
"""58 step 3 (CPU): 57's rule on 58's wider candidate sets; adopt if dev strict >= 2368 (57 + 3).
For a claim whose final label is supports / refutes: gain(c) = mean over W, X, Y (6 models) of P(label | set with c) − P(label | base set);
take the best c if gain >= 0.10. Labels never change. Dev uses 49's dev labels (2355 measured the CPU way); (57 step 3 text follows; the bar here is 2368.)
Writes past_submissions/submission-58-49 and submission-58-41c (49's / 41c's labels with the new evidence) only if adopted."""
import csv, glob, json, os, pickle, runpy
from pathlib import Path
import torch

GAIN, BAR = 0.10, 2368
DIR = Path("bert_student_output/data/evidence58")
S = Path(__file__).resolve().parents[1] / "cpu_checks"
m = runpy.run_path(str(S / "merge47.py"), run_name="m47")
c1, members, with_swap, gold = m["c1"], m["members"], m["with_swap"], m["gold"]
members["n"] = c1["load"]("sub49n")
def rule49(sp):
    flat = lambda gs: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
    p24, p27 = flat("nLMHPW"), flat("nLMXY")
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return with_swap(sp, p24.argmax(1))
dev_pred = rule49("dev")

data = pickle.load(open(DIR / "sets.pkl", "rb"))
files = sorted(glob.glob(str(DIR / "probs_*.pt")))
assert len(files) == 6, files
P = [torch.load(f) for f in files]
mean = {sp: [torch.stack([p[sp][k] for p in P]).mean(0) for k in range(len(data[sp]))] for sp in data}   # per claim: (n_sets, 3)

def choose(sp, k, lab, gain):
    pr = mean[sp][k][:, lab]
    best = int(pr[1:].argmax()) + 1 if len(pr) > 1 else 0
    return best if best and pr[best] - pr[0] >= gain else 0

read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8-sig") if l.strip()]
dev, test = read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")
gold_sets = [[{(a[2], a[3]) for a in g} for g in r["evidence"]] if r["label"].upper() != "NOT ENOUGH INFO" else [] for r in dev]
def strict(pred, evid):
    return sum(int(pred[n]) == int(gold[n]) and (int(gold[n]) == 2 or any(g <= set(evid[n]) for g in gold_sets[n])) for n in range(len(dev)))

def dev_run(gain):
    evid = [x["sets"][0] for x in data["dev"]]
    changed = fixed = broke = 0
    for k, x in enumerate(data["dev"]):
        lab = int(dev_pred[x["i"]])
        if lab == 2:
            continue
        c = choose("dev", k, lab, gain)
        if c:
            n = x["i"]; old = any(g <= set(evid[n]) for g in gold_sets[n]); evid[n] = x["sets"][c]
            new = any(g <= set(evid[n]) for g in gold_sets[n]); changed += 1; fixed += new and not old; broke += old and not new
    return strict(dev_pred, evid), changed, fixed, broke

base = strict(dev_pred, [x["sets"][0] for x in data["dev"]])
print("dev strict with the base evidence (49's labels):", base)
assert base == 2355
for gain in (GAIN, 0.02, 0.05, 0.20):
    s, ch, fx, br = dev_run(gain)
    print(f"{'PRIMARY ' if gain == GAIN else 'diagnostic'} gain >= {gain:.2f}: dev strict {s} ({s - base:+d}) | evidence changed {ch}, completed {fx}, broken {br}")
primary = dev_run(GAIN)[0]
adopt = primary >= BAR
print(f"rule: dev strict {primary} >= {BAR}?", "ADOPT" if adopt else "not adopted")

idx = {x["i"]: k for k, x in enumerate(data["test"])}
for name in ("49", "41c"):
    rows = list(csv.DictReader(open(f"bert_student_output/past_submissions/submission-{name}/submission-{name}.csv", encoding="utf-8")))
    changed = 0
    for n, r in enumerate(rows):
        lab = {"supports": 0, "refutes": 1}.get(r["predicted_label"].lower())
        if lab is None or n not in idx:
            continue
        c = choose("test", idx[n], lab, GAIN)
        if c:
            r["predicted_evidence"] = json.dumps([list(e) for e in data["test"][idx[n]]["sets"][c]], ensure_ascii=False); changed += 1
    print(f"test {name}: evidence changed on {changed} real S/R claims")
    if adopt:
        out = Path(f"bert_student_output/past_submissions/submission-58-{name}"); out.mkdir(parents=True, exist_ok=True)
        with open(out / f"submission-58-{name}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "predicted_label", "predicted_evidence"]); w.writeheader(); w.writerows(rows)
        print("  wrote", out / f"submission-58-{name}.csv")
