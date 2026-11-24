# Written with help from Claude (Anthropic), a generative AI assistant.
"""Turn 57's scores (probs_<prefix>_<model>.pt over sets.pkl) into the cache the Kaggle 57-49 notebook reads:
bert_student_output/cache/evidence57/completion_probs_<prefix>_<model>_<fp>.pt = {"dev": [...], "test": [...]}, one tensor
(n_sets, 3) per claim, for exactly the claims and candidate sets the notebook builds (all dev claims; real test claims that
49 labels supports / refutes). fp is the notebook's fingerprint of (prefix, model, every claim and context), so a cache only
loads when the notebook rebuilds the same sets. Writes the files to the local cache and to kaggle_upload/.
Usage: [LABELS=41c] nlp-hw3/bin/python analysis/evidence57/make_kaggle_cache57.py"""
import csv, hashlib, json, os, pickle, shutil
from pathlib import Path
import torch

def fingerprint(*parts):   # identical to the notebook
    digest = hashlib.sha256()
    for part in parts:
        digest.update(json.dumps(part, ensure_ascii=False, default=str).encode("utf-8"))
    return digest.hexdigest()[:12]

DIR = Path("bert_student_output/data/evidence57")
data = pickle.load(open(DIR / "sets.pkl", "rb"))
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8-sig") if l.strip()]
test = read_jsonl("test.jsonl")
L = os.environ.get("LABELS", "49")   # 49 (57-49 / 66-49 notebooks) or 41c (66-41c notebook)
t49 = [r["predicted_label"] for r in csv.DictReader(open(f"bert_student_output/past_submissions/submission-{L}/submission-{L}.csv", encoding="utf-8"))]
want = {"dev": list(range(3000)), "test": [i for i, r in enumerate(test) if r["id"] < 32000 and t49[i] != "NOT ENOUGH INFO"]}
pos = {sp: {x["i"]: k for k, x in enumerate(data[sp])} for sp in data}
items = {sp: [data[sp][pos[sp][i]] for i in want[sp]] for sp in want}
fp_items = [(x["claim"], x["contexts"]) for sp in ("dev", "test") for x in items[sp]]
out_dirs = [Path("bert_student_output/cache/evidence57"), Path("kaggle_upload/cfever-saved-results/bert_student_output/cache/evidence57")]
for d in out_dirs:
    d.mkdir(parents=True, exist_ok=True)
for prefix in ("sub24e", "sub27bX", "sub27bY"):
    for short in ("Qwen3.5-0.8B", "Qwen3-0.6B"):
        P = torch.load(DIR / f"probs_{prefix}_{short}.pt")
        sub = {sp: [P[sp][pos[sp][i]].clone() for i in want[sp]] for sp in want}
        name = f"completion_probs_{prefix}_{short}_{fingerprint(prefix, short, fp_items)}.pt"
        torch.save(sub, out_dirs[0] / name); shutil.copy2(out_dirs[0] / name, out_dirs[1] / name)
        print("wrote", name, {sp: len(v) for sp, v in sub.items()})
