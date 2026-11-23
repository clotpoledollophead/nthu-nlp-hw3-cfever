# Written with help from Claude (Anthropic), a generative AI assistant.
"""58 step 1 (CPU): 57 with a wider candidate pool (scheme E of reach58.py, chosen from reachability alone).

Fixed before results (see EXPERIMENT_LOG.md, "58 setup"):
- Claims: every dev claim, and every real test claim (id < 32000) that 49 or 41c labels supports / refutes.
  (Dev uses all claims, so the rule can be scored against gold; the decision step only touches S / R predictions.)
- Base set = the final top-5 evidence (20c). Each alternative replaces slot 5 (the lowest-ranked sentence) with one candidate:
  57's candidates (line 0 or within ±3 lines of a top-5 sentence on a top-5 page) plus the first 20 of the sub14 reranker pool
  (mean rank of the DeBERTa and RoBERTa rerankers), not already in the set.
- Context = the notebooks' build_context (sentences grouped by page in line order, page title first).
Output: bert_student_output/data/evidence57/sets.pkl with, per split, the claims, the sets and their contexts.
Usage: python3 analysis/evidence58/prep58.py"""
import csv, glob, json, pickle, re
from pathlib import Path

OUT = Path("bert_student_output/data/evidence58"); OUT.mkdir(parents=True, exist_ok=True)
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8-sig") if l.strip()]
dev, test = read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")
ev = json.load(open("bert_student_output/past_submissions/submission-20c/submission-20c-evidence.json", encoding="utf-8"))
assert ev["dev_ids"] == [r["id"] for r in dev] and ev["test_ids"] == [r["id"] for r in test]
EV = {"dev": [[tuple(e) for e in x[:5]] for x in ev["dev_evidence"]], "test": [[tuple(e) for e in x[:5]] for x in ev["test_evidence"]]}
labels_of = lambda name: [r["predicted_label"] for r in csv.DictReader(open(f"bert_student_output/past_submissions/submission-{name}/submission-{name}.csv", encoding="utf-8"))]
t49, t41 = labels_of("49"), labels_of("41c")
claims_idx = {"dev": list(range(len(dev))),
              "test": [i for i, r in enumerate(test) if r["id"] < 32000 and ("NOT ENOUGH INFO" not in (t49[i], t41[i]) or t49[i] != t41[i])]}

POOLS = {sp: [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(f"bert_student_output/cache/rerank_scores/rerank_scores_sub14_*_{sp}_*.json"))] for sp in EV}
assert all(len(v) == 2 and all(len(P) == len(EV[sp]) for P in v) for sp, v in POOLS.items())
def pool(sp, n, k=20):
    rank = {}
    for P in POOLS[sp]:
        for r, (_, p, s) in enumerate(P[n]):
            rank.setdefault((p, s), []).append(r)
    return sorted(rank, key=lambda q: sum(rank[q]) / len(rank[q]) + 1000 * (len(rank[q]) < len(POOLS[sp])))[:k]
pages = {p for sp in EV for x in EV[sp] for p, _ in x} | {p for sp in EV for n in claims_idx[sp] for p, _ in pool(sp, n)}
page_sentences = {}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for line in f:
        page = json.loads(line)
        if page["id"] not in pages:
            continue
        s = {}
        for raw in page["lines"].split("\n"):
            parts = raw.split("\t")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].strip():
                s[int(parts[0])] = parts[1].strip()
        page_sentences[page["id"]] = s

def base_title(page_id):
    return re.sub(r"_\(.*\)$", "", page_id).replace("_", " ").replace(" ", "")

def build_context(evidence):   # identical to the notebooks
    parts = []
    for page in dict.fromkeys(p for p, _ in evidence):
        ids = sorted(sid for p, sid in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(page_sentences[page][sid] for sid in ids))
    return " ".join(parts)

def candidates(evidence, extra):
    have, out = set(evidence), []
    for page in dict.fromkeys(p for p, _ in evidence):
        lines = page_sentences.get(page, {})
        near = {0} | {sid + d for p, sid in evidence if p == page for d in (-3, -2, -1, 1, 2, 3)}
        out += [(page, sid) for sid in sorted(near) if sid in lines and (page, sid) not in have]
    out += [c for c in extra if c[1] in page_sentences.get(c[0], {}) and c not in have and c not in out]
    return out

# The base contexts must equal what the classifiers saw (the 49 notebook's dump).
D = pickle.load(open("bert_student_output/data/rwkv54/rwkv_inputs.pkl", "rb"))
assert D["dev"][1] == [build_context(x) for x in EV["dev"]] and D["test"][1] == [build_context(x) for x in EV["test"]], "context mismatch"
data = {}
for sp, rows in (("dev", dev), ("test", test)):
    items = []
    for i in claims_idx[sp]:
        base = EV[sp][i]
        alts = [base[:4] + [c] for c in candidates(base, pool(sp, i))]
        items.append({"i": i, "claim": rows[i]["claim"], "sets": [base] + alts, "contexts": [build_context(s) for s in [base] + alts]})
    data[sp] = items
    print(sp, "claims", len(items), "| alternative sets", sum(len(x["sets"]) - 1 for x in items),
          f"(mean {sum(len(x['sets']) - 1 for x in items) / len(items):.1f})")
# Reachability on dev: missing gold sentences that some alternative would add
gold_sets = [[{(a[2], a[3]) for a in g} for g in r["evidence"]] if r["label"].upper() != "NOT ENOUGH INFO" else [] for r in dev]
miss = [(n, g) for n, gs in enumerate(gold_sets) if gs and not any(g <= set(EV["dev"][n]) for g in gs) for g in gs[:1]]
fixable = sum(any(g <= set(s) for gg in gold_sets[n] for g in [gg] for s in data["dev"][n]["sets"][1:]) for n, _ in miss)
print(f"dev S/R claims missing gold evidence: {len(miss)}; completed by some single slot-5 swap (any gold group): {fixable}")
pickle.dump(data, open(OUT / "sets.pkl", "wb"))
print("saved", OUT / "sets.pkl")
