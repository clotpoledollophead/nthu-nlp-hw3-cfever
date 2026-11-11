"""Error analysis of submission 17b on dev (2026-11-11). CPU only; reads saved caches, trains nothing.

Reconstructs 17b's dev probabilities exactly as the notebook does (sub-15 / sub-15r probabilities on
sub-15 evidence, overwritten for the 960 claims whose 5th sentence the hop replaced), checks them
against the saved diagnostics, then breaks every error down by where the gold evidence was lost.

Run from the repo root:  nlp-hw3/bin/python analysis/error_analysis_17b/analyze.py
Writes summary.json, cases.csv and examples.md next to this script.
"""
import collections, csv, json, random, re
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "bert_student_output"
HERE = Path(__file__).resolve().parent
PROBS, SCORES, PAST = OUT / "cache/cls_probs", OUT / "cache/rerank_scores", OUT / "past_submissions"
LABELS = ["supports", "refutes", "NOT ENOUGH INFO"]
L = {l.upper(): i for i, l in enumerate(LABELS)}

dev = [json.loads(l) for l in open(ROOT / "dev.jsonl", encoding="utf-8-sig")]
gold = torch.tensor([L[d["label"].upper()] for d in dev])
N = len(dev)

# ---- evidence: sub 15 (= sub 14) and sub 16b/17b (hop) ----
e14 = json.loads((PAST / "submission-14/submission-14-evidence.json").read_text(encoding="utf-8"))
e16 = json.loads((PAST / "submission-16b/submission-16b-evidence.json").read_text(encoding="utf-8"))
assert e14["dev_ids"] == e16["dev_ids"] == [d["id"] for d in dev]
base_ev, hop_ev = e14["dev_evidence"], e16["dev_evidence"]
changed = [i for i in range(N) if base_ev[i] != hop_ev[i]]
assert len(changed) == 960, len(changed)

# ---- 17b probabilities ----
MODELS = ["chinese-roberta-wwm-ext-large", "chinese-macbert-large", "Erlangshen-Roberta-330M-NLI",
          "Erlangshen-DeBERTa-v2-710M-Chinese"]
def one(pattern):
    hits = sorted(PROBS.glob(pattern)); assert len(hits) == 1, (pattern, hits); return hits[0]
member = {}
for group, base_prefix, upd_prefix in (("A", "sub15", "sub16b"), ("B", "sub15r", "sub17b")):
    for m in MODELS:
        p = torch.load(one(f"cls_probs_{base_prefix}_{m}_*.pt"), map_location="cpu", weights_only=True)["dev"].clone()
        u = torch.load(one(f"cls_probs_{upd_prefix}_{m}_*.pt"), map_location="cpu", weights_only=True)["dev"]
        p[changed] = u
        member[(group, m)] = p
probs = torch.stack(list(member.values())).mean(0)
pred = probs.argmax(1)

# ---- gold evidence helpers ----
def groups(d):
    return [{(x[2], x[3]) for x in g} for g in d["evidence"] if g and g[0][2] is not None]
verifiable = [d["label"].upper() != "NOT ENOUGH INFO" for d in dev]
def covered(i, ev, k=5):
    s = set(map(tuple, ev[:k]))
    return any(g <= s for g in groups(dev[i]))
ev_ok = torch.tensor([(not verifiable[i]) or covered(i, hop_ev[i]) for i in range(N)])
strict = (pred == gold) & ev_ok

diag = json.loads((PAST / "submission-17b/submission-17b-dev-diagnostics.json").read_text(encoding="utf-8"))
ref = diag["submission 17b（本次）"]
assert int(strict.sum()) == ref["strict_hits"], (int(strict.sum()), ref["strict_hits"])
assert abs((pred == gold).float().mean().item() - ref["accuracy"]) < 1e-6
print(f"reconstructed 17b: accuracy {(pred == gold).float().mean():.4f}, strict {int(strict.sum())} (matches diagnostics)")

# ---- full ranking (sub-15 reranker averages + hop) to locate gold sentences ----
def load(name):
    return json.loads(one_s(name).read_text())
def one_s(pattern):
    hits = sorted(SCORES.glob(pattern)); assert len(hits) == 1, (pattern, hits); return hits[0]
r_dev, d_dev = load("rerank_scores_sub14_roberta_dev_*.json"), load("rerank_scores_sub14_deberta_dev_*.json")
r_hop, d_hop = load("rerank_scores_sub16b_roberta_devhop_*.json"), load("rerank_scores_sub16b_deberta_devhop_*.json")
def stats(items_list):
    v = np.array([s for items in items_list for s, _, _ in items]); return v.mean(), v.std()
(mr, sr), (md, sd) = stats(r_dev), stats(d_dev)
def averaged(a, b):
    other = {(p, s): (v - md) / sd for v, p, s in b}
    return sorted([((v - mr) / sr + other[(p, s)], p, s) for v, p, s in a], key=lambda x: -x[0])
ranked = []
for i in range(N):
    own = averaged(r_dev[i], d_dev[i])
    assert [[p, s] for _, p, s in own[:5]] == base_ev[i]
    hop = averaged(r_hop[i], d_hop[i])
    top5 = [tuple(x) for x in hop_ev[i]]
    rest = sorted([(v, p, s) for v, p, s in own + hop if (p, s) not in set(top5)], key=lambda x: -x[0])
    ranked.append(top5 + [(p, s) for _, p, s in rest])

def gold_stage(i):
    """Where the best gold group is lost. Uses the group that is ranked highest (smallest worst rank)."""
    pos = {x: r for r, x in enumerate(ranked[i])}
    pool_pages = {p for p, _ in ranked[i]}
    best = None
    for g in groups(dev[i]):
        worst = max(pos.get(x, 10**6) for x in g)
        key = (worst, len(g))
        if best is None or key < best[0]:
            best = (key, g)
    (worst, _), g = best
    if worst < 5: return "top5", g
    if worst < 10: return "rank6-10", g
    if worst < 10**6: return "rank11+", g
    if not {p for p, _ in g} <= pool_pages: return "page_not_retrieved", g
    return "sentence_not_preselected", g

def partial(i, g):
    return bool(g & set(map(tuple, hop_ev[i][:5])))

# ---- per-claim table ----
conf = probs.max(1).values
agree = torch.stack([m.argmax(1) for m in member.values()])            # 8 x N
n_agree = (agree == pred).sum(0)
multi = [verifiable[i] and all(len({p for p, _ in g}) > 1 for g in groups(dev[i])) for i in range(N)]
rows = []
for i, d in enumerate(dev):
    stage, g = gold_stage(i) if verifiable[i] else ("nei", set())
    rows.append({"id": d["id"], "gold": LABELS[gold[i]], "pred": LABELS[pred[i]], "label_ok": bool(pred[i] == gold[i]),
                 "strict_ok": bool(strict[i]), "gold_stage": stage,
                 "partial_gold_in_top5": partial(i, g) if verifiable[i] and stage != "top5" else None,
                 "gold_group_size": len(g), "multi_page": multi[i], "confidence": round(conf[i].item(), 4),
                 "members_agreeing": int(n_agree[i]), "hop_changed": i in set(changed),
                 "p_sup": round(probs[i, 0].item(), 4), "p_ref": round(probs[i, 1].item(), 4),
                 "p_nei": round(probs[i, 2].item(), 4), "claim": d["claim"], "domain": d.get("domain")})

# ---- summaries ----
S = {}
def ct(rs, a, b):
    t = collections.Counter((r[a], r[b]) for r in rs); return {f"{x}|{y}": n for (x, y), n in sorted(t.items())}
ver = [r for r in rows if r["gold"] != "NOT ENOUGH INFO"]
S["totals"] = {"claims": N, "label_correct": sum(r["label_ok"] for r in rows), "strict": int(strict.sum()),
               "label_wrong": sum(not r["label_ok"] for r in rows),
               "label_right_evidence_wrong": sum(r["label_ok"] and not r["strict_ok"] for r in rows)}
S["confusion_gold_pred"] = ct(rows, "gold", "pred")
S["verifiable_gold_stage"] = dict(collections.Counter(r["gold_stage"] for r in ver))
stage_order = ["top5", "rank6-10", "rank11+", "sentence_not_preselected", "page_not_retrieved"]
S["outcome_by_stage"] = {}
for lab in ("supports", "refutes"):
    for st in stage_order:
        rs = [r for r in ver if r["gold"] == lab and r["gold_stage"] == st]
        S["outcome_by_stage"][f"{lab}|{st}"] = {"n": len(rs), **collections.Counter(r["pred"] for r in rs)}
S["refutes_to_nei"] = {st: sum(r["gold"] == "refutes" and r["pred"] == "NOT ENOUGH INFO" and r["gold_stage"] == st for r in rows)
                       for st in stage_order}
S["supports_to_nei"] = {st: sum(r["gold"] == "supports" and r["pred"] == "NOT ENOUGH INFO" and r["gold_stage"] == st for r in rows)
                        for st in stage_order}
S["label_right_evidence_wrong_by_stage"] = dict(collections.Counter(r["gold_stage"] for r in ver if r["label_ok"] and not r["strict_ok"]))
S["partial_gold_when_not_top5"] = {f"{k[0]}|partial={k[1]}": v for k, v in
                                   collections.Counter((r["gold_stage"], r["partial_gold_in_top5"]) for r in ver if r["gold_stage"] != "top5").items()}
# ceiling: label right with gold already in top 5 is the max strict achievable without touching retrieval
S["ceilings"] = {
    "strict_if_all_top5_gold_claims_labelled_right": sum(r["gold"] == "NOT ENOUGH INFO" or r["gold_stage"] == "top5" for r in rows),
    "strict_gain_if_rank6-10_moved_into_top5_and_label_kept": sum(r["label_ok"] and r["gold_stage"] == "rank6-10" for r in ver),
    "wrong_label_with_gold_in_top5": sum((not r["label_ok"]) and r["gold_stage"] == "top5" for r in ver),
    "wrong_label_nei_gold": sum((not r["label_ok"]) and r["gold"] == "NOT ENOUGH INFO" for r in rows),
}
bins = [0, .5, .6, .7, .8, .9, 1.01]
S["accuracy_by_confidence"] = {}
for lo, hi in zip(bins, bins[1:]):
    rs = [r for r in rows if lo <= r["confidence"] < hi]
    if rs: S["accuracy_by_confidence"][f"{lo:.1f}-{min(hi,1):.1f}"] = {"n": len(rs), "label_acc": round(sum(r["label_ok"] for r in rs) / len(rs), 3)}
S["accuracy_by_member_agreement"] = {}
for k in range(1, 9):
    rs = [r for r in rows if r["members_agreeing"] == k]
    if rs: S["accuracy_by_member_agreement"][f"{k}/8"] = {"n": len(rs), "label_acc": round(sum(r["label_ok"] for r in rs) / len(rs), 3)}
S["multi_page"] = {"n": sum(r["multi_page"] for r in rows), "strict": sum(r["multi_page"] and r["strict_ok"] for r in rows),
                   "stage": dict(collections.Counter(r["gold_stage"] for r in rows if r["multi_page"]))}
S["errors_by_domain"] = {}
for dom in sorted({r["domain"] for r in rows}, key=str):
    rs = [r for r in rows if r["domain"] == dom]
    S["errors_by_domain"][str(dom)] = {"n": len(rs), "strict": round(sum(r["strict_ok"] for r in rs) / len(rs), 3)}
S["nei_errors"] = {"n": sum(r["gold"] == "NOT ENOUGH INFO" and not r["label_ok"] for r in rows),
                   "pred": dict(collections.Counter(r["pred"] for r in rows if r["gold"] == "NOT ENOUGH INFO" and not r["label_ok"])),
                   "high_conf_>=0.8": sum(r["gold"] == "NOT ENOUGH INFO" and not r["label_ok"] and r["confidence"] >= .8 for r in rows)}
(HERE / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=2), encoding="utf-8")
with open(HERE / "cases.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ---- examples with sentence text ----
rng = random.Random(2026)
pick = {}
for name, cond in [("refutes→NEI, gold in top 5", lambda r: r["gold"] == "refutes" and r["pred"] == "NOT ENOUGH INFO" and r["gold_stage"] == "top5"),
                   ("NEI→refutes", lambda r: r["gold"] == "NOT ENOUGH INFO" and r["pred"] == "refutes"),
                   ("supports→refutes, gold in top 5", lambda r: r["gold"] == "supports" and r["pred"] == "refutes" and r["gold_stage"] == "top5"),
                   ("label right, gold at rank 6–10", lambda r: r["label_ok"] and r["gold_stage"] == "rank6-10")]:
    idx = [i for i, r in enumerate(rows) if cond(r)]
    pick[name] = sorted(rng.sample(idx, min(8, len(idx))))
need = {p for ids in pick.values() for i in ids for p, _ in hop_ev[i]} | \
       {p for ids in pick.values() for i in ids if verifiable[i] for g in groups(dev[i]) for p, _ in g}
text = {}
with open(ROOT / "wiki_pages.jsonl", encoding="utf-8") as f:
    for line in f:
        page = json.loads(line)
        if page["id"] in need:
            for raw in page["lines"].split("\n"):
                parts = raw.split("\t")
                if len(parts) >= 2 and parts[0].isdigit():
                    text[(page["id"], int(parts[0]))] = parts[1].replace(" ", "")
md = ["# 17b dev error examples (random, seed 2026)\n"]
for name, ids in pick.items():
    md.append(f"\n## {name}\n")
    for i in ids:
        r, gs = rows[i], set().union(*groups(dev[i])) if verifiable[i] and groups(dev[i]) else set()
        md.append(f"\n**{r['id']}** gold {r['gold']} / pred {r['pred']} (S {r['p_sup']:.2f} R {r['p_ref']:.2f} N {r['p_nei']:.2f}, "
                  f"{r['members_agreeing']}/8 agree)  \nclaim：{r['claim']}\n")
        for p, s in hop_ev[i]:
            md.append(f"- {'★' if (p, s) in gs else '·'} {p}#{s}：{text.get((p, s), '?')[:160]}")
        missing = [x for x in sorted(gs) if list(x) not in hop_ev[i]]
        for p, s in missing[:3]:
            md.append(f"- ✗ (gold, not in top 5, rank {ranked[i].index((p, s)) + 1 if (p, s) in ranked[i] else '—'}) {p}#{s}：{text.get((p, s), '?')[:160]}")
(HERE / "examples.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print(json.dumps(S, ensure_ascii=False, indent=1))
