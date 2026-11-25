# Written with help from Claude (Anthropic), a generative AI assistant.
"""76 (CPU): two ablation submissions for the report (user request: use spare slots for report material; not candidates).
A) single model: Y-group Qwen3.5-0.8B argmax labels + 66-49's final evidence (20c top 5 where 66-49 says NEI).
B) 66-49's labels + first-pass evidence only (sub14 RoBERTa/DeBERTa mean-rank top 5, no second hop / conditional reranker / completion).
Prints dev strict for both (same constructions on dev) and writes past_submissions/submission-76A-single / submission-76B-firstpass."""
import contextlib, csv, glob, io, json, runpy
from pathlib import Path
import torch
with contextlib.redirect_stdout(io.StringIO()):
    r = runpy.run_path("analysis/recall68/recall68.py")
gold, dp, E66, gs, rank_m = r["gold"], r["dev_pred"], r["E66"], r["gold_sets"], r["rank_m"]
L = ["supports", "refutes", "NOT ENOUGH INFO"]
ok = lambda n, lab, e: int(lab) == int(gold[n]) and (int(gold[n]) == 2 or any(g <= set(map(tuple, e)) for g in gs[n]))
Y = torch.load(glob.glob("bert_student_output/cache/cls_probs/cls_probs_sub27bY_Qwen3.5-0.8B_*[!n].pt")[0])
yd, yt = Y["dev"].argmax(1), Y["test"].argmax(1)
ev20 = json.load(open("bert_student_output/past_submissions/submission-20c/submission-20c-evidence.json", encoding="utf-8"))
print("66-49 dev strict (CPU)", sum(ok(n, dp[n], E66[n]) for n in range(3000)))
print("A single model dev strict", sum(ok(n, yd[n], E66[n] if int(dp[n]) != 2 else ev20["dev_evidence"][n][:5]) for n in range(3000)),
      "| accuracy", f"{(yd == torch.as_tensor(gold)).float().mean():.4f}")
print("B first-pass evidence dev strict", sum(ok(n, dp[n], rank_m[n][:5]) for n in range(3000)))
rows = list(csv.DictReader(open("bert_student_output/past_submissions/submission-66-49/submission-66-49.csv", encoding="utf-8")))
# test first-pass ranking (as the notebook's pool_order)
lists = [json.load(open(glob.glob(f"bert_student_output/cache/rerank_scores/rerank_scores_sub14_{a}_test_*.json")[0], encoding="utf-8")) for a in ("deberta", "roberta")]
def first5(n):
    rk = {}
    for ranked in lists:
        for k, (_, p, s) in enumerate(ranked[n]): rk.setdefault((p, s), []).append(k)
    return [list(q) for q in sorted(rk, key=lambda q: sum(rk[q]) / len(rk[q]) + 1000 * (len(rk[q]) < 2))[:5]]
def write(name, out):
    d = Path(f"bert_student_output/past_submissions/{name}"); d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "predicted_label", "predicted_evidence"]); w.writeheader(); w.writerows(out)
    print("wrote", d / f"{name}.csv")
A, B = [], []
for n, row in enumerate(rows):
    lab = L[int(yt[n])]
    ev = json.loads(row["predicted_evidence"]) or [list(e) for e in ev20["test_evidence"][n][:5]]
    A.append({"id": row["id"], "predicted_label": lab, "predicted_evidence": json.dumps([] if lab == "NOT ENOUGH INFO" else ev, ensure_ascii=False)})
    B.append({"id": row["id"], "predicted_label": row["predicted_label"],
              "predicted_evidence": json.dumps([] if row["predicted_label"] == "NOT ENOUGH INFO" else first5(n), ensure_ascii=False)})
print("A: test labels differing from 66-49", sum(a["predicted_label"] != r_["predicted_label"] for a, r_ in zip(A, rows)),
      "| B: evidence differing", sum(b["predicted_evidence"] != r_["predicted_evidence"] for b, r_ in zip(B, rows)))
write("submission-76A-single", A); write("submission-76B-firstpass", B)
